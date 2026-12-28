# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check and time TaoMate's staged FA3 output variants with two-rank NCCL."""

import argparse
import json
import os
import sys
from collections.abc import Callable
from contextlib import redirect_stdout
from datetime import timedelta
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
import torch.distributed as dist

with redirect_stdout(sys.stderr):
    from vllm_omni.diffusion.distributed.comm import SeqAllToAll4D
    from vllm_omni.diffusion.models.taomate_h3.attention import (
        StreamContext,
        StreamMode,
        TaoMateH3StreamingAttention,
        _stream_fa3,
    )
    from vllm_omni.diffusion.models.taomate_h3.qkv_pack import exchange_packed_output

WORLD_SIZE = 2
HEADS = 28
HEAD_DIM = 128
QUERY_ROWS = 4164
KV_ROWS = 33771
PACKED_ROWS = 4224
SEED = 9111
VARIANTS = {
    "baseline": (False, False),
    "direct_fa3_output": (True, False),
    "direct_output_exchange": (False, True),
    "both": (True, True),
}


def measure_pair(baseline: Callable, candidate: Callable, pairs: int, warmup_pairs: int) -> list[dict]:
    functions = (baseline, candidate)
    events = tuple((torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in functions)
    samples = []
    for trial in range(-warmup_pairs, pairs):
        order = (0, 1) if trial % 2 == 0 else (1, 0)
        for index in order:
            start, end = events[index]
            start.record()
            functions[index]()
            end.record()
        events[order[-1]][1].synchronize()
        if trial >= 0:
            baseline_ms, candidate_ms = (start.elapsed_time(end) for start, end in events)
            samples.append(
                {"order": "AB" if order[0] == 0 else "BA", "baseline_ms": baseline_ms, "candidate_ms": candidate_ms}
            )
    return samples


def run(rank: int, device: torch.device, args: argparse.Namespace) -> dict:
    generator = torch.Generator(device=device).manual_seed(SEED + rank)

    def random(shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=generator)

    # Q has the actual after-all-to-all stride. K/V are already staged.
    qkv = random((PACKED_ROWS, 3, HEADS, HEAD_DIM)).unbind(1)
    key = random((KV_ROWS, HEADS, HEAD_DIM))
    value = random((KV_ROWS, HEADS, HEAD_DIM))
    cache = SimpleNamespace(assemble=lambda *args: (key, value))
    attention = object.__new__(TaoMateH3StreamingAttention)
    torch.nn.Module.__init__(attention)
    attention.layer_index = 0
    attention._flash_attn_func = None
    attention.platform_attention = None
    fa3 = _stream_fa3(device, torch.bfloat16)
    assert fa3 is not None, "TaoMate fell back from bundled FA3"
    contexts = {
        name: StreamContext(
            cache=cache,
            mode=StreamMode.NOISY,
            condition_rows=torch.empty(0, dtype=torch.long, device=device),
            media_rows=torch.arange(QUERY_ROWS, device=device),
            seq_len=PACKED_ROWS,
            media_span=(0, QUERY_ROWS),
            condition_staged=True,
            use_fa3=True,
            direct_fa3_output=placement,
            direct_output_exchange=exchange,
        )
        for name, (placement, exchange) in VARIANTS.items()
    }

    def verify_fa3(*, out=None, **kwargs):
        assert out is not None, "direct-output flag did not pass a destination to FA3"
        result = fa3(out=out, **kwargs)
        assert result.data_ptr() == out.data_ptr(), "FA3 returned different storage"
        return result

    def local_output(name: str, flash: Callable = fa3) -> torch.Tensor:
        return attention._staged_condition_attention(*qkv, contexts[name], HEAD_DIM**-0.5, flash)

    def reverse(name: str, output: torch.Tensor) -> torch.Tensor:
        if contexts[name].direct_output_exchange:
            return exchange_packed_output(output, WORLD_SIZE, dist.group.WORLD)
        return SeqAllToAll4D.apply(dist.group.WORLD, output.unsqueeze(0), 1, 2, False)[0]

    baseline = local_output("baseline")
    assert baseline.shape == (PACKED_ROWS, HEADS, HEAD_DIM)
    assert torch.isfinite(baseline).all().item()
    expected = reverse("baseline", baseline)
    assert expected.shape == (PACKED_ROWS // WORLD_SIZE, WORLD_SIZE * HEADS, HEAD_DIM)
    for name, (placement, _) in VARIANTS.items():
        actual_local = local_output(name, verify_fa3 if placement else fa3)
        assert torch.equal(actual_local.view(torch.int16), baseline.view(torch.int16)), name
        assert torch.count_nonzero(actual_local[QUERY_ROWS:]).item() == 0, name
        actual = reverse(name, actual_local)
        assert actual.is_contiguous() and actual.shape == expected.shape, name
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), name
    del baseline, expected, actual_local, actual

    measures = {}
    if not args.correctness_only:
        for name in VARIANTS:
            if name == "baseline":
                continue
            measures[name] = measure_pair(
                lambda: reverse("baseline", local_output("baseline")),
                lambda name=name: reverse(name, local_output(name)),
                args.pairs,
                args.warmup_pairs,
            )
    return {"rank": rank, "bitwise": {name: True for name in VARIANTS}, "samples": measures}


def summarize(rank_reports: list[dict]) -> dict:
    result = {}
    for name in rank_reports[0]["samples"]:
        paired_max = [
            {
                "order": pair[0]["order"],
                "baseline_ms": max(sample["baseline_ms"] for sample in pair),
                "candidate_ms": max(sample["candidate_ms"] for sample in pair),
            }
            for pair in zip(*(report["samples"][name] for report in rank_reports))
        ]
        result[name] = {
            "samples": paired_max,
            "median_baseline_ms": median(sample["baseline_ms"] for sample in paired_max),
            "median_candidate_ms": median(sample["candidate_ms"] for sample in paired_max),
            "median_paired_saving_ms": median(sample["baseline_ms"] - sample["candidate_ms"] for sample in paired_max),
        }
    return result


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--warmup-pairs", type=int, default=3)
    parser.add_argument("--correctness-only", action="store_true")
    parser.add_argument("--output", type=Path, help="Write JSON to this file instead of stdout")
    args = parser.parse_args()
    if args.pairs < 2 or args.warmup_pairs < 1:
        parser.error("provide at least two measured pairs and one warm-up pair")
    if int(os.environ.get("WORLD_SIZE", "1")) != WORLD_SIZE:
        parser.error("run with torchrun --standalone --nproc-per-node=2 inside one reservation")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    with torch.accelerator.device_index(rank):
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=90))
        try:
            local_report = run(rank, device, args)
            rank_reports = [None] * WORLD_SIZE
            dist.all_gather_object(rank_reports, local_report)
            if rank == 0:
                payload = {
                    "query_rows": QUERY_ROWS,
                    "kv_rows": KV_ROWS,
                    "packed_rows": PACKED_ROWS,
                    "head_shape": [HEADS, HEAD_DIM],
                    "first_seed": SEED,
                    "scope": "FA3, output placement, and reverse NCCL. KV is pre-staged.",
                    "ranks": rank_reports,
                    "max_rank_per_pair": summarize(rank_reports),
                }
                report = json.dumps(payload, indent=2, allow_nan=False)
                if args.output is None:
                    print(report)
                else:
                    args.output.write_text(report + "\n")
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
