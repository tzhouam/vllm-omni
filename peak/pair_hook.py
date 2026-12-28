"""Per-request arm selection for the paired TaoMate-R1 USP2 benchmark (vllm-omni sources stay untouched).

Loaded by a generated ``sitecustomize.py`` in every process ``vllm serve`` starts (see pair_client.py).
Wraps only ``TaoMateR1Pipeline.prepare_encode``; nothing else is patched and no timing is added.

Environment, fixed at server launch: TAO_PAIR_DIR (output directory, enables the hook) and
TAO_PAIR_SCHEDULE (JSON array of {name, frames, arm, dump}; one entry per client request, in order).
Each rank writes pair_rank<rank>_<ordinal>.json per request for the client to check.

Arm letters: C sets ``_r1_commit_first``, D the pool's ``overlap_d2d``, F ``_r1_direct_fa3_output`` and
X ``_r1_direct_output_exchange``; each is switched off when its letter is absent. A pipeline without
``_r1_commit_first`` is accepted only when no schedule entry uses C, and is then recorded as null.

Optional TAO_PROBE_CONDITION=1: on dump requests only, right after the original ``prepare_encode`` and so
before any denoise, each rank clones the session's ``text_embeddings`` and ``anchors`` to float CPU and
records their SHA-256 for the client to compare with the dumped chunk 0.
"""

import functools
import hashlib
import importlib.abc
import json
import os
import sys
from pathlib import Path

OUT = os.environ.get("TAO_PAIR_DIR")
SCHEDULE = json.loads(os.environ.get("TAO_PAIR_SCHEDULE", "[]"))
TARGET = "vllm_omni.diffusion.models.taomate_r1.pipeline"
ATTRS = ("_r1_direct_fa3_output", "_r1_direct_output_exchange", "_r1_condition_kv_overlap_d2d")
USES_C = any("C" in str(entry.get("arm", "")) for entry in SCHEDULE if isinstance(entry, dict))
PROBE = os.environ.get("TAO_PROBE_CONDITION") == "1"
ordinal = -1  # client requests seen by this process; the engine's throwaway warmup is not counted


def digest(tensor):
    """SHA-256 of a float CPU clone; the dump writes the same ``.float().cpu()`` values."""
    value = tensor.detach().clone().float().cpu().contiguous()
    return {
        "sha256": hashlib.sha256(value.numpy().tobytes()).hexdigest(),
        "shape": list(value.shape),
        "source_dtype": str(tensor.dtype),
    }


def patch(mod):
    cls = mod.TaoMateR1Pipeline
    original = cls.__dict__["prepare_encode"]  # KeyError on source drift fails the import, and so the server

    @functools.wraps(original)
    def prepare_encode(self, state, **kwargs):
        global ordinal
        session_id = self._bound_session_id(state)
        if session_id in self._tm_warmup_session_ids:
            return original(self, state, **kwargs)
        ordinal += 1
        # Every check below sees the same inputs on both ranks, so both fail together.
        if ordinal >= len(SCHEDULE):
            raise RuntimeError(f"pair hook: request {ordinal} is beyond the {len(SCHEDULE)}-entry schedule")
        entry = SCHEDULE[ordinal]
        name, arm = entry["name"], entry["arm"]
        frames = int(getattr(state.sampling, "num_frames", None) or 0)
        if frames != entry["frames"]:
            raise RuntimeError(f"pair hook: request {ordinal} ({name}) has {frames} frames, schedule {entry['frames']}")
        missing = [attr for attr in ATTRS if not hasattr(self, attr)]
        if missing or self._r1_condition_kv_overlap_d2d is not True:
            raise RuntimeError(f"pair hook: missing {missing} or the pool is not constructed with overlap_d2d")
        has_commit = hasattr(self, "_r1_commit_first")
        if USES_C and not has_commit:
            raise RuntimeError("pair hook: the schedule uses arm C but the pipeline has no _r1_commit_first")
        if has_commit:
            self._r1_commit_first = "C" in arm
        self._r1_direct_fa3_output = "F" in arm
        self._r1_direct_output_exchange = "X" in arm
        self._r1_dump_latents_dir = Path(OUT) / "dumps" / name if entry["dump"] else None
        import torch
        torch.cuda.reset_peak_memory_stats(self.device)
        result = original(self, state, **kwargs)
        pool = self._r1_condition_kv
        if pool is None or not hasattr(pool, "overlap_d2d"):
            raise RuntimeError(f"pair hook: request {ordinal} ({name}) has no live condition K/V pool with overlap_d2d")
        pool.overlap_d2d = "D" in arm  # before the session's first forward
        owns_session = bool(pool.owns(session_id))
        d2d_stream = getattr(pool, "_d2d_stream", None) is not None
        if "D" in arm and not (owns_session and d2d_stream):
            raise RuntimeError(
                f"pair hook: request {ordinal} ({name}) arm {arm} cannot overlap: "
                f"pool owns session={owns_session}, d2d stream={d2d_stream}"
            )
        commit_first = self._r1_commit_first if has_commit else None
        if has_commit and commit_first is not ("C" in arm):
            raise RuntimeError(f"pair hook: request {ordinal} ({name}) arm {arm}: _r1_commit_first={commit_first!r}")
        actual = (
            ("C", commit_first is True),
            ("D", pool.overlap_d2d),
            ("F", self._r1_direct_fa3_output),
            ("X", self._r1_direct_output_exchange),
        )
        scalars = (bool, int, float, str, type(None))
        record = {
            "ordinal": ordinal,
            "name": name,
            "frames": frames,
            "mode": "".join(letter for letter, on in actual if on) or "-",
            "rank": int(self._dit_rank),
            "pid": os.getpid(),
            "session_id": session_id,
            "dump_dir": str(self._r1_dump_latents_dir) if self._r1_dump_latents_dir else None,
            "commit_first": commit_first,
            "pool": {
                "constructor_overlap_d2d": self._r1_condition_kv_overlap_d2d,
                **{key: value for key, value in getattr(pool, "__dict__", {}).items() if isinstance(value, scalars)},
                "overlap_d2d": bool(pool.overlap_d2d),
                "owns_session": owns_session,
                "d2d_stream": d2d_stream,
            },
        }
        if PROBE and entry["dump"]:
            session = self._session(state)
            record["condition"] = {key: digest(getattr(session, key)) for key in ("text_embeddings", "anchors")}
        path = os.path.join(OUT, f"pair_rank{record['rank']}_{ordinal:03d}.json")
        with open(path + ".tmp", "w") as handle:
            json.dump(record, handle)
        os.replace(path + ".tmp", path)
        return result

    cls.prepare_encode = prepare_encode
    decode_original = cls.__dict__["post_decode"]

    @functools.wraps(decode_original)
    def measured_decode(self, state, **kwargs):
        import torch
        index = state.chunk_index
        result = decode_original(self, state, **kwargs)
        if ordinal >= 0:
            rank = int(self._dit_rank)
            row = {
                "request": SCHEDULE[ordinal]["name"], "rank": rank, "chunk": index,
                "live_allocated_bytes": torch.cuda.memory_allocated(self.device),
                "live_reserved_bytes": torch.cuda.memory_reserved(self.device),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
            }
            with (Path(OUT) / f"peaks_{rank}.jsonl").open("a") as stream:
                print(json.dumps(row), file=stream)
        return result

    cls.post_decode = measured_decode


class Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):  # get_source, is_package, ... for inspect and linecache
        return getattr(self.inner, name)

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        patch(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != TARGET:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = Loader(spec.loader)
                return spec
        return None


def install():
    if OUT and not any(isinstance(finder, Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, Finder())
