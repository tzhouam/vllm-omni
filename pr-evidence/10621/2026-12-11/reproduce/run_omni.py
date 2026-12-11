"""Pinned-PR validation runner; no model/source modifications."""
import argparse
import asyncio
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

PROMPT = "A serene lakeside scene with a lone tree standing in calm water, surrounded by distant snow-capped mountains under a bright blue sky with drifting white clouds — gentle ripples reflect the tree and sky, creating a tranquil, meditative atmosphere."
MODEL = os.environ["LINGBOT_MODEL_SNAPSHOT"]


async def run(args):
    from vllm_omni.entrypoints.async_omni import AsyncOmni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    assets = Path(__file__).parent / "official" / "examples"
    model_config = {
        "lingbot_action_root": str(assets),
        "ar_diffusion_height": 464,
        "ar_diffusion_width": 832,
        "ar_diffusion_kv_config": {"gpu_memory_fraction": 0.6, "warmup_cudagraph": False},
        "lingbot_reuse_last_step_kv": False,
        "lingbot_share_first_block_kv": False,
        "lingbot_vae_spatial_sharding": False,
        "lingbot_vae_decode_fast_path": False,
    }
    meta = {
        "source_revision": args.revision,
        "weight_revision": "59cccf49f2d2dd27418ae7a04b82b10868d455c2",
        "seed": 42, "frames": args.frames, "height": 464, "width": 832,
        "steps": 4, "flow_shift": 10, "prompt": PROMPT,
        "model_config": model_config,
        "mode": args.mode, "torch": torch.__version__,
        "vllm": importlib.metadata.version("vllm"),
        "diffusers": importlib.metadata.version("diffusers"),
        "transformers": importlib.metadata.version("transformers"),
        "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "tf32": torch.backends.cuda.matmul.allow_tf32,
        "attention_backend": "FLASH_ATTN", "dtype": "bfloat16",
        "sp": 1, "tp": 1, "enforce_eager": True,
        "pixel_format": "uint8 RGB before video encoding",
    }
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))
    engine = AsyncOmni(
        model=MODEL,
        engine_backend="vllm_omni.experimental.ar_diffusion.engine.ARDiffusionEngine",
        enforce_eager=True, dtype="bfloat16", tensor_parallel_size=1,
        ulysses_degree=1, max_num_seqs=1, step_execution=True,
        diffusion_streaming_output=True, diffusion_attention_backend="FLASH_ATTN",
        model_config=model_config,
    )
    prompt = {"prompt": PROMPT, "multi_modal_data": {"image": str(assets / "03/image.jpg")}}

    async def request(name, capture):
        sampling = OmniDiffusionSamplingParams(
            height=464, width=832, num_frames=args.frames, num_inference_steps=4,
            max_sequence_length=512, seed=42, output_type="np",
            extra_args={"flow_shift": 10.0, "action_path": "03"},
        )
        chunks, rows = [], []
        started = previous = time.perf_counter()
        frames = 0
        async for output in engine.generate(prompt, sampling, request_id=name):
            arrived = time.perf_counter()
            if getattr(output, "error", None):
                raise RuntimeError(output.error)
            images = getattr(output, "images", None)
            if images is None or len(images) == 0:
                continue
            assert len(images) == 1, len(images)
            pixels = np.asarray(images[0])
            if pixels.ndim == 5 and pixels.shape[0] == 1:
                pixels = pixels[0]
            assert pixels.ndim == 4 and pixels.shape[1:] == (464, 832, 3), pixels.shape
            assert pixels.dtype == np.uint8, pixels.dtype
            metadata = (getattr(output, "multimodal_output", None) or {}).get("metadata", {})
            index = metadata["ar_diffusion"]["chunk_index"]
            assert index == len(rows), (index, len(rows))
            assert len(pixels) == (9 if index == 0 else 12), (index, pixels.shape)
            rows.append({"request": name, "chunk_index": index, "frames": len(pixels),
                         "arrival_seconds": arrived-started, "interval_seconds": arrived-previous})
            previous = arrived
            frames += len(pixels)
            if capture:
                chunks.append(pixels.copy())
        elapsed = time.perf_counter()-started
        assert frames == args.frames, (frames, args.frames)
        assert len(rows) == (args.frames + 3) // 12
        if capture:
            np.save(out / "rgb.npy", np.concatenate(chunks))
        return elapsed, rows

    try:
        if args.mode == "timing":
            warmup, _ = await request("warmup", False)
            rows, measurements = [], []
            for iteration in range(3):
                elapsed, current_rows = await request(f"measured-{iteration}", False)
                rows.extend(current_rows)
                measurements.append(elapsed)
            result = {"warmup_seconds": warmup, "request_seconds": measurements,
                      "measurement": "client AsyncOmni wall time through stream completion; includes transport/postprocess", "n": 3}
        else:
            elapsed, rows = await request("capture", True)
            result = {"capture_request_seconds_not_a_timing_result": elapsed}
        with (out / "timing.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        (out / "result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--frames", type=int, default=201)
    p.add_argument("--mode", choices=["capture", "timing"], default="capture")
    asyncio.run(run(p.parse_args()))
