"""Capture the pinned official implementation using the shared DiT weights."""
import argparse
import os
import json
from pathlib import Path
import sys
from functools import partial
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from run_omni import MODEL, PROMPT


def main(args):
    root = Path(__file__).parent
    sys.path.insert(0, str(root / "official"))
    import wan
    from wan.configs import WAN_CONFIGS
    import wan.image2video as implementation
    import wan.modules.attention as attention
    from safetensors.torch import load_file
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    # Pin FA2 even if the environment also contains an FA3 package.
    attention.FLASH_ATTN_3_AVAILABLE = False
    attention.flash_attn = SimpleNamespace(
        flash_attn_varlen_func=partial(flash_attn_varlen_func, fa_version=2)
    )
    attention.FLASH_ATTN_2_AVAILABLE = True

    # Exercise the actual native packing route before loading model weights.
    generator = torch.Generator(device="cuda").manual_seed(42)
    q = torch.randn((1, 7, 2, 128), device="cuda", dtype=torch.bfloat16, generator=generator)
    k = torch.randn((1, 11, 2, 128), device="cuda", dtype=torch.bfloat16, generator=generator)
    v = torch.randn((1, 11, 2, 128), device="cuda", dtype=torch.bfloat16, generator=generator)
    actual = attention.flash_attention(q, k, v)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float()
    ).transpose(1, 2).bfloat16()
    assert actual.shape == q.shape and actual.dtype == q.dtype and torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    del q, k, v, actual, expected

    # Use the exact Diffusers DiT tensor files supplied to both Omni arms.
    # Build the official class from its native configuration, avoiding the
    # incompatible Diffusers config schema. Require complete strict loading.
    def aligned_dit(model_cls, checkpoint_dir, subfolder, config, torch_dtype, extra=None):
        model = model_cls(**implementation._dit_kwargs_from_config(config, extra))
        folder = Path(MODEL) / "transformer"
        index = json.loads((folder / "diffusion_pytorch_model.safetensors.index.json").read_text())
        state = {}
        for filename in sorted(set(index["weight_map"].values())):
            state.update(load_file(str(folder / filename)))
        model.load_state_dict(state, strict=True)
        del state
        return model.to(dtype=torch_dtype)

    implementation.load_dit_model = aligned_dit
    pipe = wan.WanI2VCausal(
        config=WAN_CONFIGS["i2v-A14B"], checkpoint_dir=MODEL,
        assets_dir=os.environ["LINGBOT_NATIVE_ASSETS"],
        device_id=0, rank=0, local_attn_size=18, sink_size=9,
        infer_mode="causal_fast", convert_model_dtype=True,
    )
    video = pipe.generate(
        PROMPT, Image.open(root / "official/examples/03/image.jpg").convert("RGB"),
        action_path=str(root / "official/examples/03"), chunk_size=3,
        max_area=480*832, frame_num=args.frames, shift=10.0, seed=42,
        offload_model=True,
    )
    assert torch.isfinite(video).all(), "nonfinite official output"
    pixels = (video / 2 + 0.5).clamp(0, 1).float().mul(255).round().to(torch.uint8)
    pixels = pixels.permute(1, 2, 3, 0).cpu().numpy()
    assert pixels.shape == (args.frames, 464, 832, 3), pixels.shape
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    np.save(out / "rgb.npy", pixels)
    (out / "manifest.json").write_text(json.dumps({
        "source_revision": "1895d300d8ac936401689b26389f51cbd36530eb",
        "dit_weight_revision": "59cccf49f2d2dd27418ae7a04b82b10868d455c2",
        "dit_loading": "official class, strict load of identical Diffusers DiT tensor files",
        "vae_assets": "Wan-AI/Wan2.1-I2V-14B-480P@6b73f84e66371cdfe870c72acd6826e1d61cf279",
        "text_encoder_assets": "cached Wan2.2-TI2V-5B shared UMT5 BF16 checkpoint",
        "prompt": PROMPT, "seed": 42, "shape": list(pixels.shape),
        "attention": "vLLM 0.34 bundled FA2 via keyword-only API adapter; not standalone flash-attn", "local_attn_size": 18, "sink_size": 9,
        "chunk_size": 3, "shift": 10, "timestep_indices": [0,250,500,750],
        "dtype": "BF16 DiT, native FP32 VAE", "sp": 1,
        "offload_model": True,
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(0), "tf32": torch.backends.cuda.matmul.allow_tf32,
        "pixel_format": "uint8 RGB before video encoding",
    }, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--output", required=True)
    p.add_argument("--frames", type=int, default=201)
    main(p.parse_args())
