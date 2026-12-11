# PR #10621: fresh CUDA SP1 evidence, 2026-12-11

This is a new paired run for [PR #10621](https://github.com/vllm-project/vllm-omni/pull/10621), not recovered data from the original experiment. The old raw artifacts were not found. The PR source was not changed.

| Measurement | Baseline | PR head |
| --- | ---: | ---: |
| Global-MSE PSNR vs reference | 13.2972 dB | 18.1377 dB |
| Mean per-frame PSNR | 14.7800 dB | 20.5749 dB |
| Mean per-frame SSIM | 0.431958 | 0.650522 |
| Mean warm 201-frame request (3 requests) | 41.6145 s | 42.5447 s |
| Mean arrival interval, chunks 8–15 (zero-based) | 2.4954 s | 2.5526 s |

The request-time difference is 2.24% for this run. These are three serial repeats of one fixed workload/seed, not a multi-workload performance estimate. Baseline was measured before candidate on the same reserved GPU; order was not randomized. We did not remeasure the original internal VAE GPU timing or noise-draw count rows.

## Artifacts

- [Full comparison video](comparison.mp4) (left: baseline; middle: PR; right: reference).
- [Selected-frame preview](comparison-preview.png), plus full-resolution lossless triptychs for frames [0](comparison-frame-000.png), [48](comparison-frame-048.png), [96](comparison-frame-096.png), [144](comparison-frame-144.png), [200](comparison-frame-200.png). Individual arm PNGs are included in this directory.
- Raw chunk timings: [baseline](baseline-timing-raw.csv), [candidate](candidate-timing-raw.csv). Each has 3 requests × 17 chunks. Request totals and excluded warmup times are in [metrics.json](metrics.json).
- Full 201-frame quality rows: [baseline](baseline-quality-per-frame.csv), [candidate](candidate-quality-per-frame.csv).
- Exact source/parameter/runtime manifests: [baseline](baseline-manifest.json), [candidate](candidate-manifest.json), [reference](official-manifest.json); [input hashes](input-manifest.json).
- [Capture and analysis scripts](reproduce/) with private paths replaced by environment variables/relative output directories. Full raw RGB8 `.npy` arrays are retained locally, not included in this publication; `raw_rgb_sha256` hashes each complete `.npy` file, including its header.

## Matched workload and reference

Baseline `bc7a0f487937cc16f2bc5dcfc3a48713cd3dd51e`; PR `6edbbcc9338848374b65d18682dc87926f5f26d9`; [official source](https://github.com/Robbyant/lingbot-world-v2/tree/1895d300d8ac936401689b26389f51cbd36530eb) `1895d300d8ac936401689b26389f51cbd36530eb`. Shared DiT tensors: `robbyant/lingbot-world-v2-14b-causal-fast-diffusers` snapshot `59cccf49f2d2dd27418ae7a04b82b10868d455c2`. The official class strictly loaded all 1421 tensor keys from these same tensor files.

Example 03 image, prompt and recorded camera actions; seed 42; 201 frames, 832×464; four DMD steps; shift 10; SP1/TP1; eager; TF32 disabled. Official chunk size is explicitly 3, local attention 18, sink 9. Omni keeps BF16 VAE; native reference keeps its FP32 VAE. The image's aspect-ratio/max-area conversion yields 832×464. Prompt and input checksums are in the manifests. The native UMT5/tokenizer assets were reused from a cache; their exact download revision was not recovered. Reproduction requires supplying files matching the published hashes, rather than assuming any latest checkpoint is equivalent.

One NVIDIA L20X, driver 570.133.20, PyTorch 2.14.0+cu130, CUDA runtime 13.0, vLLM 0.34.0, diffusers 0.42.0, transformers 5.22.0. The runtime was reused from a preinstalled environment with inherited site-packages; original wheel download provenance was not recovered, so this is not a complete environment lock. No runtime packages were modified for the experiment. PyTorch build git SHA: `08187d9e0fba026dc8217405802ab5381dc88d90`; installed vLLM wheel tag: `cp38-abi3-linux_x86_64`, installed RECORD SHA256: `99659aa202de52928ad675ef3d3ad85e6b5c4643058221dccd25847953adb1fd`. The separate CPU targeted-test environment is not the GPU runtime. All full captures and both timing arms used a single scheduler reservation. A 9-frame end-to-end smoke passed for each arm before its full run.

Reference attention uses vLLM 0.34's bundled FA2 through a module-local keyword adapter, not the old standalone flash-attn binary (which was incompatible with this PyTorch ABI). Before native generation, the wrapper's actual attention packing route passed a small BF16 CUDA comparison to FP32 SDPA (`rtol=atol=0.02`). Native source was unchanged; the wrapper also adapts DiT loading to the shared tensor files. This is an adapted official reference, not proof of equivalence to every upstream attention build.

## Measurement definitions

Quality uses all 201 full-resolution uint8 RGB frames captured before video encoding. PSNR uses data range 255; both global-MSE PSNR and arithmetic mean per-frame PSNR are explicitly reported. SSIM is the mean of per-frame `skimage.metrics.structural_similarity` (0.26.0), `channel_axis=-1`, `data_range=255`, `win_size=7`, `gaussian_weights=False`, `use_sample_covariance=True`. The encoded video is for visual inspection only and is not the metric source. Reference agreement does not establish perceptual superiority or exact equality.

Each Omni timing process excludes one complete 201-frame warmup, then records three requests with RGB capture disabled. Time is client `AsyncOmni` wall time through stream completion, including decode, output transport and postprocessing; process/model startup is excluded. Chunk intervals are consecutive iterator arrivals. The chunks 8–15 mean pools 24 observations clustered within three requests. No confidence interval or kernel-only latency claim is made.

## Scope and validation

The paired command exited successfully. CPU checks for the targeted RoPE review passed (3 passed, 63 deselected, separate PyTorch 2.13 environment); a direct CPU cache check on PyTorch 2.14 confirmed canonical FP64 tables and reuse across BF16/FP32 activation requests. Those checks do not exercise CUDA module migration or Ascend. The technical reply on [RoPE ownership/cache/offload](https://github.com/vllm-project/vllm-omni/pull/10621#issuecomment-7614056502) documents the retained device-cache memory limitation.

**CUDA SP1 evidence only. Ascend SP8 remains unverified; issue #10528 remains open.**

## Visual attribution

Visuals are generated from Robbyant's LingBot-World v2 Example 03 image and camera trajectory. Source: [pinned Example 03](https://github.com/Robbyant/lingbot-world-v2/tree/1895d300d8ac936401689b26389f51cbd36530eb/examples/03); [source license, CC BY-NC-SA 4.0](https://github.com/Robbyant/lingbot-world-v2/blob/1895d300d8ac936401689b26389f51cbd36530eb/LICENSE.txt). Generated/selected comparison images and video are provided under the same CC BY-NC-SA 4.0 terms, with comparison labels/layout added. This attribution concerns the visual artifacts.
