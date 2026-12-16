# LingBot-World 2.0 on NVIDIA L20X

Recordings for [vLLM-Omni #12116](https://github.com/vllm-project/vllm-omni/pull/12116) at [0e299fcc888c534970374f2b843bcfa3b9b2defb](https://github.com/tzhouam/vllm-omni/commit/0e299fcc888c534970374f2b843bcfa3b9b2defb).

| Setting | Download or play | Client measurements | Quality |
|---|---|---|---|
| 2× L20X | [Boardwalk](sp2/boardwalk-42.mp4) · [Blossom](sp2/blossom-42.mp4) · [Street](sp2/street-42.mp4) | [Summary](sp2/summary.csv) · [All windows](sp2/windows.csv) | [Scores](sp2/scores.csv) · [Run record](sp2/summary.json) |
| 4× L20X | [Boardwalk](sp4/boardwalk-42.mp4) · [Blossom](sp4/blossom-42.mp4) · [Street](sp4/street-42.mp4) | [Summary](sp4/summary.csv) · [All windows](sp4/windows.csv) | [Scores](sp4/scores.csv) · [Run record](sp4/summary.json) |

The MP4s are original scorer inputs. Select **Download raw file** if GitHub does not preview the video. The files play at 16 fps. The workload uses a 12 fps target to calculate RTF.

## Protocol

One server per run, one stream at a time, one separate eight-chunk warmup before each measured 40-chunk session. Each session produced 477 frames at 832×480. Seed 42, three latent frames per block, four probes followed by a full clean KV pass. Last-step KV reuse was off. Both profiles use the same [deployment YAML](https://github.com/tzhouam/vllm-omni/blob/0e299fcc888c534970374f2b843bcfa3b9b2defb/vllm_omni/deploy/lingbot_world_v2_stepwise.yaml) and the [pinned weights](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers/tree/59cccf49f2d2dd27418ae7a04b82b10868d455c2).

The client records packet receipt times from the end of its session-start send. Chunk 0 measures time to first chunk. Each remaining row measures time since the previous packet. Filter to `steady=true` for indices 6 through 38 inclusive. Compute the linearly interpolated 95th percentile per scene over 33 values. The pooled statistic uses all 99 steady samples in one run. Chunk 39 includes finalization and stays visible. Whole-session RTF uses wall time through completion divided by 39.75 seconds.

Runs used driver 570.133.20, PyTorch 2.14.0+cu132, CUDA 13.2 and vLLM 0.35.0. See the [accuracy procedure](https://github.com/tzhouam/vllm-omni/blob/0e299fcc888c534970374f2b843bcfa3b9b2defb/tests/e2e/accuracy/lingbot_world/README.md). Use the CUDA profile for SP2. For SP4 change only cards and dies to 4 and the profile to `sm90_sp4`. The H100 reference label, all thresholds, cases and precision settings stay fixed. Score each capture with its own generation manifest. Dynamic degree is reported separately from the gated dimensions. The fixed-input VAE check covers 64 sampled values. Each run record includes revision IDs, scoring details and verified artifact digests. Machine-specific logs and identifiers are omitted.

## Same-pair SP2 comparison

[Control measurements](control/summary.csv) and [control windows](control/windows.csv) come from ba09f79bd0541ac670cceae9ab904468c1d9ffdb on the same two GPUs immediately before the SP2 candidate. Each scene's MP4 has the same SHA-256 digest in both runs. Use the SP2 links above for either version. The control used the same optimized deployment with the original complex rotation. This fixed-order comparison isolates the source change, with possible clock and load variation.

[Rotation microbenchmark](rope.json) records 24 alternating CUDA graph pairs on one L20X. The compiled implementations match on the tested inputs, including the separate FMA diagnostic. Eager and compiled results can differ on both implementations. The extrapolated savings cover only the isolated operation. Use the session measurements above for actual end-to-end performance.

## SP2 repeatability

Two additional server starts on a different GPU pair kept the same generation contract. See the [summary with MP4 hashes](repeats/summary.csv), [second run](repeats/trial2.csv) and [third run](repeats/trial3.csv). The same three SP2 video hashes recur in every run. Only the original paired SP2 capture was scored for this candidate. The three runs contain 297 steady intervals in total.

Verify the [file checksums](SHA256SUMS) with `sha256sum -c SHA256SUMS` from this directory.
