# TaoMate-R1 two-GPU streaming validation

These are generated audiovisual samples for the experimental USP2 configuration. The inputs are two synthetic drawings in [inputs](inputs). There are no recorded people or reference performances. All samples retain the generated audio. Download the raw MP4 to play it if the web preview is unavailable.

| Capture | Output | Measurements |
| --- | --- | --- |
| Clean deployment | [243 frames](clean/timed_1.mp4) · [957 frames](clean/long_1.mp4) | [Sessions](clean/sessions.json) · [Chunk intervals](clean/chunks.csv) · [Checks](clean/summary.json) |
| Same-server control with tiered cache, QKV packing and FA3 | [243 frames](paired/short_1_v1.mp4) · [957 frames](paired/long_1_v1.mp4) | [Schedule](paired/schedule.json) · [Sessions](paired/sessions.json) |
| Same-server control plus D, F and X | [243 frames](paired/short_1_dfx.mp4) · [957 frames](paired/long_1_dfx.mp4) | [Intervals](paired/chunks.csv) · [Checks](paired/summary.json) |
| Earlier uncached, no packing or FA3, separate deployment | [243 frames](disabled/timed_1.mp4) | [Settings](disabled/reference.yaml) · [Measurements](disabled/timed_1.metrics.json) |

The last row provides a qualitative reference on the earlier transport. It does not isolate a speedup. Within each server, repeated clips with the same frame count were byte-identical. Each row includes a representative playable file per measured length. The paired control and candidate have separate entries for the same bytes. [media.json](media.json) records the SHA-256 values, FFmpeg software decode status and stream metadata. Both tracks start at zero. The AAC stream lasts 64 ms beyond the video in all files. This checks container timing only. Lip sync and reference fidelity have not been evaluated.

## Revisions and workload

- First PR commit `fda4ea39daf0ef57ed4c8aeddc12f6066ccfa032` on upstream `1e05acbfd6048191cfbb8e135302a798a09850fe`. The [source hashes](runtime.sha256) bind the four model files and deployment YAML to the clean validation. The GPU host used vLLM-Omni `ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6` with the runtime and test files from `d0618899ff56382e7a53cf7e89ebc48679ad32f6` applied for streaming shared memory. The older disabled reference predates this backport. GPU environment used vLLM 0.35.0. The PR target expects vLLM 0.36.0.
- Two NVIDIA L20X SM90 GPUs, driver 570.133.20, CUDA 13.2, PyTorch 2.14.0+cu132, eager execution. One active session, TP1, USP2, text TP2 with layer offload, tiled VAE across two ranks, three denoise steps plus a nonterminal clean commit, per-channel FP8 DiT, BF16 LoRA and cached KV. Process memory just after loading was 128.55 and 128.40 GiB. For peaks, see the [separate allocator run](#peak-allocator-use).
- MiniMaxAI/MiniMax-H3 Ref2VA `0919fb684102ef115126612f3fbb84d1027e7317`, TaoLiveAIGC/TaoMate-R1 `377b70c6116c5381ddbae542f0ee3e1517c8d30c`. Seed 9111. The harness regenerates both 1024-square RGB inputs and sends them in numeric order, with release resizing to 2048. The prompt is `The presenter from <Picture 1> holds the mug from <Picture 2> and describes it.`
- WebSocket video and audio, 480×864 at 24 fps. A 107-frame smoke test and 243-frame prime precede measurement. Steady intervals run from zero-based index 3 through the penultimate chunk. Divide 34 times the number of steady intervals by the sum of their client-side arrival intervals. First media is measured from sending the session request. The terminal chunk skips the clean commit. See [client metrics](tools/profile_taomate_r1.py).
- In the [paired run](paired/summary.json), D restores GPU-resident layers on a separate stream, F directs FA3 into the padded output buffer and X changes the reverse Ulysses exchange layout. The dash in the schedule means the three paths are off. C was an additional scheduling experiment that was discarded. [Condition comparisons](paired/condition_probe.json), [243-frame tensor checks](paired/parity.json) and [media hashes](paired/hash_report.json) cover a single process. [Cross-run decoded comparisons](clean/restart.json) show differences across processes, including the effect of any other differences between setups. The isolated [operator trials](paired/output-pairs.json) have an order effect and do not establish a standalone speedup.
- [Clean run](clean/summary.json) uses the production YAML without test injection. Observe the difference between steady throughput and total request time. Both long runs together had 3 of 48 steady intervals over 34/24 seconds.

## Reproduction

Use an environment with two allocated GPUs, matching model dependencies, Pillow, PyYAML, websockets, FFmpeg and ffprobe. From the root of this evidence branch set `REPO`, `MODEL`, `ADAPTER` and `OUT` to absolute paths for a disposable checkout, Ref2VA, TaoMate-R1 and a fresh output root. The PR commit must be present in that checkout. To reproduce the compatibility runtime, start from the indicated older revision and apply the upstream transport change. To exercise the PR head directly on a newer runtime, skip this preparation block.

```bash
git -C "$REPO" switch --detach ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6
git -C "$REPO" diff d0618899ff56^ d0618899ff56 -- vllm_omni/diffusion/{ipc.py,worker/diffusion_worker.py} tests/diffusion/{test_async_output_worker.py,test_diffusion_ipc.py} | git -C "$REPO" apply
git -C "$REPO" diff 1e05acbfd6048191cfbb8e135302a798a09850fe fda4ea39daf0ef57ed4c8aeddc12f6066ccfa032 | git -C "$REPO" apply
(cd "$REPO" && sha256sum -c -) < runtime.sha256
```

Run the clean workload first. The four scored clips follow smoke and prime.

```bash
export PYTHONPATH="$REPO" TAO_CHECK_LONG=1
unset VLLM_BATCH_INVARIANT TAO_PAIRS TAO_PAIR_DIR TAO_PAIR_SCHEDULE TAO_PROBE_CONDITION
python tools/run_ws.py --model "$MODEL" --lora-path "$ADAPTER" --repo "$REPO" \
  --deploy-config "$REPO/vllm_omni/deploy/taomate_r1_usp2_realtime.yaml" \
  --port 18939 --out "$OUT/clean" --seed 9111 --num-frames 243 \
  --timed-sessions 2 --startup-timeout 1000 --session-timeout 340
```

The optional paired reproduction restores the discarded scheduling experiment only in the disposable checkout to replay all 23 requests. A per-request hook selects each arm in order. Tensor dumps are restricted to five validation sessions before timing.

```bash
git -C "$REPO" apply "$PWD/paired/restore-c-experiment.patch"
unset TAO_CHECK_LONG VLLM_BATCH_INVARIANT
export TAO_PAIRS="$PWD/tools/pairs.json" TAO_PROBE_CONDITION=1
python tools/pair_client.py --model "$MODEL" --lora-path "$ADAPTER" --repo "$REPO" \
  --deploy-config "$PWD/paired/v1.yaml" --out "$OUT/paired" --port 18938 \
  --seed 9111 --num-frames 243 --startup-timeout 1000 --session-timeout 320 \
  --model-config '{"taomate_r1_direct_fa3_output":true,"taomate_r1_direct_output_exchange":true,"taomate_r1_condition_kv_overlap_d2d":true,"taomate_r1_commit_first":false}'
python tools/summarize.py "$OUT/paired" --csv "$OUT/chunks.csv" > "$OUT/summary.json"
python tools/compare_restart.py "$OUT/paired" "$OUT/clean" > "$OUT/restart.json"
```


## Peak allocator use

[Per-chunk high water marks](peak/peaks.json) come from a separate memory run with the same model weights, seed, lengths, precision, rank layout and production files as the clean run above. The memory trial uses the same D/F/X control as the earlier paired trial and omits the discarded C experiment. Keep timing comparisons within a single server.

| Frames | Options | Peak allocated, ranks 0 / 1 (GiB) | Peak reserved, ranks 0 / 1 (GiB) | Steady fps | Misses |
| ---: | --- | ---: | ---: | ---: | ---: |
| 243 | Control | 123.757 / 123.757 | 127.066 / 126.932 | 24.44 | 0/3 |
| 243 | D, F, X | 123.757 / 123.757 | 127.125 / 127.029 | 24.76 | 0/3 |
| 957 | Control | 123.757 / 123.757 | 127.125 / 127.029 | 24.38 | 1/24 |
| 957 | D, F, X | 123.757 / 123.757 | 127.125 / 127.029 | 24.58 | 0/24 |

The [measurement hook](peak/pair_hook.py) is preserved as run. Its inherited module description covers the original hook only. This version also wraps `post_decode`. Each rank resets PyTorch allocator peaks immediately before the original `prepare_encode` and records live and peak allocated and reserved bytes after each original `post_decode`, including the last chunk. This covers input preparation, inference and decode. It excludes process startup and allocations outside the PyTorch allocator. [Session measurements](peak/sessions.json) · [A/B checks](peak/summary.json) · [243-frame control](peak/short_1_v1.mp4) · [243-frame DFX](peak/short_1_dfx.mp4) · [957-frame control](peak/long_1_v1.mp4) · [957-frame DFX](peak/long_1_dfx.mp4)

The PR head is `d90edf2eaa5c363fbbfe7b8f6f915af321e244b9`. It updates comments and the recipe on top of `fda4ea39daf0ef57ed4c8aeddc12f6066ccfa032`. [File comparison](equivalence.json) records Python syntax tree and token checks against the validated revision, including lint and typing directives, and compares the parsed deployment YAML. Both commits are in the PR branch. To repeat the [comparison](tools/identity.py) from this evidence directory, use the following command.

```bash
(cd "$REPO" && python - fda4ea39daf0ef57ed4c8aeddc12f6066ccfa032 d90edf2eaa5c363fbbfe7b8f6f915af321e244b9) < tools/identity.py
```

For the memory trial, use the clean reproduction checkout before applying the optional C experiment, an unused output path and a fresh server. The hook writes `peaks_0.jsonl` and `peaks_1.jsonl` in `$OUT/peak`. The table uses the last recorded peak in each request on each rank, divided by 2³⁰.

```bash
mkdir -p "$OUT/harness"
cp tools/{pair_client,profile_taomate_r1,summarize}.py peak/{pair_hook.py,pairs.json} "$OUT/harness/"
unset VLLM_BATCH_INVARIANT TAO_CHECK_LONG
export PYTHONPATH="$REPO" TAO_PAIRS="$OUT/harness/pairs.json" TAO_PROBE_CONDITION=1
python "$OUT/harness/pair_client.py" --model "$MODEL" --lora-path "$ADAPTER" --repo "$REPO" \
  --deploy-config "$REPO/vllm_omni/deploy/taomate_r1_usp2_realtime.yaml" --out "$OUT/peak" --port 18945 \
  --seed 9111 --num-frames 243 --startup-timeout 1000 --session-timeout 340
python "$OUT/harness/summarize.py" "$OUT/peak" --csv "$OUT/peak/chunks.csv" > "$OUT/peak/summary.json"
```
