# Runner layout

These are the capture/analysis scripts used for the fresh run. Only private absolute paths have been replaced by environment variables or relative output paths. Provision the exact source and weight revisions in the parent README first; use your site's GPU scheduler for every GPU command.

Place the pinned official checkout in `official/` next to these scripts. Set `LINGBOT_MODEL_SNAPSHOT` to the pinned Diffusers snapshot and `LINGBOT_NATIVE_ASSETS` to a directory containing the native Wan2.1 VAE, UMT5 checkpoint, and `google/umt5-xxl` tokenizer files matching `../input-manifest.json`. The runtime used easydict 1.15 and ftfy 6.3.1 in addition to the packages listed in the parent README.

Put this directory first on `PYTHONPATH` so `sitecustomize.py` disables TF32 for both the parent and spawned workers. Run from this directory, with the chosen Omni source checkout also on `PYTHONPATH`. The commands below are independent invocation examples, not the experimental execution order. Use the explicit actual sequence below when reproducing the paired run. Inside a scheduler allocation:

```bash
export HF_HUB_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
# Set LINGBOT_MODEL_SNAPSHOT, LINGBOT_NATIVE_ASSETS, and OMNI_SOURCE.
export PYTHONPATH="$PWD:$OMNI_SOURCE"
python run_omni.py --revision bc7a0f487937cc16f2bc5dcfc3a48713cd3dd51e --output results/smoke-baseline --mode capture --frames 9
python run_omni.py --revision bc7a0f487937cc16f2bc5dcfc3a48713cd3dd51e --output results/baseline-capture --mode capture --frames 201
python run_omni.py --revision bc7a0f487937cc16f2bc5dcfc3a48713cd3dd51e --output results/baseline-timing --mode timing --frames 201
```

Repeat for candidate revision `6edbbcc9338848374b65d18682dc87926f5f26d9`, switching `OMNI_SOURCE` and output labels. `--revision` records provenance; it does not check out or verify source, so verify each checkout yourself. For the reference:

```bash
export PYTHONPATH="$PWD:$PWD/official"
python run_official.py --output results/smoke-official --frames 9
python run_official.py --output results/official-capture --frames 201
```

Actual full-run order: baseline capture, candidate capture, reference capture, baseline timing, candidate timing, in one GPU reservation. Candidate smoke preceded the reservation; baseline and reference smoke ran at its start. Each timing invocation performs one full warmup followed by three measured requests. Captures are separate from timing.

For analysis, put the published `input-manifest.json` in `results/` after independently checking its hashes against your inputs. Install NumPy, Pillow, scikit-image 0.26.0, ffmpeg with libx264/drawtext, and DejaVu Sans. Run `python analyze.py`; outputs go to `analysis-output/`. Analysis requires the full RGB arrays from your run; the public selected PNGs cannot reproduce the full 201-frame aggregates.
