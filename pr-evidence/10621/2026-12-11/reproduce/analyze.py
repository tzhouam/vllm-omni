"""Derive public figures and raw timing exports from completed RGB8 captures."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import skimage
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import structural_similarity

root = Path(__file__).parent
results = root / "results"
out = root / "analysis-output"
out.mkdir(parents=True, exist_ok=True)
arms = ["baseline", "candidate", "official"]
arrays = {arm: np.load(results / f"{arm}-capture/rgb.npy", mmap_mode="r") for arm in arms}
for arm, array in arrays.items():
    assert array.shape == (201, 464, 832, 3) and array.dtype == np.uint8, (arm, array.shape, array.dtype)

metrics = {"quality_method": {
    "format": "unencoded RGB8, full 201 frames at 832x464; data_range=255",
    "psnr": "both global-MSE PSNR and arithmetic mean of per-frame PSNR are reported",
    "ssim": "arithmetic mean of per-frame skimage structural_similarity, channel_axis=-1, data_range=255, win_size=7, gaussian_weights=False, use_sample_covariance=True",
    "skimage_version": skimage.__version__,
    "exact_match_psnr": "Infinity (exact match); CSV uses inf; exact frame counts are explicit",
    "attention_reference": "official source 1895d300 with vLLM0.34 bundled FA2 adapter; not the historical standalone build",
}, "quality": {}, "timing": {}, "raw_rgb_sha256": {}}
for arm in arms:
    p = results / f"{arm}-capture/rgb.npy"
    digest = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(16*1024*1024), b""):
            digest.update(chunk)
    metrics["raw_rgb_sha256"][arm] = digest.hexdigest()

for arm in ("baseline", "candidate"):
    mse, psnr, ssim = [], [], []
    for frame, reference in zip(arrays[arm], arrays["official"], strict=True):
        error = np.mean((frame.astype(np.float64)-reference.astype(np.float64))**2)
        mse.append(float(error))
        psnr.append(float(10*np.log10(255**2/error)) if error else float("inf"))
        ssim.append(float(structural_similarity(frame, reference, channel_axis=-1, data_range=255,
                                                win_size=7, gaussian_weights=False, use_sample_covariance=True)))
    metrics["quality"][arm] = {
        "global_psnr_db": float(10*np.log10(255**2/np.mean(mse))) if np.mean(mse) else "Infinity (exact match)",
        "mean_frame_psnr_db": float(np.mean(psnr)) if all(np.isfinite(psnr)) else "Infinity (exact match)",
        "exact_frame_count": sum(value == 0 for value in mse), "mean_frame_ssim": float(np.mean(ssim)),
    }
    with (out / f"{arm}-quality-per-frame.csv").open("w") as f:
        writer = csv.writer(f); writer.writerow(["frame_index", "mse_rgb8", "psnr_db", "ssim"])
        writer.writerows(zip(range(201), mse, psnr, ssim, strict=True))
    timing_root = results / f"{arm}-timing"
    result = json.loads((timing_root / "result.json").read_text())
    rows = list(csv.DictReader((timing_root / "timing.csv").open()))
    assert len(rows) == 51
    assert {r["request"] for r in rows} == {f"measured-{i}" for i in range(3)}
    for i in range(3):
        current = [r for r in rows if r["request"] == f"measured-{i}"]
        assert [int(r["chunk_index"]) for r in current] == list(range(17))
        assert [int(r["frames"]) for r in current] == [9] + [12]*16
        assert all(float(r["interval_seconds"]) > 0 for r in current)
    intervals = [float(r["interval_seconds"]) for r in rows if 8 <= int(r["chunk_index"]) <= 15]
    metrics["timing"][arm] = {
        "n": 3, "request_seconds": result["request_seconds"],
        "mean_request_seconds": float(np.mean(result["request_seconds"])),
        "mean_interval_chunks_8_to_15_seconds": float(np.mean(intervals)),
        "warmup_seconds_excluded": result["warmup_seconds"],
        "measurement": result["measurement"],
    }
    shutil.copy2(timing_root / "timing.csv", out / f"{arm}-timing-raw.csv")

for arm in arms:
    manifest = json.loads((results / f"{arm}-capture/manifest.json").read_text())
    if "model_config" in manifest:
        manifest["model_config"]["lingbot_action_root"] = "<official checkout>/examples"
    (out / f"{arm}-manifest.json").write_text(json.dumps(manifest, indent=2))
shutil.copy2(results / "input-manifest.json", out / "input-manifest.json")
(out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))

font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
font = ImageFont.truetype(font_path, 24)
selected = [0, 48, 96, 144, 200]
sheet = Image.new("RGB", (2496, len(selected)*504), "#ffffff")
for row, index in enumerate(selected):
    combined = Image.new("RGB", (2496, 504), "#ffffff")
    draw = ImageDraw.Draw(combined)
    for col, arm in enumerate(arms):
        frame = Image.fromarray(arrays[arm][index])
        frame.save(out / f"{arm}-frame-{index:03d}.png")
        combined.paste(frame, (col*832, 40))
        draw.text((col*832+12, 6), f"{arm} | frame {index}", font=font, fill="#111111")
    combined.save(out / f"comparison-frame-{index:03d}.png")
    sheet.paste(combined, (0, row*504))
sheet.resize((1248, len(selected)*252), Image.Resampling.LANCZOS).save(out / "comparison-preview.png")

video = out / "comparison.mp4"
labels = ",".join(
    f"drawtext=fontfile={font_path}:text='{arm}':x={col*832+15}:y=15:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.7"
    for col, arm in enumerate(arms)
)
cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "2496x464",
       "-r", "16", "-i", "-", "-vf", labels, "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
process = subprocess.Popen(cmd, stdin=subprocess.PIPE)
for index in range(201):
    process.stdin.write(np.concatenate([arrays[arm][index] for arm in arms], axis=1).tobytes())
process.stdin.close()
assert process.wait() == 0
print(json.dumps(metrics, indent=2))
