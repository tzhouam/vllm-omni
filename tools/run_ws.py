"""Run the 12/24 WebSocket workload without injection, checking each clip before continuing."""

import asyncio
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "taomate-r1-main-20261224"))
import profile_taomate_r1 as p  # noqa: E402

signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
args = p.parse_args()
if args.analyze or "--deploy-config" not in sys.argv or args.size != "480x864" or args.num_frames != 243:
    raise SystemExit(
        "Specify --deploy-config for USP2, 480x864, 243 frames. Offline analysis uses the original client."
    )
stage = yaml.safe_load(args.deploy_config.read_text())["stages"][0]
if stage["parallel_config"]["ulysses_degree"] != 2 or stage["devices"] != "0,1":
    raise SystemExit("Expected USP2 on two reserved devices")
if args.dry_run:
    print("USP2 configuration validated. No server was started.")
    sys.exit(0)
assert len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) == 2
os.environ["PYTHONPATH"] = str(args.repo)
sys.path.insert(0, str(args.repo))
assert Path(importlib.util.find_spec("vllm_omni").origin).resolve().parent == args.repo / "vllm_omni"
out = args.out.resolve()
out.mkdir(parents=True)
refs = p.reference_images(out)
with (out / "server.log").open("w") as log:
    process = subprocess.Popen(
        p.server_command(args), cwd=out, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    )
    try:
        p.wait_healthy(args, process, out)
        lengths = [107, args.num_frames] + [args.num_frames] * args.timed_sessions
        if os.environ.get("TAO_CHECK_LONG") == "1":
            lengths.extend([957, 957])
        for i, frames in enumerate(lengths):
            name = ["smoke", "prime"][i] if i < 2 else f"timed_{i - 1}"
            if frames == 957:
                name = f"long_{i - 1 - args.timed_sessions}"
            clip = out / f"{name}.mp4"
            args.num_frames = frames
            data = asyncio.run(p.run_session(args, p.session_payload(args, refs), clip))
            (out / f"{name}.json").write_text(json.dumps(data, indent=2))
            result = p.client_metrics(data, p.chunk_plan(frames)[1])
            media = [row for row in data["chunks"] if row["kind"] == "media"]
            assert [row["model"]["clean_commit"] for row in media] == [True] * (len(media) - 1) + [False]
            streams = json.loads(
                subprocess.check_output(
                    ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", clip]
                )
            )["streams"]
            v, a = [next(s for s in streams if s["codec_type"] == kind) for kind in ("video", "audio")]
            assert (v["codec_name"], v["width"], v["height"], v["r_frame_rate"], int(v["nb_read_frames"])) == (
                "h264",
                480,
                864,
                "24/1",
                frames,
            )
            assert (a["codec_name"], a["sample_rate"], a["channels"]) == ("aac", "32000", 2)
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-xerror",
                    "-threads",
                    "2",
                    "-hwaccel",
                    "none",
                    "-i",
                    clip,
                    "-map",
                    "0:v",
                    "-map",
                    "0:a",
                    "-f",
                    "null",
                    "-",
                ],
                check=True,
            )
            result["sha256"] = hashlib.sha256(clip.read_bytes()).hexdigest()
            (out / f"{name}.metrics.json").write_text(json.dumps(result, indent=2))
            steady = f"steady={result['steady_chunk_s']:.3f}s" if i >= 2 else "unscored"
            p.log(
                f"{out.name}/{name} ttff={result['ttff_s']:.3f}s total={result['total_s']:.3f}s "
                f"{steady} sha256={result['sha256']}"
            )
    finally:
        p.stop_server(process)
