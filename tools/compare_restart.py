"""Chunk luma PSNR and decoded audio equality for paired and uninstrumented DFX WebSocket outputs."""

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np


def decode(path, *options):
    return subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-hwaccel",
            "none",
            "-i",
            path,
            *options,
            "-",
        ],
        stdout=subprocess.PIPE,
    )


def audio_hash(path):
    with decode(path, "-vn", "-f", "f32le") as worker:
        data = worker.communicate()[0]
        assert worker.returncode == 0 and data
        return hashlib.sha256(data).digest()


def compare(left, right, frames):
    args = ("-an", "-pix_fmt", "yuv420p", "-f", "rawvideo")
    plane = 480 * 864
    scores = []
    with decode(left, *args) as a, decode(right, *args) as b:
        for count in [34] * ((frames - 39) // 34) + [39]:
            sse = 0
            for _ in range(count):
                x, y = [p.stdout.read(plane * 3 // 2) for p in (a, b)]
                assert len(x) == len(y) == plane * 3 // 2
                delta = np.frombuffer(x, np.uint8, plane).astype(np.int32) - np.frombuffer(y, np.uint8, plane)
                sse += int(np.square(delta).sum(dtype=np.int64))
            scores.append(round(10 * math.log10(255**2 * plane * count / sse), 3) if sse else "identical")
        assert not a.stdout.read() and not b.stdout.read()
        assert a.wait() == b.wait() == 0
    return {"y_psnr_db_per_chunk": scores, "decoded_audio_exact": audio_hash(left) == audio_hash(right)}


if __name__ == "__main__":
    pair, fresh = map(Path, sys.argv[1:])
    metrics = {}
    for count, before, after in (
        (107, "smoke", "smoke"),
        (243, "short_1_dfx", "timed_1"),
        (957, "long_1_dfx", "long_1"),
    ):
        clips = (pair / f"{before}.mp4", fresh / f"{after}.mp4")
        result = compare(*clips, count)
        result["sha256"] = [hashlib.sha256(clip.read_bytes()).hexdigest() for clip in clips]
        metrics[str(count)] = result
    print(json.dumps(metrics, indent=2))
