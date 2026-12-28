#!/usr/bin/env python3
"""Profile TaoMate-R1 realtime serving through the real ``vllm serve`` + WebSocket path.

Starts the server with prof_hook.py injected, runs a fixed list of sessions, then writes
summary.json and summary.txt:

  prime   first full-length session (allocator growth, kernel selection); reported, not scored
  bare    hooks pass through; checks how much the instrumentation costs
  timed   CUDA-event stage timing, no torch.profiler (repeat with --timed-sessions)
  trace   torch.profiler on one warm denoise forward and one post_decode (commit + decode)

Re-run only the analysis with ``--analyze OUT_DIR``.
"""

import argparse
import asyncio
import base64
import bisect
import glob
import io
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED_REVISION = "ac8feb01ba62cd64b3bbd6d08f068f44fa0d96d6"
FPS = 24
WORLD_SIZE = int(os.environ.get("TAOMATE_PROF_WORLD_SIZE", "4"))
STEPS = 3
PROMPT = "The presenter from <Picture 1> holds the mug from <Picture 2> and describes it."


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# -- chunk plan (mirrors taomate_r1/chunks.py; checked against worker data) -----


def chunk_plan(num_frames):
    """Generated and emitted frames per chunk. The VAE holds 5 frames until the next chunk."""
    total = num_frames + (5 - num_frames) % 17
    chunks, start = [], 0
    while start < total:
        stop = min(total, 39 if start == 0 else start + 34)
        last = stop == total
        emitted_from = 0 if start == 0 else start - 5
        emitted_to = stop if last else stop - 5
        chunks.append(
            {"index": len(chunks), "generated": stop - start, "emitted": emitted_to - emitted_from, "last": last}
        )
        start = stop
    return total, chunks


# -- inputs ---------------------------------------------------------------------


def reference_images(out):
    """Two deterministic, distinguishable 1024x1024 PNGs, small enough for the 4 MiB message limit."""
    from PIL import Image, ImageDraw

    paths = []
    for index, (background, shape) in enumerate((((196, 208, 222), (150, 84, 60)), ((236, 226, 204), (32, 96, 150)))):
        image = Image.new("RGB", (1024, 1024), background)
        draw = ImageDraw.Draw(image)
        for row in range(0, 1024, 8):
            shade = tuple(max(0, value - row // 16) for value in background)
            draw.rectangle((0, row, 1023, row + 7), fill=shade)
        if index == 0:
            draw.ellipse((362, 160, 662, 520), fill=shape)
            draw.rounded_rectangle((262, 540, 762, 1023), radius=90, fill=(60, 70, 110))
        else:
            draw.rounded_rectangle((300, 300, 660, 780), radius=40, fill=shape)
            draw.arc((600, 400, 820, 680), start=-90, end=90, fill=shape, width=44)
        path = out / f"reference_{index + 1}.png"
        image.save(path, optimize=True)
        paths.append(path)
    return paths


def session_payload(args, references):
    images = [
        {"image_url": "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()} for path in references
    ]
    return {
        "type": "session.start",
        "model": args.model,
        "prompt": args.prompt,
        "image_reference": images,
        "size": args.size,
        "fps": FPS,
        "num_frames": args.num_frames,
        "seed": args.seed,
    }


# -- server ---------------------------------------------------------------------


def server_command(args):
    vllm = args.vllm_bin or shutil.which("vllm", path=str(Path(sys.executable).parent)) or shutil.which("vllm")
    if vllm is None:
        raise SystemExit("vllm executable not found; activate the environment or pass --vllm-bin")
    command = [vllm, "serve", args.model, "--omni", "--trust-remote-code"]
    command += ["--deploy-config", str(args.deploy_config), "--lora-path", args.lora_path]
    command += ["--host", "127.0.0.1", "--port", str(args.port)]
    command += ["--stage-init-timeout", str(args.startup_timeout), "--init-timeout", str(args.startup_timeout + 300)]
    if args.model_config:
        command += ["--stage-overrides", json.dumps({"0": {"model_config": args.model_config}})]
    return command


def session_plan(args):
    plan = ["prime"]
    if not args.no_bare:
        plan.append("bare")
    plan += ["timed"] * args.timed_sessions
    if not args.no_trace:
        plan.append("trace")
    return plan


def start_server(args, out, plan):
    hook_dir = out / "pyhook"
    hook_dir.mkdir()
    # Only this directory joins PYTHONPATH, so nothing else in HERE becomes importable by accident.
    (hook_dir / "sitecustomize.py").write_text(
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('taomate_prof_hook', {str(HERE / 'prof_hook.py')!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "sys.modules[spec.name] = module\n"
        "spec.loader.exec_module(module)\n"
        "module.install()\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(hook_dir), env.get("PYTHONPATH")]))
    env["TAOMATE_PROF_DIR"] = str(out)
    env["TAOMATE_PROF_PLAN"] = ",".join(plan)
    env["TAOMATE_PROF_TRACE"] = json.dumps(
        {"denoise_chunk": args.trace_chunk, "denoise_step": args.trace_step, "post_chunk": args.trace_post_chunk}
    )
    command = server_command(args)
    log("server: " + " ".join(command))
    handle = open(out / "server.log", "w")
    process = subprocess.Popen(
        command, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True, cwd=str(out)
    )
    handle.close()
    return process


def stop_server(process):
    """Stop the whole process group; workers can outlive the API server."""
    for sig, grace in ((signal.SIGTERM, 45), (signal.SIGKILL, 10)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        deadline = time.time() + grace
        while time.time() < deadline:
            process.poll()
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.5)


def tail(path, lines=40):
    return "\n".join(Path(path).read_text(errors="replace").splitlines()[-lines:])


def wait_healthy(args, process, out):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + args.startup_timeout + 300
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with {process.returncode}\n{tail(out / 'server.log')}")
        try:
            with opener.open(f"http://127.0.0.1:{args.port}/health", timeout=5) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(2)
    raise RuntimeError("server did not become healthy in time")


def check_hooks(out):
    """Every worker must have installed every worker patch, or the breakdown would have silent holes."""
    path = out / "hook_status.jsonl"
    entries = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    failed = [entry for entry in entries if entry["error"]]
    if failed:
        raise RuntimeError(f"hook failed for {failed[0]['module']}:\n{failed[0]['error']}")
    workers = defaultdict(set)
    for entry in entries:
        if entry["worker"]:
            workers[entry["pid"]].add(entry["module"])
    modules = set().union(*workers.values()) if workers else set()
    expected = 12
    if len(workers) != WORLD_SIZE or len(modules) != expected or any(m != modules for m in workers.values()):
        counts = {pid: len(names) for pid, names in workers.items()}
        raise RuntimeError(f"expected {WORLD_SIZE} workers with {expected} patched modules each, got {counts}")


# -- client ---------------------------------------------------------------------


async def run_session(args, payload, media_path):
    from websockets.asyncio.client import connect

    url = f"ws://127.0.0.1:{args.port}/v1/realtime/video"
    message = json.dumps(payload)
    if len(message) > 4 * 1024 * 1024:
        raise RuntimeError(f"session.start is {len(message)} bytes; the server limit is 4 MiB")
    record = {"chunks": []}
    media = []

    async def ping(socket):
        while True:
            await asyncio.sleep(10)
            await socket.send('{"type":"session.ping"}')

    async def receive(socket):
        pending = None
        while True:
            data = await socket.recv()
            arrived = time.perf_counter()
            if isinstance(data, bytes):
                if pending is None:
                    raise RuntimeError("binary message without metadata")
                media.append(data)
                pending.update(arrived=arrived, bytes=len(data))
                record["chunks"].append(pending)
                pending = None
                continue
            event = json.loads(data)
            kind = event.get("type")
            if kind == "video.chunk_metadata":
                pending = {key: event.get(key) for key in ("kind", "num_frames", "model", "generation_chunk_index")}
            elif kind == "video.start":
                record.update(request_id=event.get("request_id"), video_start=arrived)
            elif kind == "session.done":
                record["done"] = arrived
                return
            elif kind == "error":
                raise RuntimeError(f"server error: {event.get('message', event)}")

    async with connect(url, max_size=None, compression=None) as socket:
        record["sent"] = time.perf_counter()
        await socket.send(message)
        heartbeat = asyncio.create_task(ping(socket))
        try:
            await asyncio.wait_for(receive(socket), args.session_timeout)
        finally:
            heartbeat.cancel()
    media_path.write_bytes(b"".join(media))
    return record


def wait_session_files(out, ordinal, process, timeout):
    """The next session starts only after every rank has resolved and saved this one."""
    paths = [out / f"session{ordinal}_rank{rank}.json" for rank in range(WORLD_SIZE)]
    deadline = time.time() + timeout
    while not all(path.exists() for path in paths):
        if process.poll() is not None:
            raise RuntimeError(f"server exited with {process.returncode}\n{tail(out / 'server.log')}")
        if time.time() > deadline:
            raise RuntimeError(f"missing {[path.name for path in paths if not path.exists()]}")
        time.sleep(0.2)
    for path in paths:
        error = json.loads(path.read_text()).get("error")
        if error:
            raise RuntimeError(f"{path.name}: {error}")


def shell(command, cwd=None):
    try:
        return subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"unavailable: {exc}"


def run(args):
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    total, plan_chunks = chunk_plan(args.num_frames)
    last = len(plan_chunks) - 1
    if not args.no_trace:
        if not 1 <= args.trace_chunk <= last or not 1 <= args.trace_post_chunk < last:
            raise SystemExit(f"trace chunks must be warm, and the post chunk must commit (last chunk is {last})")
        if args.trace_step not in range(STEPS):
            raise SystemExit(f"--trace-step must be in [0, {STEPS})")
    plan = session_plan(args)
    if args.dry_run:
        print(" ".join(server_command(args)), f"\nsessions: {plan}\nchunks: {plan_chunks}")
        return
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    out.mkdir(parents=True, exist_ok=True)
    revision = shell(["git", "rev-parse", "HEAD"], cwd=args.repo)
    if revision != EXPECTED_REVISION:
        log(f"WARNING: {args.repo} is at {revision!r}, expected {EXPECTED_REVISION}")
    query = "index,name,driver_version,memory.total,clocks.max.sm,power.limit,persistence_mode"
    meta = {
        "revision": revision,
        "expected_revision": EXPECTED_REVISION,
        "dirty": shell(["git", "status", "--porcelain", "--untracked-files=no"], cwd=args.repo),
        "command": server_command(args),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpus": shell(["nvidia-smi", f"--query-gpu={query}", "--format=csv"]),
        "topology": shell(["nvidia-smi", "topo", "-m"]),
        "packages": shell([sys.executable, "-m", "pip", "list", "--format=freeze"])
        or shell(["uv", "pip", "list", "--format=freeze", "--python", sys.executable]),
        "size": args.size,
        "num_frames": args.num_frames,
        "aligned_frames": total,
        "seed": args.seed,
        "prompt": args.prompt,
        "plan": plan,
        "trace": {"chunk": args.trace_chunk, "step": args.trace_step, "post_chunk": args.trace_post_chunk},
    }
    payload = session_payload(args, reference_images(out))
    clients = []
    started = time.time()
    process = start_server(args, out, plan)
    try:
        wait_healthy(args, process, out)
        meta["startup_seconds"] = round(time.time() - started, 1)
        log(f"server ready after {meta['startup_seconds']} s")
        check_hooks(out)
        for ordinal, mode in enumerate(plan):
            record = asyncio.run(run_session(args, payload, out / f"session{ordinal}.mp4"))
            record.update(ordinal=ordinal, mode=mode)
            clients.append(record)
            wait_session_files(out, ordinal, process, args.session_timeout)
            log(f"session {ordinal} ({mode}): {record['done'] - record['sent']:.2f} s")
    finally:
        (out / "client.json").write_text(json.dumps({"meta": meta, "sessions": clients}, indent=1))
        stop_server(process)
    analyze(out)


# -- analysis: sessions ----------------------------------------------------------


def client_metrics(record, plan):
    media = [chunk for chunk in record["chunks"] if chunk["kind"] == "media"]
    if [chunk["num_frames"] for chunk in media] != [chunk["emitted"] for chunk in plan]:
        raise RuntimeError(f"unexpected frames per chunk: {[chunk['num_frames'] for chunk in media]}")
    banks = [(chunk.get("model") or {}).get("lora_bank") for chunk in media]
    if banks != ["cold"] + ["warm"] * (len(plan) - 1):
        raise RuntimeError(f"unexpected LoRA banks: {banks}")
    rows, previous, content, stall = [], record["sent"], 0.0, 0.0
    for chunk, expected in zip(media, plan):
        seconds = expected["emitted"] / FPS
        wall = chunk["arrived"] - previous
        rows.append(
            {
                "chunk": expected["index"],
                "wall_s": wall,
                "emitted_frames": expected["emitted"],
                "generated_frames": expected["generated"],
                "budget_s": seconds,
                "rtf": wall / seconds,
            }
        )
        # Extra start-up buffer, beyond the first chunk, needed to play without a stall.
        stall = max(stall, chunk["arrived"] - media[0]["arrived"] - content)
        content += seconds
        previous = chunk["arrived"]
    # History reaches its full size (sink + two chunks) at chunk 3; the last chunk skips the commit.
    steady = [row for row in rows[3:-1]] or rows[1:-1] or rows[1:]
    wall = media[-1]["arrived"] - record["sent"]
    return {
        "ttff_s": rows[0]["wall_s"],
        "total_s": wall,
        "video_s": content,
        "effective_fps": content * FPS / wall,
        "rtf_total": wall / content,
        "rtf_after_first_chunk": (wall - rows[0]["wall_s"]) / (content - rows[0]["budget_s"]),
        "steady_chunks": [row["chunk"] for row in steady],
        "steady_chunk_s": statistics.mean(row["wall_s"] for row in steady),
        "steady_rtf": statistics.mean(row["rtf"] for row in steady),
        "extra_startup_buffer_s": stall,
        "chunks": rows,
    }


SETUP_STAGES = (
    "prepare_encode",
    "image_resize",
    "build_encoder_inputs",
    "qwen3vl_encode",
    "reference_vae_encode",
    "condition_noise",
    "packed_layout",
    "reserve_staging",
)


def overlap(first, second):
    return max(0.0, min(first[1], second[1]) - max(first[0], second[0]))


def stage_metrics(worker):
    """Host and GPU milliseconds per stage. GPU time is start-to-end on the stage's stream, gaps included."""
    setup, chunks = {}, defaultdict(dict)
    intervals = {}
    for span in worker["spans"]:
        name, chunk = span["name"], span["chunk"]
        if name == "worker_rpc":
            continue
        host, gpu = 1e3 * (span["h1"] - span["h0"]), 1e3 * (span["g1"] - span["g0"])
        if name in SETUP_STAGES or chunk is None:
            target = setup
        else:
            target = chunks[chunk]
            if name == "dit_denoise":
                name = f"dit_denoise_{span['step']}"
            intervals[(chunk, name)] = (span["g0"], span["g1"])
        entry = target.setdefault(name, {"host_ms": 0.0, "gpu_ms": 0.0, "calls": 0})
        entry["host_ms"] += host
        entry["gpu_ms"] += gpu
        entry["calls"] += 1
    for chunk, stages in chunks.items():
        commit, decode = intervals.get((chunk, "dit_commit")), intervals.get((chunk, "video_decode_push"))
        if commit and decode:
            stages["commit_decode_overlap"] = {"host_ms": 0.0, "gpu_ms": 1e3 * overlap(commit, decode), "calls": 1}
    return {"setup": setup, "chunks": {str(key): value for key, value in sorted(chunks.items())}}


def mean_stages(items):
    """Average the same stage over sessions."""
    merged = defaultdict(list)
    for item in items:
        for name, entry in item.items():
            merged[name].append(entry)
    return {
        name: {key: statistics.mean(entry[key] for entry in entries) for key in ("host_ms", "gpu_ms", "calls")}
        for name, entries in merged.items()
    }


def server_metrics(out, client, worker):
    """RPC time outside the worker (scheduling, pickling, frame copies) and MP4 encoding."""
    path = out / "server_events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    window = [event for event in events if client["sent"] <= event["h0"] <= client["done"]]
    rpc = [event["h1"] - event["h0"] for event in window if event["name"] == "rpc"]
    encode = [event["h1"] - event["h0"] for event in window if event["name"] == "mp4_encode"]
    inside = [span["h1"] - span["h0"] for span in worker["spans"] if span["name"] == "worker_rpc"]
    return {
        "rpc_count": len(rpc),
        "rpc_outside_worker_ms_total": 1e3 * (sum(rpc) - sum(inside)) if inside else None,
        "mp4_encode_ms_mean": 1e3 * statistics.mean(encode) if encode else None,
    }


# -- analysis: traces --------------------------------------------------------------

LABEL_CATEGORIES = {
    "comm_a2a_qkv": "USP all-to-all QKV (incl. transposes)",
    "comm_a2a_out": "USP all-to-all output (incl. transposes)",
    "attn_condition": "attention: condition x condition",
    "attn_media": "attention: media x [history|media|condition]",
    "lora_delta": "LoRA A/B GEMM",
    "qkv_norm_rope": "QK RMSNorm + RoPE",
    "adaln_norm_gate": "RMSNorm + AdaLN scale/shift/gate",
    "adaln_proj": "AdaLN projection",
    "kv_assemble": "KV staging copies",
    "kv_stage": "KV commit writes",
    "vae_denormalize": "VAE latent denormalize",
    "vae_revert_pixels": "VAE pixel denormalize",
}
QUANT = re.compile(r"quant", re.I)
COMM = re.compile(r"nccl|all_?to_?all|all_?gather|all_?reduce|send_?recv", re.I)
SYNC = re.compile(r"Synchronize|WaitEvent|MemcpyDtoH|EventQuery", re.I)


def categorize(labels, name):
    if "token_refiner" in labels:
        return "token refiner (all text rows, every rank)"
    for label in reversed(labels):
        if label == "base_linear":
            return "FP8 activation quantization" if QUANT.search(name) else "base linear GEMM (FP8 in blocks)"
        if label in LABEL_CATEGORIES:
            return LABEL_CATEGORIES[label]
    if COMM.search(name):
        return "other collectives"
    return "unlabelled (MLP activation, embeds, VAE, ...)"


class LabelIndex:
    """Innermost-last TM:: labels covering a time on one CPU thread (labels nest properly)."""

    def __init__(self, labels):
        self.changes = defaultdict(lambda: ([], []))
        by_thread = defaultdict(list)
        for event in labels:
            by_thread[event["tid"]].append((event["ts"], event["ts"] + event["dur"], event["name"][4:]))
        for tid, spans in by_thread.items():
            times, stacks = self.changes[tid]
            active = []

            def close(until):
                while active and active[-1][0] <= until:
                    end = active.pop()[0]
                    times.append(end)
                    stacks.append(tuple(label for _, label in active))

            for start, end, label in sorted(spans, key=lambda item: (item[0], -item[1])):
                close(start)
                active.append((end, label))
                times.append(start)
                stacks.append(tuple(name for _, name in active))
            close(float("inf"))

    def at(self, tid, moment):
        times, stacks = self.changes.get(tid, ((), ()))
        position = bisect.bisect_right(times, moment) - 1
        return stacks[position] if position >= 0 else ()


def merged(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result


def quantiles(values):
    ordered = sorted(values)
    return {f"p{q}": ordered[min(len(ordered) - 1, q * len(ordered) // 100)] for q in (10, 50, 90)}


def analyze_trace(path):
    events = json.loads(Path(path).read_text())["traceEvents"]
    events = [event for event in events if event.get("ph") == "X" and "dur" in event]
    labels = [e for e in events if e.get("cat") == "user_annotation" and e["name"].startswith("TM::")]
    window = next(event for event in labels if event["name"] == "TM::window")
    start, stop = window["ts"], window["ts"] + window["dur"]
    index = LabelIndex(labels)
    runtime = [e for e in events if e.get("cat") in ("cuda_runtime", "cuda_driver") and start <= e["ts"] <= stop]
    launches = {e["args"]["correlation"]: e for e in runtime if "correlation" in e.get("args", {})}
    gpu = []
    for event in events:
        launch = launches.get(event.get("args", {}).get("correlation"))
        if event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and launch is not None:
            gpu.append((event, launch))
    if not gpu:
        # Container CUPTI may zero out kernel/runtime timestamps; fall back to matching all kernels by correlation.
        all_launches = {
            e["args"]["correlation"]: e
            for e in events
            if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {})
        }
        gpu = [
            (event, all_launches[event["args"]["correlation"]])
            for event in events
            if event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
            and event.get("args", {}).get("correlation") in all_launches
        ]
    if not gpu:
        raise RuntimeError(f"{path}: no GPU activity in the window (CUPTI unavailable?)")
    categories, kernels = defaultdict(lambda: [0.0, 0]), defaultdict(lambda: [0.0, 0])
    streams = defaultdict(float)
    for event, launch in gpu:
        category = categorize(index.at(launch["tid"], launch["ts"]), event["name"])
        for table, key in ((categories, category), (kernels, event["name"][:140])):
            table[key][0] += event["dur"] / 1e3
            table[key][1] += 1
        streams[str(event["args"].get("stream"))] += event["dur"] / 1e3
    busy = merged((event["ts"], event["ts"] + event["dur"]) for event, _ in gpu)
    gpu_start, gpu_end = busy[0][0], busy[-1][1]
    busy_ms = sum(end - begin for begin, end in busy) / 1e3
    gaps = [later[0] - earlier[1] for earlier, later in zip(busy, busy[1:])]
    delays = [event["ts"] - (launch["ts"] + launch["dur"]) for event, launch in gpu]
    syncs = defaultdict(lambda: [0.0, 0])
    for event in runtime:
        if SYNC.search(event["name"]):
            syncs[event["name"]][0] += event["dur"] / 1e3
            syncs[event["name"]][1] += 1
    # A blocking copy is a plain cudaMemcpy/cudaMemcpyAsync whose call outlasts normal launch time.
    long_calls = [
        {"name": e["name"], "ms": e["dur"] / 1e3, "labels": list(index.at(e["tid"], e["ts"]))}
        for e in sorted(runtime, key=lambda e: -e["dur"])[:10]
    ]
    attention_ops = sorted({e["name"] for e in events if e.get("cat") == "cpu_op" and "dot_product" in e["name"]})

    def table(values, limit=None):
        rows = sorted(values.items(), key=lambda item: -item[1][0])[:limit]
        return [{"name": name, "ms": ms, "count": count} for name, (ms, count) in rows]

    span_ms = (gpu_end - gpu_start) / 1e3
    return {
        "cpu_window_ms": window["dur"] / 1e3,
        "gpu_span_ms": span_ms,
        "gpu_busy_ms": busy_ms,
        "gpu_idle_ms": span_ms - busy_ms,
        "gpu_idle_fraction": (1 - busy_ms / span_ms) if span_ms > 0 else None,
        "gap_count": len(gaps),
        "gaps_over_20us": sum(gap > 20 for gap in gaps),
        "gpu_ops": len(gpu),
        "launch_to_start_us": quantiles(delays),
        "busy_ms_by_stream": dict(streams),
        "categories": table(categories),
        "top_kernels": table(kernels, 25),
        "sync_calls": table(syncs),
        "longest_runtime_calls": long_calls,
        "attention_ops": attention_ops,
    }


# -- report ------------------------------------------------------------------------


def analyze(out):
    data = json.loads((out / "client.json").read_text())
    meta = data["meta"]
    _, plan = chunk_plan(meta["num_frames"])
    sessions, stage_items = [], defaultdict(list)
    workers = {}
    for client in data["sessions"]:
        ordinal = client["ordinal"]
        workers[ordinal] = [json.loads((out / f"session{ordinal}_rank{r}.json").read_text()) for r in range(WORLD_SIZE)]
        entry = {"ordinal": ordinal, "mode": client["mode"], **client_metrics(client, plan)}
        entry["server"] = server_metrics(out, client, workers[ordinal][0])
        entry["memory_by_rank"] = [worker["memory"] for worker in workers[ordinal]]
        if client["mode"] != "bare":
            entry["stages_by_rank"] = [stage_metrics(worker) for worker in workers[ordinal]]
        sessions.append(entry)
    scored = [entry for entry in sessions if entry["mode"] == "timed"]
    if not scored:
        raise RuntimeError("no timed session completed")
    for entry in scored:
        stages = entry["stages_by_rank"][0]
        stage_items["setup"].append(stages["setup"])
        for chunk, values in stages["chunks"].items():
            stage_items[chunk].append(values)
    rank0 = workers[scored[-1]["ordinal"]][0]
    traces = {}
    for path in sorted(glob.glob(str(out / "trace_*_rank*.json"))):
        traces[Path(path).stem.removeprefix("trace_")] = analyze_trace(path)
    final = workers[data["sessions"][-1]["ordinal"]]
    summary = {
        "meta": meta,
        "runtime": rank0["static"],
        "sessions": sessions,
        "rank0_stages_mean": {key: mean_stages(items) for key, items in stage_items.items()},
        "chunk_rows": rank0["chunks"],
        "cuda_graph_calls_by_rank": [worker["graphs"] for worker in final],
        "traces": traces,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    text = render(summary, plan)
    (out / "summary.txt").write_text(text)
    print(text)


def render(summary, plan):
    buffer = io.StringIO()

    def line(text=""):
        buffer.write(text + "\n")

    runtime = summary["runtime"]
    line("TaoMate-R1 realtime profile")
    line(f"revision {summary['meta']['revision']}  size {summary['meta']['size']}  frames {summary['meta']['aligned_frames']}")
    for key, value in runtime.items():
        if key != "arch":
            line(f"  {key}: {value}")
    line()
    line("Sessions (RTF = wall / video duration; below 1 is faster than real time)")
    line(f"{'session':<10}{'TTFF s':>9}{'total s':>9}{'fps':>8}{'RTF':>8}{'steady s':>10}{'steady RTF':>12}{'buffer s':>10}")
    for entry in summary["sessions"]:
        line(
            f"{entry['mode']:<10}{entry['ttff_s']:>9.2f}{entry['total_s']:>9.2f}{entry['effective_fps']:>8.2f}"
            f"{entry['rtf_total']:>8.2f}{entry['steady_chunk_s']:>10.3f}{entry['steady_rtf']:>12.2f}"
            f"{entry['extra_startup_buffer_s']:>10.2f}"
        )
    timed_entry = [entry for entry in summary["sessions"] if entry["mode"] == "timed"][-1]
    line()
    line("Last timed session, client view per chunk")
    line(f"{'chunk':<7}{'frames':>7}{'budget s':>10}{'wall s':>9}{'RTF':>7}")
    for row in timed_entry["chunks"]:
        line(f"{row['chunk']:<7}{row['emitted_frames']:>7}{row['budget_s']:>10.3f}{row['wall_s']:>9.3f}{row['rtf']:>7.2f}")
    line(f"server: {timed_entry['server']}")
    line()
    stages = summary["rank0_stages_mean"]
    line("Rank 0 session setup, mean of timed sessions (nested stages; host ms / GPU ms)")
    for name, entry in stages["setup"].items():
        line(f"  {name:<26}{entry['host_ms']:>10.1f}{entry['gpu_ms']:>10.1f}")
    line()
    line("Rank 0 stages per chunk, mean of timed sessions (GPU ms start-to-end, then host ms)")
    names = []
    for chunk in plan:
        names += [name for name in stages.get(str(chunk["index"]), {}) if name not in names]
    line(f"  {'stage':<26}" + "".join(f"{'chunk ' + str(chunk['index']):>16}" for chunk in plan))
    for name in names:
        cells = []
        for chunk in plan:
            entry = stages.get(str(chunk["index"]), {}).get(name)
            cells.append(f"{entry['gpu_ms']:>8.1f}/{entry['host_ms']:<7.1f}" if entry else f"{'-':>16}")
        line(f"  {name:<26}" + "".join(cells))
    line("  dit_*: host close to GPU time means the pass is launch-bound (or blocked on the device).")
    line()
    line("Rows per chunk: " + json.dumps(summary["chunk_rows"]))
    line()
    line("CUDA graph calls by rank (event@pass, warmup included; {} means none ran): "
         + json.dumps(summary["cuda_graph_calls_by_rank"]))
    line()
    line("Memory by rank, last timed session (GiB)")
    for rank, memory in enumerate(timed_entry["memory_by_rank"]):
        parts = [
            f"{phase}: peak alloc {values['peak_allocated_gib']}, reserved {values['peak_reserved_gib']}, "
            f"device used {values['device_used_gib']}/{values['device_total_gib']}"
            for phase, values in memory.items()
        ]
        line(f"  rank {rank}  " + " | ".join(parts))
    for name, trace in summary["traces"].items():
        line()
        line(f"Trace {name} (profiler overhead inflates CPU launch time and idle gaps)")
        if not name.endswith("rank0"):
            line(f"  span {trace['gpu_span_ms']:.1f} ms, busy {trace['gpu_busy_ms']:.1f}, idle {(trace['gpu_idle_fraction'] or 0.0):.1%}")
            continue
        line(
            f"  CPU launch {trace['cpu_window_ms']:.1f} ms, GPU span {trace['gpu_span_ms']:.1f} ms, busy "
            f"{trace['gpu_busy_ms']:.1f} ms, idle {trace['gpu_idle_ms']:.1f} ms ({(trace['gpu_idle_fraction'] or 0.0):.1%}), "
            f"{trace['gpu_ops']} GPU ops"
        )
        line(f"  launch-to-start us {trace['launch_to_start_us']}; attention ops {trace['attention_ops']}")
        for row in trace["categories"]:
            line(f"    {row['ms']:>9.2f} ms {row['count']:>6}  {row['name']}")
        line("  top kernels")
        for row in trace["top_kernels"][:12]:
            line(f"    {row['ms']:>9.2f} ms {row['count']:>6}  {row['name'][:110]}")
        line("  sync calls: " + json.dumps(trace["sync_calls"]))
    return buffer.getvalue()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analyze", type=Path, metavar="OUT_DIR", help="re-run the analysis of a finished run")
    parser.add_argument("--model", help="MiniMax-H3/Ref2VA directory")
    parser.add_argument("--lora-path", help="TaoMate-R1 directory holding config.json, cold/ and warm/")
    parser.add_argument("--repo", type=Path, default=HERE / "vllm-omni")
    parser.add_argument("--deploy-config", type=Path, help="default: the repo's taomate_r1_usp4_realtime.yaml")
    parser.add_argument("--out", type=Path, default=HERE / "runs" / time.strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--vllm-bin")
    parser.add_argument("--port", type=int, default=18000)
    parser.add_argument("--size", default="480x864")
    parser.add_argument("--num-frames", type=int, default=243)
    parser.add_argument("--seed", type=int, default=9111)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--timed-sessions", type=int, default=2)
    parser.add_argument("--no-bare", action="store_true", help="skip the instrumentation-overhead control")
    parser.add_argument("--no-trace", action="store_true", help="skip the torch.profiler session")
    parser.add_argument("--trace-chunk", type=int, default=3, help="first chunk with full-size history")
    parser.add_argument("--trace-step", type=int, default=1)
    parser.add_argument("--trace-post-chunk", type=int, default=4)
    parser.add_argument(
        "--model-config", type=json.loads, default={}, help='JSON merged into stage 0 model_config, for A/B runs'
    )
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--session-timeout", type=int, default=300)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.analyze is None and not (args.model and args.lora_path):
        parser.error("--model and --lora-path are required")
    if args.timed_sessions < 1:
        parser.error("--timed-sessions must be at least 1")
    # The server runs from the output directory, so local paths must be absolute.
    for name in ("model", "lora_path"):
        value = getattr(args, name)
        if value and Path(value).exists():
            setattr(args, name, str(Path(value).resolve()))
    args.repo = args.repo.resolve()
    args.deploy_config = (
        args.deploy_config or args.repo / "vllm_omni" / "deploy" / "taomate_r1_usp4_realtime.yaml"
    ).resolve()
    return args


if __name__ == "__main__":
    # SIGTERM (gpu run --timeout) must still stop the server's process group.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    options = parse_args()
    if options.analyze is not None:
        analyze(options.analyze.resolve())
    else:
        run(options)
