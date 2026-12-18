#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Temporary LingBot USP4 warmup A/B diagnostic harness (branch-only, not for main).

Runs four fresh ``pytest`` subprocesses of the standard nightly
``lingbot-cuda-nightly-performance-4gpu-fast`` benchmark on one 4x H100 agent.
Arms alternate the USP4 session warmup length (8 / 40 / 40 / 8 chunks) so drift
across the job cannot be mistaken for a warmup effect.

Per arm:
  * a generated temporary DFX config under ``tests/dfx/perf/tests`` whose case
    list is identical to the shipped one; only the USP4 case changes
    (``realtime_video_warmup_num_chunks``, its ``session_warmup_chunks``
    metadata, and a distinct ``name`` / ``recipe=`` suffix). ``test_name`` and
    ``result_record.dataset_name`` are untouched, so the diagnostic points are
    distinguishable on the dashboard without contaminating the reference series.
  * ``OMNI_EXP_11842=1`` and an absolute ``LB_TRACE_DIR``
    (``tests/dfx/perf/results/trace_XX``).
  * unique, empty, writable torchinductor / triton / vLLM cache directories so
    every subprocess starts from the same (cold) compile-cache state. Nothing
    shared is deleted.
  * a 1 Hz sampler writing ``nvidia_smi.jsonl`` (device index, clocks, throttle
    reasons, power, utilization, temperature) and ``cgroup_cpu.jsonl`` into
    ``LB_TRACE_DIR``, each record carrying a monotonic timestamp.

The command matches the shipped nightly invocation except for the temporary
config and the dropped ``--require-baseline`` (this job records, it does not
gate). Completed DFX sessions and the telemetry are validated afterwards; a
failing arm does not stop the remaining arms, and all output is kept.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
PERF_TESTS_DIR = ROOT / "tests" / "dfx" / "perf" / "tests"
SOURCE_CONFIG = PERF_TESTS_DIR / "test_lingbot_world_realtime.json"
RESULTS_DIR = ROOT / "tests" / "dfx" / "perf" / "results"
CACHE_ROOT = ROOT / "tests" / "dfx" / "perf" / ".lb_diag_cache"

USP4_TEST_NAME = "test_lingbot_world_realtime_cuda_usp4_fast_clean_kv"
PYTEST_SELECT = "usp4_fast_clean_kv"
PYTEST_MARKS = "full_model and diffusion and cuda and H100 and cards_4"

# (trace index, session warmup chunks, recipe/name suffix)
ARMS: tuple[tuple[int, int, str], ...] = (
    (1, 8, "diag_w8_run1"),
    (2, 40, "diag_w40_run2"),
    (3, 40, "diag_w40_run3"),
    (4, 8, "diag_w8_run4"),
)

EXPECTED_NUM_PROMPTS = 3
EXPECTED_NUM_WARMUPS = 1
REQUIRED_METRICS = (
    "request_throughput",
    "mean_e2el_ms",
    "mean_video_ttfc_ms",
    "min_video_fps",
    "mean_video_rtf",
    "mean_video_steady_interval_ms",
    "p95_video_steady_interval_ms",
)

NVIDIA_SMI_FIELDS = (
    "index",
    "driver_version",
    "name",
    "clocks.current.sm",
    "clocks.current.memory",
    "clocks.current.graphics",
    "power.draw",
    "power.limit",
    "utilization.gpu",
    "utilization.memory",
    "temperature.gpu",
    "memory.used",
)
CGROUP_CPU_STAT_PATHS = (
    Path("/sys/fs/cgroup/cpu.stat"),
    Path("/sys/fs/cgroup/cpu/cpuacct.stat"),
)
MIN_TRACE_RECORDS = 10


def _log(message: str) -> None:
    print(f"lb_ab: {message}", flush=True)


# --- temporary per-arm DFX config ---


def _load_source_config() -> list[dict[str, Any]]:
    if not SOURCE_CONFIG.is_file():
        raise SystemExit(f"lb_ab: missing shipped config {SOURCE_CONFIG}")
    doc = json.loads(SOURCE_CONFIG.read_text(encoding="utf-8"))
    if not isinstance(doc, list) or not doc:
        raise SystemExit(f"lb_ab: {SOURCE_CONFIG} must be a non-empty list of cases")
    return doc


def _patch_metadata(metadata: list[Any], *, suffix: str, warmup_chunks: int) -> list[str]:
    """Suffix ``recipe=`` and retarget ``session_warmup_chunks=``; keep the rest."""
    patched: list[str] = []
    seen = {"recipe": False, "session_warmup_chunks": False}
    for entry in metadata:
        if not isinstance(entry, str):
            raise SystemExit("lb_ab: USP4 metadata entries must be strings")
        key, separator, value = entry.partition("=")
        if separator and key == "recipe":
            patched.append(f"recipe={value}_{suffix}")
            seen["recipe"] = True
        elif separator and key == "session_warmup_chunks":
            patched.append(f"session_warmup_chunks={warmup_chunks}")
            seen["session_warmup_chunks"] = True
        else:
            patched.append(entry)
    missing = sorted(name for name, found in seen.items() if not found)
    if missing:
        raise SystemExit(f"lb_ab: USP4 metadata is missing {missing}")
    return patched


def _write_arm_config(*, suffix: str, warmup_chunks: int) -> tuple[Path, str]:
    """Write the arm's temporary config; return its path and the diagnostic params name."""
    configs = _load_source_config()
    target = None
    for case in configs:
        if isinstance(case, dict) and case.get("test_name") == USP4_TEST_NAME:
            target = case
            break
    if target is None:
        raise SystemExit(f"lb_ab: {SOURCE_CONFIG} has no case {USP4_TEST_NAME!r}")

    params_list = target.get("benchmark_params")
    if not isinstance(params_list, list) or len(params_list) != 1:
        raise SystemExit(f"lb_ab: {USP4_TEST_NAME} must declare exactly one benchmark_params entry")
    params = params_list[0]
    if not isinstance(params, dict):
        raise SystemExit(f"lb_ab: {USP4_TEST_NAME} benchmark_params entry must be an object")
    for field in ("name", "realtime_video_warmup_num_chunks", "metadata"):
        if field not in params:
            raise SystemExit(f"lb_ab: {USP4_TEST_NAME} benchmark_params has no {field!r}")

    diagnostic_name = f"{params['name']}_{suffix}"
    params["name"] = diagnostic_name
    params["realtime_video_warmup_num_chunks"] = warmup_chunks
    params["metadata"] = _patch_metadata(params["metadata"], suffix=suffix, warmup_chunks=warmup_chunks)

    path = PERF_TESTS_DIR / f"test_lingbot_world_realtime_{suffix}.json"
    path.write_text(json.dumps(configs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _log(f"wrote temporary config {path.relative_to(ROOT)} (warmup={warmup_chunks}, name={diagnostic_name})")
    return path, diagnostic_name


# --- 1 Hz telemetry sampler ---


def _now() -> dict[str, Any]:
    return {
        "monotonic_s": time.monotonic(),
        "utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
    }


def _sample_nvidia_smi(binary: str) -> list[dict[str, Any]]:
    query = ",".join(NVIDIA_SMI_FIELDS)
    try:
        completed = subprocess.run(
            [binary, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [{**_now(), "error": f"{type(exc).__name__}: {exc}"}]
    if completed.returncode != 0:
        return [{**_now(), "error": (completed.stderr or "nvidia-smi failed").strip()[:500]}]
    records: list[dict[str, Any]] = []
    stamp = _now()
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        values = [item.strip() for item in line.split(",")]
        if len(values) != len(NVIDIA_SMI_FIELDS):
            records.append({**stamp, "error": "unexpected nvidia-smi field count", "raw": line.strip()[:500]})
            continue
        records.append({**stamp, **dict(zip(NVIDIA_SMI_FIELDS, values))})
    return records


def _sample_cgroup_cpu() -> dict[str, Any]:
    record: dict[str, Any] = _now()
    for path in CGROUP_CPU_STAT_PATHS:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        values: dict[str, Any] = {}
        for line in text.splitlines():
            key, _, value = line.partition(" ")
            if not key:
                continue
            values[key] = int(value) if value.strip().lstrip("-").isdigit() else value.strip()
        record["source"] = str(path)
        record["cpu_stat"] = values
        return record
    record["error"] = "no readable cgroup cpu.stat"
    return record


class _Sampler(threading.Thread):
    """Append GPU and cgroup CPU samples once per second until stopped."""

    def __init__(self, trace_dir: Path, interval: float = 1.0) -> None:
        super().__init__(name=f"lb-ab-sampler-{trace_dir.name}", daemon=True)
        self._trace_dir = trace_dir
        self._interval = interval
        self._stop_event = threading.Event()
        self.gpu_path = trace_dir / "nvidia_smi.jsonl"
        self.cpu_path = trace_dir / "cgroup_cpu.jsonl"
        self.gpu_records = 0
        self.cpu_records = 0

    def run(self) -> None:
        binary = shutil.which("nvidia-smi")
        with (
            self.gpu_path.open("w", encoding="utf-8") as gpu_file,
            self.cpu_path.open("w", encoding="utf-8") as cpu_file,
        ):
            if binary is None:
                gpu_file.write(json.dumps({**_now(), "error": "nvidia-smi not found"}) + "\n")
                gpu_file.flush()
            deadline = time.monotonic()
            while not self._stop_event.is_set():
                if binary is not None:
                    for record in _sample_nvidia_smi(binary):
                        gpu_file.write(json.dumps(record) + "\n")
                        self.gpu_records += 1
                    gpu_file.flush()
                cpu_file.write(json.dumps(_sample_cgroup_cpu()) + "\n")
                self.cpu_records += 1
                cpu_file.flush()
                deadline += self._interval
                self._stop_event.wait(max(0.0, deadline - time.monotonic()))

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=30)


# --- one arm ---


def _arm_env(*, trace_dir: Path, cache_dir: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["OMNI_EXP_11842"] = "1"
    env["LB_TRACE_DIR"] = str(trace_dir)
    env["BENCHMARK_DIR"] = str(RESULTS_DIR.relative_to(ROOT))
    # Matched (cold) compile-cache state per subprocess. Unique and empty; no
    # shared cache is removed. Model/HF caches stay shared and warm.
    env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_dir / "torchinductor")
    env["TRITON_CACHE_DIR"] = str(cache_dir / "triton")
    env["VLLM_CACHE_ROOT"] = str(cache_dir / "vllm")
    for key in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT"):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    return env


def _pytest_command(config_path: Path) -> list[str]:
    """The shipped nightly command, minus ``--require-baseline``, on the arm config."""
    return [
        "pytest",
        "-s",
        "-v",
        "tests/dfx/perf/scripts/run_benchmark.py",
        "--test-config-file",
        str(config_path.relative_to(ROOT)),
        "-k",
        PYTEST_SELECT,
        "-m",
        PYTEST_MARKS,
        "--run-level",
        "full_model",
    ]


def _validate_result(path: Path, *, warmup_chunks: int, diagnostic_name: str) -> list[str]:
    """Check that DFX actually completed the sessions and recorded the metrics."""
    errors: list[str] = []
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{path.name}: unreadable result ({exc})"]
    if not isinstance(result, dict):
        return [f"{path.name}: result is not an object"]

    completed = result.get("completed")
    if completed != EXPECTED_NUM_PROMPTS:
        errors.append(f"{path.name}: completed={completed!r}, expected {EXPECTED_NUM_PROMPTS}")
    video = result.get("realtime_video")
    if not isinstance(video, dict):
        errors.append(f"{path.name}: realtime_video block is missing")
    else:
        if video.get("passed") is not True:
            errors.append(f"{path.name}: realtime_video.passed={video.get('passed')!r}")
        if video.get("finalization_errors"):
            errors.append(f"{path.name}: finalization_errors={video.get('finalization_errors')!r}")
        sessions = video.get("sessions")
        warmups = video.get("warmups")
        if not isinstance(sessions, list) or len(sessions) != EXPECTED_NUM_PROMPTS:
            errors.append(f"{path.name}: expected {EXPECTED_NUM_PROMPTS} measured sessions, got {sessions!r:.200}")
        elif not all(isinstance(row, dict) and row.get("success") is True and not row.get("error") for row in sessions):
            errors.append(f"{path.name}: a measured session failed")
        if not isinstance(warmups, list) or len(warmups) != EXPECTED_NUM_WARMUPS:
            errors.append(f"{path.name}: expected {EXPECTED_NUM_WARMUPS} warmup, got {warmups!r:.200}")
        elif not all(isinstance(row, dict) and row.get("success") is True and not row.get("error") for row in warmups):
            errors.append(f"{path.name}: the warmup session failed")
    for metric in REQUIRED_METRICS:
        value = result.get(metric)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value != value:
            errors.append(f"{path.name}: missing or invalid {metric}={value!r}")

    if result.get("test_name") not in (None, USP4_TEST_NAME):
        errors.append(f"{path.name}: test_name={result.get('test_name')!r} is not the original {USP4_TEST_NAME!r}")
    metadata = result.get("metadata")
    if isinstance(metadata, dict):
        recorded = metadata.get("session_warmup_chunks")
        if recorded is not None and str(recorded) != str(warmup_chunks):
            errors.append(f"{path.name}: session_warmup_chunks={recorded!r}, expected {warmup_chunks}")
    _log(f"validated {path.name} for {diagnostic_name}: {'ok' if not errors else 'problems found'}")
    return errors


def _validate_traces(sampler: _Sampler) -> list[str]:
    errors: list[str] = []
    for label, path, count in (
        ("nvidia_smi.jsonl", sampler.gpu_path, sampler.gpu_records),
        ("cgroup_cpu.jsonl", sampler.cpu_path, sampler.cpu_records),
    ):
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"{label}: no telemetry written")
            continue
        if count < MIN_TRACE_RECORDS:
            errors.append(f"{label}: only {count} records")
    try:
        indices = {
            json.loads(line).get("index")
            for line in sampler.gpu_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"nvidia_smi.jsonl: unreadable ({exc})")
        indices = set()
    indices.discard(None)
    if len(indices) != 4:
        errors.append(f"nvidia_smi.jsonl: device indices {sorted(indices)} do not cover exactly 4 GPUs")
    return errors


def _run_arm(trace_index: int, warmup_chunks: int, suffix: str) -> dict[str, Any]:
    trace_dir = (RESULTS_DIR / f"trace_{trace_index:02d}").resolve()
    trace_dir.mkdir(parents=True, exist_ok=True)
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(tempfile.mkdtemp(prefix=f"arm_{trace_index:02d}_", dir=CACHE_ROOT))

    config_path, diagnostic_name = _write_arm_config(suffix=suffix, warmup_chunks=warmup_chunks)
    before = set(RESULTS_DIR.glob("*.json")) if RESULTS_DIR.is_dir() else set()
    command = _pytest_command(config_path)
    env = _arm_env(trace_dir=trace_dir, cache_dir=cache_dir)

    _log(f"arm {trace_index}/{len(ARMS)} warmup={warmup_chunks} trace={trace_dir} cache={cache_dir}")
    _log("command: " + " ".join(command))
    sampler = _Sampler(trace_dir)
    sampler.start()
    started = time.monotonic()
    try:
        completed = subprocess.run(command, cwd=ROOT, env=env, check=False)
        returncode = completed.returncode
    except OSError as exc:
        returncode = None
        _log(f"arm {trace_index}: failed to launch pytest: {exc}")
    finally:
        sampler.stop()
    duration = time.monotonic() - started

    errors: list[str] = []
    if returncode is None:
        errors.append("pytest did not start")
    elif returncode != 0:
        errors.append(f"pytest exited {returncode}")
    after = set(RESULTS_DIR.glob("*.json")) if RESULTS_DIR.is_dir() else set()
    produced = sorted(path for path in after - before if suffix in path.name)
    if not produced:
        errors.append("no DFX result JSON was produced for this arm")
    for path in produced:
        errors.extend(_validate_result(path, warmup_chunks=warmup_chunks, diagnostic_name=diagnostic_name))
    errors.extend(_validate_traces(sampler))
    ranks = set()
    for path in trace_dir.glob("lb_worker_*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get("stage") == "denoise_step" and row.get("cuda_ms") is not None:
                ranks.add(row["rank"])
    if len(ranks) != 4 or not list(trace_dir.glob("lb_server_*.jsonl")):
        errors.append(f"incomplete stage traces, CUDA ranks={sorted(ranks)}")

    summary = {
        **_now(),
        "arm": trace_index,
        "warmup_num_chunks": warmup_chunks,
        "suffix": suffix,
        "test_name": USP4_TEST_NAME,
        "benchmark_params_name": diagnostic_name,
        "config": str(config_path.relative_to(ROOT)),
        "trace_dir": str(trace_dir.relative_to(ROOT)),
        "pytest_returncode": returncode,
        "duration_s": round(duration, 3),
        "results": [str(path.relative_to(ROOT)) for path in produced],
        "gpu_samples": sampler.gpu_records,
        "cpu_samples": sampler.cpu_records,
        "errors": errors,
        "ok": not errors,
    }
    (trace_dir / "summary.jsonl").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    if errors:
        _log(f"arm {trace_index} problems: " + "; ".join(errors))
    else:
        _log(f"arm {trace_index} ok in {duration:.1f}s ({len(produced)} result file(s))")
    return summary


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summaries = [_run_arm(*arm) for arm in ARMS]
    overall = {
        **_now(),
        "job": "lingbot-usp4-warmup-diagnostic",
        "arms": summaries,
        "ok": all(entry["ok"] for entry in summaries),
    }
    path = RESULTS_DIR / "lb_diag_summary.json"
    path.write_text(json.dumps(overall, indent=2) + "\n", encoding="utf-8")
    _log(f"summary written to {path.relative_to(ROOT)}")
    for entry in summaries:
        state = "ok" if entry["ok"] else "FAILED"
        _log(
            f"arm {entry['arm']} warmup={entry['warmup_num_chunks']} {state} "
            f"rc={entry['pytest_returncode']} results={len(entry['results'])}"
        )
    if not overall["ok"]:
        _log("one or more arms failed; artifacts and traces are preserved above")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
