#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Temporary LingBot USP4 CPU-affinity / GC diagnostic harness (branch-only, not for main).

Runs nine fresh ``pytest`` subprocesses of the standard nightly
``lingbot-cuda-nightly-performance-4gpu-fast`` benchmark on one 4x H100 agent.
The benchmark itself is the shipped one in every arm: the shipped session warmup
(8 chunks), one warmup session and three measured 40-chunk sessions, unchanged
quality settings. Only ``LB_POLICY`` differs between arms.

Eight timed arms run in an ABBA/BAAB order (baseline, affinity, gc, both, both,
gc, affinity, baseline) so drift across the job cannot be mistaken for a policy
effect. A ninth arm runs **after** all timing arms with ``LB_POLICY=profile``;
its numbers are tracing-perturbed and are never a baseline or a timing point. It
is validated the same way as the timing arms, so a threshold miss there is a
tracing artifact, not a regression; it runs last and cannot affect the timing.

Per arm:
  * a generated temporary DFX config under ``tests/dfx/perf/tests`` whose case
    list is identical to the shipped one; only the USP4 case gets a distinct
    ``name`` / ``recipe=`` suffix plus ``lb_policy=`` metadata. Warmup, chunk
    counts, prompt counts, ``test_name`` and ``result_record.dataset_name`` are
    untouched, so the diagnostic points are distinguishable on the dashboard
    without contaminating the reference series.
  * ``OMNI_EXP_11842=1``, ``LB_POLICY=<policy>`` and an absolute ``LB_TRACE_DIR``
    (``tests/dfx/perf/results/trace_XX``).
  * unique, empty, writable torchinductor / triton / vLLM cache directories so
    every subprocess starts from the same (cold) compile-cache state. Nothing
    shared is deleted.
  * a 1 Hz sampler writing ``nvidia_smi.jsonl`` (device index, clocks, throttle
    reasons, power, utilization, temperature) and ``cgroup_cpu.jsonl`` into
    ``LB_TRACE_DIR``, each record carrying a monotonic timestamp.

The command matches the shipped nightly invocation except for the temporary
config and the dropped ``--require-baseline`` (this job records, it does not
gate). The profile arm additionally wraps that same command in ``nsys profile``
when a probed ``nsys`` supports the required options, and otherwise sets nothing
extra so the worker can fall back to its own rank-0 PyTorch profiler. The profile
arm must leave a non-empty capture (``.nsys-rep``/``.qdrep`` or PyTorch profiler
JSON); a missing or zero-byte artifact is recorded as an explicit arm failure.

Each arm runs in its own process group under a 12 minute wall-clock bound (the
first arm of the previous run paid ~499s of cold compile, the others ~250s, so a
healthy arm stays well inside it); on expiry the group is SIGTERM/SIGKILLed and
the arm is recorded as failed. A timeout also **stops the job**: nine arms at
this bound exceed the step's 100 minute timeout, and a killed arm can leave
descendants that would perturb whatever runs next, so the manifest is written
partial and the remaining arms are skipped. The timing manifest is written to
``lb_timing_manifest.json`` (and ``lb_diag_summary.json``) *before* the profile
arm starts, so losing the profile arm cannot lose the timing data. Completed DFX
sessions, the telemetry and the per-rank ``policy_*.jsonl`` probe records are
validated afterwards; any other failing arm does not stop the remaining arms,
and all output is kept.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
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

# (trace index, LB_POLICY, recipe/name suffix). Timing arms first in ABBA/BAAB
# order; the profile arm is last and is not a timing point.
TIMED_ARMS: tuple[tuple[int, str, str], ...] = (
    (1, "baseline", "diag_cpu_base_run1"),
    (2, "affinity", "diag_cpu_aff_run2"),
    (3, "gc", "diag_cpu_gc_run3"),
    (4, "both", "diag_cpu_both_run4"),
    (5, "both", "diag_cpu_both_run5"),
    (6, "gc", "diag_cpu_gc_run6"),
    (7, "affinity", "diag_cpu_aff_run7"),
    (8, "baseline", "diag_cpu_base_run8"),
)
PROFILE_ARM: tuple[int, str, str] = (9, "profile", "diag_cpu_profile_run9")
ARMS: tuple[tuple[int, str, str], ...] = (*TIMED_ARMS, PROFILE_ARM)

EXPECTED_NUM_PROMPTS = 3
EXPECTED_NUM_WARMUPS = 1
# The shipped USP4 workload this diagnostic must reproduce unchanged.
EXPECTED_SHIPPED_PARAMS = {
    "num_prompts": EXPECTED_NUM_PROMPTS,
    "num_warmups": EXPECTED_NUM_WARMUPS,
    "realtime_video_num_chunks": 40,
    "realtime_video_warmup_num_chunks": 8,
    "realtime_video_warmup_chunks": 6,
}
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

EXPECTED_RANKS = 4
EXPECTED_MEASURED_SESSIONS = EXPECTED_NUM_PROMPTS
EXPECTED_MEASURED_CHUNKS = EXPECTED_SHIPPED_PARAMS["realtime_video_num_chunks"]
# Mirrors ``lb_policy._DEFAULT_WARMUP_SESSIONS``; session 1 of an arm is the
# harness' warmup stream, so measured session ordinals are 2..4.
POLICY_WARMUP_SESSIONS = 1

# Hard wall-clock bound per arm, sized from the previous run (~499s for the
# cold-cache first arm, ~250s afterwards). Nine arms at this bound would exceed
# the step's 100 minute timeout, so a timeout ends the job instead: see
# ``ABORT_ON_TIMEOUT``.
ARM_TIMEOUT_S = 12 * 60
# A timed-out arm is killed by process group, but a surviving descendant (a
# wedged rank holding a GPU) would silently distort every later arm. Stop the
# job after the partial manifest is written rather than measure into that.
ABORT_ON_TIMEOUT = True
# Grace period between SIGTERM to the arm's process group and the SIGKILL that
# guarantees no pytest/worker child survives into the next arm's GPUs.
ARM_KILL_GRACE_S = 30.0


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


def _patch_metadata(metadata: list[Any], *, suffix: str, policy: str) -> list[str]:
    """Suffix ``recipe=`` and tag the policy; keep every workload entry as shipped."""
    patched: list[str] = []
    seen_recipe = False
    for entry in metadata:
        if not isinstance(entry, str):
            raise SystemExit("lb_ab: USP4 metadata entries must be strings")
        key, separator, value = entry.partition("=")
        if separator and key == "recipe":
            patched.append(f"recipe={value}_{suffix}")
            seen_recipe = True
        elif separator and key in ("lb_policy", "diagnostic_role"):
            continue
        else:
            patched.append(entry)
    if not seen_recipe:
        raise SystemExit("lb_ab: USP4 metadata is missing 'recipe'")
    patched.append(f"lb_policy={policy}")
    patched.append(f"diagnostic_role={'profile' if policy == 'profile' else 'timing'}")
    return patched


def _write_arm_config(*, suffix: str, policy: str) -> tuple[Path, str]:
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
    for field in ("name", "metadata"):
        if field not in params:
            raise SystemExit(f"lb_ab: {USP4_TEST_NAME} benchmark_params has no {field!r}")
    # The workload must be the shipped one in every arm; only the policy varies.
    for field, expected in EXPECTED_SHIPPED_PARAMS.items():
        if params.get(field) != expected:
            raise SystemExit(
                f"lb_ab: {USP4_TEST_NAME} {field}={params.get(field)!r}, expected the shipped {expected!r}"
            )

    diagnostic_name = f"{params['name']}_{suffix}"
    params["name"] = diagnostic_name
    params["metadata"] = _patch_metadata(params["metadata"], suffix=suffix, policy=policy)

    path = PERF_TESTS_DIR / f"test_lingbot_world_realtime_{suffix}.json"
    path.write_text(json.dumps(configs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _log(f"wrote temporary config {path.relative_to(ROOT)} (policy={policy}, name={diagnostic_name})")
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


def _arm_env(*, trace_dir: Path, cache_dir: Path, policy: str, nsys: bool) -> dict[str, str]:
    env = dict(os.environ)
    for key in ("LB_NSYS", "LB_POLICY_WARMUP_CHUNKS", "LB_POLICY_WARMUP_SESSIONS"):
        env.pop(key, None)
    env["OMNI_EXP_11842"] = "1"
    env["LB_POLICY"] = policy
    env["LB_TRACE_DIR"] = str(trace_dir)
    if nsys:
        # Tells the worker an external nsys session owns the capture range; without
        # it the profile arm falls back to the rank-0 PyTorch profiler.
        env["LB_NSYS"] = "1"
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


# --- profile arm: optional, unprivileged nsys wrapper ---


def _nsys_capabilities() -> dict[str, Any]:
    """Probe ``nsys`` without running it on the workload. No privilege is required."""
    binary = shutil.which("nsys")
    report: dict[str, Any] = {"binary": binary, "usable": False}
    if binary is None:
        report["reason"] = "nsys not found on PATH"
        return report
    try:
        version = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=30, check=False)
        usage = subprocess.run([binary, "profile", "--help"], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"
        return report
    if version.returncode != 0:
        report["reason"] = (version.stderr or "nsys --version failed").strip()[:300]
        return report
    report["version"] = (version.stdout or "").strip().splitlines()[:1]
    help_text = f"{usage.stdout}\n{usage.stderr}"
    if usage.returncode != 0 and not help_text.strip():
        report["reason"] = "nsys profile --help produced no output"
        return report
    required = ("--trace", "--sample", "--cpuctxsw", "--capture-range", "--capture-range-end", "--output")
    missing = [option for option in required if option not in help_text]
    if missing:
        report["reason"] = f"nsys profile does not document {missing}"
        report["missing_options"] = missing
        return report
    report["usable"] = True
    report["nccl_trace"] = "nccl" in help_text
    report["force_overwrite"] = "--force-overwrite" in help_text
    return report


def _nsys_wrapper(trace_dir: Path, capabilities: dict[str, Any]) -> list[str]:
    """Light, range-limited nsys command prefix; whole-process sampling stays off."""
    traces = "cuda,nvtx,osrt"
    if capabilities.get("nccl_trace"):
        traces += ",nccl"
    wrapper = [
        str(capabilities["binary"]),
        "profile",
        f"--trace={traces}",
        "--sample=none",
        "--cpuctxsw=none",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
    ]
    if capabilities.get("force_overwrite"):
        wrapper.append("--force-overwrite=true")
    wrapper += ["--output", str((trace_dir / "profile").resolve())]
    return wrapper


# --- bounded arm subprocess ---


def _terminate_group(process: subprocess.Popen[bytes]) -> None:
    """SIGTERM then SIGKILL the arm's whole process group (pytest plus workers)."""
    for signal_number, wait_s in ((signal.SIGTERM, ARM_KILL_GRACE_S), (signal.SIGKILL, 30.0)):
        try:
            os.killpg(process.pid, signal_number)
        except (ProcessLookupError, PermissionError, OSError) as exc:
            _log(f"could not send {signal_number!r} to arm process group: {exc}")
        try:
            process.wait(timeout=wait_s)
            return
        except subprocess.TimeoutExpired:
            continue
    _log("arm process group did not exit after SIGKILL")


def _run_bounded(command: list[str], env: dict[str, str]) -> tuple[int | None, bool, str | None]:
    """Run one arm in its own process group under ``ARM_TIMEOUT_S``.

    Returns ``(returncode, timed_out, launch_error)``. On timeout the entire
    group is killed; the caller then stops the job, because a descendant that
    survives the kill would perturb every later arm.
    """
    try:
        # start_new_session gives the arm its own group, so killpg reaches every
        # pytest-spawned worker rather than only the parent.
        process = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True)
    except OSError as exc:
        return None, False, f"{type(exc).__name__}: {exc}"
    try:
        return process.wait(timeout=ARM_TIMEOUT_S), False, None
    except subprocess.TimeoutExpired:
        _log(f"arm exceeded {ARM_TIMEOUT_S}s; terminating its process group")
        _terminate_group(process)
        return process.returncode, True, None


def _validate_result(path: Path, *, policy: str, diagnostic_name: str) -> list[str]:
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
        expected_warmup = EXPECTED_SHIPPED_PARAMS["realtime_video_warmup_num_chunks"]
        recorded = metadata.get("session_warmup_chunks")
        if recorded is not None and str(recorded) != str(expected_warmup):
            errors.append(f"{path.name}: session_warmup_chunks={recorded!r}, expected the shipped {expected_warmup}")
        recorded_policy = metadata.get("lb_policy")
        if recorded_policy is not None and str(recorded_policy) != policy:
            errors.append(f"{path.name}: lb_policy={recorded_policy!r}, expected {policy!r}")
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


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    """Parse one ``policy_*.jsonl``; a truncated tail record is skipped, not fatal."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return [], f"{path.name}: unreadable ({exc})"
    rows: list[dict[str, Any]] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows, None


def _validate_policy_traces(trace_dir: Path, *, policy: str) -> list[str]:
    """Lightweight check that each rank's probe did what the arm asked for.

    Reads only ``policy_*.jsonl`` (written by ``vllm_omni.lb_policy``) and
    checks, per rank: the measured sessions and their chunk counts, that
    automatic GC was disabled exactly where the arm requested it and restored
    afterwards, that a requested pin landed on a distinct physical core per rank
    and was observed in the chunk records and then restored, and -- for the
    profile arm -- that rank 0's window actually started, stopped and completed.
    Problems are returned as arm errors; nothing here changes control flow.
    """
    errors: list[str] = []
    paths = sorted(trace_dir.glob("policy_*.jsonl"))
    if not paths:
        return [f"{trace_dir.name}: no policy_*.jsonl probe records"]

    wants_gc = policy in ("gc", "both")
    wants_affinity = policy in ("affinity", "both")
    per_rank: dict[Any, list[dict[str, Any]]] = {}
    for path in paths:
        rows, error = _read_jsonl(path)
        if error:
            errors.append(error)
            continue
        for row in rows:
            per_rank.setdefault(row.get("rank"), []).append(row)
    per_rank.pop(None, None)

    if len(per_rank) != EXPECTED_RANKS:
        errors.append(f"policy_*.jsonl: ranks {sorted(map(str, per_rank))} do not cover exactly {EXPECTED_RANKS}")

    cores: dict[Any, int] = {}
    for rank, rows in sorted(per_rank.items(), key=lambda item: str(item[0])):
        label = f"policy rank {rank}"
        chunks: dict[Any, set[Any]] = {}
        active_cpus: set[Any] = set()
        active_masks: set[tuple[Any, ...]] = set()
        gc_enabled_in_measured: set[Any] = set()
        activates = [row for row in rows if row.get("event") == "policy_activate"]
        deactivates = [row for row in rows if row.get("event") == "policy_deactivate"]
        for row in rows:
            if row.get("event") != "chunk":
                continue
            ordinal = row.get("session_ordinal")
            if not isinstance(ordinal, int) or ordinal <= POLICY_WARMUP_SESSIONS:
                continue
            chunks.setdefault(ordinal, set()).add(row.get("chunk"))
            gc_enabled_in_measured.add(row.get("gc_enabled"))
            if row.get("policy_active") is True:
                active_cpus.add(row.get("cpu"))
                mask = row.get("thread_affinity")
                active_masks.add(tuple(mask) if isinstance(mask, list) else (mask,))

        if len(chunks) != EXPECTED_MEASURED_SESSIONS:
            errors.append(
                f"{label}: {len(chunks)} measured session(s) {sorted(map(str, chunks))}, "
                f"expected {EXPECTED_MEASURED_SESSIONS}"
            )
        short = {
            str(ordinal): len(seen)
            for ordinal, seen in sorted(chunks.items())
            if len(seen) != EXPECTED_MEASURED_CHUNKS
        }
        if short:
            errors.append(f"{label}: measured sessions {short} did not record {EXPECTED_MEASURED_CHUNKS} chunks each")

        # GC: disabled exactly where requested, and put back afterwards.
        if wants_gc:
            if len(activates) != EXPECTED_MEASURED_SESSIONS:
                errors.append(
                    f"{label}: {len(activates)} policy_activate record(s), expected {EXPECTED_MEASURED_SESSIONS}"
                )
            if any(row.get("gc_enabled") is not False for row in activates):
                errors.append(f"{label}: automatic GC was not disabled on activation")
            if gc_enabled_in_measured - {False}:
                observed = sorted(map(str, gc_enabled_in_measured))
                errors.append(f"{label}: gc_enabled={observed} in measured chunks, expected disabled")
            # Restored means *the state found*, which the deactivate record
            # carries as ``gc_reenabled``; it is normally True.
            unrestored = [
                row
                for row in deactivates
                if "gc_reenabled" not in row or bool(row.get("gc_reenabled")) is not (row.get("gc_enabled") is True)
            ]
            if not deactivates or unrestored:
                errors.append(f"{label}: automatic GC was not restored to the state found on activation")
        elif gc_enabled_in_measured - {True}:
            errors.append(
                f"{label}: gc_enabled={sorted(map(str, gc_enabled_in_measured))} in measured chunks, "
                "expected untouched (enabled)"
            )

        # Affinity: one distinct physical core, observed, then restored.
        if wants_affinity:
            skipped = [row.get("affinity_skipped") for row in activates if row.get("affinity_skipped")]
            if skipped:
                errors.append(f"{label}: pin skipped ({skipped[0]!r})")
            chosen = {row.get("affinity_core") for row in activates if isinstance(row.get("affinity_core"), int)}
            if len(chosen) != 1:
                errors.append(f"{label}: pinned cores {sorted(map(str, chosen))}, expected exactly one")
            else:
                core = chosen.pop()
                cores[rank] = core
                if active_cpus - {core}:
                    errors.append(f"{label}: ran on CPUs {sorted(map(str, active_cpus))} while pinned to core {core}")
                if active_masks - {(core,)}:
                    seen = sorted(map(str, active_masks))
                    errors.append(f"{label}: observed affinity mask {seen}, expected [{core}]")
            if not deactivates or any(row.get("affinity_restored") is not True for row in deactivates):
                errors.append(f"{label}: thread affinity was not restored on deactivation")
        elif any(isinstance(row.get("affinity_core"), int) for row in activates):
            errors.append(f"{label}: a core was pinned although {policy!r} did not request affinity")

        if policy == "profile" and str(rank) == "0":
            events = {row.get("event") for row in rows}
            started = events & {"cuda_profiler_start", "torch_profiler_start"}
            stopped = events & {"cuda_profiler_stop", "torch_profiler_export"}
            if not started:
                errors.append(f"{label}: profile window never started")
            if not stopped:
                errors.append(f"{label}: profile window never stopped/exported")
            if "profile_complete" not in events:
                errors.append(f"{label}: no profile_complete record")
            for row in rows:
                if row.get("event") == "profile_error":
                    errors.append(f"{label}: profile_error at {row.get('where')!r}: {str(row.get('error'))[:200]}")

    if wants_affinity and len(cores) == EXPECTED_RANKS and len(set(cores.values())) != EXPECTED_RANKS:
        shared = {str(rank): core for rank, core in sorted(cores.items(), key=lambda item: str(item[0]))}
        errors.append(f"policy_*.jsonl: ranks do not hold distinct physical cores: {shared}")
    _log(f"validated policy records in {trace_dir.name} (policy={policy}): {'ok' if not errors else 'problems found'}")
    return errors


def _run_arm(trace_index: int, policy: str, suffix: str) -> dict[str, Any]:
    is_profile = policy == "profile"
    trace_dir = (RESULTS_DIR / f"trace_{trace_index:02d}").resolve()
    trace_dir.mkdir(parents=True, exist_ok=True)
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(tempfile.mkdtemp(prefix=f"arm_{trace_index:02d}_", dir=CACHE_ROOT))

    config_path, diagnostic_name = _write_arm_config(suffix=suffix, policy=policy)
    before = set(RESULTS_DIR.glob("*.json")) if RESULTS_DIR.is_dir() else set()
    command = _pytest_command(config_path)
    capabilities: dict[str, Any] = {}
    if is_profile:
        capabilities = _nsys_capabilities()
        if capabilities["usable"]:
            command = _nsys_wrapper(trace_dir, capabilities) + command
            _log(f"profile arm: nsys usable (nccl trace={capabilities.get('nccl_trace')})")
        else:
            _log(f"profile arm: nsys unusable ({capabilities.get('reason')}); worker PyTorch profiler fallback")
        (trace_dir / "nsys_probe.json").write_text(json.dumps(capabilities, indent=2) + "\n", encoding="utf-8")
    env = _arm_env(
        trace_dir=trace_dir,
        cache_dir=cache_dir,
        policy=policy,
        nsys=bool(capabilities.get("usable")),
    )

    _log(f"arm {trace_index}/{len(ARMS)} policy={policy} trace={trace_dir} cache={cache_dir}")
    _log("command: " + " ".join(command))
    sampler = _Sampler(trace_dir)
    sampler.start()
    started = time.monotonic()
    try:
        returncode, timed_out, launch_error = _run_bounded(command, env)
    finally:
        sampler.stop()
    duration = time.monotonic() - started
    if launch_error is not None:
        _log(f"arm {trace_index}: failed to launch pytest: {launch_error}")

    errors: list[str] = []
    if timed_out:
        errors.append(f"pytest exceeded the {ARM_TIMEOUT_S}s arm bound and its process group was killed")
    if launch_error is not None:
        errors.append(f"pytest did not start ({launch_error})")
    elif returncode is None:
        errors.append("pytest did not report an exit status")
    elif returncode != 0 and not timed_out:
        errors.append(f"pytest exited {returncode}")
    after = set(RESULTS_DIR.glob("*.json")) if RESULTS_DIR.is_dir() else set()
    produced = sorted(path for path in after - before if suffix in path.name)
    if not produced:
        errors.append("no DFX result JSON was produced for this arm")
    for path in produced:
        errors.extend(_validate_result(path, policy=policy, diagnostic_name=diagnostic_name))
    errors.extend(_validate_traces(sampler))
    profile_artifacts: list[dict[str, Any]] = []
    if is_profile:
        empty: list[str] = []
        for pattern in ("*.nsys-rep", "*.qdrep", "*.json.gz", "torch_profile*.json"):
            for path in sorted(trace_dir.glob(pattern)):
                try:
                    size = path.stat().st_size
                except OSError as exc:
                    errors.append(f"{path.name}: unstatable profile artifact ({exc})")
                    continue
                profile_artifacts.append({"path": str(path.relative_to(ROOT)), "bytes": size})
                if size == 0:
                    empty.append(path.name)
        nonempty = [entry for entry in profile_artifacts if entry["bytes"] > 0]
        if empty:
            errors.append(f"profile arm produced empty profile artifact(s): {empty}")
        if not nonempty:
            # An absent or zero-byte capture is a recorded failure of the profile
            # arm, never a silent pass: the arm's conclusions need the trace.
            errors.append(
                "profile arm produced no non-empty nsys-rep/qdrep or PyTorch profiler artifact "
                f"(nsys usable={bool(capabilities.get('usable'))}, reason={capabilities.get('reason')!r})"
            )
    ranks = set()
    for path in trace_dir.glob("lb_worker_*.jsonl"):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            errors.append(f"{path.name}: unreadable ({exc})")
            continue
        for line in lines:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # a truncated tail record must not abort the experiment
            if isinstance(row, dict) and row.get("stage") == "denoise_step" and row.get("cuda_ms") is not None:
                ranks.add(row.get("rank"))
    ranks.discard(None)
    if len(ranks) != EXPECTED_RANKS or not list(trace_dir.glob("lb_server_*.jsonl")):
        errors.append(f"incomplete stage traces, CUDA ranks={sorted(map(str, ranks))}")
    if timed_out:
        # The killed arm's sessions are truncated by construction; the timeout
        # error above already says so, and the job stops after this arm.
        _log(f"arm {trace_index}: skipping policy record validation (arm timed out)")
    else:
        errors.extend(_validate_policy_traces(trace_dir, policy=policy))

    summary = {
        **_now(),
        "arm": trace_index,
        "policy": policy,
        "role": "profile" if is_profile else "timing",
        "is_timing_point": not is_profile,
        "usable_as_baseline": False,
        "warmup_num_chunks": EXPECTED_SHIPPED_PARAMS["realtime_video_warmup_num_chunks"],
        "measured_chunks": EXPECTED_SHIPPED_PARAMS["realtime_video_num_chunks"],
        "suffix": suffix,
        "test_name": USP4_TEST_NAME,
        "benchmark_params_name": diagnostic_name,
        "config": str(config_path.relative_to(ROOT)),
        "trace_dir": str(trace_dir.relative_to(ROOT)),
        "pytest_returncode": returncode,
        "timed_out": timed_out,
        "arm_timeout_s": ARM_TIMEOUT_S,
        "duration_s": round(duration, 3),
        "results": [str(path.relative_to(ROOT)) for path in produced],
        "gpu_samples": sampler.gpu_records,
        "cpu_samples": sampler.cpu_records,
        "errors": errors,
        "ok": not errors,
    }
    if is_profile:
        summary["nsys"] = capabilities
        summary["profile_artifacts"] = profile_artifacts
        summary["note"] = "tracing-perturbed; not a timing point and never a baseline"
    (trace_dir / "summary.jsonl").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    if errors:
        _log(f"arm {trace_index} problems: " + "; ".join(errors))
    else:
        _log(f"arm {trace_index} ok in {duration:.1f}s ({len(produced)} result file(s))")
    return summary


TIMING_NOTE = (
    "Timing comparisons use the eight LB_POLICY timing arms only. Arm 9 "
    "(LB_POLICY=profile) is tracing-perturbed: it is not a timing point "
    "and must never be used as a baseline."
)


def _build_overall(summaries: list[dict[str, Any]], *, complete: bool, aborted: bool = False) -> dict[str, Any]:
    timing = [entry for entry in summaries if entry["is_timing_point"]]
    profile = [entry for entry in summaries if not entry["is_timing_point"]]
    return {
        **_now(),
        "job": "lingbot-usp4-cpu-affinity-gc-diagnostic",
        "complete": complete,
        "aborted_after_timeout": aborted,
        "arms_recorded": len(summaries),
        "arms_total": len(ARMS),
        "manifest": [
            {
                "arm": entry["arm"],
                "policy": entry["policy"],
                "role": entry["role"],
                "benchmark_params_name": entry["benchmark_params_name"],
                "trace_dir": entry["trace_dir"],
                "results": entry["results"],
                "ok": entry["ok"],
            }
            for entry in summaries
        ],
        "timing_arms": timing,
        "profile_arm": profile,
        "ok": complete and not aborted and all(entry["ok"] for entry in summaries),
        "timing_ok": not aborted and len(timing) == len(TIMED_ARMS) and all(entry["ok"] for entry in timing),
        "note": TIMING_NOTE,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write via a temporary file and replace, so a reader never sees a partial manifest."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    _log(f"wrote {path.relative_to(ROOT)}")


def _report(summaries: list[dict[str, Any]]) -> None:
    for entry in summaries:
        state = "ok" if entry["ok"] else "FAILED"
        _log(
            f"arm {entry['arm']} policy={entry['policy']} ({entry['role']}) {state} "
            f"rc={entry['pytest_returncode']} results={len(entry['results'])}"
        )


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    aborted = False
    for arm in TIMED_ARMS:
        summaries.append(_run_arm(*arm))
        if ABORT_ON_TIMEOUT and summaries[-1]["timed_out"]:
            # A killed arm may leave descendants holding GPUs, and the remaining
            # arms would no longer fit the step's 100 minute budget either. Keep
            # what is measured, skip the rest.
            aborted = True
            _log(f"arm {summaries[-1]['arm']} timed out; stopping the job with a partial manifest")
            break

    # Persist the timing manifest *before* the profile arm runs. The profile arm
    # is the riskiest one (tracing, possible timeout/kill); its failure or a lost
    # agent during it must not cost the timing arms already measured.
    timing_only = _build_overall(summaries, complete=False, aborted=aborted)
    timing_only["note"] = TIMING_NOTE + " This file holds the timing arms only; the profile arm had not yet run."
    if aborted:
        timing_only["note"] += (
            f" Partial: arm {summaries[-1]['arm']} hit the {ARM_TIMEOUT_S}s bound, so the job stopped there and the "
            "remaining arms, including the profile arm, did not run."
        )
    _write_json(RESULTS_DIR / "lb_timing_manifest.json", timing_only)
    _write_json(RESULTS_DIR / "lb_diag_summary.json", timing_only)
    if aborted:
        _report(summaries)
        _log("job stopped after a timed-out arm; artifacts and traces are preserved above")
        return 1

    summaries.append(_run_arm(*PROFILE_ARM))
    overall = _build_overall(summaries, complete=True)
    _write_json(RESULTS_DIR / "lb_diag_summary.json", overall)
    _report(summaries)
    if not overall["ok"]:
        _log("one or more arms failed; artifacts and traces are preserved above")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
