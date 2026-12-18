#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Temporary LingBot USP4 CPU-affinity-mask diagnostic harness (branch-only, not for main).

Runs six fresh ``pytest`` subprocesses of the standard nightly
``lingbot-cuda-nightly-performance-4gpu-fast`` benchmark on one 4x H100 agent.
The benchmark itself is the shipped one in every arm: the shipped session warmup
(8 chunks), one warmup session and three measured 40-chunk sessions, unchanged
quality settings. Only ``LB_POLICY`` differs between arms.

The previous run (#23013) measured a single-core pin and automatic GC. This one
drops both of those questions and asks only whether a *wider, placed* mask moves
the steady-state P95: with CPU utilisation observed at ~80% and exactly one
endpoint sample per chunk and rank, and one launch thread per rank, the 27/29
versus 8/367 split points at where the launch thread is allowed to run rather
than at collector pauses. The target is a lower P95 with no mean/RTF penalty.

The three policies, all applied to the launch thread only and all derived from
the mask the process is already allowed to run on (never wider, never
privileged, never a hardcoded CPU id):

* ``baseline`` -- nothing applied; the shipped behaviour.
* ``guard`` -- the first four physical cores of each actual sysfs NUMA node,
  and their SMT siblings, are removed from the allowed mask. Every rank gets the
  same mask: it is a property of the topology, not of the rank. The idea is to
  keep the launch thread off the cores the kernel and the driver's own work
  prefer, while leaving it free to migrate everywhere else.
* ``spread`` -- a deterministic, per-rank, disjoint and *wider* mask: the middle
  half of each node's physical cores is cut into four disjoint blocks and a rank
  takes the union of its own block across every node. Migration inside that
  block is allowed on purpose; this is not a pin.

Both mask policies skip with a recorded reason when sysfs topology is missing or
the allowed mask holds too few cores; they never widen the mask and never share
one rank's ``spread`` block with another rank.

Six timed arms run in an ABBA/BAAB order (baseline, guard, spread, spread,
guard, baseline) so drift across the job cannot be mistaken for a policy effect.
There is no profiler arm and no GC arm in this run, and no inference setting is
touched.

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
gate).

Each arm runs in its own process group under a wall-clock bound: 25 minutes for
the first arm, which pays the cold cache (build #23023 only reached "Warming up"
714s into a 720s bound), and 12 minutes for the others (~250s when healthy); on
expiry the group is SIGTERM/SIGKILLed and the arm is recorded as failed. A timeout also **stops the job**: a killed arm can
leave descendants that would perturb whatever runs next, so the manifest is
written partial and the remaining arms are skipped. Completed DFX sessions, the
telemetry and the per-rank ``policy_*.jsonl`` probe records are validated
afterwards; any other failing arm does not stop the remaining arms, and all
output is kept. The manifest is written to ``lb_diag_summary.json`` (and
``lb_timing_manifest.json``).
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

# (trace index, LB_POLICY, recipe/name suffix), in ABBA/BAAB order. Every arm is
# a timing arm; this run has no profiler arm.
TIMED_ARMS: tuple[tuple[int, str, str], ...] = (
    (1, "baseline", "diag_mask_base_run1"),
    (2, "guard", "diag_mask_guard_run2"),
    (3, "spread", "diag_mask_spread_run3"),
    (4, "spread", "diag_mask_spread_run4"),
    (5, "guard", "diag_mask_guard_run5"),
    (6, "baseline", "diag_mask_base_run6"),
)
ARMS: tuple[tuple[int, str, str], ...] = TIMED_ARMS
# The policies that narrow the launch thread's mask; ``baseline`` applies none.
MASK_POLICIES = ("guard", "spread")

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
# ``spread`` must hand the launch thread a *wider* mask than the previous run's
# single-core pin; one CPU would make it a pin again.
MIN_SPREAD_MASK_CPUS = 2

# Hard wall-clock bound per arm. Later arms take ~250s when healthy. The first
# arm pays the cold cache: in build #23023 it only reached "Warming up" 714s
# into a 720s bound, so it gets its own, longer bound. 25 + 5 * 12 = 85 minutes
# stays inside the 100 minute step timeout. A timeout ends the job rather than
# measuring into a wedged agent: see ``ABORT_ON_TIMEOUT``.
ARM_TIMEOUT_S = 12 * 60
FIRST_ARM_TIMEOUT_S = 25 * 60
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
    patched.append("diagnostic_role=timing")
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


def _arm_env(*, trace_dir: Path, cache_dir: Path, policy: str) -> dict[str, str]:
    env = dict(os.environ)
    # No profiler arm in this run: drop an inherited LB_NSYS so no arm can open a
    # capture, and keep the probe's window knobs at their defaults.
    for key in ("LB_NSYS", "LB_POLICY_WARMUP_CHUNKS", "LB_POLICY_WARMUP_SESSIONS"):
        env.pop(key, None)
    env["OMNI_EXP_11842"] = "1"
    env["LB_POLICY"] = policy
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


def _arm_timeout_s(trace_index: int) -> int:
    """The wall-clock bound for one arm: longer for the cold-cache first arm."""
    return FIRST_ARM_TIMEOUT_S if trace_index == TIMED_ARMS[0][0] else ARM_TIMEOUT_S


def _run_bounded(command: list[str], env: dict[str, str], timeout_s: int) -> tuple[int | None, bool, str | None]:
    """Run one arm in its own process group under ``timeout_s`` seconds.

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
        return process.wait(timeout=timeout_s), False, None
    except subprocess.TimeoutExpired:
        _log(f"arm exceeded {timeout_s}s; terminating its process group")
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


def _mask_of(value: Any) -> tuple[int, ...] | None:
    """A recorded CPU mask as a sorted tuple, or ``None`` when it is not one."""
    if not isinstance(value, list) or not value:
        return None
    if not all(isinstance(cpu, int) and not isinstance(cpu, bool) for cpu in value):
        return None
    return tuple(sorted(value))


def _validate_policy_traces(trace_dir: Path, *, policy: str) -> tuple[list[str], dict[str, list[int]]]:
    """Check that each rank's probe did what the arm asked for.

    Reads only ``policy_*.jsonl`` (written by ``vllm_omni.lb_policy``) and
    checks, per rank: the measured sessions and their chunk counts; that the
    first (warmup) session ran unrestricted; that automatic GC was left alone in
    every arm; and, for ``guard``/``spread``, that the mask the kernel actually
    ended up with (``affinity_mask``, read back after the call) is inside the
    original allowed mask, excludes something, is identical across the arm's
    measured sessions, holds every CPU the launch thread was then observed on,
    and was restored on deactivation. Across ranks it checks that ``guard``
    gives every rank the same mask and that ``spread`` gives the ranks pairwise
    disjoint ones.

    Returns ``(errors, masks)``; ``masks`` maps rank to the mask that rank
    actually ran under, so the caller can compare the two arms of one policy.
    """
    errors: list[str] = []
    masks: dict[str, list[int]] = {}
    paths = sorted(trace_dir.glob("policy_*.jsonl"))
    if not paths:
        return [f"{trace_dir.name}: no policy_*.jsonl probe records"], masks

    wants_mask = policy in MASK_POLICIES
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

    rank_masks: dict[Any, tuple[int, ...]] = {}
    for rank, rows in sorted(per_rank.items(), key=lambda item: str(item[0])):
        label = f"policy rank {rank}"
        chunks: dict[Any, set[Any]] = {}
        active_cpus: set[Any] = set()
        active_masks: set[tuple[int, ...]] = set()
        gc_enabled_in_measured: set[Any] = set()
        warmup_active = False
        activates = [row for row in rows if row.get("event") == "policy_activate"]
        deactivates = [row for row in rows if row.get("event") == "policy_deactivate"]
        for row in rows:
            if row.get("event") != "chunk":
                continue
            ordinal = row.get("session_ordinal")
            if not isinstance(ordinal, int):
                continue
            if ordinal <= POLICY_WARMUP_SESSIONS:
                # The first session must build and first touch the worker pools
                # with the untouched mask; a policy applied there would mix the
                # arm's change into the session that is supposed to absorb it.
                warmup_active = warmup_active or row.get("policy_active") is True
                continue
            chunks.setdefault(ordinal, set()).add(row.get("chunk"))
            gc_enabled_in_measured.add(row.get("gc_enabled"))
            if row.get("policy_active") is True:
                # ``cpu``/``thread_affinity`` are best-effort /proc reads; a
                # missing one is not evidence of a wrong mask, so only values
                # the probe actually read are compared.
                cpu = row.get("cpu")
                if isinstance(cpu, int) and not isinstance(cpu, bool):
                    active_cpus.add(cpu)
                observed = _mask_of(row.get("thread_affinity"))
                if observed is not None:
                    active_masks.add(observed)

        if warmup_active:
            errors.append(f"{label}: the policy was already active during the warmup session")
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

        # No arm of this run touches automatic GC.
        if any(row.get("gc_enabled") is not True for row in activates):
            errors.append(f"{label}: automatic GC was not left enabled on activation")
        if gc_enabled_in_measured - {True}:
            observed = sorted(map(str, gc_enabled_in_measured))
            errors.append(f"{label}: gc_enabled={observed} in measured chunks, expected untouched (enabled)")

        if not wants_mask:
            applied = [row for row in activates if row.get("affinity_mask") or row.get("affinity_core") is not None]
            if applied:
                errors.append(f"{label}: an affinity mask was applied although {policy!r} requests none")
            if any(row.get("affinity_restored") is not None for row in deactivates):
                errors.append(f"{label}: a mask restoration was reported although {policy!r} applied none")
            if len(active_masks) > 1:
                seen = sorted(map(str, active_masks))
                errors.append(f"{label}: observed affinity masks {seen} changed although {policy!r} applies none")
            continue

        skipped = [row.get("affinity_skipped") for row in activates if row.get("affinity_skipped")]
        if skipped:
            # A skip is a clear, recorded error, not a silent fall back to the
            # unrestricted mask: the arm then measures baseline under a
            # policy label.
            errors.append(f"{label}: mask skipped ({skipped[0]!r})")
        if len(activates) != EXPECTED_MEASURED_SESSIONS:
            errors.append(f"{label}: {len(activates)} policy_activate record(s), expected {EXPECTED_MEASURED_SESSIONS}")

        applied_masks = {_mask_of(row.get("affinity_mask")) for row in activates}
        originals = {_mask_of(row.get("affinity_original")) for row in activates}
        if None in applied_masks or not applied_masks:
            errors.append(f"{label}: policy_activate did not record the actual affinity_mask")
        elif len(applied_masks) != 1:
            errors.append(
                f"{label}: affinity_mask differs between measured sessions: {sorted(map(str, applied_masks))}"
            )
        elif None in originals or len(originals) != 1:
            errors.append(
                f"{label}: policy_activate did not record one affinity_original: {sorted(map(str, originals))}"
            )
        else:
            # Both are the single recorded non-None mask, checked just above.
            mask = applied_masks.pop() or ()
            original = originals.pop() or ()
            rank_masks[rank] = mask
            masks[str(rank)] = list(mask)
            widened = sorted(set(mask) - set(original))
            if widened:
                errors.append(f"{label}: affinity_mask adds CPUs {widened} outside affinity_original")
            elif not set(original) - set(mask):
                errors.append(f"{label}: affinity_mask equals affinity_original; nothing was excluded")
            if policy == "spread" and len(mask) < MIN_SPREAD_MASK_CPUS:
                errors.append(
                    f"{label}: spread mask {list(mask)} holds {len(mask)} CPU(s), "
                    f"expected at least {MIN_SPREAD_MASK_CPUS} (a block, not a pin)"
                )
            outside = sorted(str(cpu) for cpu in active_cpus if cpu not in set(mask))
            if outside:
                errors.append(f"{label}: ran on CPUs {outside} outside its mask {list(mask)}")
            if not active_masks:
                errors.append(f"{label}: no affinity was observed in the measured chunks")
            elif active_masks - {mask}:
                seen = sorted(map(str, active_masks))
                errors.append(f"{label}: observed affinity mask {seen}, expected {list(mask)}")
        if not deactivates or any(row.get("affinity_restored") is not True for row in deactivates):
            errors.append(f"{label}: thread affinity was not restored on deactivation")

    if wants_mask and len(rank_masks) == EXPECTED_RANKS:
        shown = {str(rank): list(mask) for rank, mask in sorted(rank_masks.items(), key=lambda item: str(item[0]))}
        if policy == "guard":
            # guard depends on the topology only, so every rank must agree.
            if len(set(rank_masks.values())) != 1:
                errors.append(f"policy_*.jsonl: guard masks differ between ranks: {shown}")
        else:
            items = sorted(rank_masks.items(), key=lambda item: str(item[0]))
            overlaps = {
                f"{left_rank}&{right_rank}": sorted(set(left) & set(right))
                for index, (left_rank, left) in enumerate(items)
                for right_rank, right in items[index + 1 :]
                if set(left) & set(right)
            }
            if overlaps:
                errors.append(f"policy_*.jsonl: spread masks are not disjoint across ranks: {overlaps}")
    _log(f"validated policy records in {trace_dir.name} (policy={policy}): {'ok' if not errors else 'problems found'}")
    return errors, masks


def _run_arm(trace_index: int, policy: str, suffix: str) -> dict[str, Any]:
    trace_dir = (RESULTS_DIR / f"trace_{trace_index:02d}").resolve()
    trace_dir.mkdir(parents=True, exist_ok=True)
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(tempfile.mkdtemp(prefix=f"arm_{trace_index:02d}_", dir=CACHE_ROOT))

    config_path, diagnostic_name = _write_arm_config(suffix=suffix, policy=policy)
    before = set(RESULTS_DIR.glob("*.json")) if RESULTS_DIR.is_dir() else set()
    command = _pytest_command(config_path)
    env = _arm_env(trace_dir=trace_dir, cache_dir=cache_dir, policy=policy)

    timeout_s = _arm_timeout_s(trace_index)
    _log(f"arm {trace_index}/{len(ARMS)} policy={policy} timeout={timeout_s}s trace={trace_dir} cache={cache_dir}")
    _log("command: " + " ".join(command))
    sampler = _Sampler(trace_dir)
    sampler.start()
    started = time.monotonic()
    try:
        returncode, timed_out, launch_error = _run_bounded(command, env, timeout_s)
    finally:
        sampler.stop()
    duration = time.monotonic() - started
    if launch_error is not None:
        _log(f"arm {trace_index}: failed to launch pytest: {launch_error}")

    errors: list[str] = []
    if timed_out:
        errors.append(f"pytest exceeded the {timeout_s}s arm bound and its process group was killed")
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
    masks: dict[str, list[int]] = {}
    if timed_out:
        # The killed arm's sessions are truncated by construction; the timeout
        # error above already says so, and the job stops after this arm.
        _log(f"arm {trace_index}: skipping policy record validation (arm timed out)")
    else:
        policy_errors, masks = _validate_policy_traces(trace_dir, policy=policy)
        errors.extend(policy_errors)

    summary = {
        **_now(),
        "arm": trace_index,
        "policy": policy,
        "role": "timing",
        "is_timing_point": True,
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
        "arm_timeout_s": timeout_s,
        "duration_s": round(duration, 3),
        "results": [str(path.relative_to(ROOT)) for path in produced],
        "gpu_samples": sampler.gpu_records,
        "cpu_samples": sampler.cpu_records,
        "affinity_masks": masks,
        "errors": errors,
        "ok": not errors,
    }
    (trace_dir / "summary.jsonl").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    if errors:
        _log(f"arm {trace_index} problems: " + "; ".join(errors))
    else:
        _log(f"arm {trace_index} ok in {duration:.1f}s ({len(produced)} result file(s))")
    return summary


TIMING_NOTE = (
    "All six arms are LB_POLICY timing arms (baseline, guard, spread, spread, "
    "guard, baseline). This run has no profiler arm and no GC arm; guard and "
    "spread only narrow the launch thread's CPU mask."
)


def _mask_determinism(summaries: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    """The two arms of one mask policy must derive the very same per-rank masks.

    The masks are a deterministic function of the topology and the rank, so a
    difference between run N and run M of the same policy means the arms were
    not comparable and the ABBA order cannot separate drift from the policy.
    """
    report: dict[str, Any] = {}
    errors: list[str] = []
    for policy in MASK_POLICIES:
        arms = [entry for entry in summaries if entry["policy"] == policy]
        if not arms:
            continue
        observed = {str(entry["arm"]): entry.get("affinity_masks") or {} for entry in arms}
        distinct = {json.dumps(masks, sort_keys=True) for masks in observed.values()}
        consistent = len(distinct) == 1 and bool(arms[0].get("affinity_masks"))
        report[policy] = {"arms": observed, "consistent": consistent}
        if len(arms) > 1 and len(distinct) != 1:
            errors.append(f"{policy}: per-rank masks differ between its arms: {observed}")
    return report, errors


def _build_overall(summaries: list[dict[str, Any]], *, complete: bool, aborted: bool = False) -> dict[str, Any]:
    timing = [entry for entry in summaries if entry["is_timing_point"]]
    masks, mask_errors = _mask_determinism(timing)
    return {
        **_now(),
        "job": "lingbot-usp4-cpu-mask-diagnostic",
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
        "affinity_masks": masks,
        "errors": mask_errors,
        "ok": complete and not aborted and not mask_errors and all(entry["ok"] for entry in summaries),
        "timing_ok": (
            not aborted and not mask_errors and len(timing) == len(TIMED_ARMS) and all(entry["ok"] for entry in timing)
        ),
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
            # A killed arm may leave descendants holding GPUs, so what follows
            # would no longer be comparable. Keep what is measured, skip the rest.
            aborted = True
            _log(f"arm {summaries[-1]['arm']} timed out; stopping the job with a partial manifest")
            break
        # Rewrite the manifest after every arm: a lost agent later in the job
        # must not cost the arms already measured.
        partial = _build_overall(summaries, complete=len(summaries) == len(TIMED_ARMS))
        _write_json(RESULTS_DIR / "lb_timing_manifest.json", partial)
        _write_json(RESULTS_DIR / "lb_diag_summary.json", partial)

    overall = _build_overall(summaries, complete=len(summaries) == len(TIMED_ARMS) and not aborted, aborted=aborted)
    if aborted:
        overall["note"] = TIMING_NOTE + (
            f" Partial: arm {summaries[-1]['arm']} hit the {summaries[-1]['arm_timeout_s']}s bound, so the job "
            "stopped there and the "
            "remaining arms did not run."
        )
    _write_json(RESULTS_DIR / "lb_timing_manifest.json", overall)
    _write_json(RESULTS_DIR / "lb_diag_summary.json", overall)
    _report(summaries)
    if not overall["ok"]:
        for problem in overall["errors"]:
            _log(f"cross-arm problem: {problem}")
        _log("one or more arms failed; artifacts and traces are preserved above")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
