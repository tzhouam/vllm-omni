# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Temporary per-rank policy + scheduling probe for the LingBot USP4 diagnostic.

TEMPORARY DIAGNOSTIC, branch-only. It answers one question -- whether the
steady-state P95 of a LingBot streaming chunk moves when the timed worker
thread is pinned to a physical core, when automatic GC is off, or both -- and
is expected to be removed with the investigation. It is a sibling of
:mod:`vllm_omni.lb_timing`, never a replacement: ``lb_worker_*.jsonl`` keeps
exactly the format #23003's analysis reads, and everything here lands in its own
``policy_<pid>.jsonl``.

Inert unless all of these hold, in which case every entry point is a dict
lookup and a return:

* ``OMNI_EXP_11842=1``
* ``LB_TRACE_DIR`` names an absolute directory (one per measured arm)
* ``LB_POLICY`` is one of ``baseline``, ``affinity``, ``gc``, ``both``,
  ``profile``, ``guard``, ``spread``

The eight timing arms (baseline, affinity, gc, both, both, gc, affinity,
baseline) differ only in ``LB_POLICY``; the ninth ``profile`` arm runs after
every performance measurement so its overhead cannot reach them.

The second matched timing build runs six fresh-server arms (baseline, guard,
spread, spread, guard, baseline) that again differ only in ``LB_POLICY``. Both
new policies touch the launch thread's affinity only -- no GC change, no
profiler -- with the same lifecycle as ``affinity``: nothing in the warmup
session, applied at chunk 1 of every measured session, restored when it ends.
The sysfs topology (online CPUs, SMT sibling groups, NUMA node of each core) is
read once when the probe is built, never per wave; if any of it is missing the
arm is skipped with ``affinity_skipped`` saying what was absent.

* **guard** removes the first four physical cores of *every* sysfs NUMA node,
  with their SMT siblings, from the mask the thread already has. The result is
  a subset of the existing mask, so nothing is widened. Skipped if a node has
  four or fewer physical cores or fewer than four physical cores would remain.
* **spread** gives each rank its own wider mask it may migrate within. Per
  node, the middle half of the physical cores (``cores[n//4 : n//4 + n//2]`` in
  ascending order) is cut into four equal disjoint blocks; rank ``r`` takes
  block ``r`` of every node, SMT siblings included, intersected with the mask
  it already has. Every rank derives all four masks from the same topology, so
  they are disjoint without coordination. Skipped if the rank is not 0..3, a
  node has fewer than eight physical cores, or any rank would be left with
  fewer than two allowed physical cores.

A *session* here is one streaming request of the harness, and only those: the
public hooks ignore every request id that is not of the entrypoint's
``video_stream-<uuid>`` form, so the runner's own ``__ardiffusion_warmup__``
rollout never consumes a session ordinal. Session 1 is the harness' warmup
stream and runs with nothing applied; sessions 2.. are the measured ones.

What the policies do, and what they deliberately do not do:

* **affinity** (``affinity``, ``both``) pins *only the calling thread* of this
  rank -- the thread that launches the chunk -- to one physical core taken from
  the set this process is already allowed to run on. It reads that set with
  ``sched_getaffinity`` so an existing cpuset is respected rather than assumed,
  and drops SMT siblings via sysfs ``thread_siblings_list``. The remaining
  cores, in ascending order, are the list every rank of this single-node job
  agrees on, and a rank takes the entry at its own index, so the four ranks
  land on four distinct cores without talking to each other. Where the thread
  currently runs is not consulted and no NUMA node is preferred: that reading
  differs per arm and would let two ranks choose the same slot. If the allowed
  set holds fewer physical cores than there are ranks the pin is **skipped and
  logged**, never wrapped onto a core another rank already holds. The chosen
  core, its sibling group and the mask read back after the call all land in the
  trace. No other tid and nothing global is touched, and nothing here needs
  privilege.
* **gc** (``gc``, ``both``) disables *automatic* collection for this worker
  only, recording the state it found so it can put it back. It never forces a
  collection and adds no call in the hot path.
* Both apply from **chunk 1 of every measured session** and are reverted when
  that session ends. The warmup session is what keeps the thread pools out of
  it: they are built and first touched there, with the full cpuset and
  automatic GC on. Activating at chunk 9 instead would mix the arm's change
  into the same chunk as the session's own ramp.
* **profile** takes a short trace of the first measured session's steady-state
  chunks, still starting at chunk 9, so it sees the same chunks the timing arms
  are measured on: with ``LB_NSYS=1``, rank 0 drives
  ``cudaProfilerStart``/``Stop`` and every rank emits one NVTX range per chunk
  (the ranges are uniform across ranks, so no rank falls out of graph order);
  otherwise rank 0 alone runs ``torch.profiler`` over a shorter window and
  writes ``$LB_TRACE_DIR/profile.json.gz``. The end of the warmup session can
  never close that window. A failure is recorded and never raised.

Both rank fields come from ``torch.distributed.get_rank()`` when a group is
initialized -- the rank the collectives use, on one node also the local rank --
and from ``RANK``/``LOCAL_RANK`` only when it is not; ``rank_source`` in every
record says which.

No new external service, no privileged operation, no change to #11842's own
instrumentation.
"""

from __future__ import annotations

import gc
import json
import os
import resource
import threading
import time
from typing import Any

_ENV_FLAG = "OMNI_EXP_11842"
_ENV_DIR = "LB_TRACE_DIR"
_ENV_POLICY = "LB_POLICY"
_ENV_NSYS = "LB_NSYS"
# The harness fixes these; they are env-overridable only so the window can be
# moved without touching instrumented code.
_ENV_WARMUP_CHUNKS = "LB_POLICY_WARMUP_CHUNKS"
_ENV_WARMUP_SESSIONS = "LB_POLICY_WARMUP_SESSIONS"

_POLICIES = frozenset({"baseline", "affinity", "gc", "both", "profile", "guard", "spread"})
# The two policies that reshape the launch thread's mask from NUMA topology.
_MASK_POLICIES = frozenset({"guard", "spread"})
# guard: physical cores dropped from the front of every NUMA node.
_GUARD_CORES_PER_NODE = 4
# spread: the job is USP4, so each node's middle half is cut into four blocks.
_SPREAD_RANKS = 4
# spread: a rank's mask must span at least this many physical cores to be wider
# than the single-core pin of the ``affinity`` policy.
_SPREAD_MIN_CORES = 2

# Only the streaming entrypoint's own request ids are sessions for this probe;
# ``serving_video_output_stream`` mints them as ``video_stream-<uuid4 hex>``.
_SESSION_PREFIX = "video_stream-"

# Chunks 1..8 of a session are its ramp; the steady-state chunks #23003 reads
# start at 9. This bounds the profile window and the ``measured`` flag only --
# the timing arms apply from chunk 1 of a measured session.
_DEFAULT_WARMUP_CHUNKS = 8
# Session 1 of an arm is the harness' warmup session; the measured ones follow.
_DEFAULT_WARMUP_SESSIONS = 1
# Profile windows, counted in measured chunks of the first measured session.
_NSYS_CHUNKS = 3
_TORCH_PROFILER_CHUNKS = 2
# A GC storm must not grow the in-memory buffer without bound.
_MAX_GC_EVENTS = 4096

_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


# ── cheap /proc and /sys readers ──────────────────────────────────────────


def _read(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read().strip()
    except OSError:
        return None


def _parse_cpu_list(text: str) -> set[int]:
    """Parse the ``0-3,8,10-11`` form sysfs and cpusets use."""
    cpus: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                low, high = part.split("-", 1)
                cpus.update(range(int(low), int(high) + 1))
            else:
                cpus.add(int(part))
        except ValueError:
            continue
    return cpus


def _siblings(cpu: int) -> set[int]:
    """The SMT siblings of ``cpu``; ``{cpu}`` when sysfs does not say."""
    text = _read(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    return _parse_cpu_list(text) if text else {cpu}


def _numa_node(cpu: int) -> int | None:
    """The NUMA node of ``cpu`` per sysfs, or ``None`` if it does not say."""
    try:
        for entry in os.listdir(f"/sys/devices/system/cpu/cpu{cpu}"):
            if entry.startswith("node") and entry[4:].isdigit():
                return int(entry[4:])
    except OSError:
        pass
    return None


def _node_cores() -> tuple[dict[int, list[list[int]]] | None, str | None]:
    """``({node: [sibling group, ...]}, None)`` for every online CPU, or ``(None, why)``.

    Each sibling group is one physical core as a sorted CPU list; a node's
    groups are in ascending order of their lowest CPU. Nothing is assumed about
    CPU numbering: nodes come from :func:`_numa_node`, groups from
    :func:`_siblings`. Any CPU whose topology sysfs does not describe makes the
    whole reading unusable, reported rather than guessed around.
    """
    text = _read("/sys/devices/system/cpu/online")
    online = _parse_cpu_list(text) if text else set()
    if not online:
        return None, "missing topology: /sys/devices/system/cpu/online unreadable or empty"
    nodes: dict[int, list[list[int]]] = {}
    claimed: set[int] = set()
    for cpu in sorted(online):
        if cpu in claimed:
            continue
        # ``_siblings`` falls back to ``{cpu}`` when sysfs is silent, which
        # would pass a hyperthread off as a physical core; tell them apart.
        if _read(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") is None:
            return None, f"missing topology: cpu{cpu} has no thread_siblings_list in sysfs"
        siblings = _siblings(cpu) | {cpu}
        node = _numa_node(cpu)
        if node is None:
            return None, f"missing topology: cpu{cpu} has no NUMA node in sysfs"
        claimed |= siblings
        nodes.setdefault(node, []).append(sorted(siblings))
    return nodes, None


def _current_cpu() -> int | None:
    """Which CPU this thread last ran on (``/proc/thread-self/stat`` field 39)."""
    text = _read("/proc/thread-self/stat")
    if not text:
        return None
    # comm is parenthesized and may contain spaces, so split after the last ')'.
    tail = text.rsplit(")", 1)[-1].split()
    try:
        return int(tail[36])
    except (IndexError, ValueError):
        return None


def _schedstat() -> dict[str, int] | None:
    """Per-thread ``run_ns`` / ``wait_ns`` / ``timeslices``, when CONFIG_SCHEDSTATS is on."""
    text = _read("/proc/thread-self/schedstat")
    if not text:
        return None
    parts = text.split()
    if len(parts) < 3:
        return None
    try:
        return {"run_ns": int(parts[0]), "wait_ns": int(parts[1]), "timeslices": int(parts[2])}
    except ValueError:
        return None


def _rss_bytes() -> int | None:
    text = _read("/proc/self/statm")
    if not text:
        return None
    parts = text.split()
    try:
        return int(parts[1]) * _PAGE_SIZE
    except (IndexError, ValueError):
        return None


def _thread_switches() -> dict[str, int] | None:
    usage_kind = getattr(resource, "RUSAGE_THREAD", None)
    if usage_kind is None:
        return None
    try:
        usage = resource.getrusage(usage_kind)
    except (OSError, ValueError):
        return None
    return {"voluntary": int(usage.ru_nvcsw), "involuntary": int(usage.ru_nivcsw)}


def _affinity_or_none() -> list[int] | None:
    try:
        return sorted(os.sched_getaffinity(0))
    except OSError:
        return None


def _rank_ids() -> tuple[int, int, str]:
    """``(rank, local_rank, source)`` for this worker.

    This diagnostic runs as one four-rank job on one node, so the initialized
    process group is the authority for both fields: ``dist.get_rank()`` is the
    rank the collectives actually use, while ``RANK``/``LOCAL_RANK`` may be
    unset or stale in a worker the launcher spawned indirectly. With one node
    the global rank *is* the local rank, so both fields come from the same
    source and the affinity slot cannot disagree with the trace label.
    Environment variables are read only when no group is initialized, and
    ``(-1, 0)`` marks a single worker where neither says.
    """
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            rank = int(dist.get_rank())
            return rank, rank, "dist"
    except Exception:
        pass
    rank = local = None
    for name in ("RANK", "LOCAL_RANK"):
        value = os.environ.get(name)
        if value is None:
            continue
        try:
            parsed = int(value)
        except ValueError:
            continue
        if name == "RANK":
            rank = parsed
        else:
            local = parsed
    if rank is None and local is None:
        return -1, 0, "unset"
    if rank is None:
        rank = local
    if local is None:
        local = rank
    return int(rank), int(local), "env"


# ── the probe ─────────────────────────────────────────────────────────────


class _Policy:
    """One rank's arm policy, its trace file and its scheduling counters.

    Every public method is called from the worker's own thread on the chunk
    path, so each one is wrapped by the module-level entry points and can never
    propagate a failure into the rollout.
    """

    def __init__(self, directory: str, policy: str) -> None:
        self._directory = directory
        self.policy = policy
        self._nsys = os.environ.get(_ENV_NSYS) == "1"
        self._warmup_chunks = _env_int(_ENV_WARMUP_CHUNKS, _DEFAULT_WARMUP_CHUNKS)
        self._warmup_sessions = _env_int(_ENV_WARMUP_SESSIONS, _DEFAULT_WARMUP_SESSIONS)
        self._rank, self._local_rank, self._rank_source = _rank_ids()
        self._branch = (
            os.environ.get("LB_BRANCH") or os.environ.get("BUILDKITE_BRANCH") or os.environ.get("LB_ARM") or None
        )
        self._file: Any = None

        # session / chunk position
        self._session: str | None = None
        self._session_ordinal = 0
        self._chunk = 0
        self._in_chunk = False

        # applied state, so it can be put back exactly
        self._gc_applied = False
        self._gc_was_enabled: bool | None = None
        self._affinity_applied = False
        self._affinity_original: set[int] | None = None
        self._active = False

        # guard / spread: sysfs topology, read once here -- during the warmup
        # session at the latest -- so no measured chunk or wave pays for it.
        self._node_cores: dict[int, list[list[int]]] | None = None
        self._node_cores_error: str | None = None
        if policy in _MASK_POLICIES:
            try:
                self._node_cores, self._node_cores_error = _node_cores()
            except Exception as exc:  # noqa: BLE001 - report at activation, never raise
                self._node_cores, self._node_cores_error = None, f"missing topology: {exc!r}"

        # gc pause tracing: the callback appends only, and only in memory.
        # Reentrant, because the callback runs inside the collector on whatever
        # thread triggered it -- including this one while it holds the lock to
        # drain the buffer, where a plain Lock would self-deadlock the worker.
        self._gc_lock = threading.RLock()
        self._gc_events: list[dict[str, Any]] = []
        self._gc_open: dict[int, int] = {}
        self._gc_dropped = 0
        self._gc_hooked = False

        # scheduling counter baselines
        self._last_switches = _thread_switches()
        self._last_schedstat = _schedstat()

        # profile arm state
        self._profiler: Any = None
        self._profiling = False
        self._profile_done = False
        self._profile_chunks = 0
        self._nvtx_open = False

    # ── output ────────────────────────────────────────────────────────────

    def _write(self, record: dict[str, Any]) -> None:
        record.setdefault("monotonic_ns", time.monotonic_ns())
        record.setdefault("policy", self.policy)
        record.setdefault("rank", self._rank)
        record.setdefault("local_rank", self._local_rank)
        record.setdefault("rank_source", self._rank_source)
        record.setdefault("pid", os.getpid())
        record.setdefault("branch", self._branch)
        try:
            if self._file is None:
                path = os.path.join(self._directory, f"policy_{os.getpid()}.jsonl")
                self._file = open(path, "a", buffering=1, encoding="utf-8")
                self._file.write(
                    json.dumps(
                        {
                            "event": "__header__",
                            "policy": self.policy,
                            "nsys": self._nsys,
                            "rank": self._rank,
                            "local_rank": self._local_rank,
                            "rank_source": self._rank_source,
                            "pid": os.getpid(),
                            "branch": self._branch,
                            "warmup_chunks": self._warmup_chunks,
                            "warmup_sessions": self._warmup_sessions,
                            "monotonic_ns": time.monotonic_ns(),
                            "unix_ns": time.time_ns(),
                            "allowed_cpus": _affinity_or_none(),
                        },
                        separators=(",", ":"),
                        default=str,
                    )
                    + "\n"
                )
            self._file.write(json.dumps(record, separators=(",", ":"), default=str) + "\n")
        except Exception:
            # A diagnostic must never be the reason a rollout fails.
            pass

    # ── gc pause tracing ──────────────────────────────────────────────────

    def _hook_gc(self) -> None:
        if self._gc_hooked:
            return
        self._gc_hooked = True

        def callback(phase: str, info: dict[str, Any]) -> None:
            # Runs inside the collector: append in memory only, never write.
            now = time.monotonic_ns()
            generation = int(info.get("generation", -1)) if isinstance(info, dict) else -1
            with self._gc_lock:
                if phase == "start":
                    self._gc_open[generation] = now
                    return
                start = self._gc_open.pop(generation, None)
                if len(self._gc_events) >= _MAX_GC_EVENTS:
                    self._gc_dropped += 1
                    return
                self._gc_events.append(
                    {
                        "generation": generation,
                        "start_ns": start,
                        "end_ns": now,
                        "duration_ms": None if start is None else (now - start) / 1e6,
                        "collected": info.get("collected") if isinstance(info, dict) else None,
                        "uncollectable": info.get("uncollectable") if isinstance(info, dict) else None,
                    }
                )

        try:
            gc.callbacks.append(callback)
        except Exception:
            pass

    def _drain_gc(self) -> tuple[list[dict[str, Any]], int]:
        with self._gc_lock:
            events, self._gc_events = self._gc_events, []
            dropped, self._gc_dropped = self._gc_dropped, 0
        return events, dropped

    # ── affinity ──────────────────────────────────────────────────────────

    def _bind_thread(self) -> dict[str, Any]:
        """Pin this thread to this rank's own physical core in the allowed set.

        The core is chosen by position, not by where the thread happens to be
        running: every rank of this single-node job sees the same cpuset, so
        indexing the same ordered list of physical cores by rank gives the four
        ranks four distinct cores with no coordination between them. A thread's
        current CPU is deliberately not consulted -- it changes between arms and
        would make two ranks pick the same slot. The index is never wrapped: if
        the allowed set holds fewer physical cores than ranks, the pin is
        skipped and recorded, because sharing one core between two timed
        threads would measure contention this probe invented.

        Returns the record fields describing what was chosen, including why it
        was skipped. Only ``sched_setaffinity(0, ...)`` is called, which on
        Linux is this thread and nothing else.
        """
        try:
            allowed = set(os.sched_getaffinity(0))
        except OSError as exc:
            return {"affinity_skipped": f"sched_getaffinity: {exc}"}
        if len(allowed) < 2:
            return {"affinity_skipped": "allowed set has no choice", "allowed_cpus": sorted(allowed)}

        # One representative per SMT sibling group, so the pin never lands on a
        # hyperthread of a core another rank is using. Ascending order is the
        # part every rank agrees on.
        candidates: list[int] = []
        groups: dict[int, list[int]] = {}
        claimed: set[int] = set()
        for cpu in sorted(allowed):
            if cpu in claimed:
                continue
            siblings = _siblings(cpu)
            claimed |= siblings
            candidates.append(cpu)
            groups[cpu] = sorted(siblings)
        slot = self._local_rank if self._local_rank >= 0 else 0
        fields: dict[str, Any] = {
            "affinity_pool": "all_allowed",
            "affinity_pool_size": len(candidates),
            "affinity_slot": slot,
            "affinity_candidates": candidates,
            "affinity_siblings_excluded": sorted(claimed - set(candidates)),
        }
        if slot >= len(candidates):
            # Too few distinct cores for this rank's slot: skip, do not wrap.
            fields["affinity_skipped"] = f"only {len(candidates)} physical cores for slot {slot}"
            return fields

        core = candidates[slot]
        fields["affinity_core"] = core
        fields["affinity_core_numa"] = _numa_node(core)
        fields["affinity_core_siblings"] = groups[core]
        try:
            os.sched_setaffinity(0, {core})
        except OSError as exc:
            fields["affinity_skipped"] = f"sched_setaffinity: {exc}"
            return fields
        self._affinity_original = allowed
        self._affinity_applied = True
        fields["affinity_original"] = sorted(allowed)
        # The mask the kernel actually ended up with, read back rather than
        # assumed, so a silently narrowed or widened pin is visible in the log.
        fields["affinity_mask"] = _affinity_or_none()
        return fields

    def _guard_mask(self, allowed: set[int], fields: dict[str, Any]) -> set[int] | None:
        """``allowed`` minus the first four physical cores of every NUMA node."""
        assert self._node_cores is not None
        excluded: set[int] = set()
        remaining = 0
        for node, cores in sorted(self._node_cores.items()):
            if len(cores) <= _GUARD_CORES_PER_NODE:
                fields["affinity_skipped"] = (
                    f"insufficient cores: node {node} has {len(cores)} physical cores, "
                    f"guard needs more than {_GUARD_CORES_PER_NODE}"
                )
                return None
            for core in cores[:_GUARD_CORES_PER_NODE]:
                excluded.update(core)
            remaining += sum(1 for core in cores[_GUARD_CORES_PER_NODE:] if allowed.intersection(core))
        mask = allowed - excluded
        fields["affinity_excluded"] = sorted(excluded)
        fields["affinity_excluded_from_allowed"] = sorted(excluded & allowed)
        fields["affinity_physical_cores"] = remaining
        if remaining < _SPREAD_RANKS or not mask:
            fields["affinity_skipped"] = (
                f"insufficient cores: {remaining} allowed physical cores left after the guard, "
                f"need at least {_SPREAD_RANKS}"
            )
            return None
        return mask

    def _spread_mask(self, allowed: set[int], fields: dict[str, Any]) -> set[int] | None:
        """This rank's block of every node's middle half, within ``allowed``."""
        assert self._node_cores is not None
        slot = self._local_rank
        fields["affinity_slot"] = slot
        if not 0 <= slot < _SPREAD_RANKS:
            fields["affinity_skipped"] = f"rank {slot} has no spread block (ranks 0..{_SPREAD_RANKS - 1} only)"
            return None
        blocks: list[list[list[int]]] = [[] for _ in range(_SPREAD_RANKS)]
        for node, cores in sorted(self._node_cores.items()):
            middle = cores[len(cores) // 4 : len(cores) // 4 + len(cores) // 2]
            width = len(middle) // _SPREAD_RANKS
            if width < 1:
                fields["affinity_skipped"] = (
                    f"insufficient cores: node {node} has {len(cores)} physical cores, its middle half "
                    f"({len(middle)}) cannot be cut into {_SPREAD_RANKS} blocks"
                )
                return None
            for rank in range(_SPREAD_RANKS):
                blocks[rank].extend(middle[rank * width : (rank + 1) * width])
        # Every rank checks all four masks, so the arm is skipped by all ranks
        # or by none and no rank runs spread next to an unrestricted one.
        usable = [sum(1 for core in block if allowed.intersection(core)) for block in blocks]
        fields["affinity_physical_cores"] = usable[slot]
        fields["affinity_block"] = sorted(cpu for core in blocks[slot] for cpu in core)
        for rank, count in enumerate(usable):
            if count < _SPREAD_MIN_CORES:
                fields["affinity_skipped"] = (
                    f"insufficient cores: rank {rank} would get {count} allowed physical cores, "
                    f"need at least {_SPREAD_MIN_CORES}"
                )
                return None
        return allowed.intersection(fields["affinity_block"])

    def _mask_thread(self) -> dict[str, Any]:
        """Apply the ``guard`` or ``spread`` mask to this thread only.

        The mask is always a subset of what ``sched_getaffinity`` reports for
        this thread right now, so an existing cpuset is respected and nothing
        is widened. The mask the kernel ended up with is read back; if it is
        unreadable or not within the original, the original is put back and the
        arm is recorded as skipped. Only ``sched_setaffinity(0, ...)`` is
        called -- this thread, no privilege.
        """
        fields: dict[str, Any] = {"affinity_pool": self.policy}
        if self._node_cores is None:
            fields["affinity_skipped"] = self._node_cores_error or "missing topology"
            return fields
        try:
            allowed = set(os.sched_getaffinity(0))
        except OSError as exc:
            fields["affinity_skipped"] = f"sched_getaffinity: {exc}"
            return fields
        fields["affinity_original"] = sorted(allowed)
        fields["affinity_nodes"] = {str(node): len(cores) for node, cores in sorted(self._node_cores.items())}
        if self.policy == "guard":
            mask = self._guard_mask(allowed, fields)
        else:
            mask = self._spread_mask(allowed, fields)
        if mask is None:
            return fields
        if not mask or not mask < allowed:
            fields["affinity_skipped"] = "computed mask must be a nonempty proper subset of allowed CPUs"
            return fields
        fields["affinity_target"] = sorted(mask)
        try:
            os.sched_setaffinity(0, mask)
        except OSError as exc:
            fields["affinity_skipped"] = f"sched_setaffinity: {exc}"
            return fields
        actual = _affinity_or_none()
        fields["affinity_mask"] = actual
        if actual is None or set(actual) != mask:
            fields["affinity_skipped"] = "mask read back after sched_setaffinity differs from target"
            try:
                os.sched_setaffinity(0, allowed)
            except OSError as exc:
                fields["affinity_skipped"] += f"; restore failed: {exc}"
            fields["affinity_mask"] = _affinity_or_none()
            return fields
        self._affinity_original = allowed
        self._affinity_applied = True
        return fields

    def _unbind_thread(self) -> dict[str, Any]:
        if not self._affinity_applied or self._affinity_original is None:
            return {}
        fields: dict[str, Any] = {}
        try:
            os.sched_setaffinity(0, self._affinity_original)
            restored = True
        except OSError as exc:
            restored = False
            fields["affinity_restore_error"] = f"sched_setaffinity: {exc}"
        # True only when the kernel reports exactly the mask that was replaced.
        actual = _affinity_or_none()
        if restored and (actual is None or set(actual) != self._affinity_original):
            restored = False
            fields["affinity_restore_error"] = "mask read back after restore differs from original"
        self._affinity_applied = False
        fields["affinity_restored"] = restored
        fields["affinity_mask"] = actual
        return fields

    # ── activation ────────────────────────────────────────────────────────

    def _wants(self, name: str) -> bool:
        return self.policy == name or self.policy == "both"

    def _measured_session(self) -> bool:
        return self._session_ordinal > self._warmup_sessions

    def _activate(self) -> None:
        """Apply the arm's policies for a measured session, from its first chunk."""
        fields: dict[str, Any] = {"event": "policy_activate", "session": self._session, "chunk": self._chunk}
        if self._wants("affinity"):
            fields.update(self._bind_thread())
        elif self.policy in _MASK_POLICIES:
            fields.update(self._mask_thread())
        if self._wants("gc"):
            self._gc_was_enabled = gc.isenabled()
            if self._gc_was_enabled:
                gc.disable()
            self._gc_applied = True
            fields["gc_was_enabled"] = self._gc_was_enabled
        fields["gc_enabled"] = gc.isenabled()
        self._active = True
        self._write(fields)

    def _deactivate(self, reason: str) -> None:
        if not self._active:
            return
        fields: dict[str, Any] = {"event": "policy_deactivate", "reason": reason, "session": self._session}
        fields.update(self._unbind_thread())
        if self._gc_applied:
            if self._gc_was_enabled:
                gc.enable()
            fields["gc_reenabled"] = self._gc_was_enabled
            self._gc_applied = False
            self._gc_was_enabled = None
        fields["gc_enabled"] = gc.isenabled()
        self._active = False
        self._write(fields)

    # ── profile arm ───────────────────────────────────────────────────────

    def _profile_window(self) -> int:
        return _NSYS_CHUNKS if self._nsys else _TORCH_PROFILER_CHUNKS

    def _rank_zero(self) -> bool:
        """Rank 0, or a process whose rank never resolved (single worker)."""
        return self._rank <= 0

    def _profile_begin_chunk(self) -> None:
        """Open this chunk's slice of the profile window, if it is in it."""
        if self._profile_done or not self._measured_session():
            return
        if self._session_ordinal != self._warmup_sessions + 1:
            return  # first measured session only
        if self._chunk <= self._warmup_chunks:
            return
        if self._profile_chunks >= self._profile_window():
            self._profile_end(reason="window_complete")
            return
        self._profile_chunks += 1
        first = self._profile_chunks == 1
        if self._nsys:
            # Every rank emits the range, so no rank's graph order differs.
            self._nvtx(f"lb_chunk_{self._chunk}")
            if first and self._rank_zero():
                self._cuda_profiler("start")
            return
        if first and self._rank_zero():
            self._torch_profiler_start()

    def _profile_end_chunk(self) -> None:
        if self._nvtx_open:
            try:
                import torch

                torch.cuda.nvtx.range_pop()
            except Exception:
                pass
            self._nvtx_open = False
        if self._profiling and self._profile_chunks >= self._profile_window():
            self._profile_end(reason="window_complete")

    def _nvtx(self, label: str) -> None:
        if self._nvtx_open:
            # Never leave an unbalanced range behind after a failed chunk.
            self._profile_end_chunk()
        try:
            import torch

            torch.cuda.nvtx.range_push(label)
            self._nvtx_open = True
        except Exception as exc:  # noqa: BLE001 - report, never raise
            self._write({"event": "profile_error", "where": "nvtx_push", "error": repr(exc)})

    def _cuda_profiler(self, action: str) -> None:
        try:
            import torch

            if action == "start":
                torch.cuda.profiler.start()
                self._profiling = True
            else:
                torch.cuda.profiler.stop()
                self._profiling = False
            self._write({"event": f"cuda_profiler_{action}", "session": self._session, "chunk": self._chunk})
        except Exception as exc:  # noqa: BLE001 - report, never raise
            self._profiling = False
            self._write({"event": "profile_error", "where": f"cuda_profiler_{action}", "error": repr(exc)})

    def _torch_profiler_start(self) -> None:
        try:
            import torch

            self._profiler = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
            )
            self._profiler.start()
            self._profiling = True
            self._write({"event": "torch_profiler_start", "session": self._session, "chunk": self._chunk})
        except Exception as exc:  # noqa: BLE001 - report, never raise
            self._profiler = None
            self._profiling = False
            self._write({"event": "profile_error", "where": "torch_profiler_start", "error": repr(exc)})

    def _torch_profiler_stop(self) -> None:
        profiler, self._profiler = self._profiler, None
        if profiler is None:
            return
        path = os.path.join(self._directory, "profile.json.gz")
        try:
            profiler.stop()
        except Exception as exc:  # noqa: BLE001 - report, never raise
            self._write({"event": "profile_error", "where": "torch_profiler_stop", "error": repr(exc)})
            return
        try:
            profiler.export_chrome_trace(path)
        except Exception:
            # Older exporters do not gzip by name; compress the plain trace.
            try:
                import gzip
                import shutil

                plain = os.path.join(self._directory, "profile.json")
                profiler.export_chrome_trace(plain)
                with open(plain, "rb") as src, gzip.open(path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                os.unlink(plain)
            except Exception as exc:  # noqa: BLE001 - report, never raise
                self._write({"event": "profile_error", "where": "export_chrome_trace", "error": repr(exc)})
                return
        self._write({"event": "torch_profiler_export", "path": path})

    def _profile_end(self, *, reason: str) -> None:
        if self._profile_done:
            return
        self._profile_done = True
        if self._nsys:
            if self._profiling and self._rank_zero():
                self._cuda_profiler("stop")
            self._profiling = False
        else:
            self._torch_profiler_stop()
            self._profiling = False
        self._write({"event": "profile_complete", "reason": reason, "chunks": self._profile_chunks})

    # ── chunk path ────────────────────────────────────────────────────────

    def before_wave(self, request_id: str) -> None:
        """Called before every step wave; only the chunk's first wave acts."""
        if request_id != self._session:
            if self._session is not None:
                self._deactivate("session_change")
                self._profile_end_chunk()
            self._session = request_id
            self._session_ordinal += 1
            self._chunk = 0
            self._in_chunk = False
            self._hook_gc()
            self._write({"event": "session_begin", "session": request_id, "ordinal": self._session_ordinal})
        if self._in_chunk:
            return  # a later wave of the chunk already open
        self._in_chunk = True
        self._chunk += 1
        if self.policy == "profile":
            self._profile_begin_chunk()
            return
        if not self._active and self._measured_session():
            # From chunk 1 of every measured session: the whole warmup *session*
            # ran unrestricted, so the worker pools were built and first touched
            # with the full cpuset and with automatic GC on, and every chunk the
            # analysis reads -- including the per-session ramp before chunk 9 --
            # ran under the same policy. Activating mid-session instead would
            # put the arm's change and the session's own warmup transient in the
            # same chunk.
            self._activate()

    def after_chunk(self, request_id: str, finished: bool) -> None:
        """Called after the chunk's existing barrier and trace flush."""
        if self.policy == "profile":
            self._profile_end_chunk()
        self._in_chunk = False
        self._write(self._chunk_record(finished))
        if finished:
            self._deactivate("session_finished")
            if self.policy == "profile" and self._measured_session():
                # Only a measured session may close the window. The warmup
                # session finishes before the profile arm ever opens it, and
                # letting that end mark the window done would leave the arm with
                # an empty trace and no error to explain it.
                self._profile_end(reason="session_finished")
            self._session = None

    def _chunk_record(self, finished: bool) -> dict[str, Any]:
        switches = _thread_switches()
        schedstat = _schedstat()
        record: dict[str, Any] = {
            "event": "chunk",
            "session": self._session,
            "session_ordinal": self._session_ordinal,
            "chunk": self._chunk,
            # Steady state for the analysis: a measured session past its ramp.
            # A chunk can have ``policy_active`` true and ``measured`` false --
            # that is the measured session's own first eight chunks.
            "measured": self._measured_session() and self._chunk > self._warmup_chunks,
            "policy_active": self._active,
            "finished": finished,
            "gc_enabled": gc.isenabled(),
            "rss_bytes": _rss_bytes(),
            "cpu": _current_cpu(),
            "thread_affinity": _affinity_or_none(),
        }
        record["numa_node"] = None if record["cpu"] is None else _numa_node(record["cpu"])
        if switches is not None:
            record["switches"] = switches
            if self._last_switches is not None:
                record["switches_delta"] = {
                    key: switches[key] - self._last_switches.get(key, 0) for key in switches
                }
            self._last_switches = switches
        if schedstat is not None:
            record["schedstat"] = schedstat
            if self._last_schedstat is not None:
                record["schedstat_delta"] = {
                    key: schedstat[key] - self._last_schedstat.get(key, 0) for key in schedstat
                }
            self._last_schedstat = schedstat
        events, dropped = self._drain_gc()
        if events:
            record["gc_pauses"] = events
            record["gc_pause_ms"] = sum(event["duration_ms"] or 0.0 for event in events)
        if dropped:
            record["gc_pauses_dropped"] = dropped
        return record


def _env_int(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value >= 0 else default


_INSTANCE: _Policy | None = None
_INITIALIZED = False
_INIT_LOCK = threading.Lock()


def _build() -> _Policy | None:
    if os.environ.get(_ENV_FLAG) != "1":
        return None
    policy = (os.environ.get(_ENV_POLICY) or "").strip().lower()
    if policy not in _POLICIES:
        return None
    directory = os.environ.get(_ENV_DIR) or ""
    # Absolute only: workers and the server do not share a working directory.
    if not os.path.isabs(directory):
        return None
    try:
        os.makedirs(directory, exist_ok=True)
    except OSError:
        return None
    return _Policy(directory, policy)


def _policy() -> _Policy | None:
    global _INSTANCE, _INITIALIZED
    if _INITIALIZED:
        return _INSTANCE
    with _INIT_LOCK:
        if not _INITIALIZED:
            try:
                _INSTANCE = _build()
            except Exception:
                _INSTANCE = None
            _INITIALIZED = True
    return _INSTANCE


def _tracked(request_id: Any) -> bool:
    """Whether this request id is one of the harness' streaming sessions.

    The stepwise path also carries the runner's own rollout warmup session
    (``__ardiffusion_warmup__``) and any other request that reaches the same
    hook. Those must not consume a session ordinal: if they did, the harness'
    warmup stream would look like session 2 and the arm would apply its policy
    one session early. Only ids the streaming entrypoint mints -- the
    ``video_stream-<uuid>`` form from ``serving_video_output_stream`` -- count.
    """
    return isinstance(request_id, str) and request_id.startswith(_SESSION_PREFIX)


def enabled() -> bool:
    """Whether an arm policy is active in this process."""
    return _policy() is not None


def before_wave(request_id: str) -> None:
    """Hook the start of a step wave. Inert, and never raising, by default."""
    instance = _policy()
    if instance is None or not _tracked(request_id):
        return
    try:
        instance.before_wave(request_id)
    except Exception:
        pass


def after_chunk(request_id: str, finished: bool) -> None:
    """Hook the end of an emitted chunk, after its barrier and trace flush."""
    instance = _policy()
    if instance is None or not _tracked(request_id):
        return
    try:
        instance.after_chunk(request_id, finished)
    except Exception:
        pass
