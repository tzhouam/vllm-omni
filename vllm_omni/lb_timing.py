# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Temporary per-stage timing probe for the LingBot streaming investigation.

TEMPORARY DIAGNOSTIC. This module exists to answer one question -- where a
LingBot streaming chunk spends its time, per rank -- and is expected to be
removed with the investigation. It is inert unless both of these hold:

* ``OMNI_EXP_11842=1``
* ``LB_TRACE_DIR`` names an absolute directory (one per measured arm)

When inert, every entry point is a no-op that allocates nothing and imports no
device runtime, so instrumented call sites cost a dict lookup on the normal
path.

What it records, per stage occurrence: the session id, chunk index, process id,
distributed rank, absolute monotonic start/end in nanoseconds, the CPU span in
milliseconds, and -- for device stages -- the elapsed time between a pair of
CUDA events bracketing the stage.

Two properties the measurement depends on:

* **No added barriers.** CUDA event elapsed times are never read at the point
  the stage ends; the record is parked, and :func:`flush` reads it later, from
  a place in the runner that already synchronizes for that chunk. A parked
  record whose end event is not yet complete is written with ``cuda_ms: null``
  rather than waited on.
* **Reusable events.** Event pairs are taken from a free list and returned to
  it by :func:`flush`, so a long rollout does not allocate one pair per stage.
  Re-recording a pair whose elapsed time was never read is safe, so the cap is
  enforced by dropping device timing, never by blocking.

Output is one small JSONL file per process inside ``LB_TRACE_DIR``, named
``lb_<role>_<pid>.jsonl``. Records carry ids, indices and timings only -- never
prompts, images, latents or any other payload. The first line of each file
pairs ``time.monotonic_ns()`` with ``time.time_ns()`` so traces from the server
process and the worker ranks can be placed on one timeline.
"""

from __future__ import annotations

import atexit
import json
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

_ENV_FLAG = "OMNI_EXP_11842"
_ENV_DIR = "LB_TRACE_DIR"
_ENV_ROLE = "LB_TRACE_ROLE"

# A stalled flush must not grow without bound. Seven stages per chunk means a
# cap this size covers hundreds of chunks of parked records.
_MAX_PENDING = 8192
# Event pairs are recycled, so this bounds concurrently-parked device stages,
# not the rollout length.
_MAX_EVENT_PAIRS = 512


class _Tracer:
    """One process's trace file, pending records and recycled event pairs."""

    def __init__(self, directory: str, role: str) -> None:
        self._directory = directory
        self._role = role
        self._lock = threading.Lock()
        self._file: Any = None
        self._pending: list[tuple[dict[str, Any], Any]] = []
        self._free_events: list[tuple[Any, Any]] = []
        self._event_pairs = 0
        self._dropped = 0
        self._seq = 0
        self._rank: int | None = None

    # ── identity ──────────────────────────────────────────────────────────

    def set_role(self, role: str) -> None:
        with self._lock:
            if self._file is None:
                self._role = role

    def _resolve_rank(self) -> int:
        """This process's rank. Resolved from torch only once it is known.

        A worker calls into the probe before and after ``init_process_group``,
        so the environment fallback keeps early records attributable and the
        cached value is only taken once the process group can answer.
        """
        if self._rank is not None:
            return self._rank
        try:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                self._rank = int(dist.get_rank())
                return self._rank
        except Exception:
            pass
        for name in ("RANK", "LOCAL_RANK"):
            value = os.environ.get(name)
            if value is not None:
                try:
                    return int(value)
                except ValueError:
                    continue
        return -1

    # ── device events ─────────────────────────────────────────────────────

    @staticmethod
    def _cuda_live() -> bool:
        """Whether CUDA event timing can be recorded right now.

        Not cached: the server process never initializes CUDA, and a worker
        initializes it after this module is first touched.
        """
        try:
            import torch

            return bool(torch.cuda.is_available() and torch.cuda.is_initialized())
        except Exception:
            return False

    def _acquire_events(self) -> tuple[Any, Any] | None:
        if self._free_events:
            return self._free_events.pop()
        if self._event_pairs >= _MAX_EVENT_PAIRS:
            return None
        try:
            import torch

            pair = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        except Exception:
            return None
        self._event_pairs += 1
        return pair

    def begin_events(self) -> tuple[Any, Any] | None:
        """Record a start event on the current stream, or return ``None``."""
        if not self._cuda_live():
            return None
        try:
            with self._lock:
                events = self._acquire_events()
            if events is None:
                return None
            events[0].record()
            return events
        except Exception:
            return None

    # ── records ───────────────────────────────────────────────────────────

    def _open(self) -> Any:
        if self._file is None:
            path = os.path.join(self._directory, f"lb_{self._role}_{os.getpid()}.jsonl")
            self._file = open(path, "a", buffering=1, encoding="utf-8")
            self._write(
                {
                    "stage": "__header__",
                    "role": self._role,
                    "pid": os.getpid(),
                    "rank": self._resolve_rank(),
                    "monotonic_ns": time.monotonic_ns(),
                    "unix_ns": time.time_ns(),
                }
            )
        return self._file

    def _write(self, record: dict[str, Any]) -> None:
        """Append one record. Caller holds the lock."""
        try:
            handle = self._open()
            handle.write(json.dumps(record, separators=(",", ":"), default=str) + "\n")
        except Exception:
            # A diagnostic must never be the reason a rollout fails.
            pass

    def _record(
        self,
        name: str,
        start_ns: int,
        end_ns: int,
        *,
        session: str | None,
        chunk: int | None,
        fields: dict[str, Any],
    ) -> dict[str, Any]:
        self._seq += 1
        record: dict[str, Any] = {
            "stage": name,
            "role": self._role,
            "pid": os.getpid(),
            "rank": self._resolve_rank(),
            "seq": self._seq,
            "session": session,
            "chunk": chunk,
            "start_ns": start_ns,
            "end_ns": end_ns,
            "cpu_ms": (end_ns - start_ns) / 1e6,
        }
        record.update(fields)
        return record

    def end(
        self,
        name: str,
        start_ns: int,
        end_ns: int,
        events: tuple[Any, Any] | None,
        *,
        session: str | None,
        chunk: int | None,
        fields: dict[str, Any],
    ) -> None:
        """Close one stage: record the end event and park or write the record."""
        if events is not None:
            try:
                events[1].record()
            except Exception:
                events = None
        with self._lock:
            record = self._record(name, start_ns, end_ns, session=session, chunk=chunk, fields=fields)
            if events is None:
                record["cuda_ms"] = None
                self._write(record)
                return
            if len(self._pending) >= _MAX_PENDING:
                # Returning an unread pair is safe: re-recording overwrites it.
                self._dropped += 1
                self._free_events.append(events)
                record["cuda_ms"] = None
                record["dropped_device_timing"] = True
                self._write(record)
                return
            self._pending.append((record, events))

    def span(
        self,
        name: str,
        start_ns: int,
        end_ns: int,
        *,
        session: str | None,
        chunk: int | None,
        fields: dict[str, Any],
    ) -> None:
        """Write one CPU-only record for an already-measured interval."""
        with self._lock:
            record = self._record(name, start_ns, end_ns, session=session, chunk=chunk, fields=fields)
            record["cuda_ms"] = None
            self._write(record)

    def flush(self) -> None:
        """Write parked records, reading device timings without waiting.

        Call this only where the caller has already synchronized the chunk the
        parked stages belong to; this function adds no barrier of its own.
        """
        with self._lock:
            pending, self._pending = self._pending, []
            for record, events in pending:
                cuda_ms: float | None = None
                try:
                    if events[1].query():
                        cuda_ms = float(events[0].elapsed_time(events[1]))
                except Exception:
                    cuda_ms = None
                self._free_events.append(events)
                record["cuda_ms"] = cuda_ms
                if cuda_ms is None:
                    record["device_timing_incomplete"] = True
                self._write(record)
            if self._dropped:
                self._write({"stage": "__dropped__", "count": self._dropped, "monotonic_ns": time.monotonic_ns()})
                self._dropped = 0
            if self._file is not None:
                try:
                    self._file.flush()
                except Exception:
                    pass


_TRACER: _Tracer | None = None
_INITIALIZED = False
_INIT_LOCK = threading.Lock()


def _build() -> _Tracer | None:
    if os.environ.get(_ENV_FLAG) != "1":
        return None
    directory = os.environ.get(_ENV_DIR) or ""
    # Absolute only: workers and the server do not share a working directory.
    if not directory or not os.path.isabs(directory):
        return None
    try:
        os.makedirs(directory, exist_ok=True)
    except OSError:
        return None
    tracer = _Tracer(directory, os.environ.get(_ENV_ROLE) or "worker")
    atexit.register(tracer.flush)
    return tracer


def _tracer() -> _Tracer | None:
    global _TRACER, _INITIALIZED
    if _INITIALIZED:
        return _TRACER
    with _INIT_LOCK:
        if not _INITIALIZED:
            _TRACER = _build()
            _INITIALIZED = True
    return _TRACER


def enabled() -> bool:
    """Whether the probe is active in this process."""
    return _tracer() is not None


def set_role(role: str) -> None:
    """Name this process in its trace file, before the first record."""
    tracer = _tracer()
    if tracer is not None:
        tracer.set_role(role)


@contextmanager
def stage(
    name: str,
    *,
    session: str | None = None,
    chunk: int | None = None,
    device: bool = True,
    **fields: Any,
) -> Iterator[None]:
    """Time one stage. ``device=False`` skips CUDA events for CPU-only work."""
    tracer = _tracer()
    if tracer is None:
        yield
        return
    events = tracer.begin_events() if device else None
    thread_start = time.thread_time_ns()
    start_ns = time.monotonic_ns()
    try:
        yield
    finally:
        end_ns = time.monotonic_ns()
        fields["thread_ms"] = (time.thread_time_ns() - thread_start) / 1e6
        try:
            tracer.end(name, start_ns, end_ns, events, session=session, chunk=chunk, fields=fields)
        except Exception:
            pass


def record_span(
    name: str,
    start_ns: int,
    end_ns: int,
    *,
    session: str | None = None,
    chunk: int | None = None,
    **fields: Any,
) -> None:
    """Record a CPU interval the caller already has both ends of."""
    tracer = _tracer()
    if tracer is None:
        return
    try:
        tracer.span(name, start_ns, end_ns, session=session, chunk=chunk, fields=fields)
    except Exception:
        pass


def now_ns() -> int:
    """The clock the records use, so callers can mark a span's start."""
    return time.monotonic_ns()


def flush() -> None:
    """Write parked records. Only call where the chunk is already synchronized."""
    tracer = _tracer()
    if tracer is None:
        return
    try:
        tracer.flush()
    except Exception:
        pass
