#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Temporary uploader for the LingBot USP4 CPU-affinity / GC diagnostic branch (not for main).

Uploads exactly the normal CI image build step plus one H100_4 job: the standard
nightly ``lingbot-cuda-nightly-performance-4gpu-fast`` step, with its pytest call
replaced by ``lb_ab.py`` (nine fresh subprocesses: eight timed ``LB_POLICY`` arms
plus a trailing profile arm) and a 100 minute timeout. Each arm is itself bounded
to ~9 minutes by the harness, so nine arms stay inside that step timeout and a
single hung arm cannot consume the job.

The step retry is pinned to lost/stopped agents only, so a diagnostic assertion
failure never silently repeats the whole ~90 minute experiment on fresh GPUs.

The step is reused, not re-declared: this patches ``test-nightly.yml`` in the
ephemeral CPU checkout before rendering, then renders through the shipped
``upload_pipeline._render_comment_job`` so agents, plugins, retry, image
dependency and runtime setup commands stay identical to the nightly job.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
COMMON_SCRIPTS = ROOT / ".buildkite" / "common" / "scripts"
if str(COMMON_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(COMMON_SCRIPTS))


from upload_pipeline import (  # noqa: E402
    _render_comment_job,
    yaml,
    _upload_to_buildkite,
)

BOOTSTRAP_PATH = ROOT / ".buildkite" / "cuda" / "bootstrap-upload-steps.yml"
NIGHTLY_PATH = ROOT / ".buildkite" / "cuda" / "test-nightly.yml"
JOB_KEY = "lingbot-cuda-nightly-performance-4gpu-fast"
SELECTOR = f"nightly/{JOB_KEY}"
TIMEOUT_MINUTES = 100
DIAGNOSTIC_COMMANDS = [
    "bash .buildkite/cuda/scripts/install_lingbot_sage.sh",
    "export BENCHMARK_DIR=tests/dfx/perf/results",
    "python3 .buildkite/cuda/scripts/lb_ab.py",
]
ARTIFACT_PATHS = [
    "tests/dfx/perf/results/*.json",
    "tests/dfx/perf/results/trace_*/*.jsonl",
    "tests/dfx/perf/results/trace_*/*.json",
    "tests/dfx/perf/results/trace_*/*.json.gz",
    "tests/dfx/perf/results/trace_*/*.nsys-rep",
    # Older nsys builds emit .qdrep instead of .nsys-rep; the profile arm requires
    # a non-empty capture, so both extensions must be uploaded.
    "tests/dfx/perf/results/trace_*/*.qdrep",
]
# Replaces the hardware preset retry: keep the manual button, retry only when the
# agent itself is lost or stopped. Exit 1 (diagnostic assertion) is never retried.
RETRY = {
    "manual": {"permit_on_passed": True},
    "automatic": [
        {"exit_status": -1, "limit": 1},
        {"exit_status": 128, "limit": 1},
        {"signal_reason": "agent_stop", "limit": 1},
        {"signal_reason": "agent_refused", "limit": 1},
    ],
}


def _find_job(doc: dict[str, Any]) -> dict[str, Any]:
    for entry in doc.get("steps") or []:
        if not isinstance(entry, dict):
            continue
        for step in entry.get("steps") or []:
            if isinstance(step, dict) and step.get("key") == JOB_KEY:
                return step
    raise SystemExit(f"lb_upload: {NIGHTLY_PATH.name} has no step {JOB_KEY!r}")


def _patch_nightly_pipeline() -> None:
    """Rewrite the ephemeral checkout's nightly YAML so the job runs the harness."""
    doc = yaml.safe_load(NIGHTLY_PATH.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise SystemExit(f"lb_upload: invalid pipeline YAML {NIGHTLY_PATH}")
    job = _find_job(doc)
    commands = job.get("commands")
    if not isinstance(commands, list) or not any(
        isinstance(item, str) and "install_lingbot_sage.sh" in item for item in commands
    ):
        raise SystemExit(f"lb_upload: step {JOB_KEY!r} no longer installs LingBot SageAttention")
    job["commands"] = list(DIAGNOSTIC_COMMANDS)
    job["timeout_in_minutes"] = TIMEOUT_MINUTES
    job["artifact_paths"] = list(ARTIFACT_PATHS)
    job["retry"] = {"manual": dict(RETRY["manual"]), "automatic": [dict(rule) for rule in RETRY["automatic"]]}
    NIGHTLY_PATH.write_text(yaml.safe_dump(doc, sort_keys=False, width=4096), encoding="utf-8")
    print(f"lb_upload: patched {NIGHTLY_PATH.name} step {JOB_KEY!r} in the ephemeral checkout", file=sys.stderr)


def main() -> int:
    _patch_nightly_pipeline()
    rendered = _render_comment_job(SELECTOR, BOOTSTRAP_PATH)
    sys.stderr.write(rendered)
    _upload_to_buildkite(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
