#!/usr/bin/env python3
"""Offline summary of one pair_client.py RUN directory (TaoMate-R1 USP2, 24 fps). CPU only, stdlib only.

Reads schedule.json, <name>.metrics.json, parity.json, condition_probe.json (when the run probed),
hash_report.json, server.log and the names of pair_rank*.json. Prints one JSON summary to stdout and,
with --csv, the per-chunk intervals of the scored sessions.

Scored: only the short_* (243 frames) and long_* (957 frames) requests of pairs.json, grouped by length
and arm. The 107-frame smoke, the prime and the check_* dump requests are verified but never timed.
Timing rules are those of V1: an interval is the client wall time between media chunk arrivals (wall_s),
steady chunks are indices 3:-1, the deadline of a 34-frame chunk is 34/24 s.

The report holds measurements and check results only: no realtime verdict, no thresholds beyond the
playback deadline, and no host paths, process or session IDs, or other rank record contents.
Exit status: 0 clean, 1 when a check found a problem, 2 for an unusable or (without --partial) incomplete run.
"""

import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

FPS = 24
CHUNKS = {243: 7, 957: 28}
PREFIX = {"short_": 243, "long_": 957}
ARM_NAMES = {"-": "V1"}
SAFE_NAME = re.compile(r"[A-Za-z0-9_-]+")
TOLERANCE_S = 1e-6  # float rounding of recomputed sums, not a performance threshold

# Substrings of once-per-process server log lines (taomate_h3/attention.py, taomate_r1/pipeline.py).
MARKERS = {
    "d2d_stream": "TaoMate-R1 condition K/V restore copies the device layers on a second stream",
    "fa3": "TaoMate-H3 streaming attention uses vLLM's bundled varlen FlashAttention-3 on ",
    "fa3_unavailable": "TaoMate-H3 streaming FA3 was requested, but",
    "pack_direct_staged": "staged-condition (media-only) forward, Ulysses 2: direct packed exchange",
    "pack_direct_full": "full-document forward, Ulysses 2: direct packed exchange",
    "pack_fallback": "fallback to the stacked all-to-all",
    "fa3_direct_output": "TaoMate-H3 staged attention output path: FA3 direct output",
    "fa3_output_copy": "TaoMate-H3 staged attention output path: copy attention output",
    "output_exchange_direct": "direct sequence-order exchange",
    "output_exchange_legacy": "legacy reverse all-to-all",
    "commit_first": "TaoMate-R1 commit-first: issued the clean commit forward before the",
    "restore_step_0": "TaoMate-R1 condition K/V restore ran a media-only forward: denoise step 0",
    "restore_step_1": "TaoMate-R1 condition K/V restore ran a media-only forward: denoise step 1",
    "restore_step_2": "TaoMate-R1 condition K/V restore ran a media-only forward: denoise step 2",
    "restore_clean_commit": "TaoMate-R1 condition K/V restore ran a media-only forward: clean commit",
    "cache_capacity_fallback": "exceeds condition K/V capacity on a worker",
}
EXPECTED_BY_LETTER = {"F": "fa3_direct_output", "X": "output_exchange_direct", "C": "commit_first", "D": "d2d_stream"}
FALLBACKS = ("fa3_unavailable", "pack_fallback", "fa3_output_copy", "output_exchange_legacy", "cache_capacity_fallback")


def load(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def close(a, b):
    return math.isclose(a, b, rel_tol=0.0, abs_tol=TOLERANCE_S)


def check_controls(ordinal, entry, metrics, uses_c, probe):
    """The pair_client.check_ranks rules again, from the rank records embedded in the metrics."""
    name, arm, bad = entry["name"], entry["arm"], []
    if {key: metrics.get(key) for key in entry} != entry or metrics.get("ordinal") != ordinal:
        bad.append("name, frames, arm, dump or ordinal differ from the schedule")
    if not re.fullmatch(r"[0-9a-f]{64}", str(metrics.get("sha256"))):
        bad.append("no clip sha256")
    ranks = metrics.get("ranks")
    if not isinstance(ranks, list) or len(ranks) != 2 or not all(isinstance(r, dict) for r in ranks):
        return bad + ["expected two rank records"]
    for rank, record in enumerate(ranks):
        pool = record.get("pool") if isinstance(record.get("pool"), dict) else {}
        got = [record.get(key) for key in ("ordinal", "name", "frames", "mode", "rank")]
        if got != [ordinal, name, entry["frames"], arm, rank]:
            bad.append(f"rank {rank}: counter, name, frames, arm or rank differ from the schedule (ran arm {got[3]!r})")
        if pool.get("overlap_d2d") is not ("D" in arm) or pool.get("constructor_overlap_d2d") is not True:
            bad.append(f"rank {rank}: pool overlap_d2d does not follow the arm")
        owns, stream = pool.get("owns_session"), pool.get("d2d_stream")
        if type(owns) is not bool or type(stream) is not bool or ("D" in arm and not (owns and stream)):
            bad.append(f"rank {rank}: owns_session or d2d_stream does not allow the arm")
        commit = record.get("commit_first")
        if commit is not ("C" in arm) and not (commit is None and not uses_c):
            bad.append(f"rank {rank}: commit_first does not follow the arm")
        dump_dir = record.get("dump_dir")
        dumped = isinstance(dump_dir, str) and Path(dump_dir).parts[-2:] == ("dumps", name)
        if not (dumped if entry["dump"] else dump_dir is None):
            bad.append(f"rank {rank}: dump directory does not follow the schedule")
        if ("condition" in record) is not (probe and entry["dump"]):
            bad.append(f"rank {rank}: condition record does not follow condition_probe.json")
    if ranks[0].get("pid") is None or ranks[0].get("pid") == ranks[1].get("pid"):
        bad.append("rank records do not come from two processes")
    return bad


def timing(entry, metrics):
    """Per-chunk intervals of one session, with the layout and sum checks. Returns (session, problems)."""
    frames, bad = entry["frames"], []
    count = CHUNKS[frames]
    rows = metrics["chunks"]
    emitted = [row["emitted_frames"] for row in rows]
    wall = [float(row["wall_s"]) for row in rows]
    if [row["chunk"] for row in rows] != list(range(count)):
        return None, [f"chunk indices are not 0..{count - 1}"]
    if emitted != [34] * (count - 1) + [39] or sum(emitted) != frames:
        return None, [f"emitted frames are not [34]*{count - 1}+[39]"]
    steady = list(range(count))[3:-1]
    # Extra start-up buffer as client_metrics defines it: arrival after chunk 0 minus content already received.
    arrived = content = buffer = 0.0
    for index in range(1, count):
        arrived += wall[index]
        content += emitted[index - 1] / FPS
        buffer = max(buffer, arrived - content)
    sums = {
        "sum of intervals != total_s": close(sum(wall), metrics["total_s"]),
        "first interval != ttff_s": close(wall[0], metrics["ttff_s"]),
        "video_s != frames/24": close(metrics["video_s"], frames / FPS),
        "steady_chunks are not 3:-1": metrics["steady_chunks"] == steady,
        "steady_chunk_s != mean of steady intervals": close(metrics["steady_chunk_s"], statistics.fmean(wall[3:-1])),
        "extra_startup_buffer_s != recomputed": close(metrics["extra_startup_buffer_s"], buffer),
    }
    bad += [message for message, ok in sums.items() if not ok]
    # Steady slowdown: play starts when the first steady chunk arrives; how far later chunks fall behind it.
    delays, arrived, content = {steady[0]: 0.0}, 0.0, 0.0
    for index in steady[1:]:
        arrived += wall[index]
        content += emitted[index - 1] / FPS
        delays[index] = arrived - content
    session = {
        "name": entry["name"],
        "frames": frames,
        "arm": entry["arm"],
        "ordinal": metrics["ordinal"],
        "wall": wall,
        "emitted": emitted,
        "steady": steady,
        "delays": delays,
        "ttff_s": float(metrics["ttff_s"]),
        "total_s": float(metrics["total_s"]),
        "buffer_s": float(metrics["extra_startup_buffer_s"]),
    }
    return session, bad


def performance(sessions, scheduled):
    samples = [(s["wall"][i], s["emitted"][i], s["name"], i) for s in sessions for i in s["steady"]]
    walls = [sample[0] for sample in samples]
    frames = sum(sample[1] for sample in samples)
    worst = max(samples)
    lateness = max(wall - emitted / FPS for wall, emitted, _, _ in samples)
    delay, delay_name, delay_chunk = max((d, s["name"], i) for s in sessions for i, d in s["delays"].items())
    return {
        "sessions": len(sessions),
        "scheduled_sessions": scheduled,
        "session_names": [s["name"] for s in sessions],
        "steady_chunk_indices": [sessions[0]["steady"][0], sessions[0]["steady"][-1]],
        "steady_samples": len(samples),
        "steady_emitted_frames": frames,
        "steady_elapsed_s": math.fsum(walls),
        "steady_fps": frames / math.fsum(walls),
        "steady_mean_interval_s": statistics.fmean(walls),
        "steady_worst_interval_s": worst[0],
        "steady_worst_interval_session": worst[2],
        "steady_worst_interval_chunk": worst[3],
        "steady_intervals_over_34_24_s": sum(wall > emitted / FPS for wall, emitted, _, _ in samples),
        # Signed: negative when every steady interval beat its deadline.
        "steady_max_lateness_ms": lateness * 1000,
        # Arrival of a steady chunk after the first steady chunk, minus the playback time received in between.
        "steady_max_cumulative_delay_ms": delay * 1000,
        "steady_max_cumulative_delay_session": delay_name,
        "steady_max_cumulative_delay_chunk": delay_chunk,
        "median_ttff_s": statistics.median(s["ttff_s"] for s in sessions),
        "median_extra_initial_buffer_s": statistics.median(s["buffer_s"] for s in sessions),
        "median_total_s": statistics.median(s["total_s"] for s in sessions),
        "per_session_steady_mean_s": [statistics.fmean(s["wall"][i] for i in s["steady"]) for s in sessions],
        "per_session_steady_max_cumulative_delay_ms": [max(s["delays"].values()) * 1000 for s in sessions],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="pair_client.py output directory")
    parser.add_argument("--pairs", type=Path, default=Path(__file__).resolve().parent / "pairs.json")
    parser.add_argument("--partial", action="store_true", help="summarize an incomplete run; no equivalence claim")
    parser.add_argument("--csv", type=Path, help="write the per-chunk intervals of the scored sessions here")
    args = parser.parse_args()
    run = args.run

    pairs = load(args.pairs)
    if not isinstance(pairs, list) or not pairs:
        sys.exit("summarize: cannot read the pairs.json schedule")
    if load(run / "schedule.json") != pairs:
        sys.exit("summarize: schedule.json in the run is missing or differs from pairs.json")
    names = [entry["name"] for entry in pairs]
    for entry in pairs:
        length = next((frames for prefix, frames in PREFIX.items() if entry["name"].startswith(prefix)), None)
        if length not in (None, entry["frames"]) or entry["dump"] and length:
            sys.exit(f"summarize: {entry['name']} is not a timed {length}-frame request")
    scored_names = [name for name in names if name.startswith(tuple(PREFIX))]
    dumps = [entry["name"] for entry in pairs if entry["dump"]]
    uses_c = any("C" in entry["arm"] for entry in pairs)
    problems = {key: [] for key in ("sessions", "controls", "timing", "parity", "sha256", "markers")}

    # -- sessions: nothing missing, nothing extra ---------------------------------
    metrics = {}
    for name in names:
        path = run / f"{name}.metrics.json"
        if path.is_file():
            data = load(path)
            if isinstance(data, dict):
                metrics[name] = data
            else:
                problems["sessions"].append(f"{name}: unreadable metrics")
    missing = [name for name in names if not (run / f"{name}.metrics.json").is_file()]
    if missing and not args.partial:
        sys.exit(
            f"summarize: incomplete run, {len(missing)} of {len(names)} sessions have no metrics "
            f"(first: {missing[0]}); pass --partial to summarize it without an equivalence claim"
        )
    if missing:
        print(
            f"WARNING: partial run, {len(missing)} of {len(names)} sessions missing; no equivalence claim",
            file=sys.stderr,
        )
        if names[: len(names) - len(missing)] != [name for name in names if name not in missing]:
            problems["sessions"].append("the sessions with metrics are not a prefix of the schedule")
    found = {path.name[: -len(".metrics.json")] for path in run.glob("*.metrics.json")} - set(names)
    extra = sorted(name if SAFE_NAME.fullmatch(name) else "<unsafe name>" for name in found)
    if extra:
        problems["sessions"].append(f"{len(extra)} metrics file(s) outside the schedule")
    rank_files = {path.name for path in run.glob("pair_rank*.json")}
    scheduled_files = {f"pair_rank{rank}_{i:03d}.json" for i in range(len(names)) for rank in (0, 1)}
    lost = sum(
        f"pair_rank{rank}_{i:03d}.json" not in rank_files
        for i, n in enumerate(names)
        if n in metrics
        for rank in (0, 1)
    )
    if lost:
        problems["sessions"].append(f"{lost} rank record file(s) missing for sessions with metrics")
    if rank_files - scheduled_files:
        problems["sessions"].append(f"{len(rank_files - scheduled_files)} rank record file(s) beyond the schedule")

    # -- arm, counter and rank controls -------------------------------------------
    probe = (run / "condition_probe.json").is_file()
    pids = [set(), set()]
    for ordinal, entry in enumerate(pairs):
        name = entry["name"]
        if name not in metrics:
            continue
        bad = check_controls(ordinal, entry, metrics[name], uses_c, probe)
        problems["controls"] += [f"{name} ({entry['arm']}): {message}" for message in bad]
        ranks = metrics[name].get("ranks")
        if isinstance(ranks, list) and len(ranks) == 2 and all(isinstance(r, dict) for r in ranks):
            for rank, record in enumerate(ranks):
                pids[rank].add(record.get("pid"))
    if any(len(seen) > 1 for seen in pids):
        problems["controls"].append("a rank changed process during the run; the arms did not share one server")

    # -- timing of the scored sessions --------------------------------------------
    sessions = []
    for entry in pairs:
        name = entry["name"]
        if name not in scored_names or name not in metrics:
            continue
        try:
            session, bad = timing(entry, metrics[name])
        except (KeyError, TypeError, ValueError, IndexError) as error:
            session, bad = None, [f"malformed metrics ({type(error).__name__})"]
        problems["timing"] += [f"{name}: {message}" for message in bad]
        if session:
            sessions.append(session)
    performance_by_group = {}
    for frames in CHUNKS:
        arms = [e["arm"] for e in pairs if e["name"] in scored_names and e["frames"] == frames]
        for arm in dict.fromkeys(arms):
            group = [s for s in sessions if s["frames"] == frames and s["arm"] == arm]
            label = ARM_NAMES.get(arm, arm)
            if group:
                performance_by_group.setdefault(str(frames), {})[label] = performance(group, arms.count(arm))
            if len(group) != arms.count(arm) and not args.partial:
                problems["timing"].append(
                    f"{frames} frames, {label}: {len(group)} of {arms.count(arm)} sessions usable"
                )

    # -- A/V parity of the dump requests ------------------------------------------
    parity = load(run / "parity.json")
    parity_report = {"present": parity is not None}
    if parity is None:
        if all(name in metrics for name in dumps):
            problems["parity"].append("parity.json is missing or unreadable although every dump request finished")
    else:
        checks = {
            "baseline is not the first dump request": parity.get("baseline") == dumps[0],
            "matched requests are not the other dump requests": parity.get("matched") == dumps[1:],
            "chunks are not chunk_000..006.pt": parity.get("chunks")
            == [f"chunk_{i:03d}.pt" for i in range(CHUNKS[243])],
            "sha256 is not the baseline clip": parity.get("sha256") == metrics.get(dumps[0], {}).get("sha256"),
        }
        problems["parity"] += [f"parity.json: {message}" for message, ok in checks.items() if not ok]
        parity_report.update(baseline=dumps[0], matched=dumps[1:], latent_chunks=CHUNKS[243], ok=all(checks.values()))
    condition_report = {"present": probe}
    if probe:
        condition = load(run / "condition_probe.json")
        rows = condition.get("rows") if isinstance(condition, dict) else None
        ok = isinstance(rows, list) and all(isinstance(row, dict) for row in rows)
        if ok:
            want = {(n, rank, key) for n in dumps for rank in (0, 1) for key in ("text_embeddings", "anchors")}
            ok = (
                condition.get("mismatches") == []
                and {(row.get("name"), row.get("rank"), row.get("tensor")) for row in rows} == want
                and len(rows) == len(want)
                and all(row.get("matches_dump") is True and row.get("matches_baseline_probe") is True for row in rows)
            )
        condition_report.update(comparisons=len(rows) if isinstance(rows, list) else 0, ok=ok)
        if not ok:
            problems["parity"].append(
                "condition_probe.json: mismatch, or not one row per dump request, rank and tensor"
            )

    # -- clip SHA-256 agreement per length: scored sessions and dump requests ------
    sha = {name: data.get("sha256") for name, data in metrics.items()}
    arm_of = {entry["name"]: ARM_NAMES.get(entry["arm"], entry["arm"]) for entry in pairs}
    sha_report = {}
    for frames in CHUNKS:
        members = [
            e["name"]
            for e in pairs
            if e["frames"] == frames and e["name"] in sha and (e["dump"] or e["name"] in scored_names)
        ]
        if not members:
            continue
        conflicts = [{"name": n, "arm": arm_of[n], "sha256": sha[n]} for n in members if sha[n] != sha[members[0]]]
        sha_report[str(frames)] = {
            "sessions": len(members),
            "distinct": len({sha[n] for n in members}),
            "reference": members[0],
            "sha256": sha[members[0]],
            "conflicts": conflicts,
        }
        problems["sha256"] += [
            f"{c['name']} ({c['arm']}, {frames} frames) differs from {members[0]}" for c in conflicts
        ]
    report = load(run / "hash_report.json")
    hash_mismatches = None
    if not isinstance(report, dict) or not isinstance(report.get("compared"), list):
        problems["sha256"].append("hash_report.json is missing or unreadable")
    else:
        hash_mismatches = report.get("mismatches")
        first_long = next((e["name"] for e in pairs if e["frames"] == 957), None)
        # As pair_client.hash_report: every finished clip (the prime too) against its finished reference.
        references = {frames: name for frames, name in ((243, dumps[0]), (957, first_long)) if name in sha}
        want = [e["name"] for e in pairs if e["name"] in sha and references.get(e["frames"]) not in (None, e["name"])]
        rows = [row for row in report["compared"] if isinstance(row, dict)]
        consistent = (
            report.get("baseline_243") == dumps[0]
            and report.get("first_957") == first_long
            and sorted(str(row.get("name")) for row in rows) == sorted(want)
            and all(
                row.get("sha256") == sha.get(row.get("name"))
                and row.get("reference_sha256") == sha.get(row.get("reference"))
                and row.get("matches") is (row.get("sha256") == row.get("reference_sha256"))
                for row in rows
            )
            and hash_mismatches == [row.get("name") for row in rows if not row.get("matches")]
        )
        if not consistent:
            problems["sha256"].append("hash_report.json does not agree with the per-session metrics")
        elif hash_mismatches:
            problems["sha256"].append("clip mismatch in hash_report.json (includes prime)")

    # -- source markers in the server log ------------------------------------------
    observed = None
    try:
        text = (run / "server.log").read_text(errors="replace")
    except OSError:
        problems["markers"].append("server.log is missing or unreadable")
    else:
        observed = {key: marker in text for key, marker in MARKERS.items()}
        letters = {letter for e in pairs if e["name"] in metrics for letter in e["arm"] if letter in EXPECTED_BY_LETTER}
        expected = ["fa3"] + [EXPECTED_BY_LETTER[letter] for letter in sorted(letters)]
        if not missing:
            expected.extend(["pack_direct_full", "pack_direct_staged"])
            expected.extend(key for key in MARKERS if key.startswith("restore_"))
        problems["markers"] += [f"expected marker not in the log: {key}" for key in expected if not observed[key]]
        problems["markers"] += [f"fallback marker in the log: {key}" for key in FALLBACKS if observed[key]]

    clean = not any(problems.values())
    summary = {
        "workload": {"fps": FPS, "chunk_frames": {str(f): f"[34]*{n - 1}+[39]" for f, n in CHUNKS.items()}},
        "rules": {
            "scored": "short_* and long_* requests of pairs.json; smoke, prime and check_* never count",
            "interval": "client wall time between media chunk arrivals",
            "steady": "chunk indices 3:-1 of each session",
            "deadline_s": 34 / FPS,
            "steady_fps": "sum of steady emitted frames / sum of steady intervals, over the group",
        },
        "partial": bool(missing),
        "sessions": {
            "scheduled": len(names),
            "with_metrics": len(metrics),
            "missing": missing,
            "extra": extra,
            "scored_scheduled": len(scored_names),
            "scored_usable": len(sessions),
        },
        "controls_ok": not problems["sessions"] and not problems["controls"],
        "parity": parity_report,
        "condition_probe": condition_report,
        "sha256": sha_report,
        "hash_report_mismatches": hash_mismatches,
        "log_markers": observed,
        "performance": performance_by_group,
        "problems": problems,
        "checks_passed": clean,
        "comparison_scope": "243-frame dump tensors and conditions; 243/957-frame MP4 bytes within each length in this process",
        # A complete run only: schedule, controls, parity, hashes and markers all verified. Timing sums aside.
        "bitwise_equivalence_verified": None
        if missing
        else not any(found for key, found in problems.items() if key != "timing"),
    }
    json.dump(summary, sys.stdout, indent=2)
    print()

    if args.csv:
        with args.csv.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "name",
                    "frames",
                    "arm",
                    "ordinal",
                    "chunk",
                    "emitted_frames",
                    "wall_s",
                    "steady",
                    "late_ms",
                    "cumulative_steady_delay_ms",
                ]
            )
            for s in sessions:
                for index, (wall, emitted) in enumerate(zip(s["wall"], s["emitted"])):
                    delay = s["delays"].get(index)
                    writer.writerow(
                        [
                            s["name"],
                            s["frames"],
                            ARM_NAMES.get(s["arm"], s["arm"]),
                            s["ordinal"],
                            index,
                            emitted,
                            repr(wall),
                            int(index in s["steady"]),
                            repr((wall - emitted / FPS) * 1000),
                            "" if delay is None else repr(delay * 1000),
                        ]
                    )
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main())
