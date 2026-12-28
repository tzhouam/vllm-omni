"""Paired same-process TaoMate-R1 USP2 WebSocket benchmark: one server, the arm chosen per request.

TAO_PAIRS names a JSON array of {name, frames, arm, dump}, one entry per request in order. ``arm`` is "-"
or a sorted subset of C (commit first), D (condition K/V overlap_d2d), F (direct FA3 output), X (direct
output exchange), so C comes before D/F/X.
Required order: a 107-frame smoke, a 243-frame prime, then two or more 243-frame dump requests (the first
with arm "-" is the baseline), then everything else (primed, ABBA controls, 957 long) without dumps.
Every arm of a request after the dumps (the timed ones) must also be the arm of a dump request.
After the last dump request the clips and every dumped latent must match the baseline bit for bit, or the
run stops before any timed request. After that gate a clip hash difference never stops the run: every
243-frame clip is compared with the baseline and every 957-frame clip with the first 957-frame request,
and differences are logged and written to hash_report.json and the per-request metrics.
Options are those of profile_taomate_r1.py; pass all three new options
and the V1 settings in --model-config. pair_hook.py applies the schedule inside the workers.

Optional TAO_PROBE_CONDITION=1: on the dump requests both ranks hash the session's text_embeddings and
anchors right after prepare_encode; the client compares them with the dumped chunk 0, writes
condition_probe.json and stops before any timed request when they differ.
"""

import asyncio
import hashlib
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

import yaml

import profile_taomate_r1 as p

HERE = Path(__file__).resolve().parent


def load_schedule(path):
    schedule = json.loads(Path(path).read_text())
    if not isinstance(schedule, list) or len(schedule) < 4:
        raise SystemExit("TAO_PAIRS must hold a JSON array: smoke, prime, two or more dumps, then the rest")
    for entry in schedule:
        if not isinstance(entry, dict) or set(entry) != {"name", "frames", "arm", "dump"}:
            raise SystemExit(f"each entry needs exactly name, frames, arm, dump: {entry!r}")
        name, frames, arm, dump = entry["name"], entry["frames"], entry["arm"], entry["dump"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise SystemExit(f"bad name {name!r}")
        if type(frames) is not int or frames not in (107, 243, 957) or type(dump) is not bool:
            raise SystemExit(f"{name}: frames must be 107, 243 or 957 and dump a boolean")
        if not isinstance(arm, str) or not (arm == "-" or (arm and arm == "".join(sorted(set(arm) & set("CDFX"))))):
            raise SystemExit(f"{name}: arm must be '-' or a sorted subset of CDFX, got {arm!r}")
    if len({entry["name"] for entry in schedule}) != len(schedule):
        raise SystemExit("names must be unique")
    dumps = [i for i, entry in enumerate(schedule) if entry["dump"]]
    if [entry["frames"] for entry in schedule[:2]] != [107, 243] or dumps != list(range(2, 2 + len(dumps))):
        raise SystemExit("order must be: 107 smoke, 243 prime, the dump requests, then requests without dumps")
    if len(dumps) < 2 or schedule[2]["arm"] != "-" or any(schedule[i]["frames"] != 243 for i in dumps):
        raise SystemExit("need two or more 243-frame dump requests, the first with arm '-' as the baseline")
    controls = {schedule[i]["arm"] for i in dumps}
    timed = schedule[2 + len(dumps) :]
    uncovered = [f"{entry['name']} ({entry['arm']})" for entry in timed if entry["arm"] not in controls]
    if uncovered:
        raise SystemExit(f"timed requests without a 243-frame dump parity control of the same arm: {uncovered}")
    return schedule


def probe_condition():
    value = os.environ.get("TAO_PROBE_CONDITION", "0")
    if value not in ("0", "1"):
        raise SystemExit(f"TAO_PROBE_CONDITION must be 0 or 1, got {value!r}")
    return value == "1"


def check_clip(clip, frames):
    """The V1 run_ws checks: stream layout, frame count and a full software decode."""
    streams = json.loads(
        subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", clip])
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
    decode = ["ffmpeg", "-v", "error", "-xerror", "-threads", "2", "-hwaccel", "none", "-i", clip]
    subprocess.run(decode + ["-map", "0:v", "-map", "0:a", "-f", "null", "-"], check=True)


def check_ranks(out, ordinal, entry, uses_c, probe):
    """Both ranks must report what the schedule asked for, from two different processes."""
    records = [json.loads((out / f"pair_rank{rank}_{ordinal:03d}.json").read_text()) for rank in (0, 1)]
    dump_dir = str(out / "dumps" / entry["name"]) if entry["dump"] else None
    arm = entry["arm"]
    for rank, record in enumerate(records):
        got = [record[key] for key in ("ordinal", "name", "frames", "mode", "rank", "dump_dir")]
        want = [ordinal, entry["name"], entry["frames"], arm, rank, dump_dir]
        pool = record["pool"]
        if got != want or pool.get("overlap_d2d") is not ("D" in arm) or not pool["constructor_overlap_d2d"]:
            raise RuntimeError(f"rank {rank} ran {got} with pool {pool}, schedule wants {want}")
        owns, stream, commit = pool.get("owns_session"), pool.get("d2d_stream"), record.get("commit_first")
        if type(owns) is not bool or type(stream) is not bool or ("D" in arm and not (owns and stream)):
            raise RuntimeError(f"rank {rank} {entry['name']} ({arm}): owns_session={owns!r}, d2d_stream={stream!r}")
        # Null: a pipeline without _r1_commit_first, accepted only when no request asks for C.
        if commit is not ("C" in arm) and not (commit is None and not uses_c):
            raise RuntimeError(f"rank {rank} {entry['name']} ({arm}): commit_first={commit!r}")
        if ("condition" in record) is not (probe and entry["dump"]):
            raise RuntimeError(f"rank {rank} {entry['name']}: condition record does not follow TAO_PROBE_CONDITION")
    if records[0]["pid"] == records[1]["pid"]:
        raise RuntimeError("both rank records come from one process")
    return records


def same(a, b):
    import torch

    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and (a.dtype, a.shape) == (b.dtype, b.shape) and (
            a.contiguous().numpy().tobytes() == b.contiguous().numpy().tobytes()
        )
    return type(a) is type(b) and a == b


def compare_dumps(out, entries, hashes):
    """Each dump request against the first: clip bytes, then every dumped value, one chunk at a time."""
    import torch

    names = [f"chunk_{chunk['index']:03d}.pt" for chunk in p.chunk_plan(243)[1]]

    def files(name):
        found = sorted((out / "dumps" / name).rglob("chunk_*.pt"))
        if [path.name for path in found] != names or len({path.parent for path in found}) != 1:
            shown = [str(path.relative_to(out)) for path in found]
            raise RuntimeError(f"{name}: expected {names} in one session directory, found {shown}")
        return found

    def load(path, index):
        data = torch.load(path, weights_only=True, map_location="cpu")
        tensors = ["video_rows", "audio_rows"] + (["anchors", "text_embeddings"] if index == 0 else [])
        if data["chunk_index"] != index or not all(isinstance(data[key], torch.Tensor) for key in tensors):
            raise RuntimeError(f"{path.relative_to(out)}: wrong chunk index or missing {tensors}")
        return data

    base = entries[0]["name"]
    base_files = files(base)
    for entry in entries[1:]:
        name = entry["name"]
        if hashes[name] != hashes[base]:
            raise RuntimeError(f"clip mismatch: {name} ({entry['arm']}) {hashes[name]} != {base} {hashes[base]}")
        for index, (left, right) in enumerate(zip(base_files, files(name))):
            a, b = load(left, index), load(right, index)
            differ = sorted(key for key in a.keys() | b.keys() if key not in a or key not in b or not same(a[key], b[key]))
            if differ:
                raise RuntimeError(f"latent mismatch: {name} ({entry['arm']}) {right.name} differs from {base} in {differ}")
    result = {"baseline": base, "sha256": hashes[base], "matched": [e["name"] for e in entries[1:]], "chunks": names}
    (out / "parity.json").write_text(json.dumps(result, indent=2))
    p.log(f"parity: {result['matched']} match {base} in clip bytes and {len(names)} latent chunks")


def compare_condition(out, results):
    """TAO_PROBE_CONDITION: each rank's hashes from right after prepare_encode against rank 0's dumped chunk 0.

    Writes condition_probe.json and returns the mismatches; the caller raises after the dump comparison.
    """
    import torch

    rows = []
    for result in results:
        name = result["name"]
        found = sorted((out / "dumps" / name).rglob("chunk_000.pt"))
        if len(found) != 1:
            raise RuntimeError(f"{name}: expected one dumped chunk_000.pt, found {len(found)}")
        data = torch.load(found[0], weights_only=True, map_location="cpu")
        for key in ("text_embeddings", "anchors"):
            if not isinstance(data.get(key), torch.Tensor):
                raise RuntimeError(f"{name}: dumped chunk 0 has no {key}")
            value = data[key].detach().float().cpu().contiguous()
            dumped = {"sha256": hashlib.sha256(value.numpy().tobytes()).hexdigest(), "shape": list(value.shape)}
            for record in result["ranks"]:
                probed = record["condition"][key]
                rows.append(
                    {
                        "name": name,
                        "arm": result["arm"],
                        "rank": record["rank"],
                        "tensor": key,
                        "probed": probed,
                        "dumped": dumped,
                        "matches_dump": {k: probed.get(k) for k in dumped} == dumped,
                    }
                )
    # Across requests: the same rank and tensor against the baseline (first) dump request.
    base = results[0]["name"]
    first = {(row["rank"], row["tensor"]): row["probed"]["sha256"] for row in rows if row["name"] == base}
    for row in rows:
        row["matches_baseline_probe"] = row["probed"]["sha256"] == first[row["rank"], row["tensor"]]
    bad = [
        f"{row['name']} ({row['arm']}) rank {row['rank']} {row['tensor']}"
        + ("" if row["matches_dump"] else " != dumped chunk 0")
        + ("" if row["matches_baseline_probe"] else " != baseline probe")
        for row in rows
        if not (row["matches_dump"] and row["matches_baseline_probe"])
    ]
    (out / "condition_probe.json").write_text(json.dumps({"mismatches": bad, "rows": rows}, indent=2))
    p.log(f"condition probe: {len(rows)} comparisons, mismatches: {bad or 'none'}")
    return bad


def hash_report(out, summary, baseline, first_long):
    """Clip hashes after the fact: 243-frame clips against the baseline, 957-frame clips against the first one."""
    hashes = {result["name"]: result["sha256"] for result in summary}
    rows = []
    for result in summary:
        reference = {243: baseline, 957: first_long}.get(result["frames"])
        if reference in hashes and reference != result["name"]:
            row = {key: result[key] for key in ("ordinal", "name", "frames", "arm", "dump", "sha256")}
            row.update(reference=reference, reference_sha256=hashes[reference])
            row["matches"] = result["sha256"] == hashes[reference]
            rows.append(row)
    mismatches = [row["name"] for row in rows if not row["matches"]]
    report = {"baseline_243": baseline, "first_957": first_long, "mismatches": mismatches, "compared": rows}
    (out / "hash_report.json").write_text(json.dumps(report, indent=2))
    return {row["name"]: row for row in rows if not row["matches"]}


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    args = p.parse_args()
    if args.analyze or "--deploy-config" not in sys.argv or args.size != "480x864" or "TAO_PAIRS" not in os.environ:
        raise SystemExit("Specify TAO_PAIRS and --deploy-config for USP2 at 480x864")
    stage = yaml.safe_load(args.deploy_config.read_text())["stages"][0]
    if stage["parallel_config"]["ulysses_degree"] != 2 or stage["devices"] != "0,1":
        raise SystemExit("Expected USP2 on two reserved devices")
    schedule = load_schedule(os.environ["TAO_PAIRS"])
    probe = probe_condition()
    uses_c = any("C" in entry["arm"] for entry in schedule)
    text = json.dumps(schedule)
    if args.dry_run:
        print(f"condition probe: {'on' if probe else 'off'}; arm C (commit first) used: {uses_c}")
        print(" ".join(p.server_command(args)), f"\nschedule ({len(schedule)} requests):")
        print("\n".join(json.dumps(entry) for entry in schedule))
        return
    assert len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) == 2
    sys.path.insert(0, str(args.repo))
    assert Path(importlib.util.find_spec("vllm_omni").origin).resolve().parent == args.repo / "vllm_omni"
    out = args.out.resolve()
    out.mkdir(parents=True)
    (out / "schedule.json").write_text(text)
    hook_dir = out / "pyhook"
    hook_dir.mkdir()
    # Only this directory and the candidate repo join PYTHONPATH.
    (hook_dir / "sitecustomize.py").write_text(
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('taomate_pair_hook', {str(HERE / 'pair_hook.py')!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "sys.modules[spec.name] = module\n"
        "spec.loader.exec_module(module)\n"
        "module.install()\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(hook_dir), str(args.repo)]))
    env.update(TAO_PAIR_DIR=str(out), TAO_PAIR_SCHEDULE=text, no_proxy="127.0.0.1,localhost")
    env["TAO_PROBE_CONDITION"] = "1" if probe else "0"
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = env["NO_PROXY"] = env["no_proxy"]
    refs = p.reference_images(out)
    dumps = [entry for entry in schedule if entry["dump"]]
    hashes, summary = {}, []
    first_long = next((entry["name"] for entry in schedule if entry["frames"] == 957), None)
    differing = {}
    p.log(f"{out.name}: {len(schedule)} requests, arm C used: {uses_c}, condition probe: {'on' if probe else 'off'}")
    with (out / "server.log").open("w") as log:
        process = subprocess.Popen(
            p.server_command(args), cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    try:
        p.wait_healthy(args, process, out)
        for ordinal, entry in enumerate(schedule):
            name, frames = entry["name"], entry["frames"]
            clip = out / f"{name}.mp4"
            args.num_frames = frames
            data = asyncio.run(p.run_session(args, p.session_payload(args, refs), clip))
            (out / f"{name}.json").write_text(json.dumps(data, indent=2))
            result = p.client_metrics(data, p.chunk_plan(frames)[1])
            media = [row for row in data["chunks"] if row["kind"] == "media"]
            assert [row["model"]["clean_commit"] for row in media] == [True] * (len(media) - 1) + [False]
            check_clip(clip, frames)
            hashes[name] = hashlib.sha256(clip.read_bytes()).hexdigest()
            ranks = check_ranks(out, ordinal, entry, uses_c, probe)
            result.update(entry, ordinal=ordinal, sha256=hashes[name], ranks=ranks)
            if frames == 243 and dumps[0]["name"] in hashes:
                result["sha256_matches_baseline"] = hashes[name] == hashes[dumps[0]["name"]]
            if frames == 957:
                result["sha256_matches_first_957"] = hashes[name] == hashes[first_long]
            (out / f"{name}.metrics.json").write_text(json.dumps(result, indent=2))
            summary.append(result)
            p.log(
                f"{out.name}/{name} arm={entry['arm']} frames={frames} ttff={result['ttff_s']:.3f}s "
                f"total={result['total_s']:.3f}s steady={result['steady_chunk_s']:.3f}s sha256={hashes[name]} "
                f"commit_first={ranks[0]['commit_first']} owns_session={ranks[0]['pool']['owns_session']} "
                f"d2d_stream={ranks[0]['pool']['d2d_stream']}"
            )
            # Reported, never fatal here: only the dump gate below stops the run on a clip difference.
            known, differing = differing, hash_report(out, summary, dumps[0]["name"], first_long)
            for other, row in differing.items():
                if other not in known:
                    p.log(
                        f"HASH MISMATCH: {other} ({row['arm']}, {row['frames']} frames) {row['sha256']} != "
                        f"{row['reference']} {row['reference_sha256']}"
                    )
            if entry is dumps[-1]:
                results = [row for row in summary if row["dump"]]
                condition = compare_condition(out, results) if probe else []
                compare_dumps(out, dumps, hashes)
                if condition:
                    raise RuntimeError(f"condition probe mismatch before any timed request: {condition}")
        if len(list(out.glob("pair_rank*.json"))) != 2 * len(schedule):
            raise RuntimeError("workers recorded requests the schedule does not have")
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        if differing:
            p.log(f"finished with {len(differing)} clip hash mismatch(es), see hash_report.json: {sorted(differing)}")
        else:
            p.log("finished: every compared 243-frame and 957-frame clip hash matches its reference")
    finally:
        p.stop_server(process)


if __name__ == "__main__":
    main()
