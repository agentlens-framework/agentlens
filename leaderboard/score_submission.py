"""Score your own agent's runs on AgentLens-Bench for a leaderboard submission.

Each run is matched against the task's published reference PTAs
(references/v1.json, five fixed draws) and scored as the current leaderboard
version does (see scoring.py and versions.json). From version 1.1 on, a run is
scored against each baseline model's reference set (the donors drawn from the
other models; protocol.submission_references) and the scores are averaged, so
a submission is scored exactly like a baseline model. Its score rows are
labelled "<seed>/<left-out model>". Version 1 used the pooled ``_submission``
donors. Scoring is deterministic and makes no LLM calls.

A version 2.x leaderboard (leaderboard/v2/board.py; --leaderboard v2.1 for example) scores for AgentLens-Bench v2:
its 100 tasks, its references (references/<id>.json; the donors' traces come from the version's reference pack, see
leaderboard/v2/reference_pack.py), the v2 scoring rule, and the board models' own reference sets.

Input is a CSV with one row per run:

    task_id,trajectory,resolved
    django__django-11066,runs/django__django-11066/run1.json,true
    ...

``trajectory`` is a path (relative to the CSV) to an OpenHands
``trajectory_openhands.json`` or an ATIF ``trajectory.json``. ``resolved`` is
the pass/fail result from the official SWE-bench harness.

Most submitters should use submit.py, which checks the runs, scores them and
packages the trajectories in one step. This script only scores.

Usage (requires the SDK: pip install ./sdk):
    python leaderboard/score_submission.py runs.csv --format openhands \\
        --name "My Agent + Model" --model "my-model" --agent "MyScaffold" \\
        --out leaderboard/submissions/my-agent

Writes <out>/metadata.json and <out>/scores.csv, and prints a summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from datetime import date
from multiprocessing import Pool
from pathlib import Path

import protocol
from v2 import board as v2board

HERE = Path(__file__).resolve().parent
VERSIONS = json.loads((HERE / "versions.json").read_text(encoding="utf-8"))
CURRENT = VERSIONS["current"]
BENCH = protocol.ROOT / "agentlens-bench"
REFERENCES = HERE / "references" / f"{protocol.VERSION}.json"
FORMATS = ("openhands", "atif", "copilot", "trace")   # trajectory formats accepted (swe_trace_sdk.adapters names)
TRUE = {"1", "true", "yes", "pass", "passed", "resolved"}
FALSE = {"0", "false", "no", "fail", "failed", "unresolved"}
SCORE_FIELDS = ["trajectory_id", "task_id", "passed", "draw", "quality_score"]
PART_FIELDS = ["reference_score", "location_score"]
SCORING_RULE = "baseline-reference-sets"   # part of submit.py's score-cache key; change it when the rule changes
BOARDS = tuple(dict.fromkeys((CURRENT, v2board.CURRENT)))   # the leaderboard versions a submission can be scored for


def board(version: str = CURRENT) -> dict:
    """What scoring and the summary need of a leaderboard version: its scoring rule, cutoffs and table rules."""
    if v2board.is_board(version):
        return v2board.config(version)
    info = next(v for v in VERSIONS["versions"] if v["id"] == version)
    return {"id": version, "label": info["label"], "reference_version": protocol.VERSION, "scoring": version,
            "thresholds": info["thresholds"], "task_weighted": bool(info.get("task_weighted")),
            "unlucky_fail": bool(info.get("unlucky_fail")), "different_route": False, "run_tiers": False}


def board_tasks(version: str = CURRENT) -> list[str]:
    if v2board.is_board(version):
        return v2board.tasks(version)
    return sorted({r["task_id"] for r in protocol.load_annotations()})


def read_runs(path: Path) -> list[dict]:
    """Rows of a runs CSV with absolute trajectory paths and boolean outcomes."""
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    missing = {"task_id", "trajectory", "resolved"} - set(rows[0] if rows else {})
    if missing:
        raise SystemExit(f"{path}: missing column(s) {sorted(missing)}")
    for i, r in enumerate(rows):
        value = (r["resolved"] or "").strip().lower()
        if value not in TRUE | FALSE:
            raise SystemExit(f"{path}, row {i + 2}: resolved must be true or false, got {r['resolved']!r}")
        r["trajectory"] = str((path.parent / r["trajectory"]).resolve())
        r["patch"] = str((path.parent / r["patch"]).resolve()) if (r.get("patch") or "").strip() else ""
        r["resolved"] = value in TRUE
        r["run_id"] = f"{r['task_id']}#{i}"
    return rows


def load_references(version: str = CURRENT) -> dict:
    if v2board.is_board(version):
        return v2board.references(version)
    return json.loads(REFERENCES.read_text(encoding="utf-8"))


def thresholds(version: str = CURRENT) -> dict:
    return board(version)["thresholds"]


def reference_sets(draw_refs: dict, task: str, version: str) -> list[tuple[str | None, list[str]]]:
    """[(label, donor ids)] a submitted run of the task is scored against in one draw."""
    if version == "v1":
        return [(None, draw_refs[task][protocol.SUBMISSION])]
    if v2board.is_board(version):
        return v2board.reference_sets(draw_refs, task)
    return protocol.submission_references(draw_refs[task])


def donor_paths(refs: dict, version: str, task: str, donors: list[str]) -> list[str]:
    """The trace files of a reference set's donors."""
    if v2board.is_board(version):
        return [str(v2board.donor_path(refs, d, version=version)) for d in donors]
    return [str(BENCH / "trajectories" / task / f"{d}.json") for d in donors]


def require_pack(version: str) -> None:
    """For v2: every donor trace must be present and unchanged (the reference pack)."""
    if not v2board.is_board(version):
        return
    from v2 import reference_pack
    problems = reference_pack.check(version=version)
    if problems:
        raise SystemExit(f"The {version} reference pack is missing or changed ({len(problems)} file(s), e.g. "
                         f"{problems[0]}). Fetch it: python leaderboard/v2/reference_pack.py fetch --leaderboard {version}")


def _score_unit(unit: tuple) -> list[dict]:
    """Score every run of one task under one draw, against each of the draw's reference sets."""
    from swe_trace_sdk import trace as trace_api

    import scoring   # needs the SDK; imported here so CI can select submissions before installing it

    version, scoring_version, draw, task, sets, task_runs, fmt = unit
    candidates = {r["run_id"]: trace_api.load(r["trajectory"], format=fmt) for r in task_runs}
    # several left-out models often give the same donors, so references and scores are cached by donor list
    references: dict[tuple, scoring.Reference] = {}
    parts_cache: dict[tuple, dict] = {}
    out = []
    for label, donors in sets:
        if not donors:   # no reference (no model passes the task): not scored, as on the board
            out += [{"trajectory_id": r["run_id"], "task_id": task, "passed": r["resolved"], "draw": f"{draw}/{label}",
                     "quality_score": "", "reference_score": "", "location_score": ""} for r in task_runs]
            continue
        key = tuple(donors)
        if key not in references:
            references[key] = scoring.build_reference(
                scoring_version, [trace_api.load(path, format="trace") for path in donors], task)
        for r in task_runs:
            if (r["run_id"], key) not in parts_cache:
                parts_cache[(r["run_id"], key)] = scoring.score_parts(scoring_version, candidates[r["run_id"]],
                                                                      references[key], r["resolved"])
            parts = parts_cache[(r["run_id"], key)]
            row = {
                "trajectory_id": r["run_id"],
                "task_id": task,
                "passed": r["resolved"],
                "draw": draw if label is None else f"{draw}/{label}",
                "quality_score": int(parts["quality"]) if version == "v1" else parts["quality"],
            }
            if version != "v1":   # v1.1 and later: the reference and location parts
                row.update({"reference_score": parts["reference"],
                            "location_score": "" if parts["location"] is None else parts["location"]})
            out.append(row)
    return out


def score_runs(runs: list[dict], fmt: str, refs: dict | None = None, log=print, version: str = CURRENT,
               workers: int | None = None) -> list[dict]:
    """One score row per run, reference draw and reference set, under a leaderboard version.

    Task-draws are scored in parallel (default: one process per CPU).
    """
    refs = refs or load_references(version)
    require_pack(version)
    scoring_version = board(version)["scoring"]
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_task[r["task_id"]].append({k: r[k] for k in ("run_id", "trajectory", "resolved")})
    units = [(version, scoring_version, draw, task,
              [(label, donor_paths(refs, version, task, donors)) for label, donors in reference_sets(draw_refs, task, version)],
              task_runs, fmt)
             for draw, draw_refs in refs["draws"].items() for task, task_runs in sorted(by_task.items())]
    workers = max(1, min(workers or os.cpu_count() or 1, len(units)))
    out: list[dict] = []
    if workers == 1:
        results = map(_score_unit, units)
    else:
        pool = Pool(workers)
        results = pool.imap(_score_unit, units)
    try:
        for i, rows in enumerate(results, 1):
            out.extend(rows)
            if i % len(by_task) == 0:
                log(f"draw {units[i - 1][2]}: scored {len(runs)} runs")
    finally:
        if workers > 1:
            pool.close()
            pool.join()
    return out


def summarize(rows: list[dict], version: str = CURRENT) -> dict:
    """Pass rate, quality, Lucky rate, clean pass rate and Unlucky fail rate, computed exactly as the
    leaderboard table computes them (build.build_entry): per draw and averaged, and from version 1.1
    with every task counting equally."""
    import build

    info = board(version)
    rows = [{**r, "passed": str(r["passed"])} for r in rows]
    tasks = sorted({r["task_id"] for r in rows}) if info["task_weighted"] else None
    e = build.build_entry("submission", rows, {}, {}, info["thresholds"], info["unlucky_fail"], tasks,
                          different_route=info["different_route"], run_tiers=info["run_tiers"])
    out = {"runs": e["trajectories"], "tasks": e["tasks"], "pass_rate": e["pass_rate"], "quality": e["quality"],
           "lucky": e["lucky"], "clean_pass": e["clean_pass"], "unlucky_fail": e["unlucky_fail"] or 0.0}
    if info["different_route"]:
        out.update({"ideal": e["ideal"], "different_route": e["different_route"]})
    return out


def write_scores(path: Path, rows: list[dict]) -> None:
    fields = SCORE_FIELDS + [k for k in PART_FIELDS if rows and k in rows[0]]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in fields} for r in rows)


def base_metadata(args: argparse.Namespace, refs: dict, version: str = CURRENT) -> dict:
    meta = {
        "name": args.name,
        "model": args.model,
        "agent": args.agent,
        "org": args.org,
        "trajectories_url": args.trajectories_url,
        "format": args.format,
        "reference_version": refs["version"],
        "leaderboard_version": version,
        "date": date.today().isoformat(),
    }
    if v2board.is_board(version):
        meta["harness"] = harness_id(args.agent)
    return meta


def harness_id(agent: str) -> str:
    """The harness part of a v2 entry (model x harness): openhands, copilot-cli, or the agent's name in lowercase."""
    import re
    a = (agent or "").strip().lower()
    if "openhands" in a:
        return "openhands"
    if "copilot" in a:
        return "copilot-cli"
    return re.sub(r"[^a-z0-9]+", "-", a).strip("-") or "other"


def add_identity_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--format", required=True, choices=FORMATS, help="trajectory file format")
    ap.add_argument("--name", required=True, help="display name on the leaderboard")
    ap.add_argument("--model", required=True, help="model name and version")
    ap.add_argument("--agent", required=True, help="agent scaffold / harness")
    ap.add_argument("--org", default="", help="organization (optional)")
    ap.add_argument("--trajectories-url", default="", help="public link to your trajectories archive")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, help="CSV with task_id, trajectory, resolved")
    add_identity_args(ap)
    ap.add_argument("--out", type=Path, required=True, help="output folder, e.g. leaderboard/submissions/my-agent")
    ap.add_argument("--leaderboard", choices=BOARDS, default=CURRENT, help=f"leaderboard version (default {CURRENT})")
    args = ap.parse_args()

    refs = load_references(args.leaderboard)
    tasks = set(board_tasks(args.leaderboard))
    runs = read_runs(args.runs)
    unknown = sorted({r["task_id"] for r in runs} - tasks)
    if unknown:
        raise SystemExit(f"Unknown task ids (not in the leaderboard's tasks): {unknown[:5]}{' ...' if len(unknown) > 5 else ''}")
    covered = {r["task_id"] for r in runs}
    if covered != tasks:
        print(f"Warning: runs cover {len(covered)} of {len(tasks)} tasks. Missing: {sorted(tasks - covered)[:5]} ...", file=sys.stderr)

    rows = score_runs(runs, args.format, refs, version=args.leaderboard)
    args.out.mkdir(parents=True, exist_ok=True)
    write_scores(args.out / "scores.csv", rows)
    meta = base_metadata(args, refs, args.leaderboard)
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    s = summarize(rows, args.leaderboard)
    print(f"\n{args.name}: {s['runs']} runs on {s['tasks']} tasks | clean pass rate {s['clean_pass']:.1f}% "
          f"| pass rate {s['pass_rate']:.1f}% | quality {s['quality']:.1f} | Lucky {s['lucky']:.1f}% "
          f"| Unlucky fail {s['unlucky_fail']:.1f}%")
    print(f"Wrote {args.out}/metadata.json and {args.out}/scores.csv")


if __name__ == "__main__":
    main()
