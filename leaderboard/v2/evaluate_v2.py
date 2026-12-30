"""Evaluate AgentLens-Bench v2 scores: tier cutoffs, fairness across groups of runs, validity checks and standings.

  cutoffs        tier cutoffs that keep the older models' tier shares of version 1.3 on their own runs, so a tier
                 means what it meant in version 1.3
  fairness       share of passing runs labelled Lucky for each group (older models on OpenHands, older and newer
                 models on each harness), on the 47 v1 tasks and on all 100 tasks; similar shares across a row mean
                 the references favour no group
  harnesses      each model's quality and Lucky share on each harness, over the tasks it ran on both
  validity       within-task rank correlation of quality with run length (actions) for passing runs, and the
                 within-task AUC of quality for telling passing from failing runs; with --judges, agreement with
                 the blind process ratings of version 1 runs
  standings      one entry per model and harness on the 100 tasks, computed as the leaderboard computes them
                 (build.build_entry), and the older models on the 47 v1 tasks

--compare scores another scores file (for example the v1 donor pool) with the same rules, cutoffs anchored the same
way, for the fairness and validity tables.

Usage (requires the SDK for the run lengths: pip install ./sdk):
    python leaderboard/v2/evaluate_v2.py /path/to/agentlens-v2-data --compare leaderboard/results/v2_scores_v1pool.csv
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import logging
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import build  # noqa: E402
from compare_versions import auc, pearson, ranks  # noqa: E402

from v2 import pool  # noqa: E402

V13 = HERE.parent / "results" / "v1.3_scores.csv"
V13_TH = {"ideal_min": 79, "lucky_max": 61, "partial_fail_min": 58}


def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def scored(rows: list[dict]) -> list[dict]:
    """Rows with a score (a run with no reference, because no other run of its task passes, has none)."""
    return [r for r in rows if r["quality_score"] != ""]


def per_run(rows: list[dict]) -> dict[str, float]:
    d = defaultdict(list)
    for r in scored(rows):
        d[r["run"]].append(float(r["quality_score"]))
    return {k: mean(v) for k, v in d.items()}


def v13_shares() -> tuple[float, float, float]:
    """Version 1.3 tier shares on the v1 runs: passes below the Lucky cutoff, passes in Ideal, fails in Partial-fail
    or above."""
    v13 = read(V13)
    p13 = [float(r["quality_score"]) for r in v13 if r["passed"] == "True"]
    f13 = [float(r["quality_score"]) for r in v13 if r["passed"] != "True"]
    return (sum(x < V13_TH["lucky_max"] for x in p13) / len(p13), sum(x >= V13_TH["ideal_min"] for x in p13) / len(p13),
            sum(x >= V13_TH["partial_fail_min"] for x in f13) / len(f13))


def anchored_cutoffs(rows: list[dict]) -> dict:
    """Cutoffs that give the older models' v1 runs the tier shares they have in version 1.3."""
    share = v13_shares()
    mine = [r for r in scored(rows) if r["source"] == "v1"]
    p = [float(r["quality_score"]) for r in mine if r["passed"] == "True"]
    f = [float(r["quality_score"]) for r in mine if r["passed"] != "True"]

    def pick(xs, s, below):
        return min(range(101), key=lambda c: abs((sum(x < c for x in xs) if below else sum(x >= c for x in xs)) / len(xs) - s))
    return {"lucky_max": pick(p, share[0], True), "ideal_min": pick(p, share[1], False),
            "partial_fail_min": pick(f, share[2], False)}


def group(r: dict) -> str:
    return f"{r['era']} {r['harness']}" + (" (v1 run)" if r["source"] == "v1" and r["era"] == "older" else "")


def lucky_table(rows: list[dict], th: dict, tasks: set[str] | None) -> dict[str, tuple[float, int]]:
    out = defaultdict(lambda: [0, 0])
    for r in scored(rows):
        if r["passed"] != "True" or (tasks is not None and r["task"] not in tasks):
            continue
        g = out[group(r)]
        g[0] += float(r["quality_score"]) < th["lucky_max"]
        g[1] += 1
    return {k: (v[0] / v[1], v[1] // 5) for k, v in out.items()}


def length_bias(q: dict, runs: dict, length: dict, keep=lambda r: True) -> float:
    by_task = defaultdict(list)
    for rid, x in q.items():
        r = runs[rid]
        if r["passed"] and keep(r):
            by_task[r["task"]].append(rid)
    xs, ys = [], []
    for ids in by_task.values():
        if len(ids) >= 3:
            a, b = ranks([q[i] for i in ids]), ranks([length[i] for i in ids])
            xs += [v - mean(a) for v in a]
            ys += [v - mean(b) for v in b]
    return pearson(xs, ys) if xs else float("nan")


def pass_fail_auc(q: dict, runs: dict, keep=lambda r: True) -> float:
    by_task = defaultdict(lambda: ([], []))
    for rid, x in q.items():
        r = runs[rid]
        if keep(r):
            by_task[r["task"]][0 if r["passed"] else 1].append(x)
    vals = [auc(p, n) for p, n in by_task.values() if len(p) >= 3 and len(n) >= 3]
    return mean(vals) if vals else float("nan")


def _actions(job):
    import scoring
    from swe_trace_sdk import trace as trace_api
    logging.disable(logging.WARNING)
    rid, path = job
    tr = scoring._prepare("v2", trace_api.load(path, format="trace"))
    return rid, sum(1 for s in tr.states.values() if s.log_entry)


def judges(q: dict, judge_dir: Path) -> tuple[float, float, int]:
    key = {k["sample_id"]: k for k in json.loads((judge_dir / "judge_key.json").read_text())}
    ratings = defaultdict(list)
    for f in glob.glob(str(judge_dir / "labels" / "*" / "*.json")):
        for x in json.loads(Path(f).read_text()):
            ratings[x["sample_id"]].append(float(x["score"]))
    jm = {key[s]["trajectory_id"]: mean(v) for s, v in ratings.items() if s in key and key[s]["trajectory_id"] in q}
    ids = sorted(jm)
    bad = {t for t in ids if jm[t] <= 2.5}
    a = auc([-q[t] for t in ids if t in bad], [-q[t] for t in ids if t not in bad])
    rho = pearson(ranks([q[t] for t in ids]), ranks([jm[t] for t in ids]))
    return a, rho, len(ids)


def standings(rows: list[dict], th: dict, tasks: list[str], key) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        if r["task"] in tasks:
            groups[key(r)].append({"trajectory_id": r["run"], "task_id": r["task"], "passed": r["passed"],
                                   "quality_score": r["quality_score"], "draw": r["draw"]})
    entries = [{"name": k, **build.build_entry(k, g, {}, {}, th, True, tasks)} for k, g in groups.items()]
    return sorted(entries, key=lambda e: -e["clean_pass"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--scores", type=Path, default=HERE.parent / "results" / "v2_scores.csv")
    ap.add_argument("--compare", type=Path, help="another scores file to compare with (e.g. the v1 donor pool)")
    ap.add_argument("--judges", type=Path, help="folder with judge_key.json and labels/ (version 1 process ratings)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    runs = {r["id"]: r for r in pool.load(args.data.resolve())}
    v1t = pool.v1_tasks()
    all_t = sorted({r["task"] for r in runs.values()})
    files = {"v2 references": read(args.scores)}
    if args.compare:
        files["v1 references"] = read(args.compare)

    with Pool(args.workers) as p:
        length = dict(p.map(_actions, [(rid, r["trace"]) for rid, r in runs.items()], chunksize=16))

    ths = {name: anchored_cutoffs(rows) for name, rows in files.items()}
    for name, th in ths.items():
        print(f"cutoffs, {name}: Lucky below {th['lucky_max']}, Ideal from {th['ideal_min']}, "
              f"Partial-fail from {th['partial_fail_min']} (older models keep their version 1.3 tier shares)")

    print("\nShare of passing runs labelled Lucky (runs per group in brackets)")
    for scope, tasks in (("47 v1 tasks", v1t), ("all 100 tasks", None)):
        for name, rows in files.items():
            t = lucky_table(rows, ths[name], tasks)
            print(f"  {scope:13} {name:14} " + " | ".join(f"{g}: {s:.0%} ({n})" for g, (s, n) in sorted(t.items())))

    rows = files["v2 references"]
    th = ths["v2 references"]
    print("\nThe same model on each harness (tasks it ran on both; mean quality of passing runs, Lucky share)")
    both = defaultdict(lambda: defaultdict(set))
    for r in runs.values():
        if r["source"] == "v2":
            both[r["model"]][r["harness"]].add(r["task"])
    for model, h in sorted(both.items()):
        if len(h) < 2:
            continue
        common = set.intersection(*h.values())
        line = []
        for harness in sorted(h):
            sel = [r for r in scored(rows) if r["model"] == model and r["harness"] == harness and r["task"] in common
                   and r["source"] == "v2"]
            ps = [float(r["quality_score"]) for r in sel if r["passed"] == "True"]
            line.append(f"{harness}: quality {mean(ps):.1f}, Lucky {sum(x < th['lucky_max'] for x in ps) / len(ps):.0%}")
        print(f"  {model:18} ({len(common)} tasks) " + " | ".join(line))

    print("\nValidity (within task)")
    for name, rws in files.items():
        q = per_run(rws)
        parts = [f"length bias {length_bias(q, runs, length):+.2f}",
                 f"v1 runs {length_bias(q, runs, length, lambda r: r['source'] == 'v1'):+.2f}",
                 f"v2 runs {length_bias(q, runs, length, lambda r: r['source'] == 'v2'):+.2f}",
                 f"pass/fail AUC {pass_fail_auc(q, runs):.3f}"]
        if args.judges:
            a, rho, n = judges(q, args.judges)
            parts.append(f"judges ({n} v1 runs): AUROC {a:.3f}, rank correlation {rho:.3f}")
        print(f"  {name:14} " + ", ".join(parts))
    if args.judges:
        v13 = per_run([{"run": r["trajectory_id"], "quality_score": r["quality_score"]} for r in read(V13)])
        a, rho, n = judges(v13, args.judges)
        print(f"  {'version 1.3':14} judges ({n} v1 runs): AUROC {a:.3f}, rank correlation {rho:.3f}")

    print(f"\nStandings: each model and harness on the {len(all_t)} tasks (v2 references, cutoffs above)")
    # a model and harness with v2 runs on the 100 tasks; a task it has no v2 run of is covered by its v1 runs on
    # that harness (GPT-5.3-Codex on OpenHands: v1 runs on the 47 v1 tasks, v2 runs on the 53 new ones)
    v2_cover = defaultdict(set)
    for r in rows:
        if r["source"] == "v2":
            v2_cover[(r["model"], r["harness"])].add(r["task"])
    entry_rows = [r for r in rows if (r["model"], r["harness"]) in v2_cover
                  and (r["source"] == "v2" or r["task"] not in v2_cover[(r["model"], r["harness"])])]
    for i, e in enumerate(standings(entry_rows, th, all_t, lambda r: f"{r['model']} / {r['harness']}"), 1):
        print(f"  {i:>2} {e['name']:32} clean pass {e['clean_pass']:5.1f}  pass {e['pass_rate']:5.1f}  "
              f"quality {e['quality']:5.1f}  Lucky {e['lucky']:5.1f}  Ideal {e['ideal']:5.1f}  "
              f"Unlucky fail {e['unlucky_fail']:4.1f}")
    print(f"\nOn the {len(v1t)} v1 tasks, every model (older models: their v1 OpenHands runs)")
    def name_v1(r: dict) -> str:
        return f"{r['model']} / {r['harness']}" + (" (v1)" if r["source"] == "v1" else "")
    for i, e in enumerate(standings(rows, th, sorted(v1t), name_v1), 1):
        print(f"  {i:>2} {e['name']:40} clean pass {e['clean_pass']:5.1f}  pass {e['pass_rate']:5.1f}  "
              f"quality {e['quality']:5.1f}  Lucky {e['lucky']:5.1f}")


if __name__ == "__main__":
    main()
