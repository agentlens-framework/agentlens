"""Evidence behind the v2 tiers, measured on the older models' version 1 runs scored under version 2.

Version 1 runs are the ones with independent evidence (leaderboard/v2_research/validation):
  blind process review   160 passing runs, drawn 40 per version 1.1 tier, rated 1-5 by two Claude judges who saw
                         neither the model nor the score; a run is judged bad when their mean rating is 2.5 or less
  differential tests     tests written from the issue and the official fix by two model families (gpt-5.6-sol and
                         Claude); a patch is wrong when it fails a test of the issue's behaviour that the official
                         fix passes twice

It writes, for the page's "How tiers are set" section:
  cutoffs            the share-matched cutoffs, the version 1.3 shares they keep, and the blind-review (Youden)
                     cutoff, weighted back to the real sizes of the sampled strata, with its 95% interval over tasks
                     (few runs are judged bad, so the best cutoff is only loosely pinned down)
  tiers              per v2 tier of passing runs: mean judge rating, judged-bad rate and wrong-patch rate (either
                     test set), with 95% intervals over tasks; a run counts toward each draw's tier with weight
                     1/draws
                     and each tier's difference from Solid with its interval
  auroc              how well the quality score tells a judged-bad process, and a wrong patch, from the rest

Usage (standard library only):
    python leaderboard/v2/tier_evidence.py [--validation DIR] [--out results/v2_tier_evidence.json]
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import build  # noqa: E402

from v2 import evaluate_v2  # noqa: E402

V11 = HERE.parent / "results" / "v1.1_scores.csv"
V11_TH = {"lucky_max": 58, "ideal_min": 78}            # the version 1.1 cutoffs the review sample was drawn by
TIERS = ("Ideal", "Solid", "Different route", "Lucky")
BOOT = 2000


def tier_of(x: float, loc: str, steady: bool, th: dict) -> str:
    if x >= th["ideal_min"]:
        return "Ideal"
    if x >= th["lucky_max"]:
        return "Solid"
    located = loc not in ("", None) and float(loc) >= build.ROUTE_LOCATION_MIN
    return "Different route" if located and steady else "Lucky"


def steadiness(rows: list[dict], run_key: str, task_key: str, model_key: str) -> dict:
    """(model, task) -> passes steadily, each run counted once."""
    seen, by = {}, defaultdict(list)
    for r in rows:
        seen[r[run_key]] = (r[model_key], r[task_key], r["passed"] == "True")
    for m, t, ok in seen.values():
        by[(m, t)].append(ok)
    return {k: mean(v) >= build.ROUTE_STEADY_MIN for k, v in by.items()}


def auroc(pos: list[float], neg: list[float]) -> float:
    """Chance that a positive (bad) case scores lower than a negative one; ties count half."""
    if not pos or not neg:
        return float("nan")
    return mean((p < n) + 0.5 * (p == n) for p in pos for n in neg)


def boot(items: list[dict], stat, rng: random.Random) -> list[float]:
    """95% interval of stat over task resamples."""
    by = defaultdict(list)
    for x in items:
        by[x["task"]].append(x)
    tasks = sorted(by)
    out = []
    for _ in range(BOOT):
        v = stat([x for t in (rng.choice(tasks) for _ in tasks) for x in by[t]])
        if v == v:
            out.append(v)
    out.sort()
    return [out[int(0.025 * len(out))], out[int(0.975 * len(out)) - 1]]


def rate(items: list[dict], tier: str, label: str, weight: str = "") -> float:
    num = sum(x["tiers"][tier] * x.get(weight, 1) * x[label] for x in items)
    den = sum(x["tiers"][tier] * x.get(weight, 1) for x in items)
    return num / den if den else float("nan")


def load(scores: Path, validation: Path, th: dict | None = None) -> dict:
    """The v1 runs with evidence, scored under v2: {"rows", "th", "runs", "judged", "tested"}.

    runs     each passing v1 run with a score: task, model, mean score q, its score in each draw (q_draws), and its
             share of draws in each tier under th (default: the anchored cutoffs)
    judged   the runs both judges rated: rating (mean), ratings (per judge), bad (rating <= 2.5), stratum, and w, the
             weight that restores the sampled strata (40 runs per version 1.1 tier) to their real sizes
    tested   the passing patches both differential test sets judge: wrong (either set), wrong_g, wrong_c
    """
    rows = evaluate_v2.read(scores)
    th = th or evaluate_v2.anchored_cutoffs(rows)
    v1 = [r for r in rows if r["source"] == "v1"]
    steady = steadiness(v1, "run", "task", "model")

    # each passing v1 run: mean score, score per draw, and its share of draws in each v2 tier
    per = defaultdict(list)
    for r in v1:
        if r["passed"] == "True" and r["quality_score"] != "":
            per[r["run"]].append(r)
    runs = {}
    for rid, rs in per.items():
        tiers = dict.fromkeys(TIERS, 0.0)
        for r in rs:
            tiers[tier_of(float(r["quality_score"]), r["location_score"], steady[(r["model"], r["task"])], th)] += 1 / len(rs)
        runs[rid] = {"run": rid, "task": rs[0]["task"], "model": rs[0]["model"], "tiers": tiers,
                     "q": mean(float(r["quality_score"]) for r in rs),
                     "q_draws": {str(r["draw"]): float(r["quality_score"]) for r in rs}}

    # blind review: ratings of both judges, and weights that restore the sampled strata to their real sizes
    key = {k["sample_id"]: k for k in json.loads((validation / "judge_key.json").read_text())}
    ratings = defaultdict(dict)
    for f in glob.glob(str(validation / "labels" / "*" / "*.json")):
        judge = Path(f).parent.name
        for x in json.loads(Path(f).read_text()):
            ratings[x["sample_id"]][judge] = float(x["score"])
    v11 = evaluate_v2.read(V11)
    st11 = steadiness(v11, "trajectory_id", "task_id", "model")
    q11 = defaultdict(list)
    for r in v11:
        if r["passed"] == "True":
            q11[(r["model"], r["trajectory_id"], r["task_id"])].append(r)
    frame = defaultdict(int)
    for (m, t, task), rs in q11.items():
        locs = [float(r["location_score"]) for r in rs if r["location_score"] not in ("", None)]
        frame[tier_of(mean(float(r["quality_score"]) for r in rs), str(mean(locs)) if locs else "", st11[(m, task)], V11_TH)] += 1
    judged = []
    for sid, k in key.items():
        if len(ratings[sid]) == 2 and k["trajectory_id"] in runs:
            rating = mean(ratings[sid].values())
            judged.append({**runs[k["trajectory_id"]], "stratum": k["tier_v11"], "rating": rating,
                           "ratings": dict(ratings[sid]), "bad": rating <= 2.5})
    sampled = defaultdict(int)
    for x in judged:
        sampled[x["stratum"]] += 1
    for x in judged:
        x["w"] = frame[x["stratum"]] / sampled[x["stratum"]]

    # differential tests: patches both test sets can judge
    def wrong(path: Path) -> dict:
        with path.open(newline="", encoding="utf-8") as f:
            return {r["trajectory_id"]: int(r["fails_issue"]) > 0 for r in csv.DictReader(f)
                    if r["kind"] == "baseline" and int(r["issue_tests"]) > 0}
    g, c = wrong(validation / "diffsummary.csv"), wrong(validation / "diffsummary_claude.csv")
    tested = [{**runs[t], "w": 1.0, "wrong": g[t] or c[t], "wrong_g": g[t], "wrong_c": c[t]}
              for t in sorted(set(g) & set(c)) if t in runs]
    return {"rows": rows, "th": th, "runs": runs, "judged": judged, "tested": tested}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, default=HERE.parent / "results" / "v2_scores.csv")
    ap.add_argument("--validation", type=Path, default=HERE.parent / "v2_research" / "validation")
    ap.add_argument("--out", type=Path, default=HERE.parent / "results" / "v2_tier_evidence.json")
    args = ap.parse_args()
    d = load(args.scores, args.validation)
    rows, th, runs, judged, tested = d["rows"], d["th"], d["runs"], d["judged"], d["tested"]
    v1 = [r for r in rows if r["source"] == "v1"]

    def youden(xs: list[dict]) -> float:
        bad_w = sum(x["w"] for x in xs if x["bad"])
        good_w = sum(x["w"] for x in xs if not x["bad"])
        if not bad_w or not good_w:
            return float("nan")
        return max(range(40, 90), key=lambda c: (sum(x["w"] for x in xs if x["bad"] and x["q"] < c) / bad_w
                                                 - sum(x["w"] for x in xs if not x["bad"] and x["q"] < c) / good_w, -c))

    rng = random.Random(0)
    out = {
        "cutoffs": {**th, "youden_lucky_max": [youden(judged), *boot(judged, youden, rng)], "judged_runs": len(judged),
                    "judged_bad_runs": sum(x["bad"] for x in judged), "models": len({r["model"] for r in v1}),
                    "v13_shares": dict(zip(("lucky", "ideal", "partial_fail"), evaluate_v2.v13_shares()))},
        "tiers": {},
        "auroc": {
            "judged_bad": [auroc([x["q"] for x in judged if x["bad"]], [x["q"] for x in judged if not x["bad"]]),
                           *boot(judged, lambda xs: auroc([x["q"] for x in xs if x["bad"]], [x["q"] for x in xs if not x["bad"]]), rng)],
            "wrong_patch": [auroc([x["q"] for x in tested if x["wrong"]], [x["q"] for x in tested if not x["wrong"]]),
                            *boot(tested, lambda xs: auroc([x["q"] for x in xs if x["wrong"]], [x["q"] for x in xs if not x["wrong"]]), rng)],
        },
        "tested_patches": len(tested), "tested_tasks": len({x["task"] for x in tested}),
        "wrong_share": mean(x["wrong"] for x in tested),
    }
    for t in TIERS:
        out["tiers"][t] = {
            "judged": round(sum(x["tiers"][t] for x in judged), 1),
            "rating": [rate(judged, t, "rating", "w"), *boot(judged, lambda xs: rate(xs, t, "rating", "w"), rng)],
            "judged_bad": [rate(judged, t, "bad", "w"), *boot(judged, lambda xs: rate(xs, t, "bad", "w"), rng)],
            "tested": round(sum(x["tiers"][t] for x in tested), 1),
            "wrong": [rate(tested, t, "wrong"), *boot(tested, lambda xs: rate(xs, t, "wrong"), rng)],
            "wrong_g": rate(tested, t, "wrong_g"), "wrong_c": rate(tested, t, "wrong_c"),
            "share_of_v1_passes": sum(x["tiers"][t] for x in runs.values()) / len(runs),
        }
    # differences against Solid, resampling tasks together, so the two rates move with the same tasks
    for t in ("Ideal", "Different route", "Lucky"):
        for name, label, items, w in (("wrong", "wrong", tested, ""), ("judged_bad", "bad", judged, "w"),
                                      ("rating", "rating", judged, "w")):
            diff = lambda xs, t=t, label=label, w=w: rate(xs, t, label, w) - rate(xs, "Solid", label, w)  # noqa: E731
            out["tiers"][t][f"{name}_vs_solid"] = [diff(items), *boot(items, diff, rng)]
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
