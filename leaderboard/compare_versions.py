"""Compare two leaderboard versions on the baseline runs (maintainers, when releasing a version).

Reads results/<version>_scores.csv for both versions and the dataset annotations, and reports:

  length bias        within-task rank correlation between a passing run's quality (mean over draws) and its
                     length (the annotated number of states); near 0 means the score does not favour long or
                     short runs
  pass/fail AUC      within-task AUC of quality for telling passing from failing runs (tasks with at least 3
                     of each), averaged over tasks; the score does not include the outcome
  draw spread        mean standard deviation of a passing run's quality across the five draws
  model order        each model's mean quality over passing runs, and Kendall's tau between the two orders
  tier cutoffs       the new version's cutoffs that keep the old version's pooled tier shares: the share of
                     passing run-draws below the Lucky cutoff and at or above the Ideal cutoff, and the share
                     of failing run-draws at or above the Partial-fail cutoff

Standard library only.

Usage:
    python leaderboard/compare_versions.py v1.1 v1.2
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from itertools import combinations
from math import sqrt
from pathlib import Path
from statistics import mean, pstdev

HERE = Path(__file__).resolve().parent
ANNOTATIONS = HERE.parent / "agentlens-bench" / "annotations" / "trajectories.csv"
VERSIONS = json.loads((HERE / "versions.json").read_text(encoding="utf-8"))


def ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def pearson(a: list[float], b: list[float]) -> float:
    ma, mb = mean(a), mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den else 0.0


def auc(pos: list[float], neg: list[float]) -> float:
    return mean(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg)


def kendall(a: dict, b: dict) -> float:
    keys = sorted(set(a) & set(b))
    s = sum((1 if (a[x] - a[y]) * (b[x] - b[y]) > 0 else -1 if (a[x] - a[y]) * (b[x] - b[y]) < 0 else 0)
            for x, y in combinations(keys, 2))
    return s / (len(keys) * (len(keys) - 1) / 2)


def thresholds(version: str) -> dict:
    return next(v["thresholds"] for v in VERSIONS["versions"] if v["id"] == version)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    args = ap.parse_args()
    ann = {r["trajectory_id"]: r for r in csv.DictReader(ANNOTATIONS.open(encoding="utf-8"))}
    draws = {}
    for v in (args.old, args.new):
        d = defaultdict(list)
        for r in csv.DictReader((HERE / "results" / f"{v}_scores.csv").open(encoding="utf-8")):
            d[r["trajectory_id"]].append(float(r["quality_score"]))
        draws[v] = d
    passing = [t for t in ann if ann[t]["passed"] == "True"]
    failing = [t for t in ann if ann[t]["passed"] != "True"]
    by_task = defaultdict(list)
    for t in ann:
        by_task[ann[t]["task_id"]].append(t)

    def length_bias(q: dict) -> float:
        xs, ys = [], []
        for ts in by_task.values():
            ts = [t for t in ts if t in passing]
            if len(ts) >= 3:
                a, b = ranks([q[t] for t in ts]), ranks([float(ann[t]["n_states"]) for t in ts])
                xs += [v - mean(a) for v in a]
                ys += [v - mean(b) for v in b]
        return pearson(xs, ys)

    def pass_fail_auc(q: dict) -> float:
        vals = []
        for ts in by_task.values():
            pos = [q[t] for t in ts if ann[t]["passed"] == "True"]
            neg = [q[t] for t in ts if ann[t]["passed"] != "True"]
            if len(pos) >= 3 and len(neg) >= 3:
                vals.append(auc(pos, neg))
        return mean(vals)

    def model_quality(q: dict) -> dict:
        d = defaultdict(list)
        for t in passing:
            d[ann[t]["model"]].append(q[t])
        return {m: mean(v) for m, v in d.items()}

    means = {v: {t: mean(x) for t, x in draws[v].items()} for v in draws}
    print(f"{'':24}{args.old:>10}{args.new:>10}")
    print(f"{'length bias':24}{length_bias(means[args.old]):+10.2f}{length_bias(means[args.new]):+10.2f}")
    print(f"{'pass/fail AUC':24}{pass_fail_auc(means[args.old]):10.2f}{pass_fail_auc(means[args.new]):10.2f}")
    print(f"{'draw spread':24}" + "".join(f"{mean(pstdev(draws[v][t]) for t in passing):10.2f}" for v in draws))
    mo, mn = model_quality(means[args.old]), model_quality(means[args.new])
    print("\nmean quality of passing runs:")
    for m in sorted(mn, key=lambda m: -mn[m]):
        print(f"  {m:24}{mo[m]:10.1f}{mn[m]:10.1f}")
    print(f"Kendall's tau between the two model orders: {kendall(mo, mn):.2f}")

    th = thresholds(args.old)
    po = [x for t in passing for x in draws[args.old][t]]
    fo = [x for t in failing for x in draws[args.old][t]]
    pn = [x for t in passing for x in draws[args.new][t]]
    fn = [x for t in failing for x in draws[args.new][t]]
    shares = (sum(x < th["lucky_max"] for x in po) / len(po), sum(x >= th["ideal_min"] for x in po) / len(po),
              sum(x >= th["partial_fail_min"] for x in fo) / len(fo))

    def pick(xs: list[float], share: float, below: bool) -> int:
        def share_at(c: int) -> float:
            return (sum(x < c for x in xs) if below else sum(x >= c for x in xs)) / len(xs)
        return min(range(101), key=lambda c: abs(share_at(c) - share))

    lucky, ideal, partial = pick(pn, shares[0], True), pick(pn, shares[1], False), pick(fn, shares[2], False)
    print(f"\n{args.old} tier shares: Lucky {shares[0]:.3f}, Ideal {shares[1]:.3f}, Partial-fail {shares[2]:.3f}")
    print(f"{args.new} cutoffs that keep them: Lucky below {lucky}, Ideal from {ideal}, Partial-fail from {partial}")
    print(f"  giving Lucky {sum(x < lucky for x in pn) / len(pn):.3f}, Ideal {sum(x >= ideal for x in pn) / len(pn):.3f}, "
          f"Partial-fail {sum(x >= partial for x in fn) / len(fn):.3f}")


if __name__ == "__main__":
    main()
