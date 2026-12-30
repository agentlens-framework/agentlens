"""Where the tier cutoffs go, from evidence that does not depend on the score, and how firmly that evidence fixes them.

The evidence is on the older models' version 1 runs scored under version 2 (tier_evidence.load):
  Ideal   the blind judges rate the process "purposeful and efficient" (mean rating 4.5 or more: one judge gave 5
          and the other at least 4)
  Lucky   the pass is unsupported: the patch fails an issue test of either differential test set (wrong patch), or
          the judges rate the process "trial and error or luck" (mean rating 2.5 or less)

Primary rule (likelihood ratio 2). The chance of the label is modelled as a logistic function of the run's score
(two parameters, judged runs weighted back to the real tier sizes). A cutoff is where the score becomes twice as
common among runs with the label as among runs without it: the local likelihood ratio
    LR(s) = odds(label | s) / odds(label)
reaches 2 (below the Lucky cutoff LR > 2 for an unsupported pass; from the Ideal cutoff up LR >= 2 for a purposeful
process). An LR of 2 is the usual lower bound for evidence that shifts a judgement (Jaeschke, Guyatt and Sackett,
JAMA 1994). The rule does not depend on how common the label is, and the only fitted quantities are the two
logistic parameters, so it does not chase a noisy optimum.

Comparisons: the maximum-likelihood change point (one rate below, another from the cutoff up, at least 10% of runs
on each side) and Youden's J (largest sensitivity + specificity - 1).

Checks:
  intervals          2,000 resamples of tasks
  other models       leave one model out: fit on the other models' runs, apply to the held-out model's runs, and pool
                     the held-out results (the cutoff must work on runs it was not fitted on)
  label sources      each judge alone, each differential test set alone
  reference draws    each of the five draws' scores instead of their mean
  calibration        observed against fitted rates by score band
  strength           AUROC of the score; at the cutoffs: rates per band, relative risk with interval, likelihood
                     ratios, Fisher's exact test (differential tests), and a trend test over the three bands

Usage (standard library only):
    python leaderboard/v2/cutoffs.py [--out results/v2_cutoffs.json]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from v2 import tier_evidence  # noqa: E402

LR_MIN = 2.0
BOOT = 2000
MIN_SIDE = 0.10


# ---------- models ----------

def logistic(xs: list[dict], lab) -> tuple[float, float]:
    """Weighted logistic regression of lab(x) on x["q"] by Newton's method: (intercept, slope) on the score scale."""
    mu = sum(x["w"] * x["q"] for x in xs) / sum(x["w"] for x in xs)
    b0, b1 = 0.0, 0.0
    for _ in range(50):
        g0 = g1 = h00 = h01 = h11 = 0.0
        for x in xs:
            z = x["q"] - mu
            p = 1 / (1 + math.exp(-(b0 + b1 * z)))
            r, v = (lab(x) - p) * x["w"], p * (1 - p) * x["w"]
            g0, g1 = g0 + r, g1 + r * z
            h00, h01, h11 = h00 + v, h01 + v * z, h11 + v * z * z
        det = h00 * h11 - h01 * h01
        if det <= 0:
            break
        d0, d1 = (h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det
        b0, b1 = b0 + d0, b1 + d1
        if abs(d0) + abs(d1) < 1e-10:
            break
    return b0 - b1 * mu, b1


def prevalence(xs: list[dict], lab) -> float:
    return sum(x["w"] for x in xs if lab(x)) / sum(x["w"] for x in xs)


def lr_cutoff(xs: list[dict], lab, low: bool | None = None) -> float:
    """Score where the local likelihood ratio of the label reaches LR_MIN. With low given, NaN unless the fitted
    slope points the expected way (the label more likely at low scores for low=True, at high scores otherwise) and
    the cutoff lies on the score scale."""
    b0, b1 = logistic(xs, lab)
    p = prevalence(xs, lab)
    if b1 == 0 or not 0 < p < 1 or (low is not None and (b1 < 0) != low):
        return float("nan")
    c = (math.log(p / (1 - p)) + math.log(LR_MIN) - b0) / b1
    return c if low is None or 0 <= c <= 100 else float("nan")


def changepoint(xs: list[dict], lab, low: bool) -> float:
    total = sum(x["w"] for x in xs)

    def ll(c: float) -> float:
        out = 0.0
        for side in ([x for x in xs if x["q"] < c], [x for x in xs if x["q"] >= c]):
            w = sum(x["w"] for x in side)
            if w < MIN_SIDE * total:
                return -math.inf
            p = min(max(sum(x["w"] for x in side if lab(x)) / w, 1e-9), 1 - 1e-9)
            out += sum(x["w"] * (math.log(p) if lab(x) else math.log(1 - p)) for x in side)
        return out
    return max(range(40, 96), key=ll)


def youden(xs: list[dict], lab, low: bool) -> float:
    pos = [x for x in xs if lab(x)]
    neg = [x for x in xs if not lab(x)]
    wp, wn = sum(x["w"] for x in pos), sum(x["w"] for x in neg)
    flag = (lambda x, c: x["q"] < c) if low else (lambda x, c: x["q"] >= c)
    return max(range(40, 96), key=lambda c: (sum(x["w"] for x in pos if flag(x, c)) / wp
                                             - sum(x["w"] for x in neg if flag(x, c)) / wn, -c))


# ---------- statistics ----------

def slope_share(xs: list[dict], lab, low: bool, rng: random.Random, n: int = 1000) -> float:
    """Share of task resamples in which the fitted slope points the expected way."""
    return sum((logistic(resample(xs, rng), lab)[1] < 0) == low for _ in range(n)) / n


def resample(xs: list[dict], rng: random.Random) -> list[dict]:
    by = defaultdict(list)
    for x in xs:
        by[x["task"]].append(x)
    tasks = sorted(by)
    return [x for t in (rng.choice(tasks) for _ in tasks) for x in by[t]]


def interval(xs: list[dict], stat, rng: random.Random, n: int = BOOT) -> list[float]:
    vals = sorted(v for v in (stat(resample(xs, rng)) for _ in range(n)) if v == v)
    if not vals:
        return [float("nan"), float("nan")]
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]]


def auroc(xs: list[dict], lab, low: bool) -> float:
    """Chance that a run with the label is on the label's side of a run without it (weighted; ties count half)."""
    pos = [x for x in xs if lab(x)]
    neg = [x for x in xs if not lab(x)]
    num = den = 0.0
    for a in pos:
        for b in neg:
            w = a["w"] * b["w"]
            d = (b["q"] - a["q"]) if low else (a["q"] - b["q"])
            num += w * (1.0 if d > 0 else 0.5 if d == 0 else 0.0)
            den += w
    return num / den


def fisher_less(a: int, b: int, c: int, d: int) -> float:
    """One-sided Fisher exact p that the first row's rate a/(a+b) is not above the second's, against higher."""
    n1, n2, k = a + b, c + d, a + c
    def h(x): return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n1 + n2, k)
    return sum(h(x) for x in range(a, min(n1, k) + 1))


def trend_test(groups: list[tuple[int, int]]) -> float:
    """Cochran-Armitage test for a trend in proportions over ordered groups [(events, n)]; two-sided p."""
    N = sum(n for _, n in groups)
    R = sum(e for e, _ in groups)
    p = R / N
    t = sum(i * (e - n * p) for i, (e, n) in enumerate(groups))
    var = p * (1 - p) * (sum(i * i * n for i, (_, n) in enumerate(groups)) - sum(i * n for i, (_, n) in enumerate(groups)) ** 2 / N)
    z = t / math.sqrt(var)
    return math.erfc(abs(z) / math.sqrt(2))


def band_stats(xs: list[dict], lab, flag) -> dict:
    """Rates inside and outside the flagged band, relative risk, and the band's likelihood ratios."""
    inn = [x for x in xs if flag(x)]
    out = [x for x in xs if not flag(x)]
    w = lambda s: sum(x["w"] for x in s)  # noqa: E731
    wl = lambda s: sum(x["w"] for x in s if lab(x))  # noqa: E731
    nan = float("nan")
    if not inn or not out or not wl(xs) or wl(xs) == w(xs):
        return {"n_in": len(inn), "n_out": len(out), "rate_in": nan, "rate_out": nan, "relative_risk": nan,
                "sensitivity": nan, "specificity": nan, "lr_positive": nan, "lr_negative": nan}
    r_in, r_out = wl(inn) / w(inn), wl(out) / w(out)
    sens = wl(inn) / wl(xs)
    spec = (w(out) - wl(out)) / (w(xs) - wl(xs))
    return {"n_in": len(inn), "n_out": len(out), "rate_in": r_in, "rate_out": r_out,
            "relative_risk": r_in / r_out if r_out else nan, "sensitivity": sens, "specificity": spec,
            "lr_positive": sens / (1 - spec) if spec < 1 else nan, "lr_negative": (1 - sens) / spec}


# ---------- analysis ----------

def analyse(name: str, xs: list[dict], lab, low: bool, rng: random.Random) -> dict:
    cut = lr_cutoff(xs, lab)
    flag = (lambda x, c=cut: x["q"] < c) if low else (lambda x, c=cut: x["q"] >= c)
    res = {
        "label": name, "runs": len(xs), "positives": sum(bool(lab(x)) for x in xs), "prevalence": prevalence(xs, lab),
        "cutoff": cut, "cutoff_interval": interval(xs, lambda s: lr_cutoff(s, lab, low), rng),
        "slope_expected_share": slope_share(xs, lab, low, rng),
        "changepoint": changepoint(xs, lab, low), "youden": youden(xs, lab, low),
        "auroc": auroc(xs, lab, low), "auroc_interval": interval(xs, lambda s: auroc(s, lab, low), rng, 500),
        "at_cutoff": band_stats(xs, lab, flag),
    }
    rr = interval(xs, lambda s: band_stats(s, lab, (lambda x: x["q"] < cut) if low else (lambda x: x["q"] >= cut))["relative_risk"], rng, 1000)
    res["at_cutoff"]["relative_risk_interval"] = rr
    # leave one model out: cutoff from the other models, applied to the held-out model
    folds, held = {}, []
    for m in sorted({x["model"] for x in xs}):
        train = [x for x in xs if x["model"] != m]
        test = [x for x in xs if x["model"] == m]
        if not any(lab(x) for x in train):
            continue
        c = lr_cutoff(train, lab)
        folds[m] = c
        held += [{**x, "held_flag": (x["q"] < c) if low else (x["q"] >= c)} for x in test]
    res["leave_one_model_out"] = {"cutoffs": folds, "spread": [min(folds.values()), max(folds.values())],
                                  "held_out": band_stats(held, lab, lambda x: x["held_flag"])}
    # calibration: observed against fitted rate by score band
    b0, b1 = logistic(xs, lab)
    cal = []
    for lo, hi in ((0, 60), (60, 65), (65, 70), (70, 75), (75, 80), (80, 101)):
        s = [x for x in xs if lo <= x["q"] < hi]
        if s:
            fit = sum(x["w"] / (1 + math.exp(-(b0 + b1 * x["q"]))) for x in s) / sum(x["w"] for x in s)
            cal.append({"band": [lo, hi], "runs": len(s), "observed": prevalence(s, lab), "fitted": fit})
    res["calibration"] = cal
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, default=HERE.parent / "results" / "v2_scores.csv")
    ap.add_argument("--validation", type=Path, default=HERE.parent / "v2_research" / "validation")
    ap.add_argument("--out", type=Path, default=HERE.parent / "results" / "v2_cutoffs.json")
    args = ap.parse_args()
    d = tier_evidence.load(args.scores, args.validation)
    judged, tested = d["judged"], d["tested"]
    rng = random.Random(0)
    labels = {
        "ideal_judged": (judged, lambda x: x["rating"] >= 4.5, False),
        "lucky_wrong_patch": (tested, lambda x: x["wrong"], True),
        "lucky_judged": (judged, lambda x: x["rating"] <= 2.5, True),
        # sensitivity: the judged sample as drawn, ignoring that it over-represents the tails (biased; not used)
        "ideal_judged_unweighted": ([{**x, "w": 1.0} for x in judged], lambda x: x["rating"] >= 4.5, False),
    }
    out = {"lr_min": LR_MIN, "analyses": {k: analyse(k, *v, rng) for k, v in labels.items()}}
    # robustness: each label source alone, and each reference draw's scores
    alt = {
        "ideal_judged": {"judge opus (5)": (judged, lambda x: x["ratings"]["opus"] >= 5),
                         "judge sonnet (5)": (judged, lambda x: x["ratings"]["sonnet"] >= 5)},
        "lucky_wrong_patch": {"gpt-5.6-sol tests": (tested, lambda x: x["wrong_g"]),
                              "Claude tests": (tested, lambda x: x["wrong_c"])},
        "lucky_judged": {"judge opus (<= 2)": (judged, lambda x: x["ratings"]["opus"] <= 2),
                         "judge sonnet (<= 2)": (judged, lambda x: x["ratings"]["sonnet"] <= 2)},
        "ideal_judged_unweighted": {},
    }
    for k, (xs, lab, low) in labels.items():
        rob = {name: lr_cutoff(ys, f, low) for name, (ys, f) in alt[k].items()}
        for seed in sorted({s for x in xs for s in x["q_draws"]}):
            ys = [{**x, "q": x["q_draws"][seed]} for x in xs if seed in x["q_draws"]]
            rob[f"draw {seed}"] = lr_cutoff(ys, lab, low)
        out["analyses"][k]["robustness"] = rob
    # the cutoffs: Lucky from the two kinds of unsupported-pass evidence (their mean), Ideal from the judges, rounded
    # to whole points; one scale for passes and fails, so Partial-fail starts at the Lucky cutoff
    lucky = round(median([out["analyses"]["lucky_wrong_patch"]["cutoff"], out["analyses"]["lucky_judged"]["cutoff"]]))
    ideal = round(out["analyses"]["ideal_judged"]["cutoff"])
    out["cutoffs"] = {"lucky_max": lucky, "ideal_min": ideal, "partial_fail_min": lucky}
    band = lambda q: 0 if q < lucky else 2 if q >= ideal else 1  # noqa: E731
    wrong_by = [(sum(x["wrong"] for x in tested if band(x["q"]) == b), sum(band(x["q"]) == b for x in tested)) for b in (0, 1, 2)]
    out["bands"] = {"wrong_by_band": wrong_by, "wrong_trend_p": trend_test(wrong_by),
                       "fisher_wrong_lucky_vs_rest": fisher_less(wrong_by[0][0], wrong_by[0][1] - wrong_by[0][0],
                                                                 wrong_by[1][0] + wrong_by[2][0],
                                                                 wrong_by[1][1] + wrong_by[2][1] - wrong_by[1][0] - wrong_by[2][0])}
    allq = defaultdict(list)
    for r in d["rows"]:
        if r["passed"] == "True" and r["quality_score"] != "":
            allq[(r["source"], r["run"])].append(float(r["quality_score"]))
    for src in ("v1", "v2"):
        qs = [sum(v) / len(v) for (s, _), v in allq.items() if s == src]
        out["bands"][f"band_shares_{src}"] = [sum(band(q) == b for q in qs) / len(qs) for b in (0, 1, 2)]
    def clean(v):
        if isinstance(v, float):
            return None if v != v or v in (math.inf, -math.inf) else round(v, 4)
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        return v
    text = json.dumps(clean(out), indent=1, allow_nan=False)
    args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
