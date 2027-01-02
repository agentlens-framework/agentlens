"""Where the tier cutoffs go, from evidence that does not depend on the score, and how firmly that evidence fixes them.

Each tier makes a claim, and each claim has evidence that does not depend on the score:
  Lucky   the pass is unsupported: its patch fails a test of the issue's behaviour (differential tests written from
          the issue and the official fix by two state-of-the-art models; a patch is wrong under either set); 848 passing
          patches of the version 1 runs
  Ideal   the process is sound: both blind judges rate it at least 4 ("sound, with at most minor waste"; mean rating
          4 or more); 141 version 1 runs (weighted back to the real tier sizes) and 301 version 2 runs (weighted
          back to their score bands, blind_review.py)

Rule (widest band). Each tier is as wide as the evidence allows: its cutoff gives the widest band whose membership is
at least twice as likely among runs with the claimed property as among runs without it (likelihood ratio of the band,
sensitivity / (1 - specificity), of at least 2, the usual lower bound for evidence that shifts a judgement; Jaeschke,
Guyatt and Sackett, JAMA 1994), with its 95% interval over task resamples above 1. The Ideal cutoff gives the widest
band that meets the rule on both review sets (the lowest cutoff at which both sets meet it). Partial-fail starts at the Lucky cutoff (one scale for passes
and fails).

Also reported: the score where a single run's (local) likelihood ratio reaches 2 from a logistic fit, the
maximum-likelihood change point and Youden's J; each cutoff fitted without each model; AUROC; calibration by band.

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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from v2 import board, tier_evidence  # noqa: E402

LR_MIN = 2.0
BOOT = 2000
MIN_SIDE = 0.10


def ideal_on_both(a: dict, b: dict) -> int:
    """The Ideal cutoff: the widest band that meets the rule on both review sets, i.e. the lowest cutoff at which
    both meet it (each set's own widest band alone does not guarantee that a narrower one still meets it)."""
    both = sorted(int(c) for c in set(a["bands"]) & set(b["bands"]) if a["bands"][c]["meets"] and b["bands"][c]["meets"])
    if not both:
        raise SystemExit("no Ideal cutoff meets the rule on both review sets")
    return both[0]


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
            "lr_positive": sens / (1 - spec) if spec < 1 else nan, "lr_negative": (1 - sens) / spec if spec else nan}


def band_meets(xs: list[dict], lab, cut: float, low: bool, rng: random.Random, n: int = 1000) -> tuple[bool, dict]:
    """Whether the band below (low) or from the cutoff meets the rule; with the band's statistics and LR interval."""
    flag = (lambda x: x["q"] < cut) if low else (lambda x: x["q"] >= cut)
    st = band_stats(xs, lab, flag)
    if st["lr_positive"] != st["lr_positive"] or st["n_in"] < 5:
        return False, {**st, "lr_interval": [float("nan")] * 2}
    ci = interval(xs, lambda s: band_stats(s, lab, flag)["lr_positive"], rng, n)
    return st["lr_positive"] >= LR_MIN and ci[0] > 1, {**st, "lr_interval": ci}


GRID = range(50, 91)


def widest(xs: list[dict], lab, low: bool, rng: random.Random, n: int = 1000) -> float | None:
    """The cutoff of the widest band that meets the rule (None if none does)."""
    ok = [c for c in GRID if band_meets(xs, lab, c, low, rng, n)[0]]
    return (max(ok) if low else min(ok)) if ok else None


def widest_study(xs: list[dict], lab, low: bool, rng: random.Random) -> dict:
    cut = widest(xs, lab, low, rng)
    table = {}
    for c in GRID:
        ok, st = band_meets(xs, lab, c, low, rng)
        table[c] = {"meets": ok, "n_in": st["n_in"], "rate_in": st["rate_in"], "rate_out": st["rate_out"],
                    "lr": st["lr_positive"], "lr_interval": st["lr_interval"]}
    folds = {m: widest([x for x in xs if x["model"] != m], lab, low, rng, 400) for m in sorted({x["model"] for x in xs})}
    return {"cutoff": cut, "runs": len(xs), "positives": sum(bool(lab(x)) for x in xs), "prevalence": prevalence(xs, lab),
            "bands": table, "leave_one_model_out": folds,
            "auroc": auroc(xs, lab, low), "auroc_interval": interval(xs, lambda s: auroc(s, lab, low), rng, 500)}


def review_runs(path: Path) -> list[dict]:
    """The blind review of version 2 runs (blind_review.py), one row per run with its mean rating."""
    import csv
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    judges = [k for k in rows[0] if k not in ("sample_id", "run", "task", "model", "harness", "q", "band", "w")]
    return [{"run": r["run"], "task": r["task"], "model": r["model"], "harness": r["harness"], "q": float(r["q"]),
             "w": float(r["w"]), "rating": sum(float(r[j]) for j in judges) / len(judges)}
            for r in rows if all(r[j] != "" for j in judges)]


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
    ap.add_argument("--scores", type=Path, default=board.files()["scores"])
    ap.add_argument("--validation", type=Path, default=HERE.parent / "v2_research" / "validation")
    ap.add_argument("--review", type=Path, default=board.files()["review_runs"])
    ap.add_argument("--out", type=Path, default=board.files()["cutoffs"])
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
    # the cutoffs (widest band): Lucky from wrong patches; Ideal from sound processes on both review sets
    v2r = review_runs(args.review)
    sound = lambda x: x["rating"] >= 4  # noqa: E731
    out["widest"] = {"lucky_wrong_patch": widest_study(tested, lambda x: x["wrong"], True, rng),
                     "ideal_sound_v1": widest_study(judged, sound, False, rng),
                     "ideal_sound_v2": widest_study(v2r, sound, False, rng)}
    w = out["widest"]
    lucky = w["lucky_wrong_patch"]["cutoff"]
    ideal = ideal_on_both(w["ideal_sound_v1"], w["ideal_sound_v2"])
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
