"""Tiers of passing runs with the Different route split (build.build_entry with different_route), checked as rules
and as invariants on generated runs.

Usage:
    python -m unittest discover -s leaderboard/tests -v
"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import build  # noqa: E402

from v2 import build_v2  # noqa: E402

TH = {"lucky_max": 60, "ideal_min": 80, "partial_fail_min": 60}


def row(run: str, task: str, passed: bool, q, loc, draw: int = 1) -> dict:
    return {"trajectory_id": run, "run": run, "task_id": task, "task": task, "passed": str(passed),
            "quality_score": "" if q is None else str(q), "location_score": "" if loc is None else str(loc),
            "reference_score": "" if q is None else str(q), "draw": draw}


def entry(rows: list[dict], route: bool, tasks=None, run_tiers: bool = False) -> dict:
    return build.build_entry("e", rows, {}, {}, TH, True, tasks or sorted({r["task_id"] for r in rows}),
                             different_route=route, run_tiers=run_tiers)


def task_runs(task: str, passes: int, runs: int, low_loc=100.0) -> list[dict]:
    """runs of one task: the first passes with a low score and the given edit location, then more passes, then fails."""
    out = [row(f"{task}-0", task, True, 40, low_loc)]
    out += [row(f"{task}-{i}", task, True, 70, 100.0) for i in range(1, passes)]
    out += [row(f"{task}-{i}", task, False, 30, 50.0) for i in range(passes, runs)]
    return out


class DifferentRouteRule(unittest.TestCase):
    def test_off_by_default(self):
        e = build.build_entry("e", task_runs("t", 5, 5), {}, {}, TH, True, ["t"])
        self.assertNotIn("different_route", e)
        self.assertNotIn("different_route", e["shares"])
        self.assertEqual(e["counts"]["lucky"], 1)

    def test_located_low_pass_on_a_steady_task(self):
        e = entry(task_runs("t", 5, 5), True)
        self.assertEqual((e["counts"]["different_route"], e["counts"]["lucky"]), (1, 0))
        self.assertEqual(e["clean_pass"], 100.0)

    def test_steadiness_threshold(self):
        steady = entry(task_runs("t", 4, 5), True)          # 4 of 5 runs pass: 80%
        unsteady = entry(task_runs("t", 3, 5), True)        # 3 of 5: 60%
        self.assertEqual(steady["counts"]["different_route"], 1)
        self.assertEqual((unsteady["counts"]["different_route"], unsteady["counts"]["lucky"]), (0, 1))

    def test_location_threshold(self):
        for loc, expect in ((100.0, 1), (build.ROUTE_LOCATION_MIN, 1), (99.0, 0), (None, 0)):
            e = entry(task_runs("t", 5, 5, low_loc=loc), True)
            self.assertEqual(e["counts"]["different_route"], expect, loc)
            self.assertEqual(e["counts"]["different_route"] + e["counts"]["lucky"], 1, loc)

    def test_only_low_scoring_passes(self):
        rows = [row(f"r{i}", "t", True, q, 100.0) for i, q in enumerate((65, 85, 90, 70, 75))]
        e = entry(rows, True)
        self.assertEqual((e["counts"]["different_route"], e["counts"]["lucky"]), (0, 0))


class RunTiers(unittest.TestCase):
    """With run_tiers, a run has one tier, from its mean score over the draws."""

    def test_a_run_straddling_the_cutoff_gets_one_tier(self):
        rows = [row("a", "t", True, q, 50.0, d) for d, q in enumerate((55, 58, 70), 1)]       # mean 61 >= 60
        per_draw, per_run = entry(rows, True), entry(rows, True, run_tiers=True)
        self.assertAlmostEqual(per_draw["lucky"], 66.7, delta=0.1)
        self.assertEqual((per_run["lucky"], per_run["counts"]["solid"]), (0.0, 1))
        self.assertEqual(per_draw["quality"], per_run["quality"])                               # quality uses every draw

    def test_one_draw_is_the_same_either_way(self):
        rng = random.Random(3)
        rows = [row(f"r{i}", f"t{i % 4}", rng.random() < 0.7, round(rng.uniform(30, 95), 1), rng.choice([None, 80.0, 100.0]))
                for i in range(40)]
        a, b = entry(rows, True), entry(rows, True, run_tiers=True)
        for k in ("pass_rate", "clean_pass", "quality", "ideal", "lucky", "different_route", "unlucky_fail"):
            self.assertEqual(a[k], b[k], k)

    def test_different_route_uses_the_closest_reference_run_over_the_draws(self):
        # the run covers a known fix fully in one draw's references only
        rows = [row("a", "t", True, 40, loc, d) for d, loc in enumerate((100.0, 60.0, 60.0), 1)]
        rows += [row(f"b{i}", "t", True, 70, 100.0, d) for i in range(4) for d in (1, 2, 3)]
        e = entry(rows, True, run_tiers=True)
        self.assertEqual((e["counts"]["different_route"], e["counts"]["lucky"]), (1, 0))


class Invariants(unittest.TestCase):
    """On random runs, the split only moves passes from Lucky to Different route."""

    def random_rows(self, rng: random.Random) -> list[dict]:
        rows = []
        for t in range(rng.randint(2, 8)):
            n, p_pass = rng.randint(1, 6), rng.random()
            for i in range(n):
                ok = rng.random() < p_pass
                loc = rng.choice([None, 50.0, 99.0, 100.0, 100.0])
                for d in (1, 2, 3):
                    q = None if rng.random() < 0.03 else round(rng.uniform(20, 100), 1)
                    rows.append(row(f"t{t}-{i}", f"t{t}", ok, q, loc, d))
        return rows

    def test_split_moves_lucky_to_different_route(self):
        rng = random.Random(7)
        for _ in range(300):
            rows = self.random_rows(rng)
            tasks = sorted({r["task_id"] for r in rows}) + ["not-run"]
            for run_tiers in (False, True):
                self.check_split(entry(rows, False, tasks, run_tiers), entry(rows, True, tasks, run_tiers))

    def check_split(self, off: dict, on: dict):
        if True:
            for k in ("pass_rate", "quality", "ideal", "unlucky_fail"):
                self.assertEqual(off[k], on[k], k)
            self.assertAlmostEqual(off["lucky"], on["lucky"] + on["different_route"], delta=0.11)
            self.assertGreaterEqual(on["clean_pass"], off["clean_pass"])
            self.assertLessEqual(on["clean_pass"], on["pass_rate"] + 0.05)
            s = on["shares"]
            self.assertAlmostEqual(s["ideal"] + s["solid"] + s["different_route"] + s["lucky"], 100 if on["counts"]["passing"] else 0,
                                   delta=0.21)
            c = on["counts"]
            self.assertEqual(c["ideal"] + c["solid"] + c["different_route"] + c["lucky"], c["passing"])

    def test_harness_shares_match_the_table(self):
        # the harness comparison's per-task clean shares average to the entry's clean pass rate
        rng = random.Random(11)
        for _ in range(200):
            rows = self.random_rows(rng)
            tasks = sorted({r["task_id"] for r in rows})
            on = entry(rows, True, tasks, run_tiers=True)
            shares = build_v2.task_shares(rows, TH)
            self.assertAlmostEqual(100 * sum(shares[t]["clean"] for t in tasks) / len(tasks), on["clean_pass"], delta=0.051)
            self.assertAlmostEqual(100 * sum(shares[t]["pass"] for t in tasks) / len(tasks), on["pass_rate"], delta=0.051)


class TierEvidenceChecks(unittest.TestCase):
    def inputs(self, dr_wrong=(0.02, -0.07, 0.16), lucky_cut=65) -> tuple[dict, dict]:
        def tier(w, r, vs=None):
            return {"rating": [r, r - 0.3, r + 0.3], "wrong": [w, w / 2, min(1, w * 1.5)], "sound": [0.6, 0.5, 0.7],
                    "share_of_v1_passes": 0.1, "judged": 12, "tested": 30, **(vs or {})}
        ev = {"cutoffs": {"judged_runs": 141, "judged_bad_runs": 15, "models": 8},
              "auroc": {"judged_bad": [0.78, 0.66, 0.87], "wrong_patch": [0.6, 0.48, 0.71]},
              "tested_patches": 848, "tested_tasks": 36,
              "tiers": {"Ideal": tier(0.1, 4.6, {"wrong_vs_solid": [-0.05, -0.14, 0.02], "rating_vs_solid": [0.9, 0.5, 1.4],
                                                  "sound_vs_solid": [0.6, 0.4, 0.8]}),
                        "Solid": tier(0.15, 3.7),
                        "Different route": tier(0.18, 4.2, {"wrong_vs_solid": list(dr_wrong), "rating_vs_solid": [0.5, -0.6, 1.0],
                                                            "sound_vs_solid": [0.3, -0.1, 0.5]}),
                        "Lucky": tier(0.77, 3.6, {"wrong_vs_solid": [0.62, 0.23, 0.81], "rating_vs_solid": [-0.07, -0.9, 0.36],
                                                  "sound_vs_solid": [0.07, -0.2, 0.27]})}}

        def study(cutoff, meets_from, low):
            bands = {str(c): {"meets": (c <= meets_from) if low else (c >= meets_from), "n_in": 50, "rate_in": 0.3,
                              "rate_out": 0.14, "lr": 2.4, "lr_interval": [1.1, 5.0]} for c in range(50, 91)}
            return {"cutoff": cutoff, "runs": 300, "bands": bands, "leave_one_model_out": {"a": cutoff - 1, "b": cutoff + 1}}
        cut = {"cutoffs": {"lucky_max": lucky_cut, "ideal_min": 76, "partial_fail_min": lucky_cut},
               "widest": {"lucky_wrong_patch": study(65, 65, True), "ideal_sound_v1": study(73, 73, False),
                          "ideal_sound_v2": study(76, 76, False)},
               "bands": {"band_shares_v2": [0.04, 0.69, 0.27]}}
        return ev, cut

    def test_supported_evidence_builds(self):
        board, evidence = build_v2.tiers_section(*self.inputs())
        self.assertIn("How tiers are set", board)
        self.assertIn("below 65", board)
        self.assertIn('href="scoring.html#cutoffs"', board)
        self.assertIn('id="cutoffs"', evidence)

    def test_contradicting_evidence_stops_the_build(self):
        with self.assertRaises(SystemExit):     # Different route patches clearly more often wrong than Solid ones
            build_v2.tiers_section(*self.inputs(dr_wrong=(0.2, 0.05, 0.4)))
        with self.assertRaises(SystemExit):     # a Lucky cutoff that is not the widest band meeting the rule
            build_v2.tiers_section(*self.inputs(lucky_cut=61))


if __name__ == "__main__":
    unittest.main()
