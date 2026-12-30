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


def entry(rows: list[dict], route: bool, tasks=None) -> dict:
    return build.build_entry("e", rows, {}, {}, TH, True, tasks or sorted({r["task_id"] for r in rows}), different_route=route)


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
            off, on = entry(rows, False, tasks), entry(rows, True, tasks)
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
            on = entry(rows, True, tasks)
            shares = build_v2.task_shares(rows, TH)
            self.assertAlmostEqual(100 * sum(shares[t]["clean"] for t in tasks) / len(tasks), on["clean_pass"], delta=0.051)
            self.assertAlmostEqual(100 * sum(shares[t]["pass"] for t in tasks) / len(tasks), on["pass_rate"], delta=0.051)


class TierEvidenceChecks(unittest.TestCase):
    def evidence(self, **dr_wrong) -> dict:
        tier = lambda w, r=4.0, vs=None: {"rating": [r, r - 0.3, r + 0.3], "wrong": [w, w / 2, w * 1.5],  # noqa: E731
                                           "share_of_v1_passes": 0.1, "judged": 10, "tested": 50,
                                           **({} if vs is None else {"wrong_vs_solid": vs[0], "rating_vs_solid": vs[1]})}
        return {"cutoffs": {"youden_lucky_max": [64, 58, 70], "judged_runs": 141, "judged_bad_runs": 15, "models": 8,
                            "v13_shares": {"lucky": 0.1, "ideal": 0.13, "partial_fail": 0.5}},
                "auroc": {"judged_bad": [0.78, 0.66, 0.87], "wrong_patch": [0.55, 0.45, 0.68]},
                "tested_patches": 800, "tested_tasks": 36,
                "tiers": {"Ideal": tier(0.12, 4.4, ([-0.02, -0.08, 0.04], [0.5, 0.2, 0.9])),
                          "Solid": tier(0.15, 3.9),
                          "Different route": tier(0.14, 3.95, (dr_wrong.get("vs", [-0.01, -0.09, 0.1]), [0.05, -1, 0.7])),
                          "Lucky": tier(0.45, 3.5, ([0.3, 0.04, 0.6], [-0.4, -1.1, 0.01]))}}

    def test_supported_evidence_builds(self):
        html = build_v2.tiers_section(self.evidence(), {"lucky_max": 62, "ideal_min": 81, "partial_fail_min": 62})
        self.assertIn("How tiers are set", html)

    def test_contradicting_evidence_stops_the_build(self):
        with self.assertRaises(SystemExit):     # Different route patches clearly more often wrong than Solid ones
            build_v2.tiers_section(self.evidence(vs=[0.2, 0.05, 0.4]), {"lucky_max": 62, "ideal_min": 81, "partial_fail_min": 62})
        with self.assertRaises(SystemExit):     # the share-matched cutoff outside the blind-review interval
            build_v2.tiers_section(self.evidence(), {"lucky_max": 50, "ideal_min": 81, "partial_fail_min": 62})


if __name__ == "__main__":
    unittest.main()
