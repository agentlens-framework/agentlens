"""The AgentLens-Bench v2 reference rules (leaderboard/v2/references.py), checked as properties on generated runs.

Usage:
    python -m unittest discover -s leaderboard/tests -v
"""

from __future__ import annotations

import random
import sys
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from v2 import references  # noqa: E402


def runs_for(task: str, spec: dict, rng: random.Random) -> list[dict]:
    """spec: {(model, era, harness): number of passing runs}."""
    out = []
    for (model, era, harness), n in spec.items():
        for i in range(n):
            out.append({"id": f"{harness}/{model}/{i}/{task}", "task": task, "model": model, "era": era,
                        "harness": harness, "passed": True})
    rng.shuffle(out)
    return out


OLD = [f"old-{i}" for i in range(6)]
NEW = [f"new-{i}" for i in range(4)]


def full_task(task="t", rng=None):
    rng = rng or random.Random(0)
    spec = {(m, "older", "openhands"): 3 for m in OLD}
    spec[("old-0", "older", "copilot-cli")] = 4          # one older model also ran on the other harness
    for m in NEW:
        spec[(m, "newer", "openhands")] = 3
        spec[(m, "newer", "copilot-cli")] = 3
    return runs_for(task, spec, rng)


class ReferenceRules(unittest.TestCase):
    def test_never_its_own_model(self):
        runs = full_task()
        for model in OLD + NEW:
            for seed in references.SEEDS:
                donors, fallback = references.select(runs, model, seed, "t")
                self.assertFalse(fallback)
                self.assertEqual(len(donors), references.K)
                self.assertNotIn(model, {d["model"] for d in donors})

    def test_eras_alternate(self):
        runs = full_task()
        for model in OLD + NEW + [None]:
            for seed in references.SEEDS:
                donors, _ = references.select(runs, model, seed, "t")
                eras = Counter(d["era"] for d in donors)
                self.assertLessEqual(abs(eras["older"] - eras["newer"]), 1, (model, seed, eras))

    def test_the_first_era_is_not_always_the_same(self):
        runs = full_task()
        first = {references.select(runs, None, seed, task)[0][0]["era"] for seed in references.SEEDS for task in "abcdefgh"}
        self.assertEqual(first, {"older", "newer"})

    def test_harnesses_alternate_where_both_have_several_models(self):
        runs = full_task()
        for model in OLD + NEW:
            for seed in references.SEEDS:
                donors, _ = references.select(runs, model, seed, "t", k=8)
                newer = Counter(d["harness"] for d in donors if d["era"] == "newer")
                self.assertLessEqual(abs(newer["openhands"] - newer["copilot-cli"]), 1, (model, seed, newer))

    def test_one_model_does_not_take_a_harness_turn(self):
        # older era: only old-0 ran on copilot-cli, so the older runs are drawn as one group
        runs = full_task()
        counts = Counter()
        for seed in references.SEEDS:
            for task in "abcdefghij":
                donors, _ = references.select(full_task(task, random.Random(seed)), "new-0", seed, task)
                counts.update(d["model"] for d in donors if d["era"] == "older")
        self.assertLess(counts["old-0"], sum(counts.values()) / 2)
        self.assertTrue(runs)

    def test_one_run_per_model_before_any_second(self):
        runs = full_task()
        for seed in references.SEEDS:
            donors, _ = references.select(runs, None, seed, "t", k=10)
            self.assertEqual(len({d["model"] for d in donors}), 10)

    def test_newer_only_task(self):
        rng = random.Random(1)
        spec = {(m, "newer", h): 2 for m in NEW for h in ("openhands", "copilot-cli")}
        runs = runs_for("n", spec, rng)
        for seed in references.SEEDS:
            donors, fallback = references.select(runs, "new-1", seed, "n")
            self.assertFalse(fallback)
            self.assertEqual(len(donors), references.K)
            self.assertNotIn("new-1", {d["model"] for d in donors})
            h = Counter(d["harness"] for d in donors)
            self.assertLessEqual(abs(h["openhands"] - h["copilot-cli"]), 1)

    def test_deterministic_and_shared_order(self):
        runs = full_task()
        again = list(reversed(runs))
        for seed in references.SEEDS:
            a = [d["id"] for d in references.select(runs, "new-2", seed, "t")[0]]
            b = [d["id"] for d in references.select(again, "new-2", seed, "t")[0]]
            self.assertEqual(a, b)

    def test_fallback_when_too_few_other_runs(self):
        runs = runs_for("f", {("solo", "newer", "openhands"): 3, ("other", "older", "openhands"): 1}, random.Random(2))
        donors, fallback = references.select(runs, "solo", 42, "f")
        self.assertTrue(fallback)
        self.assertIn("solo", {d["model"] for d in donors})
        donors, fallback = references.select(runs, "other", 42, "f")
        self.assertFalse(fallback)
        self.assertEqual({d["model"] for d in donors}, {"solo"})

    def test_only_the_given_donors_are_drawn_and_every_model_is_scored(self):
        runs = full_task()
        old_setup = runs_for("t", {("v1-only", "older", "openhands"): 4}, random.Random(3))
        tab = references.table(runs + old_setup, donors=runs)
        for seed, draw in tab.items():
            self.assertIn("v1-only", draw["t"])                       # its runs are scored...
            for entry in draw["t"].values():                          # ...but never drawn
                self.assertFalse({d for d in entry["donors"] if d.startswith("openhands/v1-only/")})


class ReferenceOptions(unittest.TestCase):
    def test_the_scored_run_is_never_its_own_donor(self):
        runs = runs_for("f", {("solo", "newer", "openhands"): 3, ("other", "older", "openhands"): 1}, random.Random(2))
        own = next(r["id"] for r in runs if r["model"] == "solo")
        for seed in references.SEEDS:
            donors, fallback = references.select(runs, "solo", seed, "f", exclude=frozenset({own}))
            self.assertTrue(fallback)
            self.assertNotIn(own, {d["id"] for d in donors})

    def test_run_order_takes_runs_as_they_come(self):
        runs = full_task()
        for seed in references.SEEDS:
            donors, _ = references.select(runs, "new-0", seed, "t", one_per_model=False)
            self.assertEqual(len(donors), references.K)
            self.assertNotIn("new-0", {d["model"] for d in donors})
            eras = Counter(d["era"] for d in donors)
            self.assertLessEqual(abs(eras["older"] - eras["newer"]), 1)


if __name__ == "__main__":
    unittest.main()
