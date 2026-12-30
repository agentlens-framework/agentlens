"""Properties every leaderboard version must keep, checked on real AgentLens-Bench runs.

These are rules, not expected numbers, so they hold for any version and any run:

  released versions reproduce   re-scoring a sample of baseline runs under every version in versions.json gives the
                                scores committed in its scores file, so a change meant for a new version cannot
                                quietly change a released one
  scores are deterministic      the same run scores the same under different Python hash seeds
  scores are 0-100              every quality, reference and location score
  the outcome is not scored     from version 1.1, passing or failing does not change a run's quality
  a run matches itself best     a run scores at least as high against references made of itself as against the
                                task's real references
  grouping commands is free     from version 1.2, running commands in one terminal call or in several gives the
                                same steps
  spelling the interpreter is   from version 1.2, `python` and `/opt/.../bin/python3.9` give the same score
  free

The sample is a few tasks chosen by a hash of their names (not by hand), with their baseline runs.

Usage (requires the SDK: pip install ./sdk):
    python -m unittest discover -s leaderboard/tests -v
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import subprocess
import sys
import unittest
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEADERBOARD = HERE.parent
sys.path.insert(0, str(LEADERBOARD))
logging.disable(logging.WARNING)

import protocol  # noqa: E402

VERSIONS = json.loads((LEADERBOARD / "versions.json").read_text(encoding="utf-8"))
SAMPLE_TASKS = 2         # tasks re-scored per version
SAMPLE_DRAW = "42"


def sample_tasks(n: int = SAMPLE_TASKS) -> list[str]:
    """n tasks chosen by a hash of their names: a fixed sample that nobody picked."""
    tasks = sorted({r["task_id"] for r in protocol.load_annotations()})
    return sorted(tasks, key=lambda t: hashlib.sha256(t.encode()).hexdigest())[:n]


def rows_of(task: str) -> list[dict]:
    return [r for r in protocol.load_annotations() if r["task_id"] == task]


def released_versions() -> list[dict]:
    # version 2 reproduces from its reference pack, which the tests do not download (v2/README.md)
    return [v for v in VERSIONS["versions"] if v.get("scores") and (LEADERBOARD / v["scores"]).is_file()]


def core_versions() -> list[str]:
    import scoring
    return [v for v in scoring.CORE_VERSIONS if any(x["id"] == v for x in VERSIONS["versions"])]


def load(task: str, trajectory_id: str):
    from swe_trace_sdk import trace as trace_api
    return trace_api.load(str(protocol.ROOT / "agentlens-bench" / "trajectories" / task / f"{trajectory_id}.json"),
                          format="trace")


class ReleasedVersionsReproduce(unittest.TestCase):
    def test_sample_rescores_to_the_committed_scores(self):
        import score
        refs = json.loads((LEADERBOARD / "references" / "v1.json").read_text(encoding="utf-8"))
        for version in released_versions():
            committed = defaultdict(dict)
            with (LEADERBOARD / version["scores"]).open(newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r["draw"] == SAMPLE_DRAW:
                        committed[r["task_id"]][r["trajectory_id"]] = r
            for task in sample_tasks():
                rows = score.score_unit((version["id"], SAMPLE_DRAW, task, refs["draws"][SAMPLE_DRAW], rows_of(task)))
                with self.subTest(version=version["id"], task=task):
                    self.assertEqual({r["trajectory_id"] for r in rows}, set(committed[task]))
                    for r in rows:
                        want = committed[task][r["trajectory_id"]]
                        for key in ("quality_score", "reference_score", "location_score"):
                            if key in want and want[key] != "":
                                self.assertAlmostEqual(float(r[key]), float(want[key]), places=6,
                                                       msg=f"{version['id']} {r['trajectory_id']} {key}")
                        for key in ("quality_score", "reference_score", "location_score"):
                            if r.get(key) not in (None, ""):
                                self.assertTrue(0 <= float(r[key]) <= 100, f"{key} out of range: {r[key]}")


class ScoringRules(unittest.TestCase):
    """Rules checked on one sampled task's runs, for every version that scores against a consensus core."""

    @classmethod
    def setUpClass(cls):
        import scoring
        cls.scoring = scoring
        cls.task = sample_tasks(1)[0]
        cls.rows = sorted(rows_of(cls.task), key=lambda r: r["trajectory_id"])
        refs = json.loads((LEADERBOARD / "references" / "v1.json").read_text(encoding="utf-8"))
        cls.draw = refs["draws"][SAMPLE_DRAW]

    def donors_for(self, row):
        donors, _ = protocol.reference_for(self.draw, self.task, row["model"], row["trajectory_id"])
        return [load(self.task, d) for d in donors]

    def test_outcome_is_not_scored(self):
        for version in core_versions():
            row = self.rows[0]
            ref = self.scoring.build_reference(version, self.donors_for(row), self.task)
            run = load(self.task, row["trajectory_id"])
            with self.subTest(version=version):
                self.assertEqual(self.scoring.score_parts(version, run, ref, True),
                                 self.scoring.score_parts(version, run, ref, False))

    def test_a_run_matches_itself_best(self):
        for version in core_versions():
            for row in self.rows[:3]:
                run = load(self.task, row["trajectory_id"])
                own = self.scoring.build_reference(version, [run, run, run], self.task)
                real = self.scoring.build_reference(version, self.donors_for(row), self.task)
                with self.subTest(version=version, run=row["trajectory_id"]):
                    self.assertGreaterEqual(self.scoring.reference_score(version, run, own, True),
                                            self.scoring.reference_score(version, run, real, True))

    def test_scores_do_not_depend_on_the_hash_seed(self):
        row = self.rows[0]
        code = ("import json, sys, logging; logging.disable(logging.WARNING); sys.path.insert(0, sys.argv[1]); "
                "import protocol, scoring; from swe_trace_sdk import trace as t; "
                "task, tid, model, version = sys.argv[2:6]; "
                "draw = json.load(open(sys.argv[1] + '/references/v1.json'))['draws']['42']; "
                "d, _ = protocol.reference_for(draw, task, model, tid); "
                "p = lambda x: str(protocol.ROOT / 'agentlens-bench' / 'trajectories' / task / (x + '.json')); "
                "ref = scoring.build_reference(version, [t.load(p(x), format='trace') for x in d], task); "
                "print(scoring.score_parts(version, t.load(p(tid), format='trace'), ref, True))")
        for version in core_versions():
            outs = set()
            for seed in ("1", "4242"):
                env = {**os.environ, "PYTHONHASHSEED": seed}
                outs.add(subprocess.run([sys.executable, "-c", code, str(LEADERBOARD), self.task, row["trajectory_id"],
                                         row["model"], version], env=env, check=True, capture_output=True,
                                        text=True).stdout.strip())
            with self.subTest(version=version):
                self.assertEqual(len(outs), 1, outs)


class TerminalSteps(unittest.TestCase):
    """From version 1.2: how commands are grouped into calls, and how the interpreter is spelled, do not matter."""

    @staticmethod
    def rebuilt(entries):
        from swe_trace_sdk._generator import TraceGenerator
        for i, e in enumerate(entries):
            e.index = i
        return TraceGenerator()._build_trace(entries, "test.json")

    @staticmethod
    def entries_of(run):
        import copy
        return [copy.deepcopy(s.log_entry) for s in sorted((s for s in run.states.values() if s.log_entry),
                                                            key=lambda s: s.step)]

    @staticmethod
    def steps(tr):
        out = []
        for s in sorted((s for s in tr.states.values() if s.log_entry), key=lambda s: s.step):
            a = s.log_entry.args or {}
            out.append((s.log_entry.tool, a.get("command") or a.get("filePath"), s.intent_stage))
        return out

    def versions(self):
        import scoring
        return [v for v in core_versions() if v not in ("v1.1",) and v in scoring.VERSIONS]

    def sample_runs(self):
        task = sample_tasks(1)[0]
        return task, [load(task, r["trajectory_id"]) for r in sorted(rows_of(task), key=lambda r: r["trajectory_id"])[:4]]

    def test_grouping_commands_into_one_call_gives_the_same_steps(self):
        import scoring
        _, runs = self.sample_runs()
        for run in runs:
            entries = self.entries_of(run)
            pairs = [i for i in range(len(entries) - 1)
                     if entries[i].tool == entries[i + 1].tool == "run_in_terminal"
                     and "<<" not in (entries[i].args or {}).get("command", "") + (entries[i + 1].args or {}).get("command", "")
                     and not (entries[i].args or {}).get("is_input") and not (entries[i + 1].args or {}).get("is_input")]
            if not pairs:
                continue
            i = pairs[0]
            joined = self.entries_of(run)
            first, second = joined[i], joined.pop(i + 1)
            first.args = {**(first.args or {}), "command": f"{first.args['command']} && {second.args['command']}"}
            for version in self.versions():
                with self.subTest(version=version, run=run.metadata.get("source_file")):
                    self.assertEqual(self.steps(scoring._prepare(version, self.rebuilt(joined))),
                                     self.steps(scoring._prepare(version, self.rebuilt(entries))))

    def test_spelling_the_interpreter_does_not_change_the_score(self):
        import re

        import scoring
        task, runs = self.sample_runs()
        donors = runs[1:]
        run = runs[0]
        entries = self.entries_of(run)
        spelled = self.entries_of(run)
        for e in spelled:
            if e.tool == "run_in_terminal" and (e.args or {}).get("command"):
                e.args = {**e.args, "command": re.sub(r"(?<![\w/.-])python3?(?=\s)", "/opt/miniconda3/envs/testbed/bin/python3.9",
                                                      e.args["command"])}
        if all((a.args or {}).get("command") == (b.args or {}).get("command") for a, b in zip(entries, spelled)):
            self.skipTest("the sampled run never calls python")
        for version in self.versions():
            ref = scoring.build_reference(version, donors, task)
            with self.subTest(version=version):
                self.assertEqual(scoring.reference_score(version, self.rebuilt(spelled), ref, True),
                                 scoring.reference_score(version, self.rebuilt(entries), ref, True))


if __name__ == "__main__":
    unittest.main()
