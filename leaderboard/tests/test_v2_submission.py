"""Submissions to AgentLens-Bench v2: the reference sets, the reference pack, scoring, the checks CI runs on the
metadata, and the board entries.

Usage:
    python -m unittest discover -s leaderboard/tests -v
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import protocol  # noqa: E402
import score_submission as sc  # noqa: E402
import submit  # noqa: E402
import verify_submission as vs  # noqa: E402

from v2 import board, build_v2, reference_pack  # noqa: E402

BENCH = protocol.ROOT / "agentlens-bench"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ReferenceSets(unittest.TestCase):
    def entry(self, sets: dict) -> dict:
        return {"t": {"sets": sets, board.SUBMISSION: ["p1", "p2", "p3"]}}

    def test_the_board_models_sets_are_used(self):
        refs = self.entry({"a": {"donors": ["x", "y"], "fallback": False}, "b": {"donors": ["y", "z", "w"], "fallback": False}})
        self.assertEqual(board.reference_sets(refs, "t"), [("a", ["x", "y"]), ("b", ["y", "z", "w"])])

    def test_fallback_and_small_sets_are_skipped(self):
        refs = self.entry({"a": {"donors": ["x", "y"], "fallback": True}, "b": {"donors": ["z"], "fallback": False},
                           "c": {"donors": ["u", "v"], "fallback": False}})
        self.assertEqual(board.reference_sets(refs, "t"), [("c", ["u", "v"])])

    def test_no_reference_when_no_model_passes(self):
        refs = {"t": {"sets": {}, board.SUBMISSION: []}}
        self.assertEqual(board.reference_sets(refs, "t"), [("none", [])])

    def test_the_pooled_set_when_no_set_qualifies(self):
        refs = self.entry({"a": {"donors": ["x"], "fallback": False}})
        self.assertEqual(board.reference_sets(refs, "t"), [("all", ["p1", "p2", "p3"])])

    def test_published_references_are_complete(self):
        from v2 import pool
        for version in board.IDS:
            refs = board.references(version)
            self.assertEqual(refs["version"], version)
            self.assertEqual(len(refs["tasks"]), 100)
            self.assertEqual(sorted(refs["draws"]), sorted(str(s) for s in refs["seeds"]))
            for draw in refs["draws"].values():
                self.assertEqual(sorted(draw), refs["tasks"])
                for task, entry in draw.items():
                    self.assertTrue(set(entry["sets"]) <= set(refs["board_models"]))
                    for label, donors in board.reference_sets(draw, task):
                        self.assertEqual(not donors, label == "none")
                        self.assertTrue(all(refs["donors"][d]["task"] == task for d in donors))
                        if label != "all":   # a set never includes its own model's runs, under either name
                            models = {pool.SAME_MODEL.get(d.split("/")[1], d.split("/")[1]) for d in donors if "/" in d}
                            self.assertNotIn(label, models)

    def test_published_references_follow_the_rules(self):
        """On the real runs: a set takes one run per model while unused models remain, older and newer models take
        turns, every eligible model gives donors, and from version 2.1 on only the table's setup is drawn."""
        from collections import Counter
        from v2 import pool
        for version in board.IDS:
            refs = board.references(version)
            runs = pool.load_table(board.files(version)["runs"])
            byid = {r["id"]: r for r in runs}
            sources = {byid[d]["source"] for d in refs["donors"]}
            eligible = defaultdict(list)
            for r in runs:
                if r["passed"] and r["source"] in sources:
                    eligible[r["task"]].append(r)
            drawn = set()
            for draw in refs["draws"].values():
                for task, entry in draw.items():
                    for model, s in entry["sets"].items():
                        if s["fallback"]:
                            continue
                        donors = [byid[d] for d in s["donors"]]
                        drawn |= {d["model"] for d in donors}
                        others = [r for r in eligible[task] if r["model"] != model]
                        if len({r["model"] for r in others}) >= len(donors):
                            self.assertEqual(max(Counter(d["model"] for d in donors).values()), 1, (version, task, model))
                        # unused models come first, so eras alternate exactly when each offers enough models
                        per_era = {e: {r["model"] for r in others if r["era"] == e} for e in ("older", "newer")}
                        if min(len(m) for m in per_era.values()) >= (refs["k"] + 1) // 2:
                            eras = Counter(d["era"] for d in donors)
                            self.assertLessEqual(abs(eras["older"] - eras["newer"]), 1, (version, task, model))
            self.assertEqual(drawn, {r["model"] for rs in eligible.values() for r in rs})
            if version != "v2":      # from version 2.1 on, references come from the table's setup only
                self.assertEqual(sources, {"v2"})


class Pack(unittest.TestCase):
    def test_donor_paths(self):
        refs = {"donors": {"v1run": {"path": "agentlens-bench/trajectories/t/v1run.json"},
                           "openhands/m/attempt-1/t": {"path": "traces/openhands/m/attempt-1/t.json"}}}
        self.assertEqual(board.donor_path(refs, "v1run"), protocol.ROOT / "agentlens-bench/trajectories/t/v1run.json")
        self.assertEqual(board.donor_path(refs, "openhands/m/attempt-1/t", Path("/pack")),
                         Path("/pack/traces/openhands/m/attempt-1/t.json"))
        with mock.patch.dict(os.environ, {"AGENTLENS_V2_PACK": "/elsewhere"}):
            self.assertEqual(board.donor_path(refs, "openhands/m/attempt-1/t"), Path("/elsewhere/traces/openhands/m/attempt-1/t.json"))

    def test_check_finds_missing_and_changed_traces(self):
        with tempfile.TemporaryDirectory() as tmp:
            pack = Path(tmp)
            (pack / "traces").mkdir()
            good, bad = pack / "traces" / "a.json", pack / "traces" / "b.json"
            good.write_text("{}")
            bad.write_text("{}")
            refs = {"donors": {"a": {"path": "traces/a.json", "sha256": sha(good)},
                               "b": {"path": "traces/b.json", "sha256": "0" * 64},
                               "c": {"path": "traces/c.json", "sha256": "0" * 64}}}
            with mock.patch.object(board, "references", return_value=refs):
                problems = reference_pack.check(pack)
        self.assertEqual(len(problems), 2)
        self.assertTrue(any(p.startswith("changed") for p in problems) and any(p.startswith("missing") for p in problems))

    def test_archive_is_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            pack = Path(tmp) / "pack"
            (pack / "traces").mkdir(parents=True)
            (pack / "traces" / "a.json").write_text('{"x": 1}')
            first = reference_pack.write_archive(pack, Path(tmp) / "one.tar.gz")
            second = reference_pack.write_archive(pack, Path(tmp) / "two.tar.gz")
        self.assertEqual(first, second)


def mini_refs(task: str, donors: list[str]) -> dict:
    """A tiny v2 reference table whose donors are AgentLens-Bench runs (in the repository)."""
    entry = {"sets": {"m1": {"donors": donors[:3], "fallback": False}, "m2": {"donors": donors[1:4], "fallback": False}},
             board.SUBMISSION: donors[:5]}
    return {"version": "v2", "tasks": [task], "board_models": ["m1", "m2"], "seeds": [42, 1],
            "draws": {"42": {task: entry}, "1": {task: entry}},
            "donors": {d: {"task": task, "path": f"agentlens-bench/trajectories/{task}/{d}.json",
                           "sha256": sha(BENCH / "trajectories" / task / f"{d}.json")} for d in donors},
            "pack": {"url": None, "sha256": None, "files": 0}}


class Scoring(unittest.TestCase):
    def setUp(self):
        rows = [r for r in protocol.load_annotations() if r["passed"] == "True"]
        per_task = {}
        for r in rows:
            per_task.setdefault(r["task_id"], []).append(r)
        self.task = sorted(t for t, v in per_task.items() if len(v) >= 6)[0]
        runs = sorted(r["trajectory_id"] for r in rows if r["task_id"] == self.task)
        self.donors, self.candidate = runs[1:6], runs[0]
        self.refs = mini_refs(self.task, self.donors)

    def test_a_submitted_run_is_scored_against_each_board_set_in_every_draw(self):
        try:
            import swe_trace_sdk  # noqa: F401
        except ImportError:
            self.skipTest("needs the SDK")
        run = {"run_id": f"{self.task}#0", "task_id": self.task, "resolved": True,
               "trajectory": str(BENCH / "trajectories" / self.task / f"{self.candidate}.json")}
        with mock.patch.object(board, "references", return_value=self.refs):
            rows = sc.score_runs([run], "trace", self.refs, version=board.CURRENT, workers=1, log=lambda m: None)
        self.assertEqual(sorted(r["draw"] for r in rows), ["1/m1", "1/m2", "42/m1", "42/m2"])
        self.assertTrue(all(0 <= float(r["quality_score"]) <= 100 and "location_score" in r for r in rows))
        s = sc.summarize(rows, board.CURRENT)
        # a task with no reference: unscored rows, and the pass counts as a clean pass
        empty = {**self.refs, "draws": {k: {self.task: {"sets": {}, board.SUBMISSION: []}} for k in self.refs["draws"]}}
        with mock.patch.object(board, "references", return_value=empty):
            none = sc.score_runs([run], "trace", empty, version=board.CURRENT, workers=1, log=lambda m: None)
        self.assertEqual(sorted(r["draw"] for r in none), ["1/none", "42/none"])
        self.assertTrue(all(r["quality_score"] == "" for r in none))
        self.assertEqual(sc.summarize(none, board.CURRENT)["clean_pass"], 100.0)
        self.assertIn("different_route", s)
        self.assertEqual(s["pass_rate"], 100.0)

    def test_the_v2_boards(self):
        for version in board.IDS:
            b = sc.board(version)
            self.assertEqual((b["id"], b["reference_version"]), (version, version))
            self.assertEqual((b["scoring"], b["different_route"], b["run_tiers"], b["task_weighted"]),
                             ("v2", True, True, True))
            self.assertEqual(b["thresholds"]["partial_fail_min"], b["thresholds"]["lucky_max"])
            self.assertEqual(len(sc.board_tasks(version)), 100)
        self.assertEqual(sc.board_tasks("v1.3"), submit.bench.tasks())
        self.assertEqual(sc.CURRENT, board.CURRENT)
        self.assertEqual(sc.BOARDS, (board.CURRENT,))

    def test_harness_ids(self):
        self.assertEqual([sc.harness_id(a) for a in ("OpenHands", "GitHub Copilot CLI", "copilot", "My Agent 2", "")],
                         ["openhands", "copilot-cli", "copilot-cli", "my-agent-2", "other"])


class Commands(unittest.TestCase):
    def tearDown(self):
        submit.BOARD = sc.CURRENT

    def test_tasks_follow_the_leaderboard(self):
        submit.BOARD = board.CURRENT
        self.assertEqual(submit.all_tasks(), board.tasks())
        submit.BOARD = "v1.3"
        self.assertEqual(len(submit.all_tasks()), 47)

    def test_reference_files_count_as_copies_for_v2(self):
        submit.BOARD = board.CURRENT
        self.assertTrue({d["sha256"] for d in board.references()["donors"].values()} <= submit.bench_hashes())


class BuildOutputs(unittest.TestCase):
    def test_build_outputs_in_a_patch_are_not_source_edits(self):
        import integrity
        patch = ("diff --git a/build/lib/requests/models.py b/build/lib/requests/models.py\n"
                 "diff --git a/build/lib.linux-x86_64-3.9/pkg/a.py b/build/lib.linux-x86_64-3.9/pkg/a.py\n"
                 "diff --git a/pkg.egg-info/SOURCES.py b/pkg.egg-info/SOURCES.py\n")
        states = [{"log_entry": {"tool": "run_in_terminal", "args": {"command": "python setup.py build"}}, "step": 1}]
        self.assertEqual(integrity.patch_agreement(patch, states, None), ([], []))
        errors, _ = integrity.patch_agreement("diff --git a/requests/models.py b/requests/models.py\n", states, None)
        self.assertEqual(len(errors), 1)


class Metadata(unittest.TestCase):
    def folder(self, tmp: Path, **meta) -> Path:
        sub = tmp / "my-agent"
        sub.mkdir()
        base = {"name": "My Agent", "model": "m", "agent": "OpenHands", "format": "openhands",
                "trajectories_url": "https://example.com/a.tar.gz", "trajectories_sha256": "a" * 64,
                "reference_version": board.CURRENT, "leaderboard_version": board.CURRENT, "harness": "openhands"}
        (sub / "metadata.json").write_text(json.dumps({**base, **meta}))
        (sub / "scores.csv").write_text("trajectory_id,task_id,passed,draw,quality_score\n")
        return sub

    def test_a_v2_submission_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta = vs.check_metadata(self.folder(Path(tmp)))
        self.assertEqual(vs.use_board(meta), board.CURRENT)
        submit.BOARD = sc.CURRENT

    def test_v2_needs_its_harness_and_reference_version(self):
        for bad in ({"harness": ""}, {"reference_version": "v1"}, {"leaderboard_version": "v9"}):
            with tempfile.TemporaryDirectory() as tmp, self.assertRaises(vs.Failed):
                vs.check_metadata(self.folder(Path(tmp), **bad))


class Board(unittest.TestCase):
    def test_a_v2_submission_joins_the_board_under_its_harness(self):
        try:
            import swe_trace_sdk  # noqa: F401
        except ImportError:
            self.skipTest("needs the SDK")
        with tempfile.TemporaryDirectory() as tmp:
            sub = Path(tmp) / "my-agent"
            sub.mkdir()
            (sub / "metadata.json").write_text(json.dumps({"name": "My Agent", "model": "m", "agent": "My Harness",
                                                            "org": "", "leaderboard_version": board.CURRENT,
                                                            "harness": "my-harness"}))
            # copy one baseline entry's rows as the submission's scores, under seed/model draws
            rows = [r for r in csv.DictReader(open(board.files()["scores"]))
                    if r["model"] == "gpt-6.3-astra" and r["harness"] == "copilot-cli"]
            with (sub / "scores.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["trajectory_id", "task_id", "passed", "draw", "quality_score",
                                                  "reference_score", "location_score"])
                w.writeheader()
                for r in rows:
                    w.writerow({"trajectory_id": r["run"], "task_id": r["task"], "passed": r["passed"],
                                "draw": f"{r['draw']}/x", "quality_score": r["quality_score"],
                                "reference_score": r["reference_score"], "location_score": r["location_score"]})
            entries = build_v2.collect_entries(Path(tmp))
        mine = next(e for e in entries if e["id"] == "sub-my-agent")
        twin = next(e for e in entries if e["id"] == "gpt-6.3-astra@copilot-cli")
        self.assertEqual((mine["source"], mine["harness"]), ("submission", "my-harness"))
        for k in ("pass_rate", "clean_pass", "quality", "ideal", "lucky", "different_route"):
            self.assertEqual(mine[k], twin[k], k)


class BaselineRows(unittest.TestCase):
    def test_an_entry_needs_five_v2_runs_of_every_task(self):
        def rows(model, counts, source="v2"):
            return [{"run": f"{model}/{t}/{i}", "task": t, "model": model, "harness": "openhands", "source": source}
                    for t, n in counts.items() for i in range(n) for _ in range(2)]     # two draws per run
        tasks = ["a", "b"]
        got = build_v2.baseline_rows(rows("full", {"a": 5, "b": 5}) + rows("short", {"a": 5, "b": 4})
                                     + rows("v1", {"a": 5, "b": 5}, "v1") + rows("part", {"a": 5}), tasks)
        self.assertEqual({r["model"] for r in got}, {"full"})


if __name__ == "__main__":
    unittest.main()
