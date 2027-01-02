"""Tests for the submission tools (submit.py, verify_submission.py).

They use two small AgentLens-Bench tasks, with trajectories altered so they are
not byte copies of the benchmark runs, and take a few seconds.

Usage (requires the SDK: pip install ./sdk):
    python -m unittest discover -s leaderboard/tests -v
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import protocol  # noqa: E402
import score_submission as sc  # noqa: E402
import submit  # noqa: E402
import verify_submission as vs  # noqa: E402

TASKS = ("psf__requests-1766", "django__django-11066")
# The fixtures use 1-2 runs per task; CheckTests.test_runs_per_task checks the exact-count rule
submit.RUNS_PER_TASK = 0
BENCH = protocol.ROOT / "agentlens-bench"


# These tests exercise the submission pipeline on version 1 fixtures (the AgentLens-Bench runs), so they run it as
# version 1.3, the last version 1 leaderboard; test_v2_submission.py covers version 2.
_ON_V13 = []


def setUpModule():
    _ON_V13[:] = [mock.patch.object(submit, "BOARD", "v1.3"), mock.patch.object(sc, "BOARDS", ("v1.3", "v2"))]
    for patch in _ON_V13:
        patch.start()


def tearDownModule():
    for patch in _ON_V13:
        patch.stop()


def not_a_copy(d: dict, marker: str = "1") -> dict:
    """Mark a benchmark trace as a test copy, in its first step too: a run that takes exactly the steps of a
    reference run is rejected as a copy (integrity.py), and so are two runs that take the same steps."""
    d.setdefault("metadata", {})["test_copy"] = True
    for s in d["states"].values():
        e = s.get("log_entry")
        if isinstance(e, dict) and isinstance(e.get("args"), dict):
            e["args"]["test_copy"] = marker
            break
    return d


def make_runs(root: Path, per_task: int = 2) -> Path:
    """A runs.csv with altered copies of benchmark traces for TASKS."""
    rows = [r for r in protocol.load_annotations() if r["task_id"] in TASKS]
    out = []
    for task in TASKS:
        for r in [r for r in rows if r["task_id"] == task][:per_task]:
            d = not_a_copy(json.loads((BENCH / "trajectories" / task / f"{r['trajectory_id']}.json").read_text(encoding="utf-8")))
            dst = root / "runs" / task / f"{r['trajectory_id']}.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps(d), encoding="utf-8")
            out.append([task, str(dst.relative_to(root)), r["passed"]])
    path = root / "runs.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "trajectory", "resolved"])
        w.writerows(out)
    return path


class CheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.runs = make_runs(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def rewrite(self, fn):
        with self.runs.open(newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        fn(rows)
        with self.runs.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)

    def test_valid_runs_pass(self):
        res, runs = submit.check_runs(self.runs, "trace", tasks=set(TASKS))
        self.assertTrue(res.ok, res.errors)
        self.assertEqual(len(runs), 4)

    def test_runs_per_task(self):
        try:
            submit.RUNS_PER_TASK = 2
            res, _ = submit.check_runs(self.runs, "trace", tasks=set(TASKS))
            self.assertTrue(res.ok, res.errors)
            submit.RUNS_PER_TASK = 3
            res, _ = submit.check_runs(self.runs, "trace", tasks=set(TASKS))
            self.assertTrue(any("exactly 3 runs" in e for e in res.errors), res.errors)
        finally:
            submit.RUNS_PER_TASK = 0

    def test_missing_task(self):
        res, _ = submit.check_runs(self.runs, "trace", tasks=set(TASKS) | {"astropy__astropy-13236"})
        self.assertTrue(any("have no runs" in e for e in res.errors))

    def test_missing_file_and_duplicate(self):
        self.rewrite(lambda rows: rows.append([rows[1][0], rows[1][1], rows[1][2]]))
        res, _ = submit.check_runs(self.runs, "trace", tasks=set(TASKS))
        self.assertTrue(any("more than once" in e for e in res.errors))
        self.rewrite(lambda rows: rows[1].__setitem__(1, "runs/nope.json"))
        res, _ = submit.check_runs(self.runs, "trace", tasks=set(TASKS))
        self.assertTrue(any("file not found" in e for e in res.errors))

    def test_bad_outcome(self):
        self.rewrite(lambda rows: rows[1].__setitem__(2, "maybe"))
        res, _ = submit.check_runs(self.runs, "trace", tasks=set(TASKS))
        self.assertTrue(any("resolved must be true or false" in e for e in res.errors))

    def test_benchmark_copy_rejected(self):
        task = TASKS[0]
        tid = next(r["trajectory_id"] for r in protocol.load_annotations() if r["task_id"] == task)
        shutil.copy(BENCH / "trajectories" / task / f"{tid}.json", self.tmp / "copy.json")
        self.rewrite(lambda rows: rows.append([task, "copy.json", "true"]))
        res, _ = submit.check_runs(self.runs, "trace", tasks=set(TASKS))
        self.assertTrue(any("copies of AgentLens-Bench runs" in e for e in res.errors))


def make_attempts(root: Path) -> tuple[Path, dict]:
    """A runs folder with two attempts, laid out as harnesses write them, and the expected outcomes."""
    rows = [r for r in protocol.load_annotations() if r["task_id"] in TASKS]
    expected = {}
    for k, attempt in enumerate(("attempt-1", "attempt-2")):
        folder = root / "runs" / attempt
        folder.mkdir(parents=True)
        resolved = []
        for task in TASKS:
            r = [r for r in rows if r["task_id"] == task][k]
            d = not_a_copy(json.loads((BENCH / "trajectories" / task / f"{r['trajectory_id']}.json").read_text(encoding="utf-8")))
            if k == 0:  # flat: <task_id>.json
                (folder / f"{task}.json").write_text(json.dumps(d), encoding="utf-8")
            else:  # nested, as OpenHands writes: <task_id>-logs/output/trajectories/trajectory.json
                nested = folder / f"{task}-logs" / "output" / "trajectories"
                nested.mkdir(parents=True)
                (nested / "trajectory.json").write_text(json.dumps(d), encoding="utf-8")
            ok = r["passed"] == "True" and not (k == 1 and task == TASKS[0])  # one unresolved run
            expected[(attempt, task)] = ok
            if ok:
                resolved.append(task)
        report = ({"resolved_ids": resolved, "unresolved_ids": []} if k == 0
                  else {t: {"resolved": t in resolved} for t in TASKS})
        (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
    return root / "runs", expected


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_attempt_folders_are_discovered(self):
        runs_dir, expected = make_attempts(self.tmp)
        res, runs = submit.check_runs(runs_dir, tasks=set(TASKS))
        self.assertTrue(res.ok, res.errors)
        self.assertEqual(len(runs), 4)
        self.assertEqual({r["format"] for r in runs}, {"trace"})
        self.assertEqual({(r["attempt"], r["task_id"]): r["resolved"] for r in runs}, expected)

    def test_single_attempt_folder(self):
        runs_dir = make_attempts(self.tmp)[0] / "attempt-1"
        runs = submit.discover_runs(runs_dir, list(TASKS))
        self.assertEqual(len(runs), 2)

    def test_missing_report_is_an_error(self):
        (self.tmp / "empty").mkdir()
        res, _ = submit.check_runs(self.tmp / "empty", tasks=set(TASKS))
        self.assertTrue(any("no SWE-bench harness report" in e for e in res.errors))

    def test_task_id_prefix_does_not_match_another_task(self):
        folder = self.tmp / "a"
        (folder / "django__django-108801").mkdir(parents=True)
        (folder / "django__django-108801" / "trajectory.json").write_text("[]", encoding="utf-8")
        self.assertIsNone(submit._find_trajectory(folder, "django__django-10880"))

    def test_detect_format(self):
        cases = {"openhands": [{"id": 1}], "atif": {"schema_version": "ATIF-v1.6", "steps": []},
                 "trace": {"states": {}, "transitions": []}}
        copilot = self.tmp / "events.jsonl"
        copilot.write_text(json.dumps({"type": "session.start", "data": {"sessionId": "s"}, "id": "e1"}) + "\n", encoding="utf-8")
        self.assertEqual(submit.detect_format(copilot), "copilot")
        for fmt, data in cases.items():
            path = self.tmp / f"{fmt}.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(submit.detect_format(path), fmt)
        (self.tmp / "bad.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            submit.detect_format(self.tmp / "bad.json")


class UploadAndPrTests(unittest.TestCase):
    def test_hf_upload_returns_resolve_url(self):
        import types
        from unittest import mock

        calls = []
        api = types.SimpleNamespace(create_repo=lambda *a, **k: calls.append(("create", a, k)),
                                    upload_file=lambda **k: calls.append(("upload", k)))
        fake = types.ModuleType("huggingface_hub")
        fake.HfApi = lambda: api
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake}):
            url = submit.upload(Path("my-agent-trajectories.tar.gz"), "hf:me/agentlens-runs", "agentlens-my-agent")
        self.assertEqual(url, "https://huggingface.co/datasets/me/agentlens-runs/resolve/main/my-agent-trajectories.tar.gz")
        self.assertEqual(calls[1][1]["repo_type"], "dataset")

    def test_bad_upload_target(self):
        with self.assertRaises(SystemExit):
            submit.upload(Path("x.tar.gz"), "s3:bucket", "t")

    def test_open_pr_dry_run(self):
        import contextlib
        import types

        tmp = Path(tempfile.mkdtemp(dir=HERE.parent))
        try:
            sub = tmp / "my-agent"
            sub.mkdir()
            (sub / "scores.csv").write_text("x\n", encoding="utf-8")
            (sub / "metadata.json").write_text(json.dumps({"name": "My Agent", "model": "m", "agent": "a",
                                                           "trajectories_url": "https://example.org/t.tar.gz"}), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = submit.cmd_open_pr(types.SimpleNamespace(folder=sub, dry_run=True))
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("gh repo fork agentlens-framework/agentlens", out)
            self.assertIn("gh pr create --repo agentlens-framework/agentlens", out)
        finally:
            shutil.rmtree(tmp)


STUB_HARNESS = """
import argparse, json, pathlib
ap = argparse.ArgumentParser()
ap.add_argument("--dataset_name"); ap.add_argument("--predictions_path"); ap.add_argument("--instance_ids", nargs="+")
ap.add_argument("--run_id"); ap.add_argument("--max_workers"); ap.add_argument("--report_dir"); ap.add_argument("--modal")
a = ap.parse_args()
assert a.dataset_name == "SWE-bench/SWE-bench_Verified"
preds = [json.loads(l) for l in open(a.predictions_path) if l.strip()]
resolved = [p["instance_id"] for p in preds if "FIX" in p["model_patch"]]
name = preds[0]["model_name_or_path"].replace("/", "__")
pathlib.Path(a.report_dir, f"{name}.{a.run_id}.json").write_text(json.dumps({"resolved_ids": resolved, "submitted_ids": a.instance_ids}))
"""


class EvaluateTests(unittest.TestCase):
    """evaluate and publish, with a stand-in for the SWE-bench harness (no Docker needed)."""

    def setUp(self):
        from unittest import mock

        self.tmp = Path(tempfile.mkdtemp())
        stub = self.tmp / "stub" / "swebench" / "harness"
        stub.mkdir(parents=True)
        (stub.parent / "__init__.py").write_text("", encoding="utf-8")
        (stub / "__init__.py").write_text("", encoding="utf-8")
        (stub / "run_evaluation.py").write_text(STUB_HARNESS, encoding="utf-8")
        sys.path.insert(0, str(self.tmp / "stub"))
        self.env = {**__import__("os").environ, "PYTHONPATH": str(self.tmp / "stub")}
        import common
        self.patches = [mock.patch.object(common, "ensure_docker", lambda: None),
                        mock.patch.object(submit, "all_tasks", lambda: sorted(TASKS))]
        for p in self.patches:
            p.start()
        runs_dir, _ = make_attempts(self.tmp)
        for attempt in runs_dir.iterdir():
            (attempt / "report.json").unlink()
        a1, a2 = runs_dir / "attempt-1", runs_dir / "attempt-2"
        # attempt-1: predictions.jsonl, including an instance outside the benchmark
        (a1 / "predictions.jsonl").write_text("\n".join(json.dumps(x) for x in [
            {"instance_id": TASKS[0], "model_patch": "diff FIX", "model_name_or_path": "org/model"},
            {"instance_id": TASKS[1], "model_patch": "diff nope", "model_name_or_path": "org/model"},
            {"instance_id": "other__repo-1", "model_patch": "diff FIX", "model_name_or_path": "org/model"}]), encoding="utf-8")
        # attempt-2: one .patch file per task
        (a2 / f"{TASKS[0]}.patch").write_text("diff nope", encoding="utf-8")
        (a2 / f"{TASKS[1]}.diff").write_text("diff FIX", encoding="utf-8")
        self.runs = runs_dir

    def tearDown(self):
        for p in self.patches:
            p.stop()
        sys.path.remove(str(self.tmp / "stub"))
        sys.modules.pop("swebench", None)
        shutil.rmtree(self.tmp)

    def test_evaluate_writes_reports(self):
        done = submit.evaluate(self.runs, install=False, env=self.env)
        self.assertEqual(len(done), 2)
        self.assertEqual(submit.read_report(self.runs / "attempt-1" / "report.json"), {TASKS[0]})
        self.assertEqual(submit.read_report(self.runs / "attempt-2" / "report.json"), {TASKS[1]})
        res, runs = submit.check_runs(self.runs, tasks=set(TASKS))
        self.assertTrue(res.ok, res.errors)
        self.assertEqual({(r["attempt"], r["task_id"]): r["resolved"] for r in runs},
                         {("attempt-1", TASKS[0]): True, ("attempt-1", TASKS[1]): False,
                          ("attempt-2", TASKS[0]): False, ("attempt-2", TASKS[1]): True})
        # Evaluated attempts are skipped the next time
        self.assertEqual(submit.evaluate(self.runs, install=False, env=self.env), [])

    def test_runs_added_later_are_evaluated(self):
        a2 = self.runs / "attempt-2"
        late = a2 / f"{TASKS[1]}.diff"
        patch = late.read_text(encoding="utf-8")
        late.unlink()                                   # attempt-2's second task failed at first...
        self.assertEqual(submit.evaluate(self.runs, install=False, env=self.env), [self.runs / "attempt-1", a2])
        self.assertEqual(submit.read_report(a2 / "report.json"), set())
        late.write_text(patch, encoding="utf-8")        # ...and was retried later
        self.assertEqual(submit.evaluate(self.runs, install=False, env=self.env), [a2])
        self.assertEqual(submit.read_report(a2 / "report.json"), {TASKS[1]})

    def test_missing_patches(self):
        (self.runs / "attempt-1" / "predictions.jsonl").unlink()
        with self.assertRaises(SystemExit) as e:
            submit.evaluate(self.runs, install=False, env=self.env)
        self.assertIn("no patches found", str(e.exception))

    def test_publish_uses_the_saved_scores(self):
        import contextlib
        import types
        from unittest import mock

        submit.evaluate(self.runs, install=False, env=self.env)
        with contextlib.redirect_stdout(io.StringIO()):
            res, runs = submit.check_runs(self.runs)
            submit.score_cached(runs, "trace", self.runs)
        out = self.tmp / "sub" / "my-agent"
        args = types.SimpleNamespace(runs=self.runs, format="auto", name="My Agent", model="m", agent="a", org="",
                                     upload=None, trajectories_url="https://example.org/t.tar.gz", logs_url="",
                                     out=out, archive=self.tmp / "t.tar.gz", yes=True)
        opened = []
        with mock.patch.object(submit.sc, "score_runs", side_effect=AssertionError("should reuse saved scores")), \
                mock.patch.object(submit, "cmd_open_pr", lambda a: opened.append(a.folder) or 0), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = submit.cmd_publish(args)
        self.assertEqual(rc, 0)
        self.assertEqual(opened, [out])
        meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual((meta["runs"], meta["format"]), (4, "trace"))

    def test_publish_needs_evaluated_runs(self):
        import contextlib
        import types

        args = types.SimpleNamespace(runs=self.runs, name="x", out=None)
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(submit.cmd_publish(args), 1)
        self.assertIn("not evaluated", err.getvalue())


FAKE_AGENT = """
import json, pathlib, sys
task, out, attempt, source = sys.argv[1:5]
d = json.loads(pathlib.Path(source, task + ".json").read_text())
d.setdefault("metadata", {})["attempt"] = attempt
for s in d["states"].values():   # each attempt takes slightly different steps, as real attempts do
    if isinstance(s.get("log_entry"), dict) and isinstance(s["log_entry"].get("args"), dict):
        s["log_entry"]["args"]["attempt"] = attempt
        break
pathlib.Path(out, "trajectory.json").write_text(json.dumps(d))
pathlib.Path(out, "patch.diff").write_text("diff FIX" if task.startswith("psf") else "diff nope")
"""


class RunTests(EvaluateTests):
    """submit.py run: the agent loop, evaluation and scoring."""

    def setUp(self):
        super().setUp()
        self.src = self.tmp / "src"
        self.src.mkdir()
        rows = protocol.load_annotations()
        for task in TASKS:
            tid = next(r["trajectory_id"] for r in rows if r["task_id"] == task)
            shutil.copy(BENCH / "trajectories" / task / f"{tid}.json", self.src / f"{task}.json")
        (self.tmp / "agent.py").write_text(FAKE_AGENT, encoding="utf-8")
        self.out = self.tmp / "agent-runs"

    def run_cmd(self, **extra):
        import contextlib
        import types
        from unittest import mock

        cmd = ["--", sys.executable, str(self.tmp / "agent.py"), "{task_id}", "{output_dir}", "{attempt}", str(self.src)]
        args = types.SimpleNamespace(runs=self.out, attempts=2, jobs=2, workers=1, modal=False, cmd=cmd,
                                     from_openhands=None, openhands=False, **extra)
        real = submit.evaluate
        buf = io.StringIO()
        with mock.patch.object(submit, "evaluate", lambda root, **k: real(root, install=False, env=self.env, tasks=k.get("tasks"))), \
                contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            rc = submit.cmd_run(args)
        return rc, buf.getvalue()

    def test_run_end_to_end(self):
        from unittest import mock

        rc, out = self.run_cmd()
        self.assertEqual(rc, 0, out)
        self.assertIn("4 runs to do", out)
        self.assertIn("pass rate 50.0%", out)
        for k in (1, 2):
            self.assertTrue((self.out / f"attempt-{k}" / TASKS[0] / "trajectory.json").is_file())
            self.assertEqual(submit.read_report(self.out / f"attempt-{k}" / "report.json"), {TASKS[0]})
        # A second run does no agent work and reuses the saved scores
        with mock.patch.object(submit.sc, "score_runs", side_effect=AssertionError("should reuse saved scores")):
            rc, out = self.run_cmd()
        self.assertEqual(rc, 0, out)
        self.assertIn("0 runs to do", out)

    def test_smoke_test_on_a_few_tasks(self):
        try:
            submit.RUNS_PER_TASK = 5   # the real rule; a smoke test is exempt from it
            rc, out = self.run_cmd(tasks=TASKS[1])
        finally:
            submit.RUNS_PER_TASK = 0
        self.assertEqual(rc, 0, out)
        self.assertIn("2 runs to do (2 attempt(s) x 1 tasks", out)
        self.assertIn("Smoke test on 1 task(s)", out)
        self.assertFalse((self.out / "attempt-1" / TASKS[0]).exists())
        with self.assertRaises(SystemExit):
            submit.select_tasks("not-a-task")


def v1_history(task: str, marker: str = "") -> list:
    """A small OpenHands V1 (Software Agent SDK) event history, shaped as in output.jsonl."""
    def ev(kind, i, **kw):
        return {"id": f"uuid-{i}", "timestamp": f"2026-12-01T00:00:{i:02d}", "kind": kind, **kw}

    def act(i, tool, action, call):
        return ev("ActionEvent", i, source="agent", tool_name=tool, tool_call_id=call, action=action,
                  thought=[{"type": "text", "text": f"step {i} {marker}"}],
                  tool_call={"id": call, "name": tool, "arguments": json.dumps(action)})

    def obs(i, tool, action_id, call, text, error=False):
        return ev("ObservationEvent", i, source="environment", tool_name=tool, tool_call_id=call, action_id=action_id,
                  observation={"content": [{"type": "text", "text": text}], "is_error": error, "kind": "Observation"})

    return [
        ev("SystemPromptEvent", 0, source="agent", system_prompt={"type": "text", "text": "You are OpenHands."}, tools=[]),
        ev("MessageEvent", 1, source="user", llm_message={"role": "user", "content": [{"type": "text", "text": f"Fix the issue in {task}"}]}),
        ev("ConversationStateUpdateEvent", 2, source="environment", key="execution_status", value="running"),
        act(3, "terminal", {"command": "grep -rn 'def merge' /testbed/src", "is_input": False, "kind": "TerminalAction"}, "c1"),
        obs(4, "terminal", "uuid-3", "c1", "/testbed/src/merge.py:10:def merge(a, b):"),
        act(5, "file_editor", {"command": "view", "path": "/testbed/src/merge.py", "kind": "FileEditorAction"}, "c2"),
        obs(6, "file_editor", "uuid-5", "c2", "Here's the result of running `cat -n` on /testbed/src/merge.py"),
        act(7, "file_editor", {"command": "str_replace", "path": "/testbed/src/merge.py", "old_str": "return a",
                               "new_str": "return a + b", "kind": "FileEditorAction"}, "c3"),
        obs(8, "file_editor", "uuid-7", "c3", "The file /testbed/src/merge.py has been edited."),
        ev("Condensation", 9, source="environment", forgotten_event_ids=["uuid-3"], summary="earlier steps"),
        act(10, "think", {"thought": "Now verify.", "kind": "ThinkAction"}, "c4"),
        obs(11, "think", "uuid-10", "c4", "Your thought has been logged."),
        act(12, "terminal", {"command": "cd /testbed && python -m pytest tests/test_merge.py", "kind": "TerminalAction"}, "c5"),
        ev("AgentErrorEvent", 13, source="agent", tool_call_id="c5", error="timeout"),
        act(14, "finish", {"message": "Done.", "kind": "FinishAction"}, "c6"),
    ]


class OpenHandsV1Tests(unittest.TestCase):
    """The SDK reads OpenHands V1 histories (current OpenHands) as it reads V0 trajectories."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_v1_history_is_converted(self):
        from swe_trace_sdk import trace as trace_api

        path = self.tmp / "v1.json"
        path.write_text(json.dumps(v1_history("demo__demo-1")), encoding="utf-8")
        self.assertEqual(submit.detect_format(path), "openhands")
        t = trace_api.load(str(path), format="openhands")
        steps = [s for s in sorted(t.states.values(), key=lambda s: s.step) if s.log_entry]
        self.assertEqual([s.tool_used for s in steps],
                         ["run_in_terminal", "read_file", "replace_string_in_file", "think", "run_in_terminal"])
        self.assertEqual(t.metadata["task_description"], "Fix the issue in demo__demo-1")
        self.assertEqual(t.metadata["compaction_count"], 1)
        self.assertEqual(steps[1].log_entry.args["filePath"], "/src/merge.py")  # same form as V0 trajectories
        self.assertTrue(steps[2].log_entry.response.startswith("The file was edited successfully"))
        self.assertIn("def merge", steps[0].log_entry.response)
        self.assertEqual(steps[4].log_entry.response, "timeout")

    def test_output_jsonl_line_is_accepted(self):
        from swe_trace_sdk import trace as trace_api

        path = self.tmp / "line.json"
        path.write_text(json.dumps({"instance_id": "demo__demo-1", "history": v1_history("demo__demo-1")}), encoding="utf-8")
        self.assertEqual(len([s for s in trace_api.load(str(path), format="openhands").states.values() if s.log_entry]), 5)

    def test_v0_trajectories_are_unchanged(self):
        from swe_trace_sdk.models import Trace

        v0 = [{"id": 1, "action": "run", "args": {"command": "ls"}, "timestamp": "t"},
              {"id": 2, "cause": 1, "observation": "run", "content": "a.py"}]
        path = self.tmp / "v0.json"
        path.write_text(json.dumps(v0), encoding="utf-8")
        from swe_trace_sdk import trace as trace_api
        t = trace_api.load(str(path), format="openhands")
        self.assertIsInstance(t, Trace)
        self.assertEqual([s.tool_used for s in t.states.values() if s.log_entry], ["run_in_terminal"])


def copilot_journal(path: Path, root: str = "/testbed") -> Path:
    """A Copilot CLI events.jsonl for django__django-10880 that makes the known one-space fix with apply_patch."""
    n = iter(range(1, 1000))

    def ev(type_, data, **env):
        return {"type": type_, "data": data, "id": f"e{next(n)}", "timestamp": "2026-12-18T00:00:00Z", "parentId": None, **env}

    def call(cid, name, args, content, **done):
        return [ev("tool.execution_start", {"toolCallId": cid, "toolName": name, "arguments": args}),
                ev("tool.execution_complete", {"toolCallId": cid, "success": True, "result": {"content": content}, **done})]

    patch = ("*** Begin Patch\n*** Update File: django/db/models/aggregates.py\n@@\n"
             "-        extra_context['distinct'] = 'DISTINCT' if self.distinct else ''\n"
             "+        extra_context['distinct'] = 'DISTINCT ' if self.distinct else ''\n*** End Patch\n")
    events = [ev("session.start", {"sessionId": "s", "copilotVersion": "1.0.128", "producer": "copilot-agent",
                                   "context": {"cwd": root, "gitRoot": root}}),
              ev("user.message", {"content": "Query syntax error with condition and distinct combination"}),
              *call("c1", "rg", {"pattern": "DISTINCT", "paths": [f"{root}/django/db/models"]}, "aggregates.py:71"),
              *call("c2", "view", {"path": f"{root}/django/db/models/aggregates.py"}, "class Aggregate(Func): ..."),
              *call("c3", "apply_patch", patch, "Modified 1 file(s)",
                    fileEdits=[{"path": f"{root}/django/db/models/aggregates.py", "kind": "edit"}]),
              *call("c4", "bash", {"command": f"cd {root} && ./tests/runtests.py aggregation"}, "OK",
                    shellExecution={"exitCode": 0})]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return path


class CopilotTests(unittest.TestCase):
    """Copilot CLI sessions (events.jsonl) go through the same checks and scoring as other harnesses."""

    TASK = "django__django-10880"

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_found_and_detected(self):
        attempt = self.tmp / "attempt-1"
        journal = copilot_journal(attempt / self.TASK / "copilot-home" / "session-state" / "s" / "events.jsonl")
        (attempt / self.TASK / "copilot-home" / "config.json").write_text("{}", encoding="utf-8")
        self.assertEqual(submit._find_trajectory(attempt, self.TASK), journal)
        self.assertEqual(submit.detect_format(journal), "copilot")
        flat = copilot_journal(self.tmp / "attempt-2" / f"{self.TASK}.jsonl")
        self.assertEqual(submit._find_trajectory(self.tmp / "attempt-2", self.TASK), flat)
        chat = self.tmp / "chat-export-logs.json"
        chat.write_text(json.dumps({"prompts": []}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "chatlog trajectories are not accepted"):
            submit.detect_format(chat)

    def test_split_session_log_rejected(self):
        attempt = self.tmp / "runs" / "attempt-1"
        journal = copilot_journal(attempt / self.TASK / "events.jsonl")
        lines = journal.read_text(encoding="utf-8").splitlines(keepends=True)
        (journal.parent / "events.1.jsonl").write_text("".join(lines[:3]), encoding="utf-8")
        link = {"type": "session.journal_link", "data": {"previousFile": "events.1.jsonl"}, "id": "link"}
        journal.write_text(json.dumps(link) + "\n" + "".join(lines[3:]), encoding="utf-8")
        (attempt / "report.json").write_text(json.dumps({"resolved_ids": [self.TASK]}), encoding="utf-8")
        res, _ = submit.check_runs(self.tmp / "runs", tasks={self.TASK})
        self.assertTrue(any("split over several files" in e for e in res.errors), res.errors)

    def test_edit_location_is_the_function(self):
        import edits
        import scoring
        from swe_trace_sdk import trace as trace_api

        for root in ("/testbed", "/workspace/django"):
            t = trace_api.load(str(copilot_journal(self.tmp / root.strip("/") / "events.jsonl", root)), format="copilot")
            self.assertEqual(edits.edit_loci(scoring.trace_states(t), self.TASK),
                             {("django/db/models/aggregates.py", "Aggregate.as_sql")}, root)

    def test_checked_scored_packaged_and_verified(self):
        attempt = self.tmp / "runs" / "attempt-1"
        copilot_journal(attempt / self.TASK / "events.jsonl")
        (attempt / "report.json").write_text(json.dumps({"resolved_ids": [self.TASK]}), encoding="utf-8")
        res, runs = submit.check_runs(self.tmp / "runs", tasks={self.TASK})
        self.assertTrue(res.ok, res.errors)
        self.assertEqual([r["format"] for r in runs], ["copilot"])

        rows = sc.score_runs(runs, "copilot", log=lambda *_: None, version=submit.BOARD)
        self.assertEqual({float(r["location_score"]) for r in rows}, {100.0})
        self.assertTrue(all(0 <= float(r["quality_score"]) <= 100 for r in rows))

        archive = self.tmp / "t.tar.gz"
        digest = submit.build_archive(runs, archive)
        with tarfile.open(archive, "r:gz") as tar:
            self.assertIn(f"trajectories/{self.TASK}/run1.jsonl", tar.getnames())
        sub = self.tmp / "copilot-agent"
        sub.mkdir()
        sc.write_scores(sub / "scores.csv", rows)
        meta = {"name": "Copilot", "model": "m", "agent": "Copilot CLI", "format": "copilot",
                "reference_version": protocol.VERSION, "leaderboard_version": submit.BOARD,
                "trajectories_url": "https://example.org/t.tar.gz", "trajectories_sha256": digest}
        (sub / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        rep = vs.verify_one(sub, archive, 64, log=lambda *_: None, tasks={self.TASK})
        self.assertTrue(rep["ok"], rep["checks"])


FAKE_UV = """#!/usr/bin/env python3
import json, pathlib, sys
args = sys.argv[1:]
log = pathlib.Path(__file__).with_name("uv.log")
log.write_text(log.read_text() + " ".join(args) + "\\n" if log.exists() else " ".join(args) + "\\n")
if "swebench-infer" in args:
    get = lambda f: args[args.index(f) + 1]
    tasks = pathlib.Path(get("--select")).read_text().split()
    out = pathlib.Path(get("--output-dir"), "princeton-nlp", "SWE-bench_Verified-test",
                       "m_sdk_abc_maxiter_" + get("--max-iterations") + "_N_" + get("--note"))
    out.mkdir(parents=True, exist_ok=True)
    marker = get("--note")
    lines = []
    for t in tasks:
        hist = json.loads(pathlib.Path(__file__).with_name("history.json").read_text().replace("MARKER", marker + t))
        lines.append(json.dumps({"instance_id": t, "attempt": 1, "history": hist,
                                 "test_result": {"git_patch": "diff FIX" if t.startswith("psf") else "diff nope"}}))
    (out / "output.jsonl").write_text("\\n".join(lines) + "\\n")
"""


class OpenHandsResumeTests(unittest.TestCase):
    def test_unfinished_instances_are_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            f = out / "output.critic_attempt_1.jsonl"
            f.write_text("".join(json.dumps({"instance_id": i, "error": e}) + "\n"
                                 for i, e in (("a", None), ("b", "RateLimitError"), ("c", None))), encoding="utf-8")
            self.assertEqual(submit.forget_unfinished(out, {"a", "c"}), 1)
            self.assertEqual([json.loads(ln)["instance_id"] for ln in f.read_text(encoding="utf-8").splitlines()], ["a", "c"])
            self.assertEqual(len((out / "output.critic_attempt_1.jsonl.bak").read_text(encoding="utf-8").splitlines()), 3)
            self.assertEqual(submit.forget_unfinished(out, {"a", "c"}), 0)


class OpenHandsPathTests(unittest.TestCase):
    """Runs from the current OpenHands harness (repository at /workspace/<repo>) read like the reference runs."""

    def test_workspace_paths_and_conda_setup(self):
        from swe_trace_sdk._generator_openhands import _normalize_args
        edit = _normalize_args("replace_string_in_file", {"path": "/workspace/astropy/astropy/table/table.py"}, "edit")
        self.assertEqual(edit["filePath"], "/astropy/table/table.py")
        cmd = _normalize_args("run_in_terminal", {"command": "cd /workspace/astropy && source /opt/miniconda3/etc/profile.d/"
                                                             "conda.sh ; conda activate testbed && python repro.py"}, "run")
        self.assertEqual(cmd["command"], "cd /testbed && python repro.py")
        self.assertEqual(_normalize_args("read_file", {"path": "/testbed/astropy/io/x.py"}, "read")["filePath"], "/astropy/io/x.py")
        import edits
        self.assertEqual(edits.norm(edit["filePath"]), "astropy/table/table.py")
        self.assertTrue(edits.is_scratch(_normalize_args("create_file", {"path": "/workspace/astropy/repro.py"}, "edit")["filePath"]))


class OpenHandsRunTests(EvaluateTests):
    """submit.py run --openhands / --from-openhands, with a stand-in for OpenHands (fake uv) and the harness."""

    def setUp(self):
        super().setUp()
        from unittest import mock

        bin_dir = self.tmp / "bin"
        bin_dir.mkdir()
        (bin_dir / "uv").write_text(FAKE_UV, encoding="utf-8")
        (bin_dir / "uv").chmod(0o755)
        (bin_dir / "history.json").write_text(json.dumps(v1_history("MARKER", "MARKER")), encoding="utf-8")
        self.uv_log = bin_dir / "uv.log"
        self.checkout = self.tmp / "openhands-benchmarks"
        self.checkout.mkdir()
        (self.checkout / "pyproject.toml").write_text("", encoding="utf-8")
        self.llm = self.tmp / "llm.json"
        self.llm.write_text(json.dumps({"model": "anthropic/test", "api_key": "x"}), encoding="utf-8")
        self.path_patch = mock.patch.dict(__import__("os").environ, {"PATH": f"{bin_dir}:" + __import__("os").environ["PATH"]})
        self.path_patch.start()
        self.out = self.tmp / "oh-runs"

    def tearDown(self):
        self.path_patch.stop()
        super().tearDown()

    def cmd(self, **kw):
        import contextlib
        import types
        from unittest import mock

        base = dict(runs=self.out, attempts=2, jobs=2, workers=1, modal=False, cmd=[], from_openhands=None,
                    openhands=True, llm_config=self.llm, workspace="docker", max_iterations=100,
                    openhands_dir=self.checkout)
        base.update(kw)
        real = submit.evaluate
        buf = io.StringIO()
        with mock.patch.object(submit, "evaluate", lambda root, **k: real(root, install=False, env=self.env, tasks=k.get("tasks"))), \
                contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            rc = submit.cmd_run(types.SimpleNamespace(**base))
        return rc, buf.getvalue()

    def test_openhands_run_end_to_end(self):
        rc, out = self.cmd()
        self.assertEqual(rc, 0, out)
        calls = self.uv_log.read_text().splitlines()
        self.assertEqual(sum("build_images" in c for c in calls), 1)
        infer = [c for c in calls if "swebench-infer" in c]
        self.assertEqual(len(infer), 2)
        for k, c in enumerate(infer, 1):
            for part in ("--dataset princeton-nlp/SWE-bench_Verified", "--workspace docker", "--max-iterations 100",
                         "--n-critic-runs 1", f"--note attempt-{k}", "--num-workers 2"):
                self.assertIn(part, c)
        for k in (1, 2):
            self.assertTrue((self.out / f"attempt-{k}" / TASKS[0] / "trajectory.json").is_file())
            self.assertEqual(submit.read_report(self.out / f"attempt-{k}" / "report.json"), {TASKS[0]})
        info = json.loads((self.out / "agentlens-run.json").read_text(encoding="utf-8"))
        self.assertEqual((info["harness"], info["max_iterations"]), ("OpenHands", 100))
        self.assertIn("pass rate 50.0%", out)
        # Nothing is rerun the second time
        rc, out = self.cmd()
        self.assertEqual(rc, 0, out)
        self.assertEqual(len([c for c in self.uv_log.read_text().splitlines() if "swebench-infer" in c]), 2)

    def test_publish_after_openhands_records_the_harness(self):
        import contextlib
        import types
        from unittest import mock

        self.assertEqual(self.cmd(attempts=1)[0], 0)
        out = self.tmp / "sub" / "my-agent"
        args = types.SimpleNamespace(runs=self.out, format="auto", name="My Agent", model="m", agent=None, org="",
                                     upload=None, trajectories_url="https://example.org/t.tar.gz", logs_url="",
                                     out=out, archive=self.tmp / "t.tar.gz", yes=True)
        with mock.patch.object(submit, "cmd_open_pr", lambda a: 0), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(submit.cmd_publish(args), 0)
        meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["agent"], "OpenHands")
        self.assertEqual(meta["run"]["max_iterations"], 100)

    def test_from_openhands_imports_existing_outputs(self):
        self.cmd(attempts=1)   # produce output.jsonl files with the stand-in
        outputs = sorted((self.out / ".openhands" / "outputs").rglob("output.jsonl"))
        target = self.tmp / "imported"
        rc, out = self.cmd(runs=target, openhands=False, from_openhands=outputs)
        self.assertEqual(rc, 0, out)
        self.assertIn("imported 2 of 2 runs as attempt 1", out)
        self.assertTrue((target / "attempt-1" / TASKS[1] / "patch.diff").is_file())

    def test_missing_llm_config(self):
        with self.assertRaises(SystemExit):
            self.cmd(llm_config=self.tmp / "nope.json")


class VersionTests(unittest.TestCase):
    """Leaderboard versions: registry, scoring rules and reproducibility."""

    def test_registry(self):
        versions = json.loads((HERE.parent / "versions.json").read_text(encoding="utf-8"))
        ids = [v["id"] for v in versions["versions"]]
        self.assertIn(versions["current"], ids)
        self.assertEqual(sc.CURRENT, versions["current"])
        for v in versions["versions"]:
            if v.get("board") == "v2":   # a version 2.x keeps its scores, cutoffs and references in results/ and references/
                from v2 import board
                for key in ("scores", "cutoffs", "runs", "evidence", "references"):
                    self.assertTrue(board.files(v["id"])[key].is_file(), board.files(v["id"])[key])
                th = board.config(v["id"])["thresholds"]
                self.assertLess(th["lucky_max"], th["ideal_min"])
                self.assertTrue(v["changes"])
                continue
            self.assertTrue((HERE.parent / v["scores"]).is_file(), v["scores"])
            self.assertLess(v["thresholds"]["lucky_max"], v["thresholds"]["ideal_min"])

    def test_v11_score_is_reproducible_and_bounded(self):
        import subprocess
        import scoring

        code = (
            "import json, sys; sys.path.insert(0, %r); import protocol, scoring; "
            "from swe_trace_sdk import trace as T; "
            "refs = json.load(open(%r))['draws']['42']; task = %r; "
            "rows = [r for r in protocol.load_annotations() if r['task_id'] == task][:3]; "
            "d = %r + '/' + task; L = lambda t: T.load(d + '/' + t + '.json', format='trace'); out = []\n"
            "for r in rows:\n"
            "    donors, _ = protocol.reference_for(refs, task, r['model'], r['trajectory_id'])\n"
            "    out.append(scoring.score_run('v1.1', L(r['trajectory_id']), [L(x) for x in donors], r['passed'] == 'True'))\n"
            "print(out)"
        ) % (str(HERE.parent), str(HERE.parent / "references" / "v1.json"), TASKS[0], str(BENCH / "trajectories"))
        runs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                               env={**__import__("os").environ, "PYTHONHASHSEED": seed}).stdout for seed in ("1", "2")}
        self.assertEqual(len(runs), 1, runs)
        scores = json.loads(runs.pop())
        self.assertTrue(all(0 <= x <= 100 for x in scores))

    def test_unknown_version(self):
        import scoring

        with self.assertRaises(ValueError):
            scoring.build_reference("v9", [])

    def test_core_steps_are_semantic_consensus(self):
        """Core steps are taken by >= 2 donors and do not lump different kinds of command together."""
        import scoring
        from swe_trace_sdk import trace as trace_api

        refs = json.loads((HERE.parent / "references" / "v1.json").read_text(encoding="utf-8"))["draws"]["42"]
        task = "astropy__astropy-13236"
        donors = [trace_api.load(str(BENCH / "trajectories" / task / f"{d}.json"), format="trace") for d in refs[task]["_submission"]]
        ref = scoring.build_reference("v1.1", donors)
        normalized = {f"d{i}": scoring.normalize_terminal_labels(d) for i, d in enumerate(donors)}
        support = scoring.semantic_support(ref.merged, normalized)
        for sid in ref.core.states:
            if sid != ref.core.initial_state:
                self.assertGreaterEqual(len(support[sid]), 2, sid)
        self.assertIn(ref.info["fallback"], ("", "terminals from one donor", "merged PTA"))


class TableTests(unittest.TestCase):
    """Leaderboard columns: clean pass rate and Unlucky fails, per draw and averaged."""

    TH = {"ideal_min": 78, "lucky_max": 58, "partial_fail_min": 57}

    def rows(self):
        # two draws; runs a, b pass, c, d, e fail
        scores = {"a": ("True", 80, 70), "b": ("True", 50, 60), "c": ("False", 85, 90),
                  "d": ("False", 79, 40), "e": ("False", 10, 20)}
        return [{"trajectory_id": t, "task_id": f"task-{t}", "passed": p, "draw": str(d), "quality_score": str(q[d])}
                for t, (p, *q) in scores.items() for d in (0, 1)]

    def test_entry(self):
        import build
        e = build.build_entry("m", self.rows(), {}, {}, self.TH, unlucky_fail=True)
        # clean passes: draw 0 a (b is Lucky) = 1/5, draw 1 a and b = 2/5
        self.assertAlmostEqual(e["clean_pass"], 30.0)
        # Unlucky fails: draw 0 c and d = 2/3, draw 1 c = 1/3
        self.assertAlmostEqual(e["unlucky_fail"], 50.0)
        # listed only when in the Ideal band in most draws (d is in one of two)
        self.assertEqual(e["unlucky_tasks"], [["task-c", 1]])
        c = e["counts"]
        self.assertEqual(c["unlucky_fail"] + c["partial_fail"] + c["off_track"], c["failing"])
        self.assertAlmostEqual(sum(e["shares"][k] for k in ("unlucky_fail", "partial_fail", "off_track")), 100.0, places=0)
        self.assertIsNone(build.build_entry("m", self.rows(), {}, {}, self.TH)["unlucky_fail"])

    def test_every_task_counts_equally(self):
        import build
        th = self.TH
        # task x: 1 clean pass; task y: 4 failures; task z: not run
        rows = [{"trajectory_id": "x1", "task_id": "x", "passed": "True", "draw": "0", "quality_score": "70"}] + \
               [{"trajectory_id": f"y{i}", "task_id": "y", "passed": "False", "draw": "0", "quality_score": "20"} for i in range(4)]
        pooled = build.build_entry("m", rows, {}, {}, th, unlucky_fail=True)
        balanced = build.build_entry("m", rows, {}, {}, th, unlucky_fail=True, all_tasks=["x", "y", "z"])
        self.assertAlmostEqual(pooled["pass_rate"], 20.0)
        self.assertAlmostEqual(pooled["clean_pass"], 20.0)
        self.assertAlmostEqual(balanced["pass_rate"], 33.3)          # 1 of 3 tasks
        self.assertAlmostEqual(balanced["clean_pass"], 33.3)
        self.assertEqual(balanced["tasks_not_run"], ["z"])
        self.assertAlmostEqual(balanced["shares"]["off_track"], 100.0)
        # with the same number of runs on every task, both agree
        even = [{"trajectory_id": f"{t}{i}", "task_id": t, "passed": str(i < n), "draw": "0", "quality_score": "70"}
                for t, n in (("x", 1), ("y", 3)) for i in range(4)]
        a = build.build_entry("m", even, {}, {}, th, True)
        b = build.build_entry("m", even, {}, {}, th, True, ["x", "y"])
        for k in ("pass_rate", "clean_pass", "quality", "lucky", "unlucky_fail"):
            self.assertAlmostEqual(a[k], b[k])

    def test_submission_sets_are_averaged_within_a_seed(self):
        import build
        # task x: one clean pass, scored against 2 reference sets; task y: one fail, against only 1 set
        rows = [{"trajectory_id": "x1", "task_id": "x", "passed": "True", "draw": f"1/{m}", "quality_score": "70"} for m in ("a", "b")] + \
               [{"trajectory_id": "y1", "task_id": "y", "passed": "False", "draw": "1/a", "quality_score": "20"}]
        e = build.build_entry("s", rows, {}, {}, self.TH, True, ["x", "y"])
        self.assertAlmostEqual(e["clean_pass"], 50.0)     # each task counts once, whatever its number of sets
        self.assertEqual(e["draws"], 1)
        self.assertEqual((e["counts"]["passing"], e["counts"]["failing"]), (1, 1))
        self.assertAlmostEqual(sum(e["hist"]), 1.0)

    def test_summary_matches_the_table(self):
        import build
        rows = self.rows()
        s, e = sc.summarize(rows, submit.BOARD), build.build_entry("m", rows, {}, {}, self.TH, unlucky_fail=True)
        if sc.thresholds(submit.BOARD) == self.TH:
            self.assertAlmostEqual(s["clean_pass"], e["clean_pass"])
            self.assertAlmostEqual(s["unlucky_fail"], e["unlucky_fail"])
        self.assertIn("clean pass rate", submit.summary_text(s))


class SubmissionReferenceTests(unittest.TestCase):
    """A submission is scored against the baseline models' own reference sets, averaged."""

    def test_sets_are_the_baseline_sets(self):
        model_of = {r["trajectory_id"]: r["model"] for r in protocol.load_annotations()}
        for draw in sc.load_references(submit.BOARD)["draws"].values():
            for task, t in draw.items():
                for left_out, donors in protocol.submission_references(t):
                    if left_out == "all":
                        self.assertEqual(donors, t[protocol.SUBMISSION])
                        continue
                    self.assertEqual(donors, t["by_model"][left_out])
                    self.assertGreaterEqual(len(donors), protocol.MIN_DONORS)
                    self.assertNotIn(left_out, {model_of[d] for d in donors})

    def test_spread_is_across_seeds(self):
        import build
        th = {"ideal_min": 78, "lucky_max": 58, "partial_fail_min": 57}
        rows = [{"trajectory_id": "a", "task_id": "t", "passed": "True", "draw": f"{seed}/{m}", "quality_score": str(q)}
                for seed, base in (("1", 60), ("2", 70)) for m, q in (("x", base - 5), ("y", base + 5))]
        e = build.build_entry("s", rows, {}, {}, th, unlucky_fail=True)
        self.assertEqual(e["draws"], 2)
        self.assertAlmostEqual(e["quality"], 65.0)


class EditsTests(unittest.TestCase):
    """Edit detection and function-level edit-location agreement (edits.py)."""

    @staticmethod
    def st(tool, **args):
        return {"tool_used": tool, "log_entry": {"tool": tool, "args": args}}

    def test_paths(self):
        import edits
        self.assertEqual(edits.norm("/agent/workspace/local/testbed/sklearn/x.py"), "sklearn/x.py")
        for path in ("django/contrib/admin/checks.py", "django/views/debug.py", "setup.py"):
            self.assertTrue(edits.is_source(path), path)
        for path in ("reproduce.py", "final_verification.py", "/tmp/r.py",
                     "/opt/miniconda3/envs/testbed/lib/python3.9/site-packages/docutils/x.py"):
            self.assertFalse(edits.is_source(path), path)
        self.assertTrue(edits.is_test("tests/admin_checks/tests.py"))

    def test_script_edits_are_detected(self):
        import edits
        cmd = "cd /testbed && python - <<'PY'\nfrom pathlib import Path\np = Path('src/flask/blueprints.py')\np.write_text(p.read_text())\nPY"
        self.assertEqual(edits.shell_writes(cmd), {"src/flask/blueprints.py"})
        self.assertEqual(edits.shell_writes("sed -i 's/a/b/' django/db/models.py"), {"django/db/models.py"})

    def test_function_is_resolved_from_the_base_source(self):
        import edits
        task = "django__django-11066"
        edit = self.st("replace_string_in_file", filePath="/django/contrib/contenttypes/management/__init__.py",
                       oldString="content_type.save(update_fields={'model'})",
                       newString="content_type.save(using=db, update_fields={'model'})")
        self.assertEqual(edits.edit_loci([edit], task),
                         {("django/contrib/contenttypes/management/__init__.py", "RenameContentType._rename")})
        # without the snapshot only the file is known
        self.assertEqual(edits.edit_loci([edit], None), {("django/contrib/contenttypes/management/__init__.py", None)})

    def test_footprint_location_score(self):
        import edits
        fix_a = {("m.py", "f"), ("m.py", "g")}
        fix_b = {("n.py", "h")}
        footprints = [fix_a, fix_a, fix_b]
        self.assertEqual(edits.location_score(fix_b, footprints), 100.0)                       # one known fix
        self.assertEqual(edits.location_score(fix_a | fix_b, footprints), 100.0)               # a combination
        self.assertEqual(edits.location_score({("m.py", "f"), ("z.py", "q")}, footprints), 75.0)  # f exactly, g same file; extras free
        self.assertEqual(edits.location_score({("m.py", "other")}, footprints), 50.0)          # right file only
        self.assertEqual(edits.location_score({("m.py", None)}, footprints), 100.0)            # file known, function not
        self.assertEqual(edits.location_score({("z.py", "q")}, footprints), 0.0)
        self.assertIsNone(edits.location_score(set(), footprints))

    def test_call_graph_neighbours_get_partial_credit(self):
        """In matplotlib-14623, _AxesBase.set_xlim calls the locator's nonsingular()."""
        import edits
        task = "matplotlib__matplotlib-14623"
        fix_a = {("lib/matplotlib/ticker.py", "LogLocator.nonsingular")}
        run = {("lib/matplotlib/axes/_base.py", "_AxesBase.set_xlim")}
        self.assertEqual(edits.location_score(run, [fix_a], task), 75.0)
        self.assertEqual(edits.location_score(run, [fix_a], None), 0.0)   # no source snapshot: no call graph


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_archive_is_reproducible(self):
        runs = sc.read_runs(make_runs(self.tmp))
        a = submit.build_archive(runs, self.tmp / "a.tar.gz")
        b = submit.build_archive(runs, self.tmp / "b.tar.gz")
        self.assertEqual(a, b)
        with tarfile.open(self.tmp / "a.tar.gz") as tar:
            names = tar.getnames()
        self.assertEqual(names[0], "runs.csv")
        self.assertIn(f"trajectories/{TASKS[0]}/run1.json", names)

    def _tar(self, name: str, kind: str = "file") -> Path:
        path = self.tmp / f"{kind}.tar.gz"
        with tarfile.open(path, "w:gz") as tar:
            info = tarfile.TarInfo(name)
            if kind == "symlink":
                info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
                tar.addfile(info)
            else:
                info.size = 2
                tar.addfile(info, io.BytesIO(b"{}"))
        return path

    def test_safe_extract_rejects_unsafe_entries(self):
        for name, kind in (("../evil.json", "file"), ("/abs.json", "abs"), ("link.json", "symlink")):
            with self.assertRaises(vs.Failed, msg=name):
                vs.safe_extract(self._tar(name, kind), self.tmp / "out", 1 << 20)


class SelectTests(unittest.TestCase):
    def test_select(self):
        self.assertEqual(vs.select(["leaderboard/submissions/my-agent/metadata.json",
                                    "leaderboard/submissions/my-agent/scores.csv"]), ["my-agent"])
        for bad in (["leaderboard/build.py", "leaderboard/submissions/a/metadata.json"],
                    ["leaderboard/submissions/Bad Name/metadata.json"],
                    ["leaderboard/submissions/a/b/c.json"]):
            with self.assertRaises(vs.Failed):
                vs.select(bad)

    def test_select_runs_without_the_sdk(self):
        # CI runs "select" before installing the SDK (leaderboard-verify.yml)
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            changed = Path(tmp) / "changed.txt"
            changed.write_text("leaderboard/submissions/my-agent/metadata.json\n", encoding="utf-8")
            code = ("import runpy, sys; sys.modules['swe_trace_sdk'] = None; "
                    f"sys.path.insert(0, {str(HERE.parent)!r}); "
                    f"sys.argv = ['verify_submission.py', 'select', {str(changed)!r}]; "
                    f"runpy.run_path({str(HERE.parent / 'verify_submission.py')!r}, run_name='__main__')")
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "my-agent")


class VerifyTests(unittest.TestCase):
    """prepare, then verify honest and tampered submissions."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        runs = sc.read_runs(make_runs(cls.tmp, per_task=1))
        cls.archive = cls.tmp / "t.tar.gz"
        digest = submit.build_archive(runs, cls.archive)
        cls.sub = cls.tmp / "test-agent"
        cls.sub.mkdir()
        rows = sc.score_runs(runs, "trace", log=lambda *_: None, version=submit.BOARD)
        sc.write_scores(cls.sub / "scores.csv", rows)
        cls.meta = {"name": "Test", "model": "m", "agent": "a", "format": "trace", "reference_version": protocol.VERSION,
                    "leaderboard_version": submit.BOARD,
                    "trajectories_url": "https://example.org/t.tar.gz", "trajectories_sha256": digest}
        (cls.sub / "metadata.json").write_text(json.dumps(cls.meta), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def verify(self):
        return vs.verify_one(self.sub, self.archive, 64, log=lambda *_: None, tasks=set(TASKS))

    def test_honest_submission_verifies(self):
        rep = self.verify()
        self.assertTrue(rep["ok"], rep["checks"])
        with (self.sub / "scores.csv").open(newline="", encoding="utf-8") as f:
            draws = {r["draw"] for r in csv.DictReader(f)}
        self.assertTrue(all("/" in d for d in draws), draws)   # "<seed>/<left-out model>"
        self.assertGreater(len(draws), 5)
        rep["rank"] = {"rank": 2, "clean_pass": 2, "quality": 5, "pass": 3, "of": 9, "ideal": 10.0, "lucky": 5.0}
        text = vs.markdown([rep])
        self.assertIn("clean pass rate", text)
        self.assertIn("rank 2 of 9 on the leaderboard", text)

    def test_tampered_scores_fail(self):
        path = self.sub / "scores.csv"
        original = path.read_text(encoding="utf-8")
        rows = list(csv.DictReader(io.StringIO(original)))
        rows[0]["quality_score"] = str(float(rows[0]["quality_score"]) + 5)
        try:
            with path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            rep = self.verify()
            self.assertFalse(rep["ok"])
            self.assertIn("differ from scores.csv", rep["checks"][-1][2])
        finally:
            path.write_text(original, encoding="utf-8")

    def test_wrong_checksum_fails(self):
        path = self.sub / "metadata.json"
        try:
            path.write_text(json.dumps({**self.meta, "trajectories_sha256": "0" * 64}), encoding="utf-8")
            rep = self.verify()
            self.assertFalse(rep["ok"])
            self.assertIn("SHA-256", rep["checks"][-1][2])
        finally:
            path.write_text(json.dumps(self.meta), encoding="utf-8")

    def test_old_leaderboard_version_fails(self):
        path = self.sub / "metadata.json"
        try:
            path.write_text(json.dumps({**self.meta, "leaderboard_version": "v1"}), encoding="utf-8")
            rep = self.verify()
            self.assertFalse(rep["ok"])
            self.assertIn("leaderboard_version", rep["checks"][-1][2])
        finally:
            path.write_text(json.dumps(self.meta), encoding="utf-8")

    def test_bad_metadata_fails(self):
        path = self.sub / "metadata.json"
        try:
            path.write_text(json.dumps({**self.meta, "trajectories_url": "http://insecure.example/t.tar.gz"}), encoding="utf-8")
            self.assertFalse(self.verify()["ok"])
        finally:
            path.write_text(json.dumps(self.meta), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
