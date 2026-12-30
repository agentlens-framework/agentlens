"""Tests for importing runs you already have (importer.py), the integrity checks (integrity.py) and CI's
own evaluation of the patches (verify_submission.py). The exports are synthetic, built the way the
evaluation platform packs them: one zip per run, holding run_metadata.json and a nested output zip.

Usage (requires the SDK: pip install ./sdk):
    python -m unittest discover -s leaderboard/tests -v
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import shutil
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import importer  # noqa: E402
import integrity  # noqa: E402
import merge_gate  # noqa: E402
import protocol  # noqa: E402
import score_submission as sc  # noqa: E402
import submit  # noqa: E402
import verify_submission as vs  # noqa: E402
from test_submission import copilot_journal, not_a_copy, v1_history  # noqa: E402

TASK = "django__django-10880"
PATCH = """diff --git a/django/db/models/aggregates.py b/django/db/models/aggregates.py
index ac0b62d..ea88c54 100644
--- a/django/db/models/aggregates.py
+++ b/django/db/models/aggregates.py
@@ -68,7 +68,7 @@ class Aggregate(Func):
         return []
 
     def as_sql(self, compiler, connection, **extra_context):
-        extra_context['distinct'] = 'DISTINCT' if self.distinct else ''
+        extra_context['distinct'] = 'DISTINCT ' if self.distinct else ''
         if self.filter:
             if connection.features.supports_aggregate_filter_clause:
                 filter_sql, filter_params = self.filter.as_sql(compiler, connection)
"""   # the known fix, made with git diff from the base-commit source
PRIVATE = ("jane.doe@corp.example", "janedoe", "internal.corp.example")   # in the platform metadata only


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


def _zip(path: Path, files: dict[str, bytes]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


def _metadata(task: str, model: str, started: str, harness_tag: str) -> bytes:
    return json.dumps({
        "model": model, "user": PRIVATE[1], "runId": started.replace(":", ""),
        "tags": {"project": "test", "harness": harness_tag, "cli_command": f"run --runner /home/{PRIVATE[1]}/runner.sh"},
        "specialAgentInfo": {"sourceInfo": {"contact": PRIVATE[0]}},
        "dispatchMetadata": {"inputs": {"environment": PRIVATE[2]}},
        "instances": [{"jobCorrelationId": "1", "benchmarkName": "bench", "instanceId": task}],
        "instanceIds": [f"bench.eval.x86_64.{task}:v1"],
        "dispatchedAt": started}).encode()


def copilot_export(folder: Path, name: str, model: str = "gpt-6.2-sol", started: str = "2026-12-19T18:00:00Z",
                   resolved: bool = True, task: str = TASK, patch: str = PATCH, extra_command: str = "",
                   session_model: str | None = None) -> Path:
    """A Copilot CLI run as the platform exports it."""
    tmp = folder / f".{name}"
    journal = copilot_journal(tmp / "events.jsonl")
    lines = journal.read_text(encoding="utf-8").splitlines()
    start = json.loads(lines[0])
    start["data"]["selectedModel"] = session_model or model
    start["data"]["startTime"] = started
    lines[0] = json.dumps(start)
    if extra_command:   # makes the run's steps differ from another run's
        lines.insert(2, json.dumps({"type": "tool.execution_start", "id": "x1", "timestamp": started, "parentId": None,
                                    "data": {"toolCallId": "cx", "toolName": "bash", "arguments": {"command": extra_command}}}))
        lines.insert(3, json.dumps({"type": "tool.execution_complete", "id": "x2", "timestamp": started, "parentId": None,
                                    "data": {"toolCallId": "cx", "success": True, "result": {"content": "ok"}}}))
    telemetry = json.dumps({"kind": "exp_exposure", "type": "telemetry", "properties": {"flag": "x"}}) + "\n"
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("output/copilot-cli.jsonl", "\n".join(lines) + "\n")
        z.writestr("output/changes.patch", patch)
        z.writestr("output/eval.json", json.dumps({task: {"resolved": resolved}}))
        z.writestr("output/events/events.0.jsonl", telemetry)
        z.writestr("output/copilot-cli.log", f"user {PRIVATE[1]} at {PRIVATE[2]}\n")
    shutil.rmtree(tmp)
    return _zip(folder / f"{name}.zip", {
        "run_metadata.json": _metadata(task, model, started, ""),
        f"bench.eval.x86_64.{task}-runlog.txt": f"{{\"{task}\": {{\"resolved\": {str(resolved).lower()}}}}}".encode(),
        f"bench.eval.x86_64.{task}-output.zip": inner.getvalue()})


def openhands_export(folder: Path, name: str, model: str = "claude-opus-5.5", started: str = "2026-12-19T17:00:00Z",
                     task: str = TASK) -> Path:
    """An OpenHands run as the platform exports it."""
    patch = PATCH
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("output/output.jsonl", json.dumps({"instance_id": task, "history": v1_history(task, name),
                                                       "test_result": {"git_patch": patch}, "metadata": {}}) + "\n")
        z.writestr("output/pinned.patch", patch)
        z.writestr("output/eval.json", json.dumps({task: {"resolved": True}}))
        z.writestr("output/oh-outputs/ds/anthropic/m_maxiter_100/metadata.json",
                   json.dumps({"llm": {"model": f"anthropic/{model}", "api_key": "<redacted>"}, "max_iterations": 100}))
    return _zip(folder / f"{name}.zip", {
        "run_metadata.json": _metadata(task, model, started, "openhands-benchmarks-07f0e16"),
        f"bench.eval.x86_64.{task}-output.zip": inner.getvalue()})


class ImporterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.exports = self.tmp / "exports"
        self.work = self.tmp / "work"

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def collect(self, runs_per_task=1, tasks=(TASK,), **kw):
        return importer.collect([self.exports], list(tasks), runs_per_task, self.work, **kw)

    def test_copilot_export_is_read(self):
        copilot_export(self.exports, "a")
        res = self.collect()
        self.assertTrue(res.complete, res.errors)
        e = res.runs[TASK][0]
        self.assertEqual((e.task, e.model, e.harness, e.resolved), (TASK, "gpt-6.2-sol", importer.COPILOT, True))
        self.assertEqual(e.trajectory[0], "events.jsonl")   # the session stream, not the telemetry log
        self.assertIn(b'"session.start"', e.trajectory[1])
        self.assertEqual(e.patch, PATCH)
        self.assertEqual(e.harness_version, "1.0.128")

    def test_openhands_export_is_read(self):
        openhands_export(self.exports, "b")
        res = self.collect()
        self.assertTrue(res.complete, res.errors)
        e = res.runs[TASK][0]
        self.assertEqual((e.model, e.harness, e.max_iterations, e.harness_version),
                         ("claude-opus-5.5", importer.OPENHANDS, 100, "openhands-benchmarks-07f0e16"))
        self.assertEqual(e.trajectory[0], "trajectory.json")
        self.assertIsInstance(json.loads(e.trajectory[1]), list)

    def test_mixed_agents_are_rejected_and_can_be_filtered(self):
        copilot_export(self.exports, "a")
        openhands_export(self.exports, "b")
        res = self.collect()
        self.assertTrue(any("mix agents" in e for e in res.errors), res.errors)
        self.assertTrue(self.collect(harness="openhands").complete)
        self.assertTrue(self.collect(model="gpt-6.2-sol").complete)

    def test_missing_tasks_and_runs_are_listed(self):
        copilot_export(self.exports, "a")
        tasks = submit.all_tasks()
        res = self.collect(runs_per_task=5, tasks=tasks)
        self.assertFalse(res.complete)
        self.assertEqual(len(res.missing_tasks), len(tasks) - 1)
        self.assertEqual(res.short_tasks, {TASK: 1})
        text = importer.report_text(res, tasks, 5)
        self.assertIn(f"{len(tasks) - 1} of {len(tasks)} tasks have no runs", text)
        self.assertIn(f"{TASK} (1)", text)

    def test_earliest_runs_are_kept(self):
        for k, hour in enumerate((12, 9, 15, 10)):   # file order differs from start order
            copilot_export(self.exports, f"r{k}", started=f"2026-12-19T{hour}:00:00Z", extra_command=f"echo {k}",
                           resolved=k % 2 == 0)
        res = self.collect(runs_per_task=3)
        self.assertEqual([e.source for e in res.runs[TASK]], ["r1.zip", "r3.zip", "r0.zip"])
        self.assertEqual([e.source for e in res.dropped], ["r2.zip"])

    def test_start_times_in_different_forms(self):
        self.assertLess(importer.when("2026-12-19T9:00:00Z"), importer.when("2026-12-19T10:00:00Z"))
        self.assertLess(importer.when("2026-12-19T18:39:04.0612432+00:00"), importer.when("2026-12-19T18:39:05Z"))
        self.assertLess(importer.when("2026-12-19T18:00:00Z"), importer.when(""))

    def test_the_same_run_twice_is_rejected(self):
        copilot_export(self.exports, "a")
        shutil.copy(self.exports / "a.zip", self.exports / "a-again.zip")
        res = self.collect(runs_per_task=2)
        self.assertTrue(any("the same run as" in e for e in res.errors), res.errors)

    def test_secrets_block_the_import(self):
        copilot_export(self.exports, "a", extra_command="export GH=ghp_" + "a1B2c3D4e5" * 4)
        res = self.collect()
        self.assertTrue(any("GitHub token" in e for e in res.errors), res.errors)

    def test_model_disagreement_is_an_error(self):
        copilot_export(self.exports, "a", model="gpt-6.2-sol", session_model="claude-opus-5.5")
        res = self.collect()
        self.assertTrue(any("the session ran" in e for e in res.errors), res.errors)

    def test_unsafe_zip_is_rejected(self):
        _zip(self.exports / "evil.zip", {"../evil.txt": b"x", "run_metadata.json": b"{}"})
        res = self.collect()
        self.assertTrue(any("unsafe path" in e for e in res.errors), res.errors)
        self.assertFalse((self.tmp / "evil.txt").exists())

    def test_not_an_export(self):
        _zip(self.exports / "notes.zip", {"key-files/a_patch.diff": b"x"})
        res = self.collect()
        self.assertTrue(any("no agent output found" in e for e in res.errors), res.errors)

    def test_only_trajectory_and_patch_are_written(self):
        copilot_export(self.exports, "a")
        res = self.collect()
        runs = self.tmp / "runs"
        importer.write_runs(res, runs)
        files = sorted(p.relative_to(runs).as_posix() for p in runs.rglob("*") if p.is_file())
        self.assertEqual(files, ["agentlens-run.json", "attempt-1/django__django-10880/events.jsonl",
                                 "attempt-1/django__django-10880/patch.diff",
                                 "attempt-1/django__django-10880/provenance.json", "attempt-1/report.json"])
        self.assertEqual(json.loads((runs / "attempt-1" / TASK / "provenance.json").read_text()),
                         {"platform_run_id": "2026-12-19T180000Z", "started": "2026-12-19T18:00:00Z"})
        for p in runs.rglob("*"):
            if p.is_file():
                text = p.read_text(encoding="utf-8")
                for private in PRIVATE:
                    self.assertNotIn(private, text, p)
        self.assertEqual(json.loads((runs / "attempt-1" / "report.json").read_text())["resolved_ids"], [TASK])
        info = json.loads((runs / "agentlens-run.json").read_text())
        self.assertEqual((info["harness"], info["model"], info["source"]), (importer.COPILOT, "gpt-6.2-sol", "imported"))
        with self.assertRaisesRegex(SystemExit, "already holds runs"):
            importer.write_runs(res, runs)


class ImportCommandTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.exports = self.tmp / "exports"
        copilot_export(self.exports, "a")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def run_import(self, **kw):
        args = argparse.Namespace(exports=[self.exports], runs=self.tmp / "runs", tasks=None, model=None, harness=None,
                                  workers=1, modal=False)
        vars(args).update(kw)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = submit.cmd_import(args)
        return rc, out.getvalue() + err.getvalue()

    def test_incomplete_import_writes_nothing(self):
        rc, out = self.run_import()
        self.assertEqual(rc, 1)
        self.assertIn("Nothing was written", out)
        self.assertFalse(any((self.tmp / "runs").glob("attempt-*")))

    def test_smoke_import_is_checked_and_scored(self):
        rc, out = self.run_import(tasks=TASK)
        self.assertEqual(rc, 0, out)
        self.assertIn("gpt-6.2-sol in GitHub Copilot CLI: 1 runs on 1 tasks", out)
        self.assertTrue((self.tmp / "runs" / "agentlens-scores.csv").is_file())

    def test_complete_import_then_publish_takes_model_and_harness_from_it(self):
        with mock.patch.object(submit, "all_tasks", return_value=[TASK]), mock.patch.object(submit, "RUNS_PER_TASK", 1):
            rc, out = self.run_import()
            self.assertEqual(rc, 0, out)
            self.assertIn("To submit", out)
            sub = self.tmp / "sub"
            args = argparse.Namespace(runs=self.tmp / "runs", format="auto", name="Test agent", model=None, agent=None,
                                      org="", upload=None, trajectories_url="https://example.org/t.tar.gz", logs_url="",
                                      out=sub, archive=self.tmp / "t.tar.gz")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(submit.cmd_prepare(args), 0)
            meta = json.loads((sub / "metadata.json").read_text())
            self.assertEqual((meta["model"], meta["agent"], meta["run"]["source"]),
                             ("gpt-6.2-sol", importer.COPILOT, "imported"))
            args.model, args.out = "claude-opus-5.5", self.tmp / "sub2"
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                self.assertEqual(submit.cmd_prepare(args), 1)
            self.assertIn("the trajectories ran gpt-6.2-sol", err.getvalue())

    def test_start_asks_and_imports(self):
        answers = iter([str(self.tmp / "runs"), "y", str(self.exports), "n"])
        with mock.patch.object(submit, "all_tasks", return_value=[TASK]), mock.patch.object(submit, "RUNS_PER_TASK", 1), \
                mock.patch("builtins.input", lambda _: next(answers)), \
                contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            rc = submit.cmd_start(argparse.Namespace(jobs=1, workers=1, modal=False))
        self.assertEqual(rc, 0, out.getvalue())
        self.assertIn("When ready: python leaderboard/submit.py publish", out.getvalue())
        self.assertTrue((self.tmp / "runs" / "attempt-1" / TASK / "events.jsonl").is_file())


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def states(self, root="/workspace/django"):
        import scoring
        from swe_trace_sdk import trace as trace_api
        t = trace_api.load(str(copilot_journal(self.tmp / "s" / "events.jsonl", root)), format="copilot")
        return scoring.trace_states(t)

    def test_patch_files(self):
        self.assertEqual(integrity.patch_files(PATCH), ["django/db/models/aggregates.py"])
        new_file = "diff --git a/x/new.py b/x/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/x/new.py\n"
        self.assertEqual(integrity.patch_files(new_file), ["x/new.py"])

    def test_patch_must_match_the_trajectory(self):
        states = self.states()   # edits django/db/models/aggregates.py, under a workspace folder
        self.assertEqual(integrity.patch_agreement(PATCH, states, TASK), ([], []))
        other = PATCH.replace("aggregates.py", "query.py")
        errors, _ = integrity.patch_agreement(other, states, TASK)
        self.assertIn("never touches", errors[0])
        tests_only = PATCH.replace("django/db/models/aggregates.py", "tests/aggregation/tests.py")
        self.assertEqual(integrity.patch_agreement(tests_only, states, TASK), ([], []))
        self.assertIn("no steps", integrity.patch_agreement(PATCH, [], TASK)[0][0])

    def test_a_file_the_run_named_but_did_not_visibly_edit_is_a_warning(self):
        states = self.states()
        states[0]["log_entry"]["args"]["command"] = "python fix.py django/db/models/query.py"
        errors, warnings = integrity.patch_agreement(PATCH.replace("aggregates.py", "query.py"), states, TASK)
        self.assertEqual(errors, [])
        self.assertIn("no edit to it was detected", warnings[0])

    def test_copies(self):
        long_sig, short_sig = (TASK, 12, "a" * 64), (TASK, 3, "b" * 64)
        errors, _ = integrity.copies({"r1": long_sig, "r2": long_sig})
        self.assertIn("exactly the same 12 steps", errors[0])
        errors, warnings = integrity.copies({"r1": short_sig, "r2": short_sig})
        self.assertEqual(errors, [])
        self.assertTrue(warnings)

    def test_reference_steps_are_rejected_even_if_the_file_differs(self):
        row = next(r for r in protocol.load_annotations() if r["task_id"] == "psf__requests-1766")
        d = json.loads((protocol.ROOT / "agentlens-bench" / "trajectories" / row["task_id"] /
                        f"{row['trajectory_id']}.json").read_text(encoding="utf-8"))
        d.setdefault("metadata", {})["changed"] = "only the metadata"
        runs = self.tmp / "runs.csv"
        (self.tmp / "t.json").write_text(json.dumps(d), encoding="utf-8")
        runs.write_text(f"task_id,trajectory,resolved\n{row['task_id']},t.json,true\n", encoding="utf-8")
        res, _ = submit.check_runs(runs, tasks={row["task_id"]}, runs_per_task=0)
        self.assertTrue(any("same" in e and "reference run" in e for e in res.errors), res.errors)
        not_a_copy(d)
        (self.tmp / "t.json").write_text(json.dumps(d), encoding="utf-8")
        res, _ = submit.check_runs(runs, tasks={row["task_id"]}, runs_per_task=0)
        self.assertTrue(res.ok, res.errors)


class CiEvaluationTests(unittest.TestCase):
    """The archive carries the patches; CI's own SWE-bench results decide pass/fail; the merge needs a verdict."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        attempt = self.tmp / "runs" / "attempt-1"
        journal = copilot_journal(attempt / TASK / "events.jsonl")
        lines = journal.read_text(encoding="utf-8").splitlines()
        start = json.loads(lines[0])
        start["data"]["selectedModel"] = "gpt-6.2-sol"
        journal.write_text("\n".join([json.dumps(start)] + lines[1:]) + "\n", encoding="utf-8")
        (attempt / TASK / "patch.diff").write_text(PATCH, encoding="utf-8")
        (attempt / "report.json").write_text(json.dumps({"resolved_ids": [TASK]}), encoding="utf-8")
        res, runs = submit.check_runs(self.tmp / "runs", tasks={TASK})
        self.assertTrue(res.ok, res.errors)
        self.archive = self.tmp / "t.tar.gz"
        digest = submit.build_archive(runs, self.archive)
        self.sub = self.tmp / "my-agent"
        self.sub.mkdir()
        sc.write_scores(self.sub / "scores.csv", sc.score_runs(runs, "copilot", log=lambda *_: None, version=submit.BOARD))
        self.meta = {"name": "Mine", "model": "gpt-6.2-sol", "agent": importer.COPILOT, "format": "copilot",
                     "reference_version": protocol.VERSION, "leaderboard_version": submit.BOARD,
                     "trajectories_url": "https://example.org/t.tar.gz", "trajectories_sha256": digest}
        self.write_meta()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def write_meta(self, **kw):
        (self.sub / "metadata.json").write_text(json.dumps({**self.meta, **kw}), encoding="utf-8")

    def verify(self, evaluated):
        return vs.verify_one(self.sub, self.archive, 64, log=lambda *_: None, tasks={TASK}, evaluated=evaluated)

    def test_archive_holds_the_patches(self):
        with tarfile.open(self.archive, "r:gz") as tar:
            self.assertIn(f"patches/{TASK}/run1.diff", tar.getnames())
            self.assertEqual(tar.extractfile(f"patches/{TASK}/run1.diff").read().decode(), PATCH)
            rows = list(csv.DictReader(io.StringIO(tar.extractfile("runs.csv").read().decode())))
        self.assertEqual(rows[0]["patch"], f"patches/{TASK}/run1.diff")

    def test_pass_fail_must_match_ci(self):
        key = f"patches/{TASK}/run1.diff"
        rep = self.verify({key: True})
        self.assertTrue(rep["ok"], rep["checks"])
        self.assertIn("once a maintainer approves", vs.markdown([rep]))
        rep = self.verify({key: False})
        self.assertFalse(rep["ok"])
        self.assertIn("submitted pass, CI fail", rep["checks"][-1][2])
        rep = self.verify({})
        self.assertIn("no SWE-bench result", rep["checks"][-1][2])

    def test_declared_model_must_match_the_trajectories(self):
        self.write_meta(model="claude-opus-5.5")
        rep = self.verify({f"patches/{TASK}/run1.diff": True})
        self.assertFalse(rep["ok"])
        self.assertIn("ran gpt-6.2-sol", rep["checks"][-1][2])

    def test_archives_without_patches_are_rejected(self):
        runs = self.tmp / "old" / "runs.csv"
        runs.parent.mkdir()
        shutil.copy(self.tmp / "runs" / "attempt-1" / TASK / "events.jsonl", runs.parent / "t.jsonl")
        runs.write_text(f"task_id,trajectory,resolved\n{TASK},t.jsonl,true\n", encoding="utf-8")
        res, _ = submit.check_runs(runs, tasks={TASK}, require_patches=True)
        self.assertTrue(any("no patch file" in e for e in res.errors), res.errors)

    def test_evaluate_task_reruns_a_disagreement(self):
        extracted = self.tmp / "x"
        vs.safe_extract(self.archive, extracted, 1 << 26)
        results = iter([False, True])
        with mock.patch.object(vs, "_run_harness", lambda *a: next(results)):
            res = vs.evaluate_task(extracted, TASK, self.tmp / "eval" / f"{TASK}.json", self.tmp / "w")
        self.assertEqual(res["runs"][0], {"patch": f"patches/{TASK}/run1.diff", "resolved": True, "submitted": True,
                                          "tries": [False, True]})
        self.assertEqual(vs.load_evaluated(self.tmp / "eval"), {f"patches/{TASK}/run1.diff": True})

    def test_plan_lists_the_tasks(self):
        with mock.patch.object(submit, "all_tasks", return_value=[TASK]):
            self.assertEqual(vs.plan(self.sub, self.tmp / "plan", self.archive, 64), [TASK])
        self.assertTrue((self.tmp / "plan" / "archive" / "runs.csv").is_file())

    def test_verdict_only_with_ci_evaluation(self):
        report, verdict = self.tmp / "r.md", self.tmp / "verdict"
        evaluated = self.tmp / "eval"
        evaluated.mkdir()
        (evaluated / "t.json").write_text(json.dumps({"runs": [{"patch": f"patches/{TASK}/run1.diff", "resolved": True}]}))
        argv = ["verify_submission.py", "verify", str(self.sub), "--archive", str(self.archive), "--report", str(report),
                "--verdict", str(verdict)]
        for extra, expected in (([], "not verified"), (["--evaluated", str(evaluated)], "verified")):
            with mock.patch.object(sys, "argv", argv + extra), mock.patch.object(submit, "all_tasks", return_value=[TASK]), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as done:
                vs.main()
            self.assertEqual(done.exception.code, 0)
            self.assertEqual(verdict.read_text().strip(), expected)


def oh_history(model="anthropic/claude-opus-5.5", budget=100, actions=3) -> list:
    state = {"kind": "ConversationStateUpdateEvent", "key": "full_state",
             "value": {"agent": {"kind": "Agent", "llm": {"model": model}}, "max_iterations": budget}}
    return [state] + [{"kind": "ActionEvent", "id": str(i)} for i in range(actions)]


class OpenHandsChecksTests(unittest.TestCase):
    """OpenHands histories name their model and step budget in their state events."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def write(self, events):
        path = self.tmp / "trajectory.json"
        path.write_text(json.dumps(events), encoding="utf-8")
        return path

    def test_model_and_budget_are_read(self):
        path = self.write(oh_history())
        self.assertEqual(integrity._openhands_state(path),
                         {"actions": 3, "model": "anthropic/claude-opus-5.5", "max_iterations": 100})
        self.assertEqual(integrity.trajectory_model(mock.Mock(metadata={}), path), "anthropic/claude-opus-5.5")
        self.assertEqual(integrity.step_budget(path), [])

    def test_budget_limits(self):
        self.assertIn("at most 100", integrity.step_budget(self.write(oh_history(budget=150)))[0])
        self.assertIn("more than its budget", integrity.step_budget(self.write(oh_history(budget=2, actions=5)))[0])

    def test_other_files_say_nothing(self):
        self.assertEqual(integrity._openhands_state(copilot_journal(self.tmp / "events.jsonl")), {})
        self.assertEqual(integrity.step_budget(self.write({"states": {}})), [])
        self.assertIsNone(integrity.trajectory_model(mock.Mock(metadata={}), self.write([{"kind": "MessageEvent"}])))


class ProvenanceTests(unittest.TestCase):
    """The platform's run ids and start times travel with the runs, and are checked."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def runs(self, starts, ids):
        root = self.tmp / "runs"
        for k, (start, rid) in enumerate(zip(starts, ids), 1):
            folder = root / f"attempt-{k}" / TASK
            copilot_journal(folder / "events.jsonl", root=f"/testbed{k}")   # different paths, different steps
            (folder / "patch.diff").write_text(PATCH, encoding="utf-8")
            (folder / "provenance.json").write_text(json.dumps({"platform_run_id": rid, "started": start}), encoding="utf-8")
            (root / f"attempt-{k}" / "report.json").write_text(json.dumps({"resolved_ids": [TASK]}), encoding="utf-8")
        return root

    def test_in_order_and_distinct_runs_pass_and_travel_in_the_archive(self):
        root = self.runs(["2026-12-19T09:00:00Z", "2026-12-19T10:00:00Z"], ["a1", "a2"])
        res, runs = submit.check_runs(root, tasks={TASK}, runs_per_task=0)
        self.assertTrue(res.ok, res.errors)
        archive = self.tmp / "t.tar.gz"
        submit.build_archive(runs, archive)
        with tarfile.open(archive, "r:gz") as tar:
            rows = list(csv.DictReader(io.StringIO(tar.extractfile("runs.csv").read().decode())))
        self.assertEqual([(r["started"], r["source_run_id"]) for r in rows],
                         [("2026-12-19T09:00:00Z", "a1"), ("2026-12-19T10:00:00Z", "a2")])

    def test_out_of_order_attempts_are_rejected(self):
        root = self.runs(["2026-12-19T10:00:00Z", "2026-12-19T09:00:00Z"], ["a1", "a2"])
        res, _ = submit.check_runs(root, tasks={TASK}, runs_per_task=0)
        self.assertTrue(any("not in the order the runs started" in e for e in res.errors), res.errors)

    def test_a_platform_run_counts_once(self):
        root = self.runs(["2026-12-19T09:00:00Z", "2026-12-19T10:00:00Z"], ["same", "same"])
        res, _ = submit.check_runs(root, tasks={TASK}, runs_per_task=0)
        self.assertTrue(any("platform run id" in e for e in res.errors), res.errors)


class MergeGateTests(unittest.TestCase):
    """A submission merges only when CI verified its current commit and a maintainer approved that commit."""

    HEAD, OLD = "h" * 40, "o" * 40
    PERMS = {"maint": "write", "admin1": "admin", "outsider": "read", "author": "admin"}

    def review(self, who, state, commit=HEAD):
        return {"user": {"login": who}, "state": state, "commit_id": commit}

    def gate(self, reviews):
        return merge_gate.approval_problem(reviews, self.HEAD, "author", lambda u: self.PERMS.get(u, "none"))

    def test_approval(self):
        self.assertIsNone(self.gate([self.review("maint", "APPROVED")]))
        self.assertEqual(self.gate([]), "waiting for a maintainer's approval")
        self.assertEqual(self.gate([self.review("outsider", "APPROVED")]), "waiting for a maintainer's approval")
        self.assertEqual(self.gate([self.review("author", "APPROVED")]), "waiting for a maintainer's approval")
        self.assertIn("earlier commit", self.gate([self.review("maint", "APPROVED", self.OLD)]))
        self.assertIn("asked for changes", self.gate([self.review("maint", "APPROVED"), self.review("admin1", "CHANGES_REQUESTED")]))
        # a reviewer's latest decision counts: approving after asking for changes clears it
        self.assertIsNone(self.gate([self.review("maint", "CHANGES_REQUESTED"), self.review("maint", "APPROVED")]))
        self.assertEqual(self.gate([self.review("maint", "APPROVED"), self.review("maint", "DISMISSED")]),
                         "waiting for a maintainer's approval")

    def test_files(self):
        ok = [{"status": "added", "filename": "leaderboard/submissions/a/metadata.json"},
              {"status": "added", "filename": "leaderboard/submissions/a/scores.csv"}]
        self.assertIsNone(merge_gate.files_problem(ok))
        for bad in ([{"status": "modified", "filename": "leaderboard/submissions/a/metadata.json"}],
                    ok + [{"status": "added", "filename": ".github/workflows/x.yml"}],
                    ok + [{"status": "added", "filename": "leaderboard/submissions/b/metadata.json"}],
                    [{"status": "removed", "filename": "leaderboard/submissions/a/metadata.json"}], []):
            self.assertIsNotNone(merge_gate.files_problem(bad), bad)

    def test_verification(self):
        done = {"status": "completed", "conclusion": "success"}
        report = {"verdict": "verified", "pr_number": "7"}
        self.assertIsNone(merge_gate.verification_problem([done], report, 7))
        self.assertIn("not checked", merge_gate.verification_problem([], report, 7))
        self.assertIn("still checking", merge_gate.verification_problem([{"status": "in_progress"}], report, 7))
        self.assertIn("failed", merge_gate.verification_problem([{**done, "conclusion": "failure"}], report, 7))
        self.assertIn("does not say", merge_gate.verification_problem([done], {**report, "verdict": "not verified"}, 7))
        self.assertIn("does not say", merge_gate.verification_problem([done], {**report, "pr_number": "8"}, 7))
        self.assertIn("does not say", merge_gate.verification_problem([done], None, 7))


class SelectTests(unittest.TestCase):
    """Only new submission folders, one per pull request, with added files only."""

    def test_statuses(self):
        ok = ["added\tleaderboard/submissions/new/metadata.json", "added\tleaderboard/submissions/new/scores.csv"]
        self.assertEqual(vs.select(ok, existing={"old"}), ["new"])
        for bad in (["removed\tleaderboard/submissions/old/metadata.json"],
                    ["renamed\tleaderboard/submissions/new/metadata.json"],
                    ["modified\tleaderboard/submissions/old/metadata.json"],
                    ok + ["added\tleaderboard/submissions/other/metadata.json"]):
            with self.assertRaises(vs.Failed):
                vs.select(bad, existing={"old"})


if __name__ == "__main__":
    unittest.main()
