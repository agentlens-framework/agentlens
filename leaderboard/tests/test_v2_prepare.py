"""Preparing the v2 runs from the evaluation platform's batch bundles (leaderboard/v2/prepare_runs.py).

Usage (requires the SDK: pip install ./sdk):
    python -m unittest discover -s leaderboard/tests -v
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from test_submission import copilot_journal, v1_history  # noqa: E402

TASK = "django__django-10880"
PATCH = ("diff --git a/django/db/models/aggregates.py b/django/db/models/aggregates.py\n--- a/django/db/models/aggregates.py\n"
         "+++ b/django/db/models/aggregates.py\n@@ -1 +1 @@\n-a\n+b\n")


def zip_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


class PrepareRuns(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.data = self.tmp / "data"
        journal = copilot_journal(self.tmp / "events.jsonl").read_bytes()
        history = v1_history(TASK)
        copilot_output = zip_bytes({"output/copilot-cli.jsonl": journal, "output/changes.patch": PATCH.encode(),
                                    "output/eval.json": json.dumps({TASK: {"resolved": True}}).encode()})
        oh_row = {"instance_id": TASK, "history": history, "test_result": {"git_patch": PATCH}}
        oh_output = zip_bytes({"output/eval.json": json.dumps({TASK: {"resolved": False}}).encode(),
                               "output/harbor_logs/jobs/x/agent/output.jsonl": (json.dumps(oh_row) + "\n").encode(),
                               "output/harbor_logs/jobs/x/agent/oh-outputs/m/metadata.json":
                                   json.dumps({"llm": {"model": "openai/gpt-6.2-sol"}, "max_iterations": 100}).encode()})
        self.bundle("copilot-cli", "gpt-6.2-sol", 1, "111", {TASK: copilot_output}, "gpt-6.2-sol")
        self.bundle("openhands", "gpt-6.2-sol", 1, "222", {TASK: oh_output}, "gpt-6.2-sol")
        with (self.data / "grades.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["harness", "model", "attempt", "task", "run", "benchmark_version", "platform_grade",
                        "official_grade", "reference_solution_passes"])
            w.writerow(["copilot-cli", "gpt-6.2-sol", 1, TASK, "111", "swebench@2.0.2", "fail", "pass", "yes"])
            w.writerow(["openhands", "gpt-6.2-sol", 1, TASK, "222", "swebench@2.0.2", "pass", "fail", "yes"])

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def bundle(self, harness, model, attempt, run, outputs, meta_model):
        folder = self.data / harness / model / f"attempt-{attempt}"
        folder.mkdir(parents=True)
        files = {"run_metadata.json": json.dumps({"model": meta_model, "runId": run,
                                                   "instances": [{"instanceId": t} for t in outputs]}).encode()}
        for task, data in outputs.items():
            files[f"swebench.eval.x86_64.{task}-output.zip"] = data
        (folder / f"{model}_{harness}_attempt{attempt}_{run}.zip").write_bytes(zip_bytes(files))

    def prepare(self):
        return subprocess.run([sys.executable, str(HERE.parent / "v2" / "prepare_runs.py"), str(self.data), "--workers", "1",
                               "--run-table", str(self.data / "v2_runs.csv")],
                              capture_output=True, text=True, check=True).stdout

    def test_every_graded_run_is_prepared_with_the_official_grade(self):
        out = self.prepare()
        self.assertIn("2 of 2 graded runs prepared", out)
        self.assertNotIn("problem:", out)
        rows = list(csv.DictReader((self.data / "runs.csv").open()))
        got = {(r["harness"], r["passed"]) for r in rows}
        self.assertEqual(got, {("copilot-cli", "True"), ("openhands", "False")})     # official_grade, not the platform's grade
        for r in rows:
            for key in ("trajectory", "trace", "patch"):
                self.assertTrue((self.data / r[key]).is_file(), r[key])
            self.assertGreater(int(r["steps"]), 0)
            self.assertEqual((self.data / r["patch"]).read_text(), PATCH)
        self.assertEqual({r["format"] for r in rows}, {"copilot", "openhands"})

    def test_problems_are_listed_and_left_out(self):
        self.bundle("copilot-cli", "claude-opus-5.5", 1, "333",
                    {TASK: zip_bytes({"output/changes.patch": PATCH.encode()})}, "claude-opus-5.5")
        with (self.data / "grades.csv").open("a", newline="") as f:
            csv.writer(f).writerow(["copilot-cli", "claude-opus-5.5", 1, TASK, "333", "swebench@2.0.2", "pass", "pass", "yes"])
            csv.writer(f).writerow(["copilot-cli", "claude-opus-5.5", 2, TASK, "999", "swebench@2.0.2", "pass", "pass", "yes"])
        out = self.prepare()
        self.assertIn("2 of 4 graded runs prepared", out)
        self.assertIn("no copilot-cli.jsonl in the task's output", out)
        self.assertIn("bundle not found", out)

    def test_a_run_naming_another_model_is_rejected(self):
        shutil.rmtree(self.data / "openhands")
        self.bundle("openhands", "gpt-6.2-sol", 1, "222",
                    {TASK: zip_bytes({"output/output.jsonl": (json.dumps({"instance_id": TASK, "history": v1_history(TASK),
                                                                         "test_result": {"git_patch": PATCH},
                                                                         "metadata": {"llm": {"model": "claude-opus-5.5"}}})
                                                              + "\n").encode()})}, "claude-opus-5.5")
        out = self.prepare()
        self.assertIn("1 of 2 graded runs prepared", out)
        self.assertIn("grades.csv says 'gpt-6.2-sol'", out)

    def test_a_run_that_used_up_its_step_budget_is_a_failed_run_without_a_trajectory(self):
        log = b"... ConversationRunError: Conversation run failed for id=x: MaxIterationsReached: Agent reached maximum " \
              b"iterations limit (100).\n"
        self.bundle("openhands", "claude-opus-4.5", 1, "444",
                    {TASK: zip_bytes({"output/agent.log": log, "output/error.json": b"{}"})}, "claude-opus-4.5")
        self.bundle("openhands", "claude-opus-4.5", 2, "555",
                    {TASK: zip_bytes({"output/agent.log": b"something else went wrong\n"})}, "claude-opus-4.5")
        with (self.data / "grades.csv").open("a", newline="") as f:
            w = csv.writer(f)
            w.writerow(["openhands", "claude-opus-4.5", 1, TASK, "444", "swebench@2.0.2", "fail", "fail", "yes"])
            w.writerow(["openhands", "claude-opus-4.5", 2, TASK, "555", "swebench@2.0.2", "fail", "fail", "yes"])
            w.writerow(["openhands", "claude-opus-4.5", 3, TASK, "666", "swebench@2.0.2", "", "no result", "yes"])
        out = self.prepare()
        self.assertIn("4 of 5 graded runs prepared", out)                  # the "no result" row is a failed run
        self.assertIn("(1 without a trajectory: step limit; 1 without a result, counted as failed)", out)
        self.assertIn("no result (a failed run): openhands/claude-opus-4.5/attempt-3", out)
        self.assertIn("openhands/claude-opus-4.5/attempt-2/django__django-10880: no output.jsonl", out)
        rows = {r["run_id"]: r for r in csv.DictReader((self.data / "runs.csv").open())}
        self.assertEqual(tuple(rows["444"][k] for k in ("passed", "trace", "steps", "note")), ("False", "", "100", "step limit"))
        self.assertEqual(tuple(rows["666"][k] for k in ("passed", "trace", "note")), ("False", "", "no result"))
        table = {r["id"]: r for r in csv.DictReader((self.data / "v2_runs.csv").open())}
        run = table[f"openhands/claude-opus-4.5/attempt-1/{TASK}"]
        self.assertEqual((run["model"], run["passed"]), ("opus-4.5", "False"))    # the model's v1 name

    def test_a_credential_in_the_trajectory_is_redacted(self):
        shutil.rmtree(self.data / "openhands")
        key = "ghu_" + "A1b2C3d4" * 5
        history = json.loads(json.dumps(v1_history(TASK)).replace("def merge(a, b):", f"LLM_API_KEY={key}", 1))
        row = {"instance_id": TASK, "history": history, "test_result": {"git_patch": PATCH}}
        self.bundle("openhands", "gpt-6.2-sol", 1, "222",
                    {TASK: zip_bytes({"output/output.jsonl": (json.dumps(row) + "\n").encode()})}, "gpt-6.2-sol")
        self.prepare()
        run = next(r for r in csv.DictReader((self.data / "runs.csv").open()) if r["harness"] == "openhands")
        self.assertEqual(run["note"], "credential redacted")
        for name in ("trajectory", "trace"):
            text = (self.data / run[name]).read_text()
            self.assertNotIn(key, text)
            self.assertIn("<redacted>", text)


if __name__ == "__main__":
    unittest.main()
