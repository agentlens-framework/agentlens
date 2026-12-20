"""The contracts that benchmarks/ and harnesses/ modules follow, so that adding one that misses a piece fails here."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import benchmarks  # noqa: E402
import harnesses  # noqa: E402
import importer  # noqa: E402
import layout  # noqa: E402
import score_submission as sc  # noqa: E402

HARNESS_NAMES = ("NAME", "SDK_FORMAT", "TRAJECTORY_FILE", "EXPORT_FILE", "EXPORT_PATCH_FILES")
HARNESS_FUNCTIONS = ("read_export", "model_from_file", "run_problems")
BENCHMARK_NAMES = ("NAME", "DATASET", "HARNESS_VERSION", "TASK_ID", "PREDICTION_FILES")
BENCHMARK_FUNCTIONS = ("tasks", "load_predictions", "ensure_harness", "harness_command", "find_report",
                       "read_report", "report_covers")


class HarnessContractTests(unittest.TestCase):
    def test_every_harness_has_the_contract(self):
        for h in harnesses.ALL:
            for name in HARNESS_NAMES:
                self.assertTrue(getattr(h, name, None), f"{h.__name__} has no {name}")
            for name in HARNESS_FUNCTIONS:
                self.assertTrue(callable(getattr(h, name, None)), f"{h.__name__} has no {name}()")

    def test_harnesses_are_wired_into_the_rest(self):
        for h in harnesses.ALL:
            self.assertIn(h.SDK_FORMAT, sc.FORMATS, f"{h.NAME}: add {h.SDK_FORMAT!r} to score_submission.FORMATS")
            self.assertIn(h.TRAJECTORY_FILE, layout.TRAJECTORY_NAMES,
                          f"{h.NAME}: add {h.TRAJECTORY_FILE!r} to layout.TRAJECTORY_NAMES")
            self.assertIn(h.EXPORT_FILE, importer.MARKERS)
            self.assertIs(harnesses.for_format(h.SDK_FORMAT), h)
        self.assertEqual(len({h.NAME for h in harnesses.ALL}), len(harnesses.ALL))
        self.assertEqual(len({h.SDK_FORMAT for h in harnesses.ALL}), len(harnesses.ALL))

    def test_the_sdk_reads_every_harness(self):
        try:
            from swe_trace_sdk import adapters
        except ImportError:
            self.skipTest("the SDK is not installed")
        for h in harnesses.ALL:
            self.assertIn(h.SDK_FORMAT, adapters.names())
        for fmt in sc.FORMATS:
            self.assertIn(fmt, adapters.names())

    def test_export_markers(self):
        self.assertEqual(importer.MARKERS,
                         ("copilot-cli.jsonl", "output.jsonl", "eval.json", "changes.patch", "pinned.patch"))

    def test_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertIsNone(harnesses.for_export(out))
            (out / "output.jsonl").write_text("", encoding="utf-8")
            self.assertIs(harnesses.for_export(out), harnesses.openhands)
            (out / "copilot-cli.jsonl").write_text("", encoding="utf-8")
            self.assertIs(harnesses.for_export(out), harnesses.copilot)
            history = out / "trajectory.json"
            history.write_text(json.dumps([{"kind": "ConversationStateUpdateEvent",
                                            "value": {"max_iterations": 500, "agent": {"llm": {"model": "m"}}}}]),
                               encoding="utf-8")
            no_model = SimpleNamespace(metadata={})
            self.assertEqual(harnesses.trajectory_model(no_model, history), "m")
            self.assertEqual(harnesses.trajectory_model(SimpleNamespace(metadata={"model": "x"}), history), "x")
            self.assertEqual(len(harnesses.run_problems(no_model, history)), 1)
            self.assertIn("at most 100", harnesses.run_problems(no_model, history)[0])
            # A Copilot run saved as an SDK trace keeps its journal metadata, and is checked whatever its format
            split = SimpleNamespace(metadata={"journal_files": ["a.jsonl", "b.jsonl"]})
            saved = out / "saved.json"
            saved.write_text(json.dumps({"states": {}}), encoding="utf-8")
            problems = harnesses.run_problems(split, saved)
            self.assertEqual(len(problems), 1)
            self.assertIn("split over several files", problems[0])
            self.assertEqual(harnesses.run_problems(no_model, saved), [])


class BenchmarkContractTests(unittest.TestCase):
    def test_current_benchmark_has_the_contract(self):
        b = benchmarks.CURRENT
        for name in BENCHMARK_NAMES:
            self.assertTrue(getattr(b, name, None), f"{b.__name__} has no {name}")
        for name in BENCHMARK_FUNCTIONS:
            self.assertTrue(callable(getattr(b, name, None)), f"{b.__name__} has no {name}()")
        tasks = b.tasks()
        self.assertEqual(tasks, sorted(set(tasks)))
        self.assertTrue(all(b.TASK_ID.fullmatch(t) for t in tasks))

    def test_ci_pins_the_harness_version(self):
        workflow = (HERE.parent.parent / ".github" / "workflows" / "leaderboard-verify.yml").read_text(encoding="utf-8")
        pins = set(re.findall(r"swebench==([\w.]+)", workflow))
        self.assertEqual(pins, {benchmarks.swebench_verified.HARNESS_VERSION})

    def test_harness_command(self):
        cmd = benchmarks.swebench_verified.harness_command(Path("/w/preds.jsonl"), ["a__b-1"], "r1", workers=2, modal=True)
        self.assertEqual(cmd[1:3], ["-m", "swebench.harness.run_evaluation"])
        for part in (["--dataset_name", "SWE-bench/SWE-bench_Verified"], ["--instance_ids", "a__b-1"],
                     ["--run_id", "r1"], ["--max_workers", "2"], ["--modal", "true"]):
            i = cmd.index(part[0])
            self.assertEqual(cmd[i:i + 2], part)


class ImportWithoutSDKTests(unittest.TestCase):
    def test_scripts_import_without_the_sdk(self):
        """CI's select step and the importer run before the SDK is installed."""
        code = ("import sys; sys.modules['swe_trace_sdk'] = None; sys.path.insert(0, sys.argv[1]); "
                "import verify_submission, importer, integrity, submit, fetch_sources")
        subprocess.run([sys.executable, "-c", code, str(HERE.parent)], check=True)


if __name__ == "__main__":
    unittest.main()
