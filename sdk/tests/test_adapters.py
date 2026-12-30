"""Trajectory adapters: the registry, format detection, the patch parser and the Copilot CLI adapter.

The Copilot fixtures in fixtures/copilot are trimmed real Copilot CLI sessions (see their README);
the other cases build small synthetic inputs.
"""

from __future__ import annotations

import itertools
import json
import logging
from pathlib import Path

import pytest

from swe_trace_sdk import adapters, trace
from swe_trace_sdk.adapters import base as adapters_base
from swe_trace_sdk.adapters.copilot import CANONICAL_WORKSPACE, _Workspace
from swe_trace_sdk.adapters.patches import parse_patch

FIXTURES = Path(__file__).parent / "fixtures" / "copilot"


def steps(t):
    return [s for s in t.states.values() if s.log_entry is not None]


# ═══════════════════════════════════════════════════════════════════════════
# Registry and detection
# ═══════════════════════════════════════════════════════════════════════════


class TestRegistry:
    def test_builtin_formats_in_detection_order(self):
        assert adapters.names()[:5] == ["trace", "atif", "chatlog", "openhands", "copilot"]

    def test_unknown_format(self, tmp_path):
        with pytest.raises(ValueError, match="Unsupported trajectory format: 'nope'.*copilot"):
            trace.load(str(tmp_path / "x.json"), format="nope")

    def test_unknown_option(self, tmp_path):
        p = tmp_path / "t.json"
        p.write_text("[]")
        with pytest.raises(TypeError):
            trace.load(str(p), format="openhands", inline_subagents=False)
        with pytest.raises(TypeError):
            trace.load(str(FIXTURES / "fix-one-line.events.jsonl"), format="copilot", bogus=1)

    def test_duplicate_name_refused(self):
        with pytest.raises(ValueError, match="already registered"):
            adapters.register(adapters.get("copilot"))

    def test_custom_adapter_needs_no_core_change(self, tmp_path):
        class Lines(adapters.TrajectoryAdapter):
            name = "test-lines"
            filenames = ("run.lines",)

            def sniff(self, doc):
                return doc.head.startswith("LINES\n")

            def load(self, path, **options):
                from swe_trace_sdk.models import LogEntry

                cmds = Path(path).read_text().splitlines()[1:]
                entries = [
                    LogEntry(
                        id=str(i),
                        kind="toolCall",
                        raw_data={},
                        index=i,
                        tool="run_in_terminal",
                        args={"command": c},
                        response="ok",
                    )
                    for i, c in enumerate(cmds)
                ]
                return adapters.build_trace(entries, {"source_format": self.name})

        adapters.register(Lines)
        try:
            p = tmp_path / "a" / "run.lines"
            p.parent.mkdir()
            p.write_text("LINES\npytest -q\ngit diff\n")
            assert adapters.detect(p) == "test-lines"
            assert (p, "test-lines") in adapters.find_trajectories(tmp_path)
            t = trace.load(str(p), format="auto")
            assert [s.resulting_state for s in steps(t)] == ["terminal:pytest", "terminal:git"]
            assert t.metadata["num_entries"] == 2
        finally:
            adapters.unregister("test-lines")
        assert "test-lines" not in adapters.names()

    def test_entry_point_plugins(self, monkeypatch, caplog):
        class FromPlugin(adapters.TrajectoryAdapter):
            name = "test-plugin"

            def sniff(self, doc):
                return False

        class EP:
            def __init__(self, name, obj):
                self.name, self._obj = name, obj

            def load(self):
                if isinstance(self._obj, Exception):
                    raise self._obj
                return self._obj

        monkeypatch.setattr(
            adapters_base,
            "_entry_points",
            lambda: [EP("good", FromPlugin), EP("broken", ImportError("boom")), EP("clash", adapters.get("copilot"))],
        )
        with caplog.at_level(logging.WARNING):
            adapters_base._load_entry_points()
        try:
            assert isinstance(adapters.get("test-plugin"), FromPlugin)
            assert "boom" in caplog.text and "already registered" in caplog.text
        finally:
            adapters.unregister("test-plugin")


def _write(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) if not isinstance(data, str) else data)
    return path


class TestDetection:
    def test_each_format(self, tmp_path):
        cases = {
            "trace": {"initial_state": None, "states": {}, "transitions": []},
            "atif": {"schema_version": "ATIF-v1.6", "steps": []},
            "chatlog": {"prompts": []},
            "openhands": [{"id": 1, "action": "message"}],
        }
        for fmt, data in cases.items():
            assert adapters.detect(_write(tmp_path / f"{fmt}.json", data)) == fmt
        assert adapters.detect(_write(tmp_path / "oh.json", {"instance_id": "x", "history": []})) == "openhands"
        assert adapters.detect(FIXTURES / "fix-one-line.events.jsonl") == "copilot"
        assert adapters.detect(FIXTURES / "subagent-and-async-shell.stream.jsonl") == "copilot"

    def test_single_line_json_is_not_copilot(self, tmp_path):
        p = _write(tmp_path / "t.json", json.dumps({"schema_version": "ATIF-v1.6", "steps": [], "type": "x"}))
        assert adapters.detect(p) == "atif"

    def test_not_a_trajectory(self, tmp_path):
        for name, text in {"a.json": '{"hello": 1}', "b.txt": "plain text", "c.jsonl": '{"a": 1}\n'}.items():
            with pytest.raises(ValueError, match="not a trajectory"):
                adapters.detect(_write(tmp_path / name, text))

    def test_folders(self, tmp_path):
        session = tmp_path / "session"
        _write(session / "events.jsonl", (FIXTURES / "fix-one-line.events.jsonl").read_text())
        _write(session / "workspace.yaml", "id: x\n")
        assert adapters.detect(session) == "copilot"
        assert len(steps(trace.load(str(session), format="auto"))) == 8

        mixed = tmp_path / "mixed"
        _write(mixed / "r1" / "events.jsonl", (FIXTURES / "fix-one-line.events.jsonl").read_text())
        _write(mixed / "r2" / "trajectory.json", [{"id": 1}])
        _write(mixed / "r3" / "atif" / "claude" / "trajectory.json", {"schema_version": "ATIF-v1.6", "steps": []})
        found = {p.relative_to(mixed).as_posix(): f for p, f in adapters.find_trajectories(mixed)}
        assert found == {
            "r1/events.jsonl": "copilot",
            "r2/trajectory.json": "openhands",
            "r3/atif/claude/trajectory.json": "atif",
        }
        with pytest.raises(ValueError, match="several formats"):
            adapters.detect(mixed)


class TestExistingFormatsUnchanged:
    """trace.load gives exactly what each format's reader gives."""

    def test_openhands(self, tmp_path):
        from swe_trace_sdk._generator_openhands import OpenHandsTraceGenerator

        events = [
            {"id": 1, "source": "user", "action": "message", "args": {"content": "fix it"}},
            {"id": 2, "source": "agent", "action": "run", "args": {"command": "ls /testbed", "thought": "look"}},
            {"id": 3, "source": "agent", "observation": "run", "cause": 2, "content": "a.py"},
            {
                "id": 4,
                "source": "agent",
                "action": "edit",
                "args": {"command": "str_replace", "path": "/testbed/a.py", "old_str": "x = 1", "new_str": "x = 2"},
            },
            {"id": 5, "source": "agent", "observation": "edit", "cause": 4, "content": "edited", "message": "ok"},
        ]
        p = _write(tmp_path / "trajectory_openhands.json", events)
        assert trace.load(str(p), format="openhands").to_dict() == OpenHandsTraceGenerator().generate(str(p)).to_dict()
        assert trace.load(str(p), format="auto").to_dict() == OpenHandsTraceGenerator().generate(str(p)).to_dict()

    def test_atif(self, tmp_path):
        from swe_trace_sdk._generator_atif import ATIFTraceGenerator

        data = {
            "schema_version": "ATIF-v1.6",
            "agent": {"name": "claude-code"},
            "steps": [
                {"step_id": 1, "source": "user", "message": "fix"},
                {
                    "step_id": 2,
                    "source": "agent",
                    "tool_calls": [
                        {"tool_call_id": "c1", "function_name": "Read", "arguments": {"file_path": "/repo/a.py"}},
                        {"tool_call_id": "c2", "function_name": "Bash", "arguments": {"command": "pytest"}},
                    ],
                    "observation": {
                        "results": [
                            {"source_call_id": "c1", "content": "x"},
                            {"source_call_id": "c2", "content": "1 passed"},
                        ]
                    },
                },
            ],
        }
        p = _write(tmp_path / "trajectory.json", data)
        assert trace.load(str(p), format="atif").to_dict() == ATIFTraceGenerator().generate(str(p)).to_dict()
        assert (
            trace.load(str(p), format="atif", inline_subagents=False).to_dict()
            == ATIFTraceGenerator(inline_subagents=False).generate(str(p)).to_dict()
        )

    def test_chatlog(self, tmp_path):
        from swe_trace_sdk._generator import TraceGenerator

        logs = [
            {"id": "r0", "kind": "request", "metadata": {"model": "m"}, "response": {"message": "plan"}},
            {"id": "t1", "kind": "toolCall", "tool": "read_file", "args": {"filePath": "/a.py"}, "response": ["x"]},
            {"id": "r1", "kind": "request", "metadata": {"model": "m"}, "response": {"message": "done"}},
        ]
        p = _write(tmp_path / "chat-export-logs.json", {"prompts": [{"logs": logs}]})
        assert trace.load(str(p), format="chatlog").to_dict() == TraceGenerator().generate(str(p)).to_dict()

    def test_saved_trace_round_trip(self, tmp_path):
        t = trace.load(str(FIXTURES / "fix-one-line.events.jsonl"), format="copilot")
        p = tmp_path / "saved.json"
        t.save(str(p))
        assert adapters.detect(p) == "trace"
        assert trace.load(str(p), format="auto").to_dict() == t.to_dict()


# ═══════════════════════════════════════════════════════════════════════════
# Patch parser
# ═══════════════════════════════════════════════════════════════════════════


class TestPatches:
    def test_begin_patch_all_operations(self):
        ops = parse_patch(
            "*** Begin Patch\n"
            "*** Add File: pkg/new.py\n+def f():\n+    return 1\n"
            "*** Delete File: pkg/old.py\n"
            "*** Update File: pkg/a.py\n*** Move to: pkg/b.py\n"
            "@@ def g():\n     x = 1\n-    return x\n+    return x + 1\n"
            "@@\n y = 2\n-z = 3\n+z = 4\n\n"
            "*** Update File: pkg/c.py\n@@\n-a\n+b\n*** End of File\n"
            "*** End Patch\n"
        )
        assert [(o.kind, o.path, o.move_to) for o in ops] == [
            ("add", "pkg/new.py", None),
            ("delete", "pkg/old.py", None),
            ("update", "pkg/a.py", "pkg/b.py"),
            ("update", "pkg/c.py", None),
        ]
        assert ops[0].content == "def f():\n    return 1"
        assert [(h.old, h.new, h.header) for h in ops[2].hunks] == [
            ("    x = 1\n    return x", "    x = 1\n    return x + 1", "def g():"),
            ("y = 2\nz = 3", "y = 2\nz = 4", ""),
        ]
        assert [(h.old, h.new) for h in ops[3].hunks] == [("a", "b")]

    def test_blank_context_line_and_first_hunk_without_header(self):
        ops = parse_patch("*** Begin Patch\n*** Update File: m.py\n a = 1\n\n-b = 2\n+b = 3\n*** End Patch")
        assert [(h.old, h.new) for h in ops[0].hunks] == [("a = 1\n\nb = 2", "a = 1\n\nb = 3")]

    def test_pure_rename_has_no_hunks(self):
        ops = parse_patch("*** Begin Patch\n*** Update File: a.py\n*** Move to: b.py\n*** End Patch\n")
        assert [(o.kind, o.path, o.move_to, o.hunks) for o in ops] == [("update", "a.py", "b.py", [])]

    def test_unified_diff(self):
        ops = parse_patch(
            "diff --git a/pkg/a.py b/pkg/a.py\n--- a/pkg/a.py\n+++ b/pkg/a.py\n"
            "@@ -1,3 +1,3 @@\n x = 1\n--- y\n+++ y\n z = 3\n"
            "--- /dev/null\n+++ b/pkg/new.py\n@@ -0,0 +1,2 @@\n+n = 1\n+m = 2\n"
            "--- a/pkg/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-q = 1\n"
        )
        assert [(o.kind, o.path) for o in ops] == [
            ("update", "pkg/a.py"),
            ("add", "pkg/new.py"),
            ("delete", "pkg/gone.py"),
        ]
        assert [(h.old, h.new) for h in ops[0].hunks] == [("x = 1\n-- y\nz = 3", "x = 1\n++ y\nz = 3")]
        assert ops[1].content == "n = 1\nm = 2"

    def test_not_a_patch(self):
        assert parse_patch("") == [] and parse_patch("hello\nworld") == [] and parse_patch(None) == []


# ═══════════════════════════════════════════════════════════════════════════
# Copilot: the recorded sessions
# ═══════════════════════════════════════════════════════════════════════════


class TestCopilotRecorded:
    def test_fix_one_line(self):
        t = trace.load(str(FIXTURES / "fix-one-line.events.jsonl"), format="copilot")
        s = steps(t)
        assert [(x.log_entry.tool, x.resulting_state) for x in s] == [
            ("run_in_terminal", "terminal:git"),
            ("file_search", "file_search:found:**/*"),
            ("grep_search", "grep_search:found_matches"),
            ("read_file", "file_read:inventory/stock.py"),
            ("read_file", "file_read:tests/test_stock.py"),
            ("run_in_terminal", "terminal:find"),
            ("replace_string_in_file", "file_modified:inventory/stock.py"),
            ("run_in_terminal", "terminal:python"),
        ]
        assert [x.intent_stage for x in s][-2:] == ["implementation", "verification"]
        edit = s[6].log_entry.args
        assert edit["filePath"] == "/inventory/stock.py"
        assert edit["oldString"].strip().endswith("if q <= threshold)") and edit["newString"].strip().endswith(
            "if q < threshold)"
        )
        m = t.metadata
        assert (m["source_format"], m["model"], m["agent_version"]) == ("copilot", "gpt-6-luna", "1.0.128")
        assert (m["total_prompt_tokens"], m["total_completion_tokens"], m["token_source"]) == (
            80182,
            513,
            "session.usage_record",
        )
        # Each API call's tokens go to the first step it produced; the final answer (16590 in, 42 out) produced none.
        assert sum(x.metadata["input_tokens"] for x in s) == 80182 - 16590
        assert sum(x.metadata["output_tokens"] for x in s) == 513 - 42
        assert m["human_input_count"] == 1 and m["human_input_positions"] == [0]
        assert m["workspace_root"] == "/home/dev/inventory"
        assert "Issue: Stock.below" in m["task_description"] and "All 4 tests pass" in m["final_message"]

    def test_subagent_and_async_shell(self):
        t = trace.load(str(FIXTURES / "subagent-and-async-shell.events.jsonl"), format="copilot")
        s, m = steps(t), t.metadata
        assert m["tool_calls"] == 15 and len(s) == 12
        assert m["skipped_tools"] == {"read_agent": 1, "task": 1}
        assert (m["subagent_count"], m["subagents_failed"], m["subagent_steps"]) == (1, 1, 0)
        assert m["human_input_count"] == 1  # the sub-agent's prompt is not a human message
        pytest_step = s[-1]
        assert pytest_step.log_entry.args["command"] == "python -m pytest -q"
        assert (
            "started in background" in pytest_step.log_entry.response and "6 passed" in pytest_step.log_entry.response
        )
        assert pytest_step.metadata["exit_code"] == 0 and m["shell_reads_folded"] == 1
        assert s[2].log_entry.args["searchPaths"] == ["/"]

    def test_stream_matches_journal(self):
        j = trace.load(str(FIXTURES / "subagent-and-async-shell.events.jsonl"), format="copilot")
        st = trace.load(str(FIXTURES / "subagent-and-async-shell.stream.jsonl"), format="copilot")

        def sig(t):
            return [
                (
                    x.log_entry.tool,
                    x.resulting_state,
                    json.dumps(x.log_entry.args, sort_keys=True),
                    x.log_entry.response,
                    x.intent_stage,
                    x.metadata.get("exit_code"),
                )
                for x in steps(t)
            ]

        assert sig(st) == sig(j)
        assert st.metadata["token_source"].startswith("assistant.message outputTokens")
        assert (
            st.metadata["total_prompt_tokens"] == 0
            and st.metadata["total_completion_tokens"] == j.metadata["total_completion_tokens"]
        )
        assert st.metadata["exit_code"] == 0

    def test_patch_move_and_resume(self):
        t = trace.load(str(FIXTURES / "patch-move-and-resume.events.jsonl"), format="copilot")
        s, m = steps(t), t.metadata
        assert m["tool_calls"] == 16 and len(s) == 18
        assert (s[0].resulting_state, s[0].metadata["success"]) == ("file_read:docs/design.md", False)
        assert s[1].log_entry.args == {"filePath": "/shapes/area.py", "startLine": 1, "endLine": 6}
        assert s[2].log_entry.args == {"filePath": "/shapes/area.py", "startLine": 7}
        patch = [(x.log_entry.tool, x.log_entry.args["filePath"], x.metadata.get("patch_part")) for x in s[6:10]]
        assert patch == [
            ("create_file", "/shapes/compat.py", "1/4"),
            ("delete_file", "/shapes/legacy.py", "2/4"),
            ("replace_string_in_file", "/shapes/__init__.py", "3/4"),
            ("create_file", "/shapes/perimeter.py", "4/4"),
        ]
        assert [x.resulting_state for x in s[6:10]] == [
            "file_created:shapes/compat.py",
            "tool_result:delete_file:success",
            "file_modified:shapes/__init__.py",
            "file_created:shapes/perimeter.py",
        ]
        assert s[6].metadata["input_tokens"] > 0 and all(x.metadata["input_tokens"] == 0 for x in s[7:10])
        assert (m["human_input_count"], m["human_input_positions"], m["resume_count"]) == (2, [0, 15], 1)

    def test_model_unavailable(self):
        t = trace.load(str(FIXTURES / "model-unavailable.events.jsonl"), format="copilot")
        assert steps(t) == [] and t.metadata["error_count"] == 1 and t.metadata["num_entries"] == 0


# ═══════════════════════════════════════════════════════════════════════════
# Copilot: synthetic edge cases
# ═══════════════════════════════════════════════════════════════════════════


class Session:
    """Builds a Copilot events.jsonl."""

    def __init__(self, root="/repo", cwd=None, prefix="e"):
        self._ids = itertools.count(1)
        self._prefix = prefix
        self.events = [
            self.ev(
                "session.start",
                {
                    "sessionId": "s",
                    "copilotVersion": "1.0.128",
                    "producer": "copilot-agent",
                    "context": {"cwd": cwd or root, "gitRoot": root},
                },
            )
        ]

    def ev(self, type_, data=None, **envelope):
        e = {
            "type": type_,
            "data": data or {},
            "id": f"{self._prefix}{next(self._ids)}",
            "timestamp": "2026-12-18T00:00:00Z",
            "parentId": None,
        }
        e.update({k: v for k, v in envelope.items() if v is not None})
        return e

    def add(self, type_, data=None, **envelope):
        e = self.ev(type_, data, **envelope)
        self.events.append(e)
        return e

    def call(self, cid, name, args, *, success=True, content="ok", agent=None, complete=True, **done):
        start = self.add(
            "tool.execution_start", {"toolCallId": cid, "toolName": name, "arguments": args}, agentId=agent
        )
        if complete:
            data = {"toolCallId": cid, "success": success, **done}
            if content is not None:
                data["result"] = {"content": content}
            self.add("tool.execution_complete", data, agentId=agent)
        return start

    def write(self, path: Path, extra_lines=()) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(e) + "\n" for e in self.events) + "".join(extra_lines))
        return path

    def load(self, tmp_path, name="events.jsonl", **options):
        return trace.load(str(self.write(tmp_path / name)), format="copilot", **options)


class TestCopilotTools:
    def test_claude_style_tools(self, tmp_path):
        s = Session()
        s.call("c1", "create", {"path": "/repo/pkg/new.py", "file_text": "x = 1\n"})
        s.call("c2", "edit", {"path": "/repo/pkg/a.py", "old_str": "a = 1", "new_str": "a = 2"})
        s.call(
            "c3",
            "edit",
            {"path": "/repo/pkg/a.py", "old_str": "zzz", "new_str": "y"},
            success=False,
            content=None,
            error={"message": "No match found", "code": "failure"},
        )
        s.call("c4", "view", {"path": "/repo/pkg/a.py", "view_range": [3, 9]})
        s.call("c5", "view", {"path": "/repo/pkg"}, toolTelemetry={"properties": {"viewType": "directory"}})
        s.call("c6", "edit", {"command": "insert", "path": "/repo/pkg/a.py", "insert_line": 4, "new_str": "b = 1"})
        got = [(x.log_entry.tool, x.resulting_state, x.log_entry.args) for x in steps(s.load(tmp_path))]
        assert got == [
            ("create_file", "file_created:pkg/new.py", {"filePath": "/pkg/new.py", "content": "x = 1\n"}),
            (
                "replace_string_in_file",
                "file_modified:pkg/a.py",
                {"filePath": "/pkg/a.py", "oldString": "a = 1", "newString": "a = 2"},
            ),
            (
                "replace_string_in_file",
                "file_modify_failed:pkg/a.py",
                {"filePath": "/pkg/a.py", "oldString": "zzz", "newString": "y"},
            ),
            ("read_file", "file_read:pkg/a.py", {"filePath": "/pkg/a.py", "startLine": 3, "endLine": 9}),
            ("list_dir", "dir_listed:", {"filePath": "/pkg"}),
            (
                "replace_string_in_file",
                "file_modified:pkg/a.py",
                {"filePath": "/pkg/a.py", "newString": "b = 1", "insert_line": 4},
            ),
        ]

    def test_failed_edit_response(self, tmp_path):
        s = Session()
        s.call(
            "c1",
            "edit",
            {"path": "/repo/a.py", "old_str": "x", "new_str": "y"},
            success=False,
            content=None,
            error={"message": "No match found"},
        )
        (st,) = steps(s.load(tmp_path))
        assert st.log_entry.response == "Failed: No match found" and st.metadata["success"] is False

    def test_patch_parts_follow_file_edits(self, tmp_path):
        s = Session()
        patch = (
            "*** Begin Patch\n*** Update File: a.py\n@@\n-x\n+y\n*** Update File: /repo/b.py\n@@\n-p\n+q\n*** End Patch"
        )
        s.call(
            "c1", "apply_patch", patch, content="Modified 1 file(s)", fileEdits=[{"path": "/repo/a.py", "kind": "edit"}]
        )
        got = [(x.log_entry.args["filePath"], x.resulting_state) for x in steps(s.load(tmp_path))]
        assert got == [("/a.py", "file_modified:a.py"), ("/b.py", "file_modify_failed:b.py")]

    def test_unreadable_patch_kept_as_one_step(self, tmp_path):
        s = Session()
        s.call("c1", "apply_patch", "this is not a patch")
        (st,) = steps(s.load(tmp_path))
        assert st.log_entry.tool == "apply_patch" and st.log_entry.args == {"input": "this is not a patch"}

    def test_incomplete_call(self, tmp_path):
        s = Session()
        s.call("c1", "edit", {"path": "/repo/a.py", "old_str": "x", "new_str": "y"}, complete=False)
        t = s.load(tmp_path)
        (st,) = steps(t)
        assert st.resulting_state == "file_modify_failed:a.py" and st.metadata["incomplete"] is True
        assert t.metadata["incomplete_tool_calls"] == 1

    def test_searches(self, tmp_path):
        s = Session()
        s.call(
            "c1",
            "rg",
            {"pattern": "foo", "glob": "*.py", "paths": ["/repo/src"]},
            content="",
            toolTelemetry={"properties": {"matches_found": "false"}},
        )
        s.call("c2", "glob", {"pattern": "**/*.rs"}, content="", toolTelemetry={"properties": {"files_found": "false"}})
        s.call("c3", "semantic_code_search", {"query": "where is auth"})
        got = [(x.log_entry.tool, x.resulting_state, x.log_entry.args) for x in steps(s.load(tmp_path))]
        assert got == [
            (
                "grep_search",
                "grep_search:no_matches",
                {"query": "foo", "includePattern": "*.py", "searchPaths": ["/src"]},
            ),
            ("file_search", "file_search:not_found:**/*.rs", {"query": "**/*.rs"}),
            ("semantic_search", "semantic_search:results", {"query": "where is auth"}),
        ]

    def test_shells(self, tmp_path):
        s = Session()
        s.call(
            "c1",
            "bash",
            {"command": "python -i", "mode": "async"},
            content="<command started in background with shellId: 3>",
            structuredContent=None,
        )
        s.events[-1]["data"]["result"]["structuredContent"] = {"shellId": "3"}
        s.call("c2", "write_bash", {"shellId": "3", "input": "print(1)"}, content="")
        s.call("c3", "read_bash", {"shellId": "3"}, content="1", shellExecution={"exitCode": 0})
        s.call("c4", "read_bash", {"shellId": "99"}, content="?")
        s.call("c5", "stop_bash", {"shellId": "3"})
        t = s.load(tmp_path)
        st = steps(t)
        assert [(x.log_entry.args, x.resulting_state) for x in st] == [
            ({"command": "python -i"}, "terminal:python"),
            ({"command": "print(1)", "is_input": True}, "terminal:print(1)"),
        ]
        assert st[1].log_entry.response == "1" and st[1].metadata["exit_code"] == 0
        assert st[0].log_entry.response == "<command started in background with shellId: 3>"
        assert t.metadata["shell_reads_folded"] == 1 and t.metadata["skipped_tools"] == {"read_bash": 1, "stop_bash": 1}

    def test_skipped_calls(self, tmp_path, caplog):
        s = Session()
        s.call("c1", "report_intent", {"intent": "x"})
        s.call("c2", "github-mcp-server-get_file_contents", {"path": "x"})
        s.events[-2]["data"]["mcpServerName"] = "github-mcp-server"
        s.call("c3", "bash", {"command": "ls"}, isUserRequested=True)
        s.call("c4", "frobnicate", {})
        s.call("c5", "bash", {"command": "ls"})
        s.add("tool.user_requested", {"toolCallId": "c5"})
        with caplog.at_level(logging.WARNING):
            t = s.load(tmp_path)
        assert steps(t) == []
        assert t.metadata["skipped_tools"] == {
            "(run by the user)": 2,
            "frobnicate": 1,
            "github-mcp-server-get_file_contents": 1,
            "report_intent": 1,
        }
        assert "Unknown Copilot tool 'frobnicate'" in caplog.text


class TestCopilotSessions:
    def test_subagents_inlined_in_order(self, tmp_path):
        s = Session()
        s.call("t1", "task", {"prompt": "explore"}, content="Agent started in background with agent_id: sub1")
        s.add("subagent.started", {"toolCallId": "t1", "agentName": "explore"}, agentId="sub1")
        s.call("c1", "view", {"path": "/repo/a.py"}, agent="sub1")
        s.call("c2", "view", {"path": "/repo/b.py"})
        s.add("user.message", {"content": "sub-agent prompt"}, agentId="sub1")
        s.call("c3", "rg", {"pattern": "x"}, agent="sub1")
        t = s.load(tmp_path)
        assert [(x.log_entry.tool, x.metadata["agent_name"]) for x in steps(t)] == [
            ("read_file", "explore"),
            ("read_file", ""),
            ("grep_search", "explore"),
        ]
        assert t.metadata["subagent_steps"] == 2 and t.metadata["human_input_count"] == 0
        t2 = trace.load(str(tmp_path / "events.jsonl"), format="copilot", inline_subagents=False)
        assert [x.log_entry.args["filePath"] for x in steps(t2)] == ["/b.py"]
        assert t2.metadata["skipped_tools"] == {"(sub-agent calls)": 2, "task": 1}

    def test_human_messages(self, tmp_path):
        s = Session()
        s.add("user.message", {"content": "do it"})
        s.call("c1", "apply_patch", "*** Begin Patch\n*** Add File: a.py\n+x\n*** Add File: b.py\n+y\n*** End Patch")
        s.add("user.message", {"content": "continue", "isAutopilotContinuation": True})
        s.add("user.message", {"content": "hidden", "source": "skill-pdf"})
        s.add("user.message", {"content": "and also"})
        s.call("c2", "bash", {"command": "ls"})
        m = s.load(tmp_path).metadata
        assert (m["human_input_count"], m["human_input_positions"], m["task_description"]) == (2, [0, 2], "do it")

    def test_tokens(self, tmp_path):
        s = Session()
        s.add(
            "session.usage_record", {"usage": {"accounting": {"usageId": "A"}, "inputTokens": 100, "outputTokens": 7}}
        )
        s.add(
            "assistant.message",
            {
                "messageId": "m1",
                "apiCallId": "A",
                "content": "",
                "outputTokens": 7,
                "toolRequests": [
                    {"toolCallId": "c1", "name": "report_intent"},
                    {"toolCallId": "c2", "name": "bash"},
                    {"toolCallId": "c3", "name": "bash"},
                ],
            },
        )
        s.call("c1", "report_intent", {})
        s.call("c2", "bash", {"command": "ls"})
        s.call("c3", "bash", {"command": "pwd"})
        s.add("assistant.usage", {"apiCallId": "B", "inputTokens": 50, "outputTokens": 5}, ephemeral=True)
        s.add(
            "assistant.message",
            {
                "messageId": "m2",
                "apiCallId": "B",
                "outputTokens": 5,
                "toolRequests": [{"toolCallId": "c4", "name": "bash"}],
            },
        )
        s.call("c4", "bash", {"command": "id"})
        s.add(
            "assistant.message",
            {
                "messageId": "m3",
                "apiCallId": "C",
                "outputTokens": 3,
                "toolRequests": [{"toolCallId": "c5", "name": "bash"}],
            },
        )
        s.call("c5", "bash", {"command": "env"})
        t = s.load(tmp_path)
        assert [(x.metadata["input_tokens"], x.metadata["output_tokens"]) for x in steps(t)] == [
            (100, 7),
            (0, 0),
            (50, 5),
            (0, 3),
        ]
        assert (t.metadata["total_prompt_tokens"], t.metadata["total_completion_tokens"]) == (150, 12)

    def test_paths_and_commands(self, tmp_path):
        s = Session(root="/repo", cwd="/repo/sub")
        s.call("c1", "view", {"path": "mod.py"})
        s.call("c2", "view", {"path": "../top.py"})
        s.call("c3", "view", {"path": "/usr/lib/python3/x.py"})
        s.call("c4", "view", {"path": "/repo2/y.py"})
        s.call("c5", "bash", {"command": "cd /repo && python /repo/sub/mod.py > /repo2/out.txt; ls /repo"})
        s.add("session.context_changed", {"cwd": "/other", "gitRoot": "/other"})
        s.call("c6", "view", {"path": "/other/z.py"})
        st = steps(s.load(tmp_path))
        assert [x.log_entry.args.get("filePath") for x in st[:4]] == [
            "/sub/mod.py",
            "/top.py",
            "/usr/lib/python3/x.py",
            "/repo2/y.py",
        ]
        ws = CANONICAL_WORKSPACE
        assert st[4].log_entry.args["command"] == f"cd {ws} && python {ws}/sub/mod.py > /repo2/out.txt; ls {ws}"
        assert st[4].log_entry.raw_data["command_verbatim"].startswith("cd /repo && ")
        assert st[5].log_entry.args["filePath"] == "/z.py"

    def test_workspace_helper(self):
        win = _Workspace(root="C:/work/Repo", cwd="C:/work/Repo")
        assert win.rel("C:\\work\\Repo\\pkg\\A.py") == "/pkg/A.py" and win.rel("c:/WORK/repo/pkg/a.py") == "/pkg/a.py"
        mac = _Workspace(root="/private/tmp/r", cwd="/private/tmp/r")
        assert mac.rel("/tmp/r/a.py") == "/a.py" and mac.command("cat /tmp/r/a.py") == "cat /testbed/a.py"
        same = _Workspace(root="/testbed", cwd="/testbed")
        assert same.command("cd /testbed && ls") == "cd /testbed && ls" and same.rel("/testbed") == "/"
        none = _Workspace()
        assert (
            none.rel("a/b.py") == "/a/b.py"
            and none.rel("/abs/c.py") == "/abs/c.py"
            and none.command("ls /x") == "ls /x"
        )
        rootfs = _Workspace(root="/", cwd="/")
        assert rootfs.rel("/etc/hosts") == "/etc/hosts" and rootfs.command("ls /etc") == "ls /etc"


class TestCopilotJournal:
    def test_damaged_lines_checkpoints_and_duplicates(self, tmp_path):
        s = Session()
        first = s.call("c1", "bash", {"command": "ls"})
        s.events.append(dict(first))  # the same event twice
        s.add(
            "tool.execution_start",
            {"toolCallId": "old", "toolName": "bash", "arguments": {"command": "rm -rf /"}},
            checkpoint=True,
        )
        s.write(tmp_path / "events.jsonl", extra_lines=['{"type": "tool.execution_start", "data": {"toolC'])
        t = trace.load(str(tmp_path / "events.jsonl"), format="copilot")
        assert [x.log_entry.args["command"] for x in steps(t)] == ["ls"]
        assert (t.metadata["invalid_lines"], t.metadata["checkpoint_records_skipped"]) == (1, 1)

    def test_rotated_journal(self, tmp_path):
        old = Session(prefix="old-")
        old.call("c1", "bash", {"command": "first"})
        old.write(tmp_path / "events.1.jsonl")
        new = Session(prefix="new-")
        new.events = [
            new.ev("session.journal_link", {"previousFile": "events.1.jsonl", "sessionId": "s", "version": 1})
        ]
        new.add(
            "tool.execution_start",
            {"toolCallId": "c1", "toolName": "bash", "arguments": {"command": "first"}},
            checkpoint=True,
        )
        new.call("c2", "bash", {"command": "second"})
        new.write(tmp_path / "events.jsonl")
        t = trace.load(str(tmp_path / "events.jsonl"), format="copilot")
        assert [x.log_entry.args["command"] for x in steps(t)] == ["first", "second"]
        assert (
            t.metadata["journal_files"] == ["events.1.jsonl", "events.jsonl"] and not t.metadata["journal_incomplete"]
        )

        (tmp_path / "events.1.jsonl").unlink()
        t = trace.load(str(tmp_path / "events.jsonl"), format="copilot")
        assert [x.log_entry.args["command"] for x in steps(t)] == ["second"] and t.metadata["journal_incomplete"]

    def test_rewinds_in_a_stream(self, tmp_path):
        s = Session()
        s.call("c1", "bash", {"command": "keep"})
        undone = s.call("c2", "bash", {"command": "undone"})
        s.add("session.snapshot_rewind", {"upToEventId": undone["id"], "eventsRemoved": 2}, ephemeral=True)
        s.call("c3", "bash", {"command": "after"})
        drop = s.call("c4", "bash", {"command": "dropped by id"})
        s.add(
            "session.snapshot_rewind",
            {"upToEventId": drop["id"], "eventIds": [drop["id"]], "eventsRemoved": 1},
            ephemeral=True,
        )
        s.add("assistant.message_delta", {"messageId": "m", "deltaContent": "hi"}, ephemeral=True)
        s.events.append({"type": "result", "timestamp": "t", "sessionId": "s", "exitCode": 1})
        t = s.load(tmp_path, name="stream.jsonl")
        assert [x.log_entry.args["command"] for x in steps(t)] == ["keep", "after"]
        # the completion of c4 survives its rewound start, and is ignored as a completion without a start
        assert t.metadata["rewound_events"] == 3 and t.metadata["exit_code"] == 1


class TestReviewFindings:
    """Cases found in review, each of which once gave a wrong result."""

    def test_split_response_tokens_counted_once(self, tmp_path):
        s = Session()
        s.add(
            "session.usage_record",
            {"usage": {"accounting": {"usageId": "api-1"}, "inputTokens": 1000, "outputTokens": 50}},
        )
        for k, cid in enumerate(("c1", "c2")):
            s.add(
                "assistant.message",
                {
                    "messageId": f"m{k}",
                    "apiCallId": "api-1",
                    "chunkIndex": k,
                    "chunkCount": 2,
                    "toolRequests": [{"toolCallId": cid, "name": "view"}],
                },
            )
            s.call(cid, "view", {"path": f"/repo/{cid}.py"})
        t = s.load(tmp_path)
        assert [(x.metadata["input_tokens"], x.metadata["output_tokens"]) for x in steps(t)] == [(1000, 50), (0, 0)]

    def test_root_replaced_only_as_a_whole_path(self):
        tmp = _Workspace(root="/tmp/x", cwd="/tmp/x")
        assert tmp.command("cd /private/tmp/x && ls /tmp/x/a") == "cd /testbed && ls /testbed/a"
        repo = _Workspace(root="/repo", cwd="/repo")
        assert repo.command("ls /srv/repo/a ~/repo x/repo /repo") == "ls /srv/repo/a ~/repo x/repo /testbed"
        assert repo.command("PYTHONPATH=/repo:/repo/lib python") == "PYTHONPATH=/testbed:/testbed/lib python"
        win = _Workspace(root="C:/Users/x/repo", cwd="C:/Users/x/repo")
        assert win.command("cd C:\\Users\\x\\Repo && dir c:/users/x/repo/src") == "cd /testbed && dir /testbed/src"

    def test_workspace_edge_paths(self):
        ws = _Workspace(root="/repo", cwd="/repo")
        assert ws.rel("~/notes.py") == "~/notes.py"
        none = _Workspace()
        assert none.rel("../x.py") == "../x.py" and none.rel("./a/../b.py") == "/b.py"
        from swe_trace_sdk.adapters.copilot import _context_root

        moved = _context_root({"cwd": "c:/WORK/repo/sub"}, _Workspace(root="C:/work/repo", cwd="C:/work/repo"))
        assert moved.root == "C:/work/repo"

    def test_other_files_with_history_are_not_openhands(self, tmp_path):
        swe_agent = _write(
            tmp_path / "x.traj", {"environment": "e", "trajectory": [], "history": [{"role": "system"}], "info": {}}
        )
        with pytest.raises(ValueError, match="not a trajectory"):
            adapters.detect(swe_agent)
        record = _write(tmp_path / "r.json", {"instance_id": "a__b-1", "history": [{"id": 0, "action": "message"}]})
        assert adapters.detect(record) == "openhands"

    def test_detection_order_does_not_depend_on_imports(self):
        import os
        import subprocess
        import sys

        code = (
            "import swe_trace_sdk.adapters.copilot, swe_trace_sdk.adapters.builtin\n"
            "from swe_trace_sdk import adapters\nprint(adapters.names())"
        )
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True).stdout
        assert out.strip() == str(["trace", "atif", "chatlog", "openhands", "copilot"])

    def test_patch_parts_follow_file_edits_when_the_call_failed(self, tmp_path):
        s = Session()
        patch = "*** Begin Patch\n*** Update File: a.py\n@@\n-x\n+y\n*** Update File: b.py\n@@\n-p\n+q\n*** End Patch"
        s.call(
            "c1",
            "apply_patch",
            patch,
            success=False,
            content=None,
            error={"message": "b.py: no match"},
            fileEdits=[{"path": "/repo/a.py", "kind": "edit"}],
        )
        got = [(x.resulting_state, x.metadata["success"]) for x in steps(s.load(tmp_path))]
        assert got == [("file_modified:a.py", True), ("file_modify_failed:b.py", False)]

    def test_one_line_journal_without_final_newline(self, tmp_path):
        p = tmp_path / "events.jsonl"
        p.write_text(json.dumps({"type": "session.start", "data": {"sessionId": "s"}, "id": "e1"}))
        assert adapters.detect(p) == "copilot"


class TestSWEbenchContainers:
    """Copilot CLI in a SWE-bench container, as an evaluation platform runs it: the repository at /testbed, the
    OpenHands prompt naming it /workspace/<repo> (a link), and commands that set up conda first."""

    def container_session(self, cwd="/testbed"):
        s = Session(root="/testbed", cwd=cwd)
        s.call("c1", "view", {"path": "/testbed/django/db/models/aggregates.py"})
        s.call("c2", "rg", {"pattern": "def as_sql", "paths": "django/db/models/expressions.py"})
        s.call(
            "c3",
            "apply_patch",
            "*** Begin Patch\n*** Update File: /workspace/django/django/db/models/aggregates.py\n@@\n"
            "-        extra_context['distinct'] = 'DISTINCT' if self.distinct else ''\n"
            "+        extra_context['distinct'] = 'DISTINCT ' if self.distinct else ''\n*** End Patch\n",
            fileEdits=[{"path": "/workspace/django/django/db/models/aggregates.py", "kind": "edit"}],
        )
        s.call("c4", "bash", {"command": "cd /workspace/django && sed -n 71p django/db/models/aggregates.py"})
        s.call(
            "c5",
            "bash",
            {
                "command": "source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed && "
                "PYTHONPATH=. python tests/runtests.py aggregation"
            },
        )
        return s

    def test_workspace_link_is_the_repository(self, tmp_path):
        st = steps(self.container_session().load(tmp_path))
        assert st[0].log_entry.args["filePath"] == "/django/db/models/aggregates.py"
        assert st[1].log_entry.args["searchPaths"] == ["/django/db/models/expressions.py"]
        assert (st[2].log_entry.args["filePath"], st[2].resulting_state) == (
            "/django/db/models/aggregates.py",
            "file_modified:django/db/models/aggregates.py",
        )
        assert st[3].log_entry.args["command"] == "cd /testbed && sed -n 71p django/db/models/aggregates.py"

    def test_conda_setup_is_removed(self, tmp_path):
        st = steps(self.container_session().load(tmp_path))
        assert st[4].log_entry.args["command"] == "PYTHONPATH=. python tests/runtests.py aggregation"
        assert st[4].log_entry.raw_data["command_verbatim"].startswith("source /opt/miniconda3")

    def test_working_directory_that_links_to_the_repository(self, tmp_path):
        s = Session(root="/srv/checkout", cwd="/home/dev/proj")  # git resolved the link to /srv/checkout
        s.call("c1", "view", {"path": "pkg/a.py"})
        s.call("c2", "view", {"path": "/home/dev/proj/pkg/b.py"})
        s.call("c3", "view", {"path": "/srv/checkout/pkg/c.py"})
        assert [x.log_entry.args["filePath"] for x in steps(s.load(tmp_path))] == [
            "/pkg/a.py",
            "/pkg/b.py",
            "/pkg/c.py",
        ]

    def test_workspace_paths_outside_swebench_stay_absolute(self):
        ws = _Workspace(root="/home/dev/repo", cwd="/home/dev/repo")
        assert ws.rel("/workspace/django/x.py") == "/workspace/django/x.py"
        assert ws.command("ls /workspace/django") == "ls /workspace/django"
        sb = _Workspace(root="/testbed", cwd="/testbed")
        assert sb.rel("/workspace/django") == "/" and sb.rel("/workspace") == "/workspace"
        assert sb.command("ls /workspace/django2/x /srv/workspace/django") == "ls /testbed/x /srv/workspace/django"


def test_openhands_skill_invocations_are_skipped_quietly(tmp_path, caplog):
    from swe_trace_sdk._generator_openhands import OpenHandsTraceGenerator

    events = [
        {"id": 1, "source": "agent", "action": "invoke_skill", "args": {"name": "simplified-technical-english"}},
        {
            "id": 2,
            "source": "agent",
            "observation": "invoke_skill",
            "cause": 1,
            "content": "# Simplified Technical English",
        },
        {"id": 3, "source": "agent", "action": "run", "args": {"command": "ls /testbed"}},
        {"id": 4, "source": "agent", "observation": "run", "cause": 3, "content": "django"},
    ]
    p = _write(tmp_path / "trajectory.json", events)
    with caplog.at_level(logging.WARNING):
        t = OpenHandsTraceGenerator().generate(str(p))
    assert [s.resulting_state for s in steps(t)] == ["terminal:ls"]
    assert "invoke_skill" not in caplog.text
