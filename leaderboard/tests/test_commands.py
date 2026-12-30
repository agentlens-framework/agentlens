"""Tests for comparing terminal steps action by action (commands.py, scoring.terminal_actions; leaderboard version 1.2).

Usage (requires the SDK: pip install ./sdk):
    python -m unittest discover -s leaderboard/tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import commands  # noqa: E402


class SplitTests(unittest.TestCase):
    def test_top_level_separators(self):
        self.assertEqual(commands.split_command("cd /testbed && sed -n '1,80p' a.py; grep -n x b.py || true\npytest -q"),
                         ["cd /testbed", "sed -n '1,80p' a.py", "grep -n x b.py", "true", "pytest -q"])

    def test_what_stays_one_action(self):
        cases = {
            "grep -rn 'a && b; c' src | head -5": ["grep -rn 'a && b; c' src | head -5"],
            'python -c "import a; print(a)"': ['python -c "import a; print(a)"'],
            "X=$(cd a && pwd)": ["X=$(cd a && pwd)"],
            "(cd tests && python runtests.py)": ["(cd tests && python runtests.py)"],
            "{ echo a; echo b; } > out.txt": ["{ echo a; echo b; } > out.txt"],
            "for f in a b; do sed -n 1,5p $f; done": ["for f in a b; do sed -n 1,5p $f; done"],
            "if [ -f x ]; then cat x; else echo no; fi": ["if [ -f x ]; then cat x; else echo no; fi"],
            "while read l; do echo $l; done < f": ["while read l; do echo $l; done < f"],
            "case $x in a) echo 1;; b) echo 2;; esac": ["case $x in a) echo 1;; b) echo 2;; esac"],
            "echo one \\\n  two": ["echo one   two"],
        }
        for cmd, want in cases.items():
            with self.subTest(cmd=cmd):
                self.assertEqual(commands.split_command(cmd), want)

    def test_heredoc_body_is_part_of_its_command(self):
        cmd = "cat > /tmp/r.py <<'PY'\nimport x && y; z\nPY\npython /tmp/r.py && echo done"
        self.assertEqual(commands.split_command(cmd),
                         ["cat > /tmp/r.py <<'PY'\nimport x && y; z\nPY", "python /tmp/r.py", "echo done"])

    def test_substitutions_expansions_and_quoted_words(self):
        cases = {
            "cd /testbed && echo $((1<<2)) && pytest": ["cd /testbed", "echo $((1<<2))", "pytest"],
            'grep x <<< "a b" && ls': ['grep x <<< "a b"', "ls"],
            "echo ${x:-)} ; ls": ["echo ${x:-)}", "ls"],
            'echo "$(ls ")" x)" && pwd': ['echo "$(ls ")" x)"', "pwd"],
            'FOO="a;b" ls && pwd': ['FOO="a;b" ls', "pwd"],
            "f() { echo x; }; f": ["f() { echo x; }", "f"],
        }
        for cmd, want in cases.items():
            with self.subTest(cmd=cmd):
                self.assertEqual(commands.split_command(cmd), want)

    def test_heredoc_body_stays_with_the_command_that_opened_it(self):
        self.assertEqual(commands.split_command("cat > t.py <<EOF && python t.py\nprint(1)\nEOF"),
                         ["cat > t.py <<EOF \nprint(1)\nEOF", "python t.py"])
        self.assertEqual(commands.split_command("cat <<A; cat <<B\na\nA\nb\nB\nls"),
                         ["cat <<A\na\nA", "cat <<B\nb\nB", "ls"])

    def test_commands_inside_assignments_and_echo_are_actions(self):
        self.assertFalse(commands.is_header('echo "result: $(python repro.py)"'))
        self.assertFalse(commands.is_setup("OUT=$(python -m pytest -q)"))
        self.assertEqual(commands.assignment_command("OUT=$(python -m pytest -q)"), "python -m pytest -q")
        self.assertIsNone(commands.assignment_command("X=$((1+2))"))
        self.assertTrue(commands.is_setup("X=$((1+2))"))

    def test_comments_and_unparseable(self):
        self.assertEqual(commands.split_command("git diff  # a && b"), ["git diff"])
        self.assertIsNone(commands.split_command('echo "unclosed'))
        self.assertIsNone(commands.split_command("cat <<EOF\nno end"))

    def test_setup_and_headers(self):
        for seg in ("cd tests", "export A=1", "source /opt/miniconda3/etc/profile.d/conda.sh", "conda activate testbed",
                    "A=1 B=2", ". venv/bin/activate"):
            self.assertTrue(commands.is_setup(seg), seg)
        for seg in ("A=1 python x.py", "python x.py", "conda env list", "X=$(mktemp /tmp/a.XXXX.py)"):
            self.assertFalse(commands.is_setup(seg), seg)
        self.assertTrue(commands.is_header("printf '\\n--- tests ---\\n'"))
        self.assertEqual(commands.header_text("printf '\\n--- tests ---\\n'"), "--- tests ---")
        self.assertEqual(commands.header_text("printf '%s\\n' '== b =='"), "== b ==")
        for seg in ("echo x > f", "echo $(ls)", "printf x | tee y"):
            self.assertFalse(commands.is_header(seg), seg)

    def test_normalize(self):
        cases = {
            '"$CONDA_PREFIX/bin/python" -m pytest -q': "python -m pytest -q",
            "/opt/miniconda3/envs/testbed/bin/python3.9 repro.py": "python repro.py",
            "$PY -c 1": "python -c 1",
            "PYTHONPATH=/testbed timeout 300 python3 x.py": "python x.py",
            "env -u X A=1 /usr/bin/env python t.py": "python t.py",
            "python3.11 -V": "python -V",
            "pytest -q": "pytest -q",
            "./runtests.py": "./runtests.py",
            "env | grep PATH": "env | grep PATH",
            "command -v pytest": "command -v pytest",
            "$HAPPY x": "$HAPPY x",
            "$PYTEST_ARGS": "$PYTEST_ARGS",
            "${PYTHON_BIN} y": "python y",
        }
        for seg, want in cases.items():
            with self.subTest(seg=seg):
                self.assertEqual(commands.normalize(seg), want)

    def test_working_directory_and_file_views(self):
        sh = commands.Shell()
        for seg, cwd in (("cd /testbed", ""), ("cd django/db", "django/db"), ("cd ..", "django"), ("cd /tmp", None),
                         ("cd /testbed/tests", "tests")):
            sh.cd(seg)
            self.assertEqual(sh.cwd, cwd, seg)
        for seg in ("cd -", 'cd "$(dirname x)"', "popd"):
            sh = commands.Shell()
            sh.cd("cd /testbed/a")
            sh.cd(seg)
            self.assertIsNone(sh.cwd, seg)
        self.assertEqual(commands.file_view("sed -n '10,40p' models.py", "django/db"),
                         {"filePath": "/django/db/models.py", "startLine": 10, "endLine": 40})
        self.assertEqual(commands.file_view("nl -ba x/y.py | sed -n '5,9p'"),
                         {"filePath": "/x/y.py", "startLine": 5, "endLine": 9})
        self.assertEqual(commands.file_view("head -n 20 a.py"), {"filePath": "/a.py", "startLine": 1, "endLine": 20})
        self.assertEqual(commands.file_view("cat /testbed/setup.py", None), {"filePath": "/setup.py"})
        for action, cwd in (("cat /tmp/x.py", ""), ("cat ../../setup.cfg", "a"), ("cat tests", ""), ("cat a.py", None),
                            ("cat a.py b.py", ""), ("grep -n x a.py", "")):
            self.assertIsNone(commands.file_view(action, cwd), action)


class TerminalActionsTests(unittest.TestCase):
    """scoring.terminal_actions on small traces."""

    @staticmethod
    def trace(calls):
        from swe_trace_sdk._generator import TraceGenerator
        from swe_trace_sdk.models import LogEntry
        entries = [LogEntry(id=f"e{i}", kind="toolCall", raw_data={}, index=i, tool=tool, args=args, response=resp)
                   for i, (tool, args, resp) in enumerate(calls)]
        return TraceGenerator()._build_trace(entries, "test.json")

    @staticmethod
    def steps(tr):
        return sorted((s for s in tr.states.values() if s.log_entry), key=lambda s: s.step)

    def test_compound_command_becomes_one_step_per_action(self):
        import scoring
        tr = self.trace([
            ("run_in_terminal", {"command": "cd /testbed/django && sed -n '1,80p' db/models/base.py && "
                                            "printf '== tests ==\\n' && "
                                            '"$CONDA_PREFIX/bin/python" -m pytest -q'}, "FILE TEXT\n== tests ==\n3 passed"),
            ("replace_string_in_file", {"filePath": "/django/db/models/base.py", "oldString": "a", "newString": "b"},
             "The file was edited successfully"),
        ])
        out = self.steps(scoring.terminal_actions(tr))
        self.assertEqual([s.log_entry.tool for s in out], ["read_file", "run_in_terminal", "replace_string_in_file"])
        self.assertEqual(out[0].log_entry.args, {"filePath": "/django/db/models/base.py", "startLine": 1, "endLine": 80})
        self.assertEqual(out[1].log_entry.args["command"], "python -m pytest -q")
        self.assertEqual((out[0].log_entry.response, out[1].log_entry.response), ("FILE TEXT\n", "== tests ==\n3 passed"))
        self.assertEqual([s.step for s in out], [1, 2, 3])
        self.assertTrue(out[-1].metadata.get("is_terminal"))
        self.assertEqual(scoring.normalize_terminal_labels(scoring.terminal_actions(tr)).states[out[1].state_id].resulting_state,
                         "terminal:python")

    def test_output_goes_with_the_last_action_without_headers(self):
        import scoring
        tr = self.trace([("run_in_terminal", {"command": "git status && git diff"}, "ALL")])
        out = self.steps(scoring.terminal_actions(tr))
        self.assertEqual([(s.log_entry.args["command"], s.log_entry.response) for s in out],
                         [("git status", ""), ("git diff", "ALL")])

    def test_repeated_headers_split_the_output(self):
        import scoring
        self.assertEqual(scoring._split_output("---\nA---\nB---\nC", ["---", "---", "---"]),
                         ["---\nA", "---\nB", "---\nC"])
        self.assertEqual(scoring._split_output("no headers", ["", "x"]), ["", "no headers"])

    def test_unparseable_command_stays_one_step(self):
        import scoring
        tr = self.trace([("run_in_terminal", {"command": 'cd /testbed && echo "open'}, "o")])
        out = self.steps(scoring.terminal_actions(tr))
        self.assertEqual([s.log_entry.args["command"] for s in out], ['cd /testbed && echo "open'])

    def test_directory_is_followed_across_steps(self):
        import scoring
        out = self.steps(scoring.terminal_actions(self.trace([
            ("run_in_terminal", {"command": "cd /testbed/tests"}, ""),
            ("run_in_terminal", {"command": "cat test_x.py"}, "X"),
        ])))
        self.assertEqual([s.log_entry.args for s in out], [{"filePath": "/tests/test_x.py"}])

    def test_single_actions_are_unchanged(self):
        import scoring
        tr = self.trace([("run_in_terminal", {"command": "pytest -q"}, "ok"),
                         ("read_file", {"filePath": "/a.py"}, "text")])
        self.assertIs(scoring.terminal_actions(tr), tr)
        only_setup = self.trace([("run_in_terminal", {"command": "cd /testbed"}, "")])
        self.assertIs(scoring.terminal_actions(only_setup), only_setup)

    def test_input_to_a_running_process_is_not_split(self):
        import scoring
        tr = self.trace([("run_in_terminal", {"command": "y && n", "is_input": True}, "")])
        self.assertIs(scoring.terminal_actions(tr), tr)


class DraftV13Tests(unittest.TestCase):
    """Draft version 1.3: shell edits as edit steps, and no verification before the first source edit."""

    def test_sed_substitution(self):
        self.assertEqual(commands.sed_substitution("sed -i 's/^    if x:$/    if y and x:/' lib/a.py"),
                         ("lib/a.py", "    if x:", "    if y and x:"))
        self.assertEqual(commands.sed_substitution("sed -i.bak -e 's|foo\\.bar|baz|g' x.py"), ("x.py", "foo.bar", "baz"))
        self.assertIsNone(commands.sed_substitution("sed -i 's/a.*b/c/' x.py"))
        self.assertIsNone(commands.sed_substitution("sed -n '1,5p' x.py"))

    def test_shell_edits_become_edit_steps(self):
        import scoring
        sh = commands.Shell()
        self.assertEqual(scoring._shell_edits("sed -i 's/x/y/' lib/a.py", sh),
                         [("replace_string_in_file", {"filePath": "/lib/a.py", "oldString": "x", "newString": "y"})])
        self.assertEqual(scoring._shell_edits("cat > pkg/x.py <<'EOF'\nprint(1)\nEOF", sh),
                         [("create_file", {"filePath": "/pkg/x.py"})])
        self.assertEqual(scoring._shell_edits("echo 'x' >> pkg/m.py", sh),
                         [("replace_string_in_file", {"filePath": "/pkg/m.py"})])
        self.assertEqual(scoring._shell_edits("cat > /tmp/r.py <<'EOF'\nx\nEOF", sh), [])
        self.assertEqual(scoring._shell_edits("grep -n x a.py > /tmp/out.txt", sh), [])

    def test_no_verification_before_the_first_source_edit(self):
        import scoring
        tr = TerminalActionsTests.trace([
            ("run_in_terminal", {"command": "python -m pytest -q tests/test_a.py"}, "1 failed"),
            ("read_file", {"filePath": "/pkg/a.py"}, "text"),
            ("replace_string_in_file", {"filePath": "/pkg/a.py", "oldString": "a", "newString": "b"},
             "The file was edited successfully"),
            ("run_in_terminal", {"command": "python -m pytest -q tests/test_a.py"}, "1 passed"),
        ])
        steps = TerminalActionsTests.steps(tr)
        self.assertEqual(steps[0].intent_stage, "verification")
        out = TerminalActionsTests.steps(scoring.restage(tr))
        self.assertEqual([s.intent_stage for s in out], ["exploration", "exploration", "implementation", "verification"])
        no_edit = TerminalActionsTests.trace([("run_in_terminal", {"command": "python -m pytest -q"}, "ok")])
        self.assertIs(scoring.restage(no_edit), no_edit)


class DraftV14Tests(unittest.TestCase):
    """Draft version 1.4: a blind retry is the same call again, not another command."""

    def retries(self, calls, same_args):
        from swe_trace_sdk.intent import _count_blind_retries
        steps = TerminalActionsTests.steps(TerminalActionsTests.trace(calls))
        return _count_blind_retries(steps, same_args=same_args)

    def test_different_commands_are_not_retries(self):
        calls = [("run_in_terminal", {"command": c}, "ok") for c in ("grep -rn foo lib", "grep -rn bar lib", "grep -rn baz lib")]
        self.assertEqual(self.retries(calls, same_args=False), 1)      # versions up to 1.3
        self.assertEqual(self.retries(calls, same_args=True), 0)

    def test_the_same_command_again_is_a_retry(self):
        calls = [("run_in_terminal", {"command": "python -m pytest -q"}, "1 failed")] * 4
        self.assertEqual(self.retries(calls, same_args=False), 2)
        self.assertEqual(self.retries(calls, same_args=True), 2)

    def test_reading_on_in_a_file_is_not_a_retry(self):
        calls = [("read_file", {"filePath": "/pkg/a.py", "startLine": a, "endLine": a + 99}, "text") for a in (1, 101, 201)]
        self.assertEqual(self.retries(calls, same_args=True), 0)

    def test_shell_edits_without_their_text_are_not_retries(self):
        calls = [("replace_string_in_file", {"filePath": "/pkg/a.py"}, "")] * 3
        self.assertEqual(self.retries(calls, same_args=False), 1)
        self.assertEqual(self.retries(calls, same_args=True), 0)

    def test_the_same_command_in_another_directory_is_not_a_retry(self):
        import scoring
        from swe_trace_sdk.intent import _count_blind_retries

        def retries(commands_run):
            tr = scoring._prepare("v1.4", TerminalActionsTests.trace([("run_in_terminal", {"command": c}, "ok") for c in commands_run]))
            return _count_blind_retries(TerminalActionsTests.steps(tr), same_args=True)

        self.assertEqual(retries([f"cd /testbed/{d} && python -m pytest -q" for d in ("a", "b", "c")]), 0)
        self.assertEqual(retries(["cd /testbed/a && python -m pytest -q"] * 3), 1)
        self.assertEqual(retries(["python -m pytest -q", "cd /testbed/b", "python -m pytest -q", "cd /testbed/c", "python -m pytest -q"]), 0)
        self.assertEqual(retries([f"SEED={n} python -m pytest -q" for n in (1, 2, 3)]), 0)
        self.assertEqual(retries([f"cd /tmp/{d} && python -m pytest -q" for d in ("a", "b", "c")]), 0)
        self.assertEqual(retries(["cd /tmp/a && python -m pytest -q"] * 3), 1)
        self.assertEqual(retries(["cd $DIR && python -m pytest -q"] * 3), 0)            # the directory cannot be told

    def test_other_arguments_count_and_notes_do_not(self):
        import scoring
        from swe_trace_sdk.intent import _count_blind_retries

        def retries(command, **changing):
            calls = [("run_in_terminal", {"command": command, **{k: v[i] for k, v in changing.items()}}, "ok") for i in range(3)]
            tr = scoring._prepare("v1.4", TerminalActionsTests.trace(calls))
            return _count_blind_retries(TerminalActionsTests.steps(tr), same_args=True)

        for command in ("cd /testbed && python -m pytest -q", "python -m pytest -q"):
            self.assertEqual(retries(command, timeout=(60, 120, 240)), 0)
            self.assertEqual(retries(command, timeout=(60, 60, 60)), 1)
            self.assertEqual(retries(command, thought=("try", "again", "once more")), 1)

    def test_directories_count_in_the_v14_score(self):
        import scoring

        def score(version, dirs):
            calls = [("replace_string_in_file", {"filePath": "/pkg/a.py", "oldString": "a", "newString": "b"}, "edited")]
            calls += [("run_in_terminal", {"command": f"cd /testbed/{d} && python -m pytest -q"}, "1 passed") for d in dirs]
            tr = TerminalActionsTests.trace(calls)
            return scoring.reference_score(version, tr, scoring.build_reference(version, [tr, tr]), True)

        self.assertGreater(score("v1.4", ("a", "b", "c")), score("v1.4", ("a", "a", "a")))
        self.assertEqual(score("v1.3", ("a", "b", "c")), score("v1.3", ("a", "a", "a")))

    def test_only_v14_changes_the_score(self):
        import scoring
        tr = TerminalActionsTests.trace(
            [("run_in_terminal", {"command": f"grep -rn {w} lib"}, "ok") for w in ("a", "b", "c", "d")]
            + [("replace_string_in_file", {"filePath": "/pkg/a.py", "oldString": "a", "newString": "b"}, "edited"),
               ("run_in_terminal", {"command": "python -m pytest -q"}, "1 passed")])
        score = {v: scoring.reference_score(v, tr, scoring.build_reference(v, [tr, tr]), True) for v in ("v1.3", "v1.4")}
        self.assertGreater(score["v1.4"], score["v1.3"])


class V2RetryTests(unittest.TestCase):
    """Version 2: a blind retry is the same kind of action on the same target again, in a separate call."""

    @staticmethod
    def retries(commands_run, version="v2"):
        import scoring
        from swe_trace_sdk.intent import _count_blind_retries
        tr = scoring._prepare(version, TerminalActionsTests.trace([("run_in_terminal", {"command": c}, "ok") for c in commands_run]))
        return _count_blind_retries(TerminalActionsTests.steps(tr), same_action=version == "v2")

    def test_different_searches_are_not_a_retry(self):
        searches = ["grep -rn foo lib", "grep -rn bar lib", "grep -rn baz lib"]
        self.assertEqual(self.retries(searches, "v1.3"), 1)
        self.assertEqual(self.retries(searches), 0)

    def test_viewing_the_same_file_again_is_a_retry_whatever_the_lines(self):
        self.assertEqual(self.retries([f"head -{n} /testbed/pkg/a.py | tail -20" for n in (324, 334, 350, 319)]), 2)
        self.assertEqual(self.retries([f"head -{n} /testbed/pkg/{f}.py | tail -20" for n, f in ((324, "a"), (40, "b"), (50, "c"))]), 0)

    def test_the_same_script_again_is_a_retry(self):
        self.assertEqual(self.retries(["python reproduce.py"] * 3), 1)
        self.assertEqual(self.retries(["python reproduce.py", "python check.py", "python other.py"]), 0)

    def test_the_pieces_of_one_call_are_one_attempt(self):
        self.assertEqual(self.retries(["ls; ls; ls"]), 0)
        self.assertEqual(self.retries(["ls", "ls", "ls"]), 1)

    def test_only_version_2_counts_retries_this_way(self):
        import scoring
        tr = TerminalActionsTests.trace(
            [("run_in_terminal", {"command": f"grep -rn {w} lib"}, "ok") for w in ("a", "b", "c", "d")]
            + [("replace_string_in_file", {"filePath": "/pkg/a.py", "oldString": "a", "newString": "b"}, "edited"),
               ("run_in_terminal", {"command": "python -m pytest -q"}, "1 passed")])
        score = {v: scoring.reference_score(v, tr, scoring.build_reference(v, [tr, tr]), True) for v in ("v1.3", "v2")}
        self.assertGreater(score["v2"], score["v1.3"])


if __name__ == "__main__":
    unittest.main()
