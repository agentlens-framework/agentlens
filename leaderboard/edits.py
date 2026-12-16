"""Where a run changed the code: edit detection and edit-location agreement.

Edits are edit tool calls on code or config files, and terminal commands that
write such files: sed -i, perl -pi, redirects, tee, patches, and Python that
opens a file for writing or calls write_text (the files it names). Paths are
taken relative to the repository (workspace prefixes such as /testbed/ or
/agent/workspace/local/ are removed). Not edit locations: scratch scripts (code
files in the repository root other than project files such as setup.py, and
anything under /tmp), files outside the repository (site-packages, /opt, /usr),
and test files (under tests/ or testing/, test_*.py, *_test(s).py, conftest.py).

Each edit is located at function level: its old text is found in the file as it
stood before the edit (the file at the task's base commit, from
references/sources/, with the run's earlier edits applied), and Python's parser
gives the innermost enclosing function or method ("Class.method"; "<module>"
outside any function). An edit that cannot be located (an unknown file, text not
found, a shell edit) keeps only its file.

Edit-location agreement of a run, against the reference runs (donors) of a
task. Each donor passed, so each donor's set of edited functions is the
footprint of one valid fix. The run is scored against its closest footprint:

    score = 100 x max over footprints P of mean over functions p in P of match(p)

    match(p) = 1     the run edited p (or edited p's file at an unknown function)
               0.75  the run edited a function that calls p or is called by p
               0.5   the run edited p's file
               0     otherwise

A run that contains any known fix scores 100, whatever else it changed, so
combining approaches and extra edits are never penalised; a partial fix gets
partial credit; fixing the same problem one step up or down the call chain gets
most of the credit. The call graph comes from the base-commit source (functions
are matched by name). Only the reference runs are used, so the method needs no
official solution. A run with no detected edit gets None.

Standard library only.
"""

from __future__ import annotations

import ast
import json
import re
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "references" / "sources"

EDIT_TOOLS = {"replace_string_in_file", "create_file", "multi_replace_string_in_file", "apply_patch"}
CODE_EXT = (".py", ".pyx", ".pyi", ".js", ".ts", ".c", ".h", ".cpp", ".java", ".rs", ".go", ".rb", ".cfg", ".toml", ".ini")
CONSENSUS = 2

PROJECT_ROOT_FILES = {"setup.py", "setup.cfg", "pyproject.toml", "conftest.py", "tox.ini", "manage.py", "noxfile.py"}
OUTSIDE_REPO = re.compile(r"(^|/)site-packages/|^(opt|usr|root|home|etc|var)/")
WORKSPACE_PREFIXES = ("agent/workspace/local/", "workspace/", "testbed/", "./")
TEST_FILE = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*$|_tests?\.py$|(^|/)conftest\.py$")
WRITE_MARK = re.compile(r"\.write_text\(|\.write_bytes\(|open\([^)]*,\s*['\"][wa]")
QUOTED_CODE = re.compile(r"['\"]([^'\"\s]+\.(?:py|pyx|pyi|js|ts|c|h|cpp|java|rs|go|rb|cfg|toml|ini))['\"]")
SHELL_WRITE = re.compile(r">{1,2}\s*([^\s;&|<>]+\.\w+)|\btee\s+(?:-a\s+)?([^\s;&|]+\.\w+)")
INPLACE = re.compile(r"\b(?:sed\s+-i|perl\s+-\w*i)")
PATCH = re.compile(r"\bgit\s+apply\b|\bpatch\s+-p\d|\bapply_patch\b")
PATCH_TARGET = re.compile(r"^\+\+\+\s+(?:b/)?(\S+)", re.M)
CODE_TOKEN = re.compile(r"[\w./-]+\.(?:py|pyx|pyi|js|ts|c|h|cpp|java|rs|go|rb|cfg|toml|ini)\b")


def norm(path: str) -> str:
    """Path relative to the repository."""
    path = (path or "").strip().strip("'\"").lstrip("/")
    changed = True
    while changed:
        changed = False
        for prefix in WORKSPACE_PREFIXES:
            if path.startswith(prefix):
                path, changed = path[len(prefix):].lstrip("/"), True
    return path


def is_scratch(path: str) -> bool:
    """Scratch scripts and files outside the repository."""
    p = norm(path)
    return p.startswith("tmp/") or bool(OUTSIDE_REPO.search(p)) or ("/" not in p and p not in PROJECT_ROOT_FILES)


def is_source(path: str) -> bool:
    p = norm(path)
    return bool(p) and p.endswith(CODE_EXT) and not is_scratch(p)


def is_test(path: str) -> bool:
    return bool(TEST_FILE.search(norm(path)))


def shell_writes(cmd: str) -> set[str]:
    """Source files a terminal command writes (normalised); '<patch>' for a patch without file names."""
    targets: set[str] = set()
    for m in SHELL_WRITE.finditer(cmd):
        targets.add(next(g for g in m.groups() if g))
    if INPLACE.search(cmd):
        targets.update(CODE_TOKEN.findall(cmd))
    if WRITE_MARK.search(cmd):
        targets.update(QUOTED_CODE.findall(cmd))
    if PATCH.search(cmd):
        targets.update(PATCH_TARGET.findall(cmd) or ["<patch>"])
    return {t if t == "<patch>" else norm(t) for t in targets if t == "<patch>" or is_source(t)}


# ── Functions in the source ───────────────────────────────────────────────

@lru_cache(maxsize=None)
def _manifest() -> dict:
    path = SOURCES / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def base_source(task: str, path: str) -> str | None:
    """The file at the task's base commit, if it is in the snapshot."""
    f = SOURCES / task / path
    return f.read_text(encoding="utf-8", errors="replace") if f.is_file() else None


def _functions(text: str) -> list[tuple[int, int, str]]:
    """(first line, last line, qualified name) of every function and method."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    out = []

    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{prefix}{child.name}"
                out.append((child.lineno, getattr(child, "end_lineno", child.lineno), name))
                walk(child, name + ".")
            elif isinstance(child, ast.ClassDef):
                walk(child, f"{prefix}{child.name}.")
            else:
                walk(child, prefix)

    walk(tree, "")
    return out


def function_at(text: str, first: int, last: int) -> str:
    """Innermost function containing lines first..last ('<module>' if none)."""
    best = None
    for a, b, name in _functions(text):
        if a <= first and last <= b and (best is None or b - a < best[1] - best[0]):
            best = (a, b, name)
    return best[2] if best else "<module>"


# ── Edits and their locations ─────────────────────────────────────────────

def edit_loci(states: list[dict], task: str | None = None) -> set[tuple[str, str | None]]:
    """(file, function) locations of a run's source edits; function None when it cannot be resolved."""
    loci: set[tuple[str, str | None]] = set()
    content: dict[str, str | None] = {}
    for s in states:
        e = s.get("log_entry") or {}
        tool = e.get("tool") or s.get("tool_used")
        args = e.get("args") or {}
        if tool in EDIT_TOOLS:
            path = norm(args.get("filePath", ""))
            if not is_source(path) or is_test(path):
                continue
            if path not in content:
                content[path] = base_source(task, path) if task else None
            text = content[path]
            if tool == "create_file" or text is None:
                loci.add((path, None))
                if tool == "create_file":
                    content[path] = args.get("content") or args.get("newString") or ""
                continue
            old, new = args.get("oldString") or "", args.get("newString") or ""
            insert_line = args.get("insert_line")
            if old and old in text:
                start = text[: text.index(old)].count("\n") + 1
                loci.add((path, function_at(text, start, start + old.count("\n"))))
                content[path] = text.replace(old, new, 1)
            elif insert_line is not None and new:
                line = int(insert_line)
                loci.add((path, function_at(text, max(1, line), max(1, line))))
                lines = text.split("\n")
                content[path] = "\n".join(lines[:line] + new.split("\n") + lines[line:])
            else:
                loci.add((path, None))
        elif tool == "run_in_terminal":
            for f in shell_writes(args.get("command", "") or ""):
                if f != "<patch>" and not is_test(f):
                    loci.add((f, None))
                    content[f] = None   # contents unknown after a shell edit
    return loci


@lru_cache(maxsize=None)
def call_graph(task: str) -> dict[tuple[str, str], frozenset[str]]:
    """(file, function) -> names of the functions it calls, for the task's source snapshot."""
    graph: dict[tuple[str, str], frozenset[str]] = {}
    root = SOURCES / task
    if not task or not root.is_dir():
        return graph
    for f in root.rglob("*.py"):
        path = f.relative_to(root).as_posix()
        try:
            tree = ast.parse(f.read_text(encoding="utf-8", errors="replace"))
        except (SyntaxError, ValueError):
            continue

        def walk(node, prefix):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    name = prefix + child.name
                    called = {c.func.attr if isinstance(c.func, ast.Attribute) else getattr(c.func, "id", None)
                              for c in ast.walk(child) if isinstance(c, ast.Call)}
                    graph[(path, name)] = frozenset(x for x in called if x)
                    walk(child, name + ".")
                elif isinstance(child, ast.ClassDef):
                    walk(child, prefix + child.name + ".")
                else:
                    walk(child, prefix)

        walk(tree, "")
    return graph


def _short(fn: str) -> str:
    return fn.rsplit(".", 1)[-1]


def _match(p: tuple[str, str | None], loci: set, graph: dict) -> float:
    f, fn = p
    files = {x for x, _ in loci}
    if fn is None:
        return 1.0 if f in files else 0.0
    if p in loci or any(x == f and y is None for x, y in loci):
        return 1.0
    for r in loci:
        if r[1] and (_short(fn) in graph.get(r, ()) or _short(r[1]) in graph.get(p, ())):
            return 0.75
    return 0.5 if f in files else 0.0


def location_score(loci: set[tuple[str, str | None]], footprints: list[set], task: str | None = None) -> float | None:
    """Edit-location agreement (0-100) of a run with its closest donor footprint; None if the run has no detected edit."""
    footprints = [fp for fp in footprints if fp]
    if not loci or not footprints:
        return None
    graph = call_graph(task) if task else {}
    return round(100 * max(sum(_match(p, loci, graph) for p in fp) / len(fp) for fp in footprints), 1)
