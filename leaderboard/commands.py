"""Shell commands as the actions they run, for comparing terminal steps across agents (leaderboard version 1.2).

Agents differ in how they use the terminal. One runs `sed -n '1,80p' a.py`, then `grep -n foo b.py`, then
`python -m pytest`, as three tool calls. Another runs all three in one call, joined with `&&`, and also
spells the interpreter as `"$CONDA_PREFIX/bin/python"`. Both did the same three things. This module turns a
command into those actions, so that steps are compared by what they do:

  split_command(cmd)    the command's actions, split at top-level `&&`, `||`, `;` and line breaks. Quotes,
                        `$(...)`, `( ... )` and `{ ...; }` groups, backslash line continuations and heredoc
                        bodies are respected. A pipeline is one action, and so is a whole `for`, `while`,
                        `until`, `if` or `case` statement.
  is_setup(segment)     changing directory, environment setup (`source`, `export`, `conda activate`, a bare
                        variable assignment, ...): not an action of its own.
  is_header(segment)    `echo` or `printf` that only prints a label between actions: not an action either;
                        header_text() is the label, used to split the output between the actions.
  normalize(segment)    the action without environment assignments or wrappers (`env`, `timeout 60`, `time`)
                        in front, and with an interpreter given by path or variable (`/opt/.../bin/python3.9`,
                        `"$CONDA_PREFIX/bin/python"`, `$PY`) written as `python`.
  Shell.cd(segment)     follows `cd` so that a relative path names the right repository file.
  file_view(action, cwd)
                        read_file arguments when the action only shows (part of) one repository file
                        (`cat`, `sed -n 'A,Bp'`, `head`, `tail`, `nl -ba f | sed -n ...`), else None.

Standard library only.
"""

from __future__ import annotations

import posixpath
import re

REPO_ROOT = "/testbed"      # where SWE-bench images check the repository out; readers write it so in commands

_OPENERS = {"for": "done", "while": "done", "until": "done", "select": "done", "if": "fi", "case": "esac"}
_CONTINUE = {"do", "then", "else", "elif", "!", "{"}    # a command word follows these
_SETUP = re.compile(r"^(?:cd|pushd|popd|source|\.|export|set|unset|shopt|ulimit|umask|clear|true|:|hash|alias)(?:\s|$)"
                    r"|^conda\s+(?:activate|deactivate)\b")
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*="                       # NAME= then quoted text, $(...), `...` or a word
                         r"""(?:"(?:\\.|[^"\\])*"|'[^']*'|\$\((?:[^()]|\([^()]*\))*\)|`[^`]*`|[^\s;&|]+)*""")
_HEADER = re.compile(r"^(?:printf|echo)(?:\s|$)")
_WRAPPERS = re.compile(r"^(?:(?:/usr/bin/)?env(?:\s+(?:-u\s+\S+|-\S+))*|time(?:\s+-p)?|nice(?:\s+-n\s*-?\d+)?|command"
                       r"|stdbuf(?:\s+-\S+)+|timeout(?:\s+-\S+)*\s+\d+(?:\.\d+)?[smhd]?)\s+(?=[^\s|;&<>-])")
_INTERPRETER = re.compile(r"""^(?:["']?(?:\$\{?\w+\}?|[\w./~+-]*)/(?:bin/)?(?:python[\d.]*)["']?"""   # a path to python
                          r"""|["']?\$\{?(?:\w+_)?PY(?:THON)?[23]?(?:_\w+)?\}?["']?"""              # $PY, ${PYTHON_BIN}
                          r"""|python[\d.]+)(?=\s|$)""", re.IGNORECASE)                       # python3, python3.11


def _closing(cmd: str, i: int) -> int:
    """Index of the bracket that closes the one at cmd[i] ("(" or "{"), skipping quoted text and nested brackets;
    -1 if it is not closed."""
    open_ch = cmd[i]
    close_ch = ")" if open_ch == "(" else "}"
    depth, j, n = 1, i + 1, len(cmd)
    while j < n:
        c = cmd[j]
        if c == "\\":
            j += 2
            continue
        if c == "'":
            k = cmd.find("'", j + 1)
            if k < 0:
                return -1
            j = k + 1
            continue
        if c in "\"`":
            k = j + 1
            while k < n and cmd[k] != c:
                if cmd[k] == "\\":
                    k += 1
                elif c == '"' and cmd.startswith("$(", k):
                    end = _closing(cmd, k + 1)
                    if end < 0:
                        return -1
                    k = end
                k += 1
            if k >= n:
                return -1
            j = k + 1
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return j
        j += 1
    return -1


def split_command(cmd: str) -> list[str] | None:
    """The actions of a shell command (see the module docstring), or None if it cannot be parsed (an unclosed
    quote or group), in which case it stays one step."""
    parts: list[str] = []
    buf: list[str] = []
    i, n = 0, len(cmd)
    quote = ""
    depth = 0                    # ( ... ) and { ... } groups
    blocks: list[str] = []       # open for/while/if/case statements: the word that closes each
    heredocs: list[tuple[str, bool, int]] = []   # (delimiter, strip tabs, the part the body belongs to)
    at_command = True            # the next word is in command position

    def flush() -> None:
        nonlocal buf
        parts.append("".join(buf))
        buf = []

    while i < n:
        c = cmd[i]
        if quote:
            if quote == '"' and cmd.startswith("$(", i):            # command substitution inside double quotes
                end = _closing(cmd, i + 1)
                if end < 0:
                    return None
                buf.append(cmd[i:end + 1])
                i = end + 1
                continue
            buf.append(c)
            if c == "\\" and quote != "'" and i + 1 < n:
                buf.append(cmd[i + 1])
                i += 2
                continue
            if c == quote:
                quote = ""
            i += 1
            continue
        if c == "\\" and i + 1 < n:
            if cmd[i + 1] == "\n":
                i += 2           # line continuation
                continue
            buf += [c, cmd[i + 1]]
            i += 2
            at_command = False
            continue
        if c in "'\"`":
            quote = c
            buf.append(c)
            i += 1
            at_command = False
            continue
        if c == "#" and (not buf or buf[-1] in " \t\n;&|("):
            j = cmd.find("\n", i)            # a comment runs to the end of the line
            i = n if j < 0 else j
            continue
        if cmd.startswith("$(", i) or cmd.startswith("${", i):     # $(...), $((...)) and ${...}: one word
            end = _closing(cmd, i + 1)
            if end < 0:
                return None
            buf.append(cmd[i:end + 1])
            i = end + 1
            at_command = False
            continue
        if cmd.startswith("<<<", i):                               # a here-string
            buf.append("<<<")
            i += 3
            continue
        if cmd.startswith("<<", i):
            m = re.match(r"<<(-?)\s*(['\"]?)([A-Za-z0-9_.-]+)\2", cmd[i:])
            if m:
                heredocs.append((m.group(3), bool(m.group(1)), len(parts)))
                buf.append(m.group(0))
                i += m.end()
                continue
        if c == "\n" and heredocs:
            i += 1
            for delim, strip_tabs, part in heredocs:          # the bodies follow the line, in order
                body = []
                while i < n:
                    j = cmd.find("\n", i)
                    line = cmd[i:] if j < 0 else cmd[i:j]
                    i = n if j < 0 else j + 1
                    body.append(line)
                    if (line.lstrip("\t") if strip_tabs else line) == delim:
                        break
                else:
                    return None                         # unterminated heredoc
                text = "\n" + "\n".join(body)
                if part < len(parts):
                    parts[part] += text                 # the body of an earlier command on the line
                else:
                    buf.append(text)
            heredocs = []
            if depth == 0 and not blocks:
                flush()
                at_command = True
            else:
                buf.append("\n")
            continue
        if c == "(":
            if cmd.startswith("()", i):                 # a function definition: "f() { ...; }"
                buf.append("()")
                i += 2
                at_command = True
                continue
            depth += 1
            buf.append(c)
            i += 1
            at_command = True
            continue
        if c == ")":
            if depth == 0:
                if "esac" not in blocks:
                    return None
                buf.append(c)                    # a case pattern: "a) ...;;"
                i += 1
                at_command = True
                continue
            depth -= 1
            buf.append(c)
            i += 1
            at_command = False
            continue
        if at_command and c not in " \t\n":
            m = re.match(r"[^\s;&|()<>'\"`$\\]+", cmd[i:])
            word = m.group(0) if m else ""
            if word == "{" or (word in _CONTINUE):
                if word == "{":
                    depth += 1
                buf.append(word)
                i += len(word)
                continue
            if word == "}" and depth:
                depth -= 1
                buf.append(word)
                i += len(word)
                at_command = False
                continue
            if word in _OPENERS:
                blocks.append(_OPENERS[word])
            elif blocks and word == blocks[-1]:
                blocks.pop()
            at_command = False
            if word:
                buf.append(word)
                i += len(word)
                continue
        if depth == 0 and not blocks:
            if cmd.startswith("&&", i) or cmd.startswith("||", i):
                flush()
                i += 2
                at_command = True
                continue
            if c in ";\n" and not cmd.startswith(";;", i):
                flush()
                i += 1
                at_command = True
                continue
        if c in ";\n|&":
            at_command = True
        elif c not in " \t":
            at_command = False
        buf.append(c)
        i += 1
    if quote or depth or blocks or heredocs:
        return None
    flush()
    return [p.strip() for p in parts if p.strip()]


def _assignments(segment: str) -> tuple[list[str], str]:
    """The variable assignments a segment starts with, and the rest of it."""
    found, rest = [], segment.strip()
    while (m := _ASSIGNMENT.match(rest)) and m.end() > 0 and rest[m.end():m.end() + 1] in ("", " ", "\t"):
        found.append(m.group(0))
        rest = rest[m.end():].lstrip()
    return found, rest


def _substitutions(text: str) -> list[str]:
    """The commands in the $(...) and `...` substitutions of text (outside single quotes)."""
    out, i, n = [], 0, len(text)
    while i < n:
        if text[i] == "'":
            k = text.find("'", i + 1)
            i = n if k < 0 else k + 1
            continue
        if text.startswith("$((", i):
            end = _closing(text, i + 1)
            i = n if end < 0 else end + 1
            continue
        if text.startswith("$(", i):
            end = _closing(text, i + 1)
            if end < 0:
                break
            out.append(text[i + 2:end].strip())
            i = end + 1
            continue
        if text[i] == "`":
            k = text.find("`", i + 1)
            if k < 0:
                break
            out.append(text[i + 1:k].strip())
            i = k + 1
            continue
        i += 1
    return out


def is_setup(segment: str) -> bool:
    """Changing directory or setting up the environment: not an action of its own. A variable assignment that
    runs a command ("OUT=$(pytest -q)") is an action (assignment_command)."""
    s = segment.strip()
    if _SETUP.match(s):
        return True
    found, rest = _assignments(s)
    return bool(found) and rest == "" and not _substitutions(s)


def assignment_command(segment: str) -> str | None:
    """The command a segment of variable assignments runs ("OUT=$(python -m pytest -q)" runs the tests), when it
    is only assignments and runs exactly one command; else None."""
    found, rest = _assignments(segment)
    if not found or rest:
        return None
    subs = _substitutions(segment)
    return subs[0] if len(subs) == 1 and subs[0] else None


def is_header(segment: str) -> bool:
    """`echo` or `printf` that only prints a label: no redirection or pipe outside quotes, no command substitution."""
    if not _HEADER.match(segment):
        return False
    if _substitutions(segment):
        return False
    unquoted = re.sub(r"'[^']*'|\"(?:\\.|[^\"\\])*\"", "", segment)
    return not re.search(r"[>|`]", unquoted)


def header_text(segment: str) -> str:
    """The text a header prints (its last argument, without format specifiers and escapes)."""
    args = re.findall(r"'([^']*)'|\"((?:\\.|[^\"\\])*)\"|(\S+)", segment)[1:]
    texts = [a or b or c for a, b, c in args if (a or b) or (c and not re.match(r"^-[A-Za-z]+$", c))]
    texts = [t for t in texts if not re.fullmatch(r"(?:%s|\\n)+", t)]
    if not texts:
        return ""
    return re.sub(r"\\[nt]|%s", "", texts[-1]).strip()


def normalize(segment: str) -> str:
    """The action without environment assignments and wrappers in front, and with its interpreter as `python`."""
    s = segment.strip()
    for _ in range(8):
        before = s
        m = _ASSIGNMENT.match(s)
        if m and m.end() and s[m.end():m.end() + 1] in (" ", "\t"):
            s = s[m.end():].lstrip()
        m = _WRAPPERS.match(s)
        if m:
            s = s[m.end():].lstrip()
        if s == before:
            break
    return _INTERPRETER.sub("python", s, count=1)


class Shell:
    """The working directory of a terminal session: cwd is relative to the repository ("" is its root; None outside
    it), and where names the directory anywhere ("?1", "?2", ... when it cannot be told)."""

    def __init__(self) -> None:
        self.cwd: str | None = ""
        self.where = REPO_ROOT
        self._unknown = 0

    def cd(self, segment: str) -> None:
        s = segment.strip()
        if not re.match(r"^(?:cd|pushd|popd)\b", s):
            return
        m = re.match(r"^(?:cd|pushd)\s+(?:--\s+)?([\"']?)([^\s\"';&|$`]+)\1\s*$", s)
        if not m or m.group(2) == "-":
            self.cwd = None              # home, the previous directory, popd, or a directory we cannot tell
            self._unknown += 1
            self.where = f"?{self._unknown}"
            return
        self.cwd = resolve(m.group(2), self.cwd)
        path = m.group(2)
        self.where = path if path.startswith("~") else posixpath.normpath(posixpath.join(self.where, path))


def resolve(path: str, cwd: str | None) -> str | None:
    """A path as repository-relative ("" for the root), or None when it is outside the repository or unknown."""
    path = path.strip("\"'")
    if path.startswith(REPO_ROOT + "/") or path == REPO_ROOT:
        rel = path[len(REPO_ROOT):].lstrip("/")
    elif path.startswith(("/", "~", "$")):
        return None
    elif cwd is None:
        return None
    else:
        rel = posixpath.join(cwd, path)
    rel = posixpath.normpath(rel) if rel else ""
    if rel == ".":
        return ""
    if rel.startswith(".."):
        return None
    return rel


_FILE = r"(?P<file>[\"']?[\w./+-]+[\"']?)"
_RANGE = r"[\"']?(?P<a>\d+)\s*,\s*(?P<b>\d+)\s*p;?[\"']?"
_FILE_VIEWS = [
    re.compile(rf"^cat(?:\s+-[A-Za-z]+)*\s+{_FILE}$"),
    re.compile(rf"^sed\s+-n\s+{_RANGE}\s+{_FILE}$"),
    re.compile(rf"^head(?:\s+-n)?\s+-?(?P<b>\d+)\s+{_FILE}$"),
    re.compile(rf"^head\s+{_FILE}$"),
    re.compile(rf"^(?:cat\s+-n|nl(?:\s+-[A-Za-z]+)*)\s+{_FILE}\s*\|\s*sed\s+-n\s+{_RANGE}$"),
    re.compile(rf"^(?:cat(?:\s+-n)?|nl(?:\s+-[A-Za-z]+)*)\s+{_FILE}\s*\|\s*head(?:\s+-n)?\s+-?(?P<b>\d+)$"),
    re.compile(rf"^tail(?:\s+-n)?(?:\s+[-+]?\d+)?\s+{_FILE}$"),
    re.compile(rf"^nl(?:\s+-[A-Za-z]+)*\s+{_FILE}$"),
]


def file_view(action: str, cwd: str | None = "") -> dict | None:
    """read_file arguments ({"filePath": "/<repo path>", "startLine", "endLine"}) when the action only shows
    (part of) one file of the repository, else None."""
    for rx in _FILE_VIEWS:
        m = rx.match(action.strip())
        if not m:
            continue
        rel = resolve(m.group("file"), cwd)
        if not rel or "." not in posixpath.basename(rel):
            return None                  # outside the repository, a directory, or not a file name
        args = {"filePath": "/" + rel}
        g = m.groupdict()
        if g.get("b"):
            args.update(startLine=int(g.get("a") or 1), endLine=int(g["b"]))
        return args
    return None


# ── Draft v1.3: shell edits ───────────────────────────────────────────────

_SED_SUB = re.compile(r"""^sed\s+-i(?:\S*)?\s+(?:-e\s+)?(['"])s(?P<d>[/|#,:@])(?P<old>(?:\\.|(?!(?P=d)).)*)(?P=d)"""
                      r"""(?P<new>(?:\\.|(?!(?P=d)).)*)(?P=d)[gI0-9]*\1\s+(?P<file>[^\s;&|]+)$""")
_REGEX_SPECIAL = re.compile(r"(?<!\\)[*+?\[\]{}()|]")


def sed_substitution(action: str) -> tuple[str, str, str] | None:
    """(file, old text, new text) for `sed -i 's/old/new/' file` when old is literal text (anchors and escapes
    allowed), else None."""
    m = _SED_SUB.match(action.strip())
    if not m or _REGEX_SPECIAL.search(m.group("old")):
        return None
    old = m.group("old")
    if old.startswith("^"):
        old = old[1:]
    if old.endswith("$") and not old.endswith("\\$"):
        old = old[:-1]
    unescape = lambda t: re.sub(r"\\(.)", r"\1", t)           # noqa: E731
    old, new = unescape(old), unescape(m.group("new").replace("&", m.group("old")) if "&" in m.group("new") else m.group("new"))
    return (m.group("file").strip("\"'"), old, new) if old else None
