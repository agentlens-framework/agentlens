"""Import runs you already have: exports from an evaluation platform, one zip (or folder) per run.

Each export holds one run of one task: the platform's run metadata (run_metadata.json), the agent's
output (usually a nested <...>-output.zip), the patch and the platform's own test result (eval.json).
This module reads the platform's part; each harness module (harnesses/) reads its own output:

    GitHub Copilot CLI   copilot-cli.jsonl (the session's JSON event stream) and changes.patch
    OpenHands            output.jsonl (the run's history and git_patch), and the OpenHands config
                         (oh-outputs/.../metadata.json) for the model and the step budget

`submit.py import` reads every export, puts each run's trajectory and patch into the runs/ layout the rest
of submit.py uses (runs/attempt-<n>/<task_id>/), writes each attempt's report.json from the platform's
results, and lists what is missing. Only the trajectory and the patch are copied, with the platform's run id and start time (provenance.json),
so each run can be traced; the rest of the platform's metadata and logs, which can hold user names and
internal links, stays behind.

The runs of each task become attempts 1, 2, ... in the order they started. A task with more runs than the
leaderboard takes keeps the earliest ones, so the runs kept never depend on which of them passed.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import harnesses
from benchmarks import CURRENT as bench
from common import load_json as _json
from common import norm_model, same_model

MAX_EXPORT_BYTES = 2 << 30      # uncompressed size of one export, nested zips included
MAX_MEMBERS = 20_000
TASK_RE = bench.TASK_ID
MARKERS = harnesses.EXPORT_MARKERS
COPILOT, OPENHANDS = harnesses.copilot.NAME, harnesses.openhands.NAME
# Credentials that must never be published. A match blocks the import.
SECRET_RES = {
    "an OpenAI-style API key": re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}"),
    "a GitHub token": re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{40,}"),
    "an AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "a bearer token": re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{30,}=*"),
    "a JSON web token": re.compile(r"\beyJ[A-Za-z0-9_-]{15,}\.eyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{10,}"),
    "a private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}


class ExportError(Exception):
    """An export that cannot be read at all."""


@dataclass
class Export:
    source: str                          # the zip or folder name, for messages
    task: str | None = None
    model: str | None = None             # as the run names it (platform or session)
    harness: str | None = None
    harness_version: str | None = None
    started: str = ""                    # ISO time, for ordering
    run_id: str | None = None            # the platform's id for the run (opaque; kept so the run can be traced)
    trajectory: tuple[str, bytes] | None = None   # (file name in the run folder, content)
    patch: str | None = None
    resolved: bool | None = None
    max_iterations: int | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ── Unpacking ─────────────────────────────────────────────────────────────

def safe_unzip(path: Path, dest: Path, budget: list[int]) -> None:
    """Extract regular files only; reject absolute paths, '..' and links; nested zips share one size budget."""
    try:
        zf = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as e:
        raise ExportError(f"{path.name}: not a readable zip file ({e})") from e
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_MEMBERS:
            raise ExportError(f"{path.name}: more than {MAX_MEMBERS} files")
        for info in infos:
            name = PurePosixPath(info.filename)
            if name.is_absolute() or ".." in name.parts:
                raise ExportError(f"{path.name}: unsafe path {info.filename!r}")
            if info.is_dir():
                continue
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ExportError(f"{path.name}: {info.filename!r} is a link")
            budget[0] -= info.file_size
            if budget[0] < 0:
                raise ExportError(f"{path.name}: unpacks to more than {MAX_EXPORT_BYTES >> 20} MB")
            target = dest.joinpath(*name.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)


def unpack(source: Path, work: Path) -> Path:
    """The export as a folder: zips are extracted into work, and so are the zips inside them (one level)."""
    budget = [MAX_EXPORT_BYTES]
    if source.is_dir():
        root = source
    else:
        root = work / re.sub(r"[^A-Za-z0-9._-]+", "_", source.stem)
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)
        safe_unzip(source, root, budget)
    for inner in sorted(root.rglob("*.zip")):
        dest = work / "nested" / re.sub(r"[^A-Za-z0-9._-]+", "_", f"{root.name}_{inner.stem}")
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        safe_unzip(inner, dest, budget)
    return root


def find_output(root: Path, work: Path) -> Path | None:
    """The folder that holds the agent's output: the one with copilot-cli.jsonl, output.jsonl, eval.json ..."""
    nested = work / "nested"
    places = [root] + ([p for p in nested.iterdir() if p.name.startswith(root.name + "_")] if nested.is_dir() else [])
    best = None
    for place in places:
        for marker in MARKERS:
            for hit in sorted(place.rglob(marker), key=lambda p: len(p.parts)):
                if best is None or len(hit.parent.parts) < len(best.parts):
                    best = hit.parent
                break
    return best


# ── Reading one export ────────────────────────────────────────────────────

def _result(out: Path, task: str | None) -> bool | None:
    """The platform's test result: eval.json or report.json, {"<task>": {"resolved": ...}}."""
    for name in ("eval.json", "report.json"):
        data = _json(out / name)
        if not isinstance(data, dict):
            continue
        if task and isinstance(data.get(task), dict) and "resolved" in data[task]:
            return bool(data[task]["resolved"])
        if isinstance(data.get("resolved_ids"), list) and task:
            return task in data["resolved_ids"]
    return None


def when(stamp: str):
    """A start time for ordering runs. Platforms write ISO times in several forms (Z or +00:00, up to seven
    fractional digits); one that cannot be read sorts last."""
    from datetime import datetime, timezone

    s = (stamp or "").strip().replace("Z", "+00:00")
    m = re.match(r"^(\d{4}-\d{2}-\d{2})[T ](\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?(.*)$", s)
    if not m:
        return datetime.max.replace(tzinfo=timezone.utc)
    day, hour, minute, second, frac, zone = m.groups()
    text = f"{day}T{int(hour):02d}:{minute}:{second or '00'}" + (f".{(frac + '000000')[:6]}" if frac else "") + zone
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return datetime.max.replace(tzinfo=timezone.utc)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _started(meta: dict) -> str:
    for key in ("dispatchedAt", "queuedInCesAt", "startedAt", "createdAt"):
        if isinstance(meta.get(key), str):
            return meta[key]
    for event in meta.get("lifecycle") or []:
        if isinstance(event, dict) and isinstance(event.get("at"), str):
            return event["at"]
    return ""


def read_export(source: Path, work: Path) -> Export:
    exp = Export(source=source.name)
    try:
        root = unpack(source, work)
    except ExportError as e:
        exp.errors.append(str(e))
        return exp
    metas = sorted(root.rglob("run_metadata.json"), key=lambda p: len(p.parts))
    meta = (_json(metas[0]) if metas else None) or {}
    if isinstance(meta, dict):
        inst = [i.get("instanceId") for i in meta.get("instances") or [] if isinstance(i, dict)]
        ids = inst or [m.group(1) for s in meta.get("instanceIds") or [] if (m := TASK_RE.search(str(s)))]
        if len(set(ids)) > 1:
            exp.errors.append(f"the export holds runs of {len(set(ids))} tasks; export one run per zip")
        exp.task = ids[0] if ids else None
        exp.model = meta.get("model") or None
        tags = meta.get("tags") or {}
        exp.harness_version = tags.get("harness") if isinstance(tags, dict) else None
        exp.started = _started(meta)
        exp.run_id = str(meta["runId"]) if meta.get("runId") else None
    out = find_output(root, work)
    if out is None:
        exp.errors.append(f"no agent output found ({' or '.join(h.EXPORT_FILE for h in harnesses.ALL)})")
        return exp
    harness = harnesses.for_export(out)
    if harness is not None:
        harness.read_export(out, exp)
    else:
        exp.errors.append(f"no trajectory: no {harnesses.export_names()}")
    if exp.task is None:
        data = _json(out / "eval.json")
        if isinstance(data, dict) and len(data) == 1:
            exp.task = next(iter(data))
    if exp.task is None:
        exp.errors.append("cannot tell which task this run is")
    if exp.patch is None and exp.trajectory is not None:
        exp.errors.append(f"no patch ({', '.join(n for h in harnesses.ALL for n in h.EXPORT_PATCH_FILES)} "
                          "or the run's git_patch)")
    exp.resolved = _result(out, exp.task)
    if exp.resolved is None:
        exp.warnings.append("no platform test result (eval.json); evaluate with: python leaderboard/submit.py evaluate runs/")
    for label, rx in SECRET_RES.items():
        for name, text in (("trajectory", (exp.trajectory or ("", b""))[1].decode("utf-8", "replace")),
                           ("patch", exp.patch or "")):
            if rx.search(text):
                exp.errors.append(f"the {name} contains what looks like {label}; remove it before submitting")
    return exp


# ── Importing many exports ────────────────────────────────────────────────

def expand(sources: list[Path]) -> list[Path]:
    """Export zips or folders: a folder that holds exports (rather than being one) is expanded."""
    out = []
    for s in sources:
        if not s.exists():
            raise SystemExit(f"{s}: not found")
        if s.is_dir() and not (s / "run_metadata.json").is_file() and not any((s / m).is_file() for m in MARKERS):
            kids = sorted(p for p in s.iterdir() if (p.suffix == ".zip" or p.is_dir()) and not p.name.startswith("."))
            if not kids:
                raise SystemExit(f"{s}: no export zips or folders in it")
            out += kids
        else:
            out.append(s)
    return out


@dataclass
class ImportResult:
    runs: dict[str, list[Export]]                 # task -> kept runs, in attempt order
    exports: list[Export]
    dropped: list[Export] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing_tasks: list[str] = field(default_factory=list)
    short_tasks: dict[str, int] = field(default_factory=dict)
    harness: str | None = None
    model: str | None = None

    @property
    def complete(self) -> bool:
        return not self.errors and not self.missing_tasks and not self.short_tasks


def collect(sources: list[Path], tasks: list[str], runs_per_task: int, work: Path,
            model: str | None = None, harness: str | None = None) -> ImportResult:
    """Read every export and decide which runs make up the submission (nothing is written yet)."""
    exports = [read_export(s, work) for s in expand(sources)]
    res = ImportResult(runs={}, exports=exports)
    for e in exports:
        res.errors += [f"{e.source}: {m}" for m in e.errors]
        res.warnings += [f"{e.source}: {m}" for m in e.warnings]
    good = [e for e in exports if not e.errors]

    if model:
        good = [e for e in good if same_model(e.model, model)]
    if harness:
        good = [e for e in good if (e.harness or "").lower().startswith(harness.lower())]
    groups = Counter((e.harness, norm_model(e.model)) for e in good)
    if len(groups) > 1:
        names = {(e.harness, norm_model(e.model)): e.model for e in good}
        listing = "; ".join(f"{h} with {names[(h, m)]}: {n} run(s)" for (h, m), n in groups.most_common())
        res.errors.append(f"the exports mix agents ({listing}). A submission is one model in one harness: "
                          "import them separately with --model and --harness")
        return res
    if not good:
        if not res.errors:
            res.errors.append("no usable runs" + (" for that model/harness" if model or harness else ""))
        return res
    res.harness, res.model = good[0].harness, good[0].model

    task_set = set(tasks)
    unknown = sorted({e.task for e in good} - task_set)
    if unknown:
        res.warnings.append(f"{len(unknown)} task(s) are not leaderboard tasks and are skipped: {', '.join(unknown[:5])}")
    seen: dict[str, str] = {}
    by_task: dict[str, list[Export]] = defaultdict(list)
    for e in sorted(good, key=lambda e: (when(e.started), e.source)):
        if e.task not in task_set:
            continue
        digest = hashlib.sha256(e.trajectory[1]).hexdigest()
        if digest in seen:
            res.errors.append(f"{e.source}: the same run as {seen[digest]} (identical trajectory)")
            continue
        seen[digest] = e.source
        by_task[e.task].append(e)
    for task, runs in by_task.items():
        if runs_per_task and len(runs) > runs_per_task:
            res.dropped += runs[runs_per_task:]
            by_task[task] = runs[:runs_per_task]
    res.runs = dict(by_task)
    res.missing_tasks = [t for t in tasks if t not in by_task]
    if runs_per_task:
        res.short_tasks = {t: len(r) for t, r in by_task.items() if len(r) < runs_per_task}
    return res


def write_runs(res: ImportResult, root: Path) -> None:
    """Write the kept runs to root/attempt-<n>/<task>/ with each attempt's report.json and agentlens-run.json."""
    old = sorted(p for p in root.glob("attempt-*") if p.is_dir()) if root.is_dir() else []
    if old:
        raise SystemExit(f"{root} already holds runs ({old[0].name}, ...). Import into an empty folder (--runs) "
                         "or delete the attempt folders first.")
    attempts: dict[int, dict[str, Export]] = defaultdict(dict)
    for task, runs in res.runs.items():
        for k, e in enumerate(runs, 1):
            attempts[k][task] = e
    for k, runs in sorted(attempts.items()):
        folder = root / f"attempt-{k}"
        for task, e in runs.items():
            out = folder / task
            out.mkdir(parents=True, exist_ok=True)
            (out / e.trajectory[0]).write_bytes(e.trajectory[1])
            (out / "patch.diff").write_text(e.patch or "", encoding="utf-8")
            prov = {k: v for k, v in (("platform_run_id", e.run_id), ("started", e.started)) if v}
            if prov:
                (out / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
        if all(e.resolved is not None for e in runs.values()):
            report = {"resolved_ids": sorted(t for t, e in runs.items() if e.resolved),
                      "submitted_ids": sorted(runs), "source": "platform"}
            (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    versions = sorted({e.harness_version for runs in res.runs.values() for e in runs if e.harness_version})
    steps = sorted({e.max_iterations for runs in res.runs.values() for e in runs if e.max_iterations})
    info = {"harness": res.harness, "model": res.model, "source": "imported"}
    if versions:
        info["harness_version"] = versions[0] if len(versions) == 1 else versions
    if steps:
        info["max_iterations"] = steps[0] if len(steps) == 1 else steps
    root.mkdir(parents=True, exist_ok=True)
    (root / "agentlens-run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def report_text(res: ImportResult, tasks: list[str], runs_per_task: int) -> str:
    """What was imported and, above all, what is missing."""
    kept = sum(len(r) for r in res.runs.values())
    lines = [f"Read {len(res.exports)} export(s)."]
    if res.harness:
        lines.append(f"Agent: {res.model} in {res.harness}. Imported {kept} run(s) on {len(res.runs)} of {len(tasks)} tasks"
                     + (f" ({sum(e.resolved is True for r in res.runs.values() for e in r)} passed by the platform's tests)." if kept else "."))
    if res.dropped:
        lines.append(f"Kept the earliest {runs_per_task} runs of each task; {len(res.dropped)} later run(s) not used: "
                     + ", ".join(e.source for e in res.dropped[:5]) + (" ..." if len(res.dropped) > 5 else ""))
    missing = []
    missing += res.errors
    if res.missing_tasks and res.harness:
        shown = ", ".join(res.missing_tasks[:6]) + (" ..." if len(res.missing_tasks) > 6 else "")
        missing.append(f"{len(res.missing_tasks)} of {len(tasks)} tasks have no runs: {shown} "
                       "(see python leaderboard/submit.py tasks)")
    if res.short_tasks:
        shown = ", ".join(f"{t} ({n})" for t, n in list(res.short_tasks.items())[:6])
        missing.append(f"{len(res.short_tasks)} task(s) have fewer than {runs_per_task} runs: {shown}")
    no_result = [f"{t} (attempt {k})" for t, r in res.runs.items() for k, e in enumerate(r, 1) if e.resolved is None]
    if no_result:
        missing.append(f"{len(no_result)} run(s) have no test result, e.g. {', '.join(no_result[:3])}; "
                       "run: python leaderboard/submit.py evaluate runs/")
    if missing:
        lines += ["", "Missing or wrong:"] + [f"  - {m}" for m in missing]
    for w in res.warnings:
        lines.append(f"warning: {w}")
    return "\n".join(lines)
