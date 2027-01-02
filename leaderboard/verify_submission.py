"""Verify leaderboard submissions. CI runs this on pull requests; you can run it locally.

  select    read the list of files a pull request changes (one per line, optionally
            "<status><TAB><path>") and print the submission folders it adds. Fails if
            the pull request touches anything outside leaderboard/submissions/, deletes
            or renames a file, changes a submission that is already on the leaderboard,
            or uses an invalid folder name.
  plan      download and check a submission's archive and list the tasks to evaluate
            (CI evaluates each task in a separate job).
  evaluate-task
            run the official SWE-bench Verified harness on every patch of one task in
            the archive; a result that disagrees with the submitted one is run again.
  verify    for each submission folder: validate metadata.json, download the
            trajectories archive and check its SHA-256, extract it safely, check
            the runs (integrity.py: the patches agree with the trajectories, one
            model, no copies), compare the submitted pass/fail with CI's own
            SWE-bench results (--evaluated), re-score the runs, and require the
            scores to match scores.csv exactly. Writes a Markdown report with a rank
            preview and a verdict. Exits 1 if any submission fails.

Scoring is deterministic, so an honest submission always reproduces exactly. Pass/fail is
not taken on trust: CI evaluates every patch itself.

A submission is checked and scored for the leaderboard version its metadata.json names
(leaderboard_version): the current version, or v2 (AgentLens-Bench v2, which needs the v2 reference
pack: python leaderboard/v2/reference_pack.py fetch).

Usage (requires the SDK: pip install ./sdk):
    python leaderboard/verify_submission.py select changed_files.txt
    python leaderboard/verify_submission.py verify leaderboard/submissions/my-agent --report report.md
    python leaderboard/verify_submission.py verify leaderboard/submissions/my-agent \\
        --archive my-agent-trajectories.tar.gz      # skip the download
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath

import protocol
import score_submission as sc
import submit
from benchmarks import CURRENT as bench

HERE = Path(__file__).resolve().parent
SUBMISSIONS_PREFIX = "leaderboard/submissions/"
ALLOWED_FILES = {"metadata.json", "scores.csv", "README.md"}
REQUIRED_META = ("name", "model", "agent", "format", "trajectories_url", "trajectories_sha256", "reference_version")
MAX_MEMBERS = 10_000
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
SWEBENCH_VERSION = bench.HARNESS_VERSION    # pinned in CI, so a submission's results do not depend on when it was checked


class Failed(Exception):
    pass


# ── select ────────────────────────────────────────────────────────────────

def select(changed: list[str], existing: set[str] | None = None) -> list[str]:
    """Submission folder names from a pull request's changed files ("path" or "status<TAB>path" lines).

    existing: the submission folders already on the base branch, which a pull request may not change."""
    statuses = {}
    for line in changed:
        status, _, path = line.rpartition("\t")
        statuses[path] = status or "added"
    changed = list(statuses)
    gone = [f"{f} ({s})" for f, s in statuses.items() if s not in ("added", "modified", "changed")]
    if gone:
        raise Failed("A submission pull request may only add files; this one also "
                     f"deletes or renames: {', '.join(gone[:5])}")
    outside = [f for f in changed if not f.startswith(SUBMISSIONS_PREFIX)]
    if outside:
        raise Failed("A submission pull request may only change files under leaderboard/submissions/. "
                     f"This one also changes: {', '.join(outside[:5])}{' ...' if len(outside) > 5 else ''}")
    names = []
    for f in changed:
        parts = f[len(SUBMISSIONS_PREFIX):].split("/")
        if len(parts) != 2:
            raise Failed(f"Unexpected path {f}: files must sit directly in leaderboard/submissions/<name>/")
        if not submit.NAME_RE.match(parts[0]):
            raise Failed(f"Invalid submission folder name {parts[0]!r}: use lowercase letters, digits, '.', '_' or '-'")
        if existing is not None and parts[0] in existing:
            raise Failed(f"leaderboard/submissions/{parts[0]} is already on the leaderboard and cannot be changed; "
                         "submit new runs under a new name")
        if parts[0] not in names:
            names.append(parts[0])
    if not names:
        raise Failed("No submission folder found in this pull request")
    if len(names) > 1:
        raise Failed(f"One submission per pull request; this one adds {', '.join(names)}")
    return names


# ── verify ────────────────────────────────────────────────────────────────

def check_metadata(sub: Path) -> dict:
    links = sorted(p.name for p in sub.iterdir() if p.is_symlink())
    if links:
        raise Failed(f"symbolic links are not allowed: {links}")
    files = {p.name for p in sub.iterdir()}
    missing = {"metadata.json", "scores.csv"} - files
    if missing:
        raise Failed(f"missing {', '.join(sorted(missing))}")
    extra = sorted(files - ALLOWED_FILES)
    if extra:
        raise Failed(f"unexpected file(s) {extra}; a submission folder holds only metadata.json, scores.csv and an optional README.md")
    try:
        meta = json.loads((sub / "metadata.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise Failed(f"metadata.json is not valid JSON: {e}") from e
    absent = [k for k in REQUIRED_META if not str(meta.get(k, "")).strip()]
    if absent:
        raise Failed(f"metadata.json is missing {absent}")
    if meta["format"] not in sc.FORMATS:
        raise Failed(f"format must be one of {sc.FORMATS}, got {meta['format']!r}")
    if not str(meta["trajectories_url"]).startswith("https://"):
        raise Failed("trajectories_url must be an https:// link")
    if not SHA_RE.match(str(meta["trajectories_sha256"])):
        raise Failed("trajectories_sha256 must be a lowercase hex SHA-256 (submit.py prepare writes it)")
    version = meta.get("leaderboard_version", "v1")
    if version not in sc.BOARDS:
        raise Failed(f"leaderboard_version is {version!r}; submissions are accepted for {' or '.join(sc.BOARDS)}. "
                     "Prepare the submission again with the latest submit.py")
    expected = sc.board(version)["reference_version"]
    if meta["reference_version"] != expected:
        raise Failed(f"reference_version is {meta['reference_version']!r}; leaderboard {version} scores {expected!r}")
    if sc.v2board.is_board(version) and not str(meta.get("harness", "")).strip():
        raise Failed("metadata.json is missing \"harness\" (a v2 entry is a model in a harness; submit.py writes it)")
    return meta


def use_board(meta: dict) -> str:
    """Make submit.py's checks use the submission's leaderboard version; returns it."""
    submit.BOARD = meta.get("leaderboard_version", "v1")
    return submit.BOARD


def download(url: str, dest: Path, max_bytes: int) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "agentlens-leaderboard-ci"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
            total = 0
            while chunk := resp.read(1 << 20):
                total += len(chunk)
                if total > max_bytes:
                    raise Failed(f"archive is larger than {max_bytes // (1 << 20)} MB")
                out.write(chunk)
    except (OSError, ValueError) as e:
        raise Failed(f"could not download {url}: {e}") from e


def safe_extract(archive: Path, dest: Path, max_bytes: int) -> None:
    """Extract regular files only; reject absolute paths, '..', links and special files."""
    import tarfile

    try:
        tar = tarfile.open(archive, "r:gz")
    except (tarfile.TarError, OSError) as e:
        raise Failed(f"archive is not a readable .tar.gz: {e}") from e
    with tar:
        total = 0
        for i, m in enumerate(tar):
            if i >= MAX_MEMBERS:
                raise Failed(f"archive has more than {MAX_MEMBERS} entries")
            path = PurePosixPath(m.name)
            if path.is_absolute() or ".." in path.parts:
                raise Failed(f"archive entry {m.name!r} has an unsafe path")
            if m.isdir():
                continue
            if not m.isfile():
                raise Failed(f"archive entry {m.name!r} is not a regular file")
            total += m.size
            if total > max_bytes:
                raise Failed(f"archive expands to more than {max_bytes // (1 << 20)} MB")
            target = dest.joinpath(*path.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(m) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)


def _key(r: dict) -> tuple:
    """What must match between submitted and re-scored rows."""
    def num(v):
        return "" if v in ("", None) else round(float(v), 1)
    return (str(r["passed"]), num(r["quality_score"]), num(r.get("reference_score", "")), num(r.get("location_score", "")))


def compare_scores(submitted: Path, rescored: list[dict]) -> None:
    with submitted.open(newline="", encoding="utf-8") as f:
        sub = {(r["trajectory_id"], r["draw"]): _key(r) for r in csv.DictReader(f)}
    new = {(r["trajectory_id"], str(r["draw"])): _key(r) for r in rescored}
    if set(sub) != set(new):
        raise Failed(f"scores.csv has {len(sub)} rows but the archive yields {len(new)}; "
                     "regenerate both with submit.py prepare")
    diff = [k for k in new if new[k] != sub[k]]
    if diff:
        k = diff[0]
        raise Failed(f"{len(diff)} of {len(new)} scores differ from scores.csv, e.g. {k[0]} draw {k[1]}: "
                     f"submitted {sub[k]}, re-scored {new[k]}")


def compare_evaluation(runs: list[dict], evaluated: dict[str, bool]) -> None:
    """Every run's submitted pass/fail must equal CI's own SWE-bench result for its patch."""
    missing = [r["run_id"] for r in runs if r["patch_key"] not in evaluated]
    if missing:
        raise Failed(f"CI has no SWE-bench result for {len(missing)} run(s), e.g. {missing[:3]}")
    wrong = [r for r in runs if evaluated[r["patch_key"]] != r["resolved"]]
    if wrong:
        r = wrong[0]
        raise Failed(f"{len(wrong)} of {len(runs)} runs' pass/fail differ from CI's SWE-bench evaluation, e.g. "
                     f"{r['task_id']} ({r['patch_key']}): submitted {'pass' if r['resolved'] else 'fail'}, "
                     f"CI {'pass' if evaluated[r['patch_key']] else 'fail'}")


def load_evaluated(folder: Path) -> dict[str, bool]:
    """CI's SWE-bench results: patch path in the archive -> resolved, from evaluate-task's files."""
    out = {}
    for f in sorted(folder.rglob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        for row in data.get("runs", []):
            out[row["patch"]] = bool(row["resolved"])
    return out


def verify_one(sub: Path, archive: Path | None, max_mb: int, log=print, tasks: set[str] | None = None,
               evaluated: dict[str, bool] | None = None) -> dict:
    """Run every check on one submission folder; returns a report dict.

    evaluated: CI's own SWE-bench results (load_evaluated); None skips that check (a local run)."""
    rep = {"name": sub.name, "checks": [], "warnings": [], "ok": False, "evaluated": evaluated is not None}

    def step(label: str, fn):
        try:
            value = fn()
        except Failed as e:
            rep["checks"].append((label, False, str(e)))
            raise
        rep["checks"].append((label, True, ""))
        return value

    max_bytes = max_mb << 20
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        try:
            meta = step("metadata.json is complete", lambda: check_metadata(sub))
            rep["meta"] = meta
            version = use_board(meta)
            local = archive or tmp / "trajectories.tar.gz"
            if archive is None:
                step("trajectories archive downloads", lambda: download(meta["trajectories_url"], local, max_bytes))

            def sha():
                got = submit.sha256_file(local)
                if got != meta["trajectories_sha256"]:
                    raise Failed(f"SHA-256 is {got}, metadata.json says {meta['trajectories_sha256']}")
            step("archive matches trajectories_sha256", sha)
            step("archive extracts safely", lambda: safe_extract(local, tmp / "x", max_bytes))

            def runs_ok():
                runs_csv = tmp / "x" / "runs.csv"
                if not runs_csv.is_file():
                    raise Failed("archive has no runs.csv at its top level")
                res, runs = submit.check_runs(runs_csv, meta["format"], tasks=tasks, require_patches=True)
                rep["warnings"] += res.warnings
                if not res.ok:
                    raise Failed("; ".join(res.errors[:5]))
                rep["models"] = sorted(res.models)
                import importer
                started = sorted((r["started"] for r in runs if r.get("started")), key=importer.when)
                if started:
                    rep["provenance"] = {"first": started[0], "last": started[-1], "with_time": len(started),
                                         "with_id": sum(bool(r.get("source_run_id")) for r in runs), "runs": len(runs)}
                root = (tmp / "x").resolve()
                for r in runs:
                    r["patch_key"] = Path(r["patch"]).resolve().relative_to(root).as_posix()
                return runs
            runs = step("runs cover every task, parse, and their patches match their trajectories", runs_ok)

            def model_ok():
                import importer
                named = rep.get("models") or []
                if named and not any(importer.same_model(meta["model"], m) for m in named):
                    raise Failed(f"metadata.json says model {meta['model']!r} but the trajectories ran {', '.join(named)}")
                if not named:
                    rep["warnings"].append("the trajectories do not name their model (OpenHands histories do not), "
                                           "so the model could not be checked against them")
            step("the trajectories ran the declared model", model_ok)
            if evaluated is not None:
                step("pass/fail matches CI's own SWE-bench evaluation of every patch",
                     lambda: compare_evaluation(runs, evaluated))
            rows = sc.score_runs(runs, meta["format"], sc.load_references(version), log=log, version=version)
            step("re-scored results match scores.csv", lambda: compare_scores(sub / "scores.csv", rows))
            rep["summary"] = sc.summarize(rows, version)
            rep["ok"] = True
        except Failed:
            return rep

    try:
        if sc.v2board.is_board(meta.get("leaderboard_version", "")):
            from v2 import build_v2
            entries = build_v2.collect_entries(version=meta["leaderboard_version"])
        else:
            import build
            version = meta.get("leaderboard_version", "v1")
            entries = build.collect_entries(next(v for v in build.load_versions()["versions"] if v["id"] == version))
        me = next(e for e in entries if e["id"] == f"sub-{sub.name}")
        rep["rank"] = {"rank": me["rank"], "clean_pass": me["clean_pass_rank"], "quality": me["quality_rank"],
                       "pass": me["pass_rank"], "of": len(entries), "ideal": me["ideal"], "lucky": me["lucky"]}
    except (StopIteration, SystemExit, OSError) as e:
        rep["warnings"].append(f"rank preview unavailable: {e}")
    return rep


def fetch_and_extract(sub: Path, dest: Path, archive: Path | None, max_mb: int) -> dict:
    """metadata.json checked, the archive downloaded (unless given), its SHA-256 checked and extracted to dest."""
    meta = check_metadata(sub)
    local = archive or dest.parent / "trajectories.tar.gz"
    if archive is None:
        download(meta["trajectories_url"], local, max_mb << 20)
    got = submit.sha256_file(local)
    if got != meta["trajectories_sha256"]:
        raise Failed(f"SHA-256 is {got}, metadata.json says {meta['trajectories_sha256']}")
    safe_extract(local, dest, max_mb << 20)
    return meta


def plan(sub: Path, out: Path, archive: Path | None, max_mb: int) -> list[str]:
    """Extract the archive into out/archive and return the tasks it has runs of (for CI's evaluation jobs)."""
    meta = fetch_and_extract(sub, out / "archive", archive, max_mb)
    use_board(meta)
    runs_csv = out / "archive" / "runs.csv"
    if not runs_csv.is_file():
        raise Failed("archive has no runs.csv at its top level")
    res, runs = submit.check_runs(runs_csv, meta["format"], load=False, require_patches=True)
    if not res.ok:
        raise Failed("; ".join(res.errors[:5]))
    return sorted({r["task_id"] for r in runs})


def _run_harness(task: str, patch: str, work: Path, run_id: str) -> bool:
    """Whether the patch resolves the task under the benchmark's official harness."""
    import subprocess

    if not patch.strip():
        return False
    work.mkdir(parents=True, exist_ok=True)
    preds = work / f"{run_id}.jsonl"
    preds.write_text(json.dumps({"instance_id": task, "model_name_or_path": run_id, "model_patch": patch}) + "\n",
                     encoding="utf-8")
    subprocess.run(bench.harness_command(preds, [task], run_id, workers=1), check=True, cwd=work)
    report = bench.find_report(work, run_id)
    if report is None:
        raise Failed(f"the SWE-bench harness wrote no report for {task} ({run_id})")
    return task in bench.read_report(report)


def evaluate_task(archive_dir: Path, task: str, out: Path, work: Path) -> dict:
    """CI's own result for every patch of the task; a result that disagrees with the submission is run once more
    (a flaky test), and the second result counts."""
    runs = [r for r in sc.read_runs(archive_dir / "runs.csv") if r["task_id"] == task]
    if not runs:
        raise Failed(f"no runs of {task} in the archive")
    root = archive_dir.resolve()
    rows = []
    for k, r in enumerate(runs, 1):
        if not r.get("patch"):
            raise Failed(f"{task}: a run has no patch in the archive")
        patch = Path(r["patch"]).read_text(encoding="utf-8", errors="replace")
        resolved = _run_harness(task, patch, work, f"ci-{task}-run{k}")
        tries = [resolved]
        if resolved != r["resolved"]:
            resolved = _run_harness(task, patch, work, f"ci-{task}-run{k}-again")
            tries.append(resolved)
        rows.append({"patch": Path(r["patch"]).resolve().relative_to(root).as_posix(), "resolved": resolved,
                     "submitted": r["resolved"], "tries": tries})
    result = {"task": task, "swebench": SWEBENCH_VERSION, "runs": rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def clean(text: object, limit: int = 120) -> str:
    """Submitter-supplied text made safe for one line of a Markdown comment."""
    text = " ".join(str(text).split())[:limit]
    return text.replace("|", "/").replace("@", "@\u200b").replace("`", "'")


def markdown(reports: list[dict], rejection: str = "") -> str:
    lines = ["## AgentLens leaderboard submission check", ""]
    if rejection:
        return "\n".join(lines + [f"❌ {clean(rejection, 600)}", ""])
    for rep in reports:
        lines += [f"### `{rep['name']}` {'✅ verified' if rep['ok'] else '❌ failed'}", "",
                  "| Check | Result |", "|---|---|"]
        lines += [f"| {label} | {'✅' if ok else '❌ ' + clean(detail, 400)} |" for label, ok, detail in rep["checks"]]
        lines.append("")
        if rep.get("summary"):
            s, m = rep["summary"], rep["meta"]
            lines += [f"**{clean(m['name'])}** ({clean(m['model'])}, {clean(m['agent'])}): {s['runs']} runs on {s['tasks']} tasks, "
                      f"{submit.summary_text(s)}.", ""]
        if rep.get("provenance"):
            p = rep["provenance"]
            lines += [f"Provenance: {p['with_time']} of {p['runs']} runs record when they started "
                      f"({clean(p['first'], 40)} to {clean(p['last'], 40)}); {p['with_id']} carry the platform's run id.", ""]
        if rep.get("rank"):
            r = rep["rank"]
            lines += [f"Preview: rank {r['rank']} of {r['of']} on the leaderboard (by clean pass rate); "
                      f"rank {r['quality']} by quality, rank {r['pass']} by pass rate "
                      f"(Ideal {r['ideal']:.1f}%, Lucky {r['lucky']:.1f}% of passing runs).", ""]
        for w in rep["warnings"]:
            lines.append(f"- ⚠️ {clean(w, 400)}")
        if rep["ok"] and rep.get("evaluated"):
            lines += ["", "Scores reproduce exactly, and every patch passed or failed in CI's own SWE-bench run "
                      "exactly as submitted. **It merges automatically once a maintainer approves this commit.**"]
        elif rep["ok"]:
            lines += ["", "Scores reproduce exactly. Pass/fail was not evaluated here (a local check)."]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("select", help="list submission folders from a changed-files list")
    s.add_argument("files", type=Path)
    s.add_argument("--report", type=Path, help="write a rejection report here if the pull request is invalid")
    s.add_argument("--existing", type=Path, help="the base branch's leaderboard/submissions folder (its folders cannot be changed)")
    pl = sub.add_parser("plan", help="extract a submission's archive and list the tasks to evaluate (JSON)")
    pl.add_argument("folder", type=Path)
    pl.add_argument("--out", type=Path, required=True, help="working folder; the archive is extracted to <out>/archive")
    pl.add_argument("--archive", type=Path, help="local archive to use instead of downloading")
    pl.add_argument("--max-mb", type=int, default=2048)
    et = sub.add_parser("evaluate-task", help="evaluate one task's patches with the SWE-bench harness")
    et.add_argument("archive_dir", type=Path, help="the extracted archive (plan's <out>/archive)")
    et.add_argument("task")
    et.add_argument("--out", type=Path, required=True, help="where to write the results JSON")
    et.add_argument("--work", type=Path, default=Path("swebench-work"), help="the harness's working folder")
    v = sub.add_parser("verify", help="verify submission folders")
    v.add_argument("folders", type=Path, nargs="+")
    v.add_argument("--archive", type=Path, help="local archive to use instead of downloading (one folder only)")
    v.add_argument("--report", type=Path, help="write the Markdown report here")
    v.add_argument("--evaluated", type=Path, help="folder of evaluate-task results; pass/fail must match them")
    v.add_argument("--verdict", type=Path, help="write 'verified' here if every submission passed every check, "
                   "including the evaluation (used for the automatic merge)")
    v.add_argument("--max-mb", type=int, default=2048, help="size limit for the archive and its contents")
    args = ap.parse_args()

    if args.command == "select":
        changed = [l.strip("\n") for l in args.files.read_text(encoding="utf-8").splitlines() if l.strip()]
        existing = {p.name for p in args.existing.iterdir() if p.is_dir()} if args.existing and args.existing.is_dir() else set()
        try:
            print("\n".join(select(changed, existing)))
        except Failed as e:
            if args.report:
                args.report.write_text(markdown([], str(e)), encoding="utf-8")
            print(f"error: {e}", file=sys.stderr)
            sys.exit(1)
        return

    if args.command == "plan":
        try:
            tasks = plan(args.folder, args.out, args.archive, args.max_mb)
        except Failed as e:
            print(f"error: {e}", file=sys.stderr)
            sys.exit(1)
        print(json.dumps(tasks))
        return
    if args.command == "evaluate-task":
        try:
            res = evaluate_task(args.archive_dir, args.task, args.out, args.work)
        except Failed as e:
            print(f"error: {e}", file=sys.stderr)
            sys.exit(1)
        print(json.dumps(res))
        return

    if args.archive and len(args.folders) != 1:
        ap.error("--archive works with one folder only")
    evaluated = load_evaluated(args.evaluated) if args.evaluated else None
    reports = [verify_one(f, args.archive, args.max_mb, evaluated=evaluated) for f in args.folders]
    text = markdown(reports)
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    ok = all(r["ok"] for r in reports)
    if args.verdict:
        args.verdict.write_text("verified\n" if ok and evaluated is not None else "not verified\n", encoding="utf-8")
    print(text)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
