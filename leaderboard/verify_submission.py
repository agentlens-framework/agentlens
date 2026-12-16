"""Verify leaderboard submissions. CI runs this on pull requests; you can run it locally.

  select    read the list of files a pull request changes (one per line) and print
            the submission folders it adds. Fails if the pull request touches
            anything outside leaderboard/submissions/ or uses an invalid folder name.
  verify    for each submission folder: validate metadata.json, download the
            trajectories archive and check its SHA-256, extract it safely, check
            the runs, re-score them, and require the scores to match scores.csv
            exactly. Writes a Markdown report with a rank preview. Exits 1 if any
            submission fails.

Scoring is deterministic, so an honest submission always reproduces exactly.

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

HERE = Path(__file__).resolve().parent
SUBMISSIONS_PREFIX = "leaderboard/submissions/"
ALLOWED_FILES = {"metadata.json", "scores.csv", "README.md"}
REQUIRED_META = ("name", "model", "agent", "format", "trajectories_url", "trajectories_sha256", "reference_version")
MAX_MEMBERS = 10_000
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class Failed(Exception):
    pass


# ── select ────────────────────────────────────────────────────────────────

def select(changed: list[str]) -> list[str]:
    """Submission folder names from a pull request's changed files."""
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
        if parts[0] not in names:
            names.append(parts[0])
    if not names:
        raise Failed("No submission folder found in this pull request")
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
    if meta["reference_version"] != protocol.VERSION:
        raise Failed(f"reference_version is {meta['reference_version']!r}; this leaderboard scores {protocol.VERSION!r}")
    if meta.get("leaderboard_version", "v1") != sc.CURRENT:
        raise Failed(f"leaderboard_version is {meta.get('leaderboard_version', 'v1')!r}; the current version is "
                     f"{sc.CURRENT!r}. Prepare the submission again with the latest submit.py")
    return meta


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


def verify_one(sub: Path, archive: Path | None, max_mb: int, log=print, tasks: set[str] | None = None) -> dict:
    """Run every check on one submission folder; returns a report dict."""
    rep = {"name": sub.name, "checks": [], "warnings": [], "ok": False}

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
                res, runs = submit.check_runs(runs_csv, meta["format"], tasks=tasks)
                rep["warnings"] += res.warnings
                if not res.ok:
                    raise Failed("; ".join(res.errors[:5]))
                return runs
            runs = step("runs cover every task and parse", runs_ok)
            rows = sc.score_runs(runs, meta["format"], log=log)
            step("re-scored results match scores.csv", lambda: compare_scores(sub / "scores.csv", rows))
            rep["summary"] = sc.summarize(rows)
            rep["ok"] = True
        except Failed:
            return rep

    try:
        import build

        entries = build.collect_entries()
        me = next(e for e in entries if e["id"] == f"sub-{sub.name}")
        rep["rank"] = {"rank": me["rank"], "clean_pass": me["clean_pass_rank"], "quality": me["quality_rank"],
                       "pass": me["pass_rank"], "of": len(entries), "ideal": me["ideal"], "lucky": me["lucky"]}
    except (StopIteration, SystemExit, OSError) as e:
        rep["warnings"].append(f"rank preview unavailable: {e}")
    return rep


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
        if rep.get("rank"):
            r = rep["rank"]
            lines += [f"Preview: rank {r['rank']} of {r['of']} on the leaderboard (by clean pass rate); "
                      f"rank {r['quality']} by quality, rank {r['pass']} by pass rate "
                      f"(Ideal {r['ideal']:.1f}%, Lucky {r['lucky']:.1f}% of passing runs).", ""]
        for w in rep["warnings"]:
            lines.append(f"- ⚠️ {clean(w, 400)}")
        if rep["ok"]:
            logs = rep["meta"].get("evaluation_logs_url")
            lines += ["", "**For the maintainer:** scores reproduce exactly. Pass/fail is self-reported; "
                      + (f"harness logs: {clean(logs, 300)}" if logs else "no harness logs linked") + "."]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("select", help="list submission folders from a changed-files list")
    s.add_argument("files", type=Path)
    s.add_argument("--report", type=Path, help="write a rejection report here if the pull request is invalid")
    v = sub.add_parser("verify", help="verify submission folders")
    v.add_argument("folders", type=Path, nargs="+")
    v.add_argument("--archive", type=Path, help="local archive to use instead of downloading (one folder only)")
    v.add_argument("--report", type=Path, help="write the Markdown report here")
    v.add_argument("--max-mb", type=int, default=2048, help="size limit for the archive and its contents")
    args = ap.parse_args()

    if args.command == "select":
        changed = [l.strip() for l in args.files.read_text(encoding="utf-8").splitlines() if l.strip()]
        try:
            print("\n".join(select(changed)))
        except Failed as e:
            if args.report:
                args.report.write_text(markdown([], str(e)), encoding="utf-8")
            print(f"error: {e}", file=sys.stderr)
            sys.exit(1)
        return

    if args.archive and len(args.folders) != 1:
        ap.error("--archive works with one folder only")
    reports = [verify_one(f, args.archive, args.max_mb) for f in args.folders]
    text = markdown(reports)
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    print(text)
    sys.exit(0 if all(r["ok"] for r in reports) else 1)


if __name__ == "__main__":
    main()
