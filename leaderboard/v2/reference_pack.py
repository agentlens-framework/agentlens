"""The AgentLens-Bench v2 references for submissions: the donor table and the reference pack.

A submitted run is scored against reference runs of the same task. The version 1 donors are in agentlens-bench/
(in the repository); the version 2 donors' traces are in the reference pack, a folder (or its .tar.gz) of Trace.save
files that references/v2.json lists with their SHA-256.

  publish <data>   maintainers: write references/v2.json from the scored donor table
                   (results/v2_scores.references.json) and copy the version 2 donors' traces into the pack folder
                   (--pack, default <data>/agentlens-bench-v2); --archive also writes the pack's .tar.gz and
                   records its SHA-256 (its URL is set in references/v2.json when it is uploaded)
  fetch            download the pack archive named in references/v2.json, check its SHA-256 and unpack it
                   (into $AGENTLENS_V2_PACK or agentlens-bench-v2/)
  check            check that every donor trace is present and unchanged

references/v2.json:
    version, k, min_donors, seeds, tasks (the 100 task ids)
    board_models     the models with an entry on the board (version 2 runs on every task)
    draws            {seed: {task: {"sets": {model: {"donors": [...], "fallback": bool}}, "_submission": [...]}}}:
                     each board model's reference set (drawn without that model's runs, references.py), and the
                     pooled set drawn from every model
    donors           {donor id: {"task", "path", "sha256"}}: path is under agentlens-bench/ (version 1 runs) or
                     under traces/ in the pack
    pack             {"url", "sha256", "files"}

Usage:
    python leaderboard/v2/reference_pack.py publish /path/to/agentlens-v2-data --archive
    python leaderboard/v2/reference_pack.py fetch
    python leaderboard/v2/reference_pack.py check
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from v2 import board, pool, references  # noqa: E402

SCORED_REFERENCES = HERE.parent / "results" / "v2_scores.references.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_path(run_id: str) -> str:
    return f"traces/{run_id}.json"


def publish(data: Path, pack: Path, archive: bool) -> dict:
    runs = {r["id"]: r for r in pool.load(data)}
    tab = json.loads(SCORED_REFERENCES.read_text(encoding="utf-8"))["draws"]
    tasks = sorted({r["task"] for r in runs.values()})
    cover = defaultdict(set)
    for r in runs.values():
        if r["source"] == "v2":
            cover[r["model"]].add((r["harness"], r["task"]))
    harnesses = defaultdict(lambda: defaultdict(set))
    for m, pairs in cover.items():
        for h, t in pairs:
            harnesses[m][h].add(t)
    board_models = sorted(m for m, hs in harnesses.items() if any(len(ts) == len(tasks) for ts in hs.values()))
    draws, used = {}, set()
    for seed, by_task in tab.items():
        draws[seed] = {}
        for task in tasks:
            entry = by_task[task]
            sets = {m: entry[m] for m in board_models if m in entry}
            draws[seed][task] = {"sets": sets, board.SUBMISSION: entry["_submission"]["donors"]}
            used.update(d for s in sets.values() for d in s["donors"])
            used.update(entry["_submission"]["donors"])
    donors = {}
    if pack.exists():
        shutil.rmtree(pack / "traces", ignore_errors=True)
    for d in sorted(used):
        r = runs[d]
        if r["source"] == "v1":
            path = f"agentlens-bench/trajectories/{r['task']}/{d}.json"
            digest = sha256(board.ROOT / path)
        else:
            path = pack_path(d)
            dest = pack / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(r["trace"], dest)
            digest = sha256(dest)
        donors[d] = {"task": r["task"], "path": path, "sha256": digest}
    in_pack = sum(not v["path"].startswith("agentlens-bench/") for v in donors.values())
    (pack / "README.md").write_text(
        "# AgentLens-Bench v2 reference pack\n\nTraces (Trace.save format) of the version 2 reference runs that "
        "leaderboard/references/v2.json lists. A submitted run is scored against them; see "
        "leaderboard/v2/reference_pack.py.\n", encoding="utf-8")
    out = {"version": "v2", "k": references.K, "min_donors": references.MIN_DONORS, "seeds": list(references.SEEDS),
           "tasks": tasks, "board_models": board_models, "draws": draws, "donors": donors,
           "pack": {"url": None, "sha256": None, "files": in_pack}}
    if archive:
        tgz = pack.parent / f"{pack.name}.tar.gz"
        out["pack"]["sha256"] = write_archive(pack, tgz)
        print(f"wrote {tgz} (sha256 {out['pack']['sha256'][:12]}...)")
    board.REFERENCES.write_text(json.dumps(out, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {board.REFERENCES.relative_to(board.ROOT)}: {len(tasks)} tasks, board models {board_models}, "
          f"{len(donors)} donors ({in_pack} in the pack at {pack})")
    return out


def write_archive(pack: Path, tgz: Path) -> str:
    """A reproducible .tar.gz of the pack (sorted names, fixed times and owners); returns its SHA-256."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for f in sorted(p for p in pack.rglob("*") if p.is_file()):
            info = tarfile.TarInfo(f.relative_to(pack.parent).as_posix())
            info.size, info.mtime, info.mode, info.uid, info.gid = f.stat().st_size, 0, 0o644, 0, 0
            with f.open("rb") as fh:
                tar.addfile(info, fh)
    import gzip
    with tgz.open("wb") as out, gzip.GzipFile(fileobj=out, mode="wb", mtime=0, filename="") as gz:
        gz.write(buf.getvalue())
    return sha256(tgz)


def check(pack: Path | None = None) -> list[str]:
    """Problems with the donor traces: missing or changed files (an empty list when all is well)."""
    refs = board.references()
    problems = []
    for d, info in refs["donors"].items():
        path = board.donor_path(refs, d, pack)
        if not path.is_file():
            problems.append(f"missing: {path}")
        elif sha256(path) != info["sha256"]:
            problems.append(f"changed: {path}")
    return problems


def fetch(dest: Path) -> None:
    refs = board.references()
    url, digest = refs["pack"]["url"], refs["pack"]["sha256"]
    if not url:
        raise SystemExit("references/v2.json names no reference pack URL yet")
    with tempfile.TemporaryDirectory() as tmp:
        tgz = Path(tmp) / "pack.tar.gz"
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "agentlens"}), timeout=600) as r, \
                tgz.open("wb") as f:
            shutil.copyfileobj(r, f)
        if sha256(tgz) != digest:
            raise SystemExit(f"{url}: SHA-256 does not match references/v2.json")
        import verify_submission
        unpacked = Path(tmp) / "unpacked"
        verify_submission.safe_extract(tgz, unpacked, max_bytes=4 << 30)
        top = next(p for p in unpacked.iterdir() if p.is_dir())
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(top), dest)
    problems = check(dest)
    if problems:
        raise SystemExit(f"the reference pack has {len(problems)} problem(s), e.g. {problems[:3]}")
    print(f"reference pack ready in {dest}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("publish")
    p.add_argument("data", type=Path)
    p.add_argument("--pack", type=Path, help="pack folder (default <data>/agentlens-bench-v2)")
    p.add_argument("--archive", action="store_true", help="also write the pack's .tar.gz")
    f = sub.add_parser("fetch")
    f.add_argument("--dest", type=Path, default=None)
    c = sub.add_parser("check")
    c.add_argument("--pack", type=Path, default=None)
    args = ap.parse_args()
    if args.cmd == "publish":
        publish(args.data, (args.pack or args.data / "agentlens-bench-v2").resolve(), args.archive)
    elif args.cmd == "fetch":
        fetch(args.dest or board.pack_dir())
    else:
        problems = check(args.pack)
        print("\n".join(problems) if problems else "all donor traces present and unchanged")
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
