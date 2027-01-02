"""The AgentLens-Bench v2 references for submissions: the donor table and the reference pack.

A submitted run is scored against reference runs of the same task. The version 1 donors are in agentlens-bench/
(in the repository); the version 2 donors' traces are in the reference pack, a folder (or its .tar.gz) of Trace.save
files that references/<id>.json lists with their SHA-256. Each version 2.x leaderboard has its own (--leaderboard,
default the current one).

  publish <data>   maintainers: write references/<id>.json from the scored donor table
                   (results/<id>_scores.references.json) and copy the donors' traces into the pack folder
                   (--pack, default <data>/agentlens-bench-<id>); --archive also writes the pack's .tar.gz and
                   records its SHA-256 (its URL is set in references/<id>.json when it is uploaded)
  fetch            download the pack archive named in references/<id>.json, check its SHA-256 and unpack it
                   (into $AGENTLENS_V2_PACK or agentlens-bench-<id>/)
  check            check that every donor trace is present and unchanged

references/<id>.json:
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



def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_path(run_id: str) -> str:
    return f"traces/{run_id}.json"


def publish(data: Path, pack: Path, archive: bool, version: str = board.CURRENT) -> dict:
    files = board.files(version)
    runs = {r["id"]: r for r in pool.load(data)}
    tab = json.loads(files["scored_references"].read_text(encoding="utf-8"))["draws"]
    tasks = sorted({r["task"] for r in runs.values()})
    # the board models: those with an entry on the table, i.e. board.RUNS_PER_TASK v2 runs of every task in a harness
    count = defaultdict(int)
    for r in runs.values():
        if r["source"] == "v2":
            count[(r["model"], r["harness"], r["task"])] += 1
    board_models = sorted({m for (m, h, _) in count if all(count[(m, h, t)] == board.RUNS_PER_TASK for t in tasks)})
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
    pack.mkdir(parents=True, exist_ok=True)
    (pack / "README.md").write_text(
        f"# AgentLens-Bench reference pack, leaderboard {version}\n\nTraces (Trace.save format) of the reference runs "
        f"that leaderboard/references/{version}.json lists. A submitted run is scored against them; see "
        "leaderboard/v2/reference_pack.py.\n", encoding="utf-8")
    out = {"version": version, "k": references.K, "min_donors": references.MIN_DONORS, "seeds": list(references.SEEDS),
           "tasks": tasks, "board_models": board_models, "draws": draws, "donors": donors,
           "pack": {"url": None, "sha256": None, "files": in_pack}}
    if archive:
        tgz = pack.parent / f"{pack.name}.tar.gz"
        out["pack"]["sha256"] = write_archive(pack, tgz)
        print(f"wrote {tgz} (sha256 {out['pack']['sha256'][:12]}...)")
    files["references"].write_text(json.dumps(out, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {files['references'].relative_to(board.ROOT)}: {len(tasks)} tasks, board models {board_models}, "
          f"{len(donors)} donors ({in_pack} in the pack at {pack})")
    shares = donor_shares(out, list(runs.values()))
    print("share of donor slots: " + ", ".join(f"{m} {100 * v:.1f}%" for m, v in shares.items()))
    return out


def donor_shares(refs: dict, runs: list[dict]) -> dict[str, float]:
    """Each model's share of the donor slots of the board models' sets, over every draw and task."""
    model = {r["id"]: r["model"] for r in runs}
    counts: dict[str, int] = defaultdict(int)
    for draw in refs["draws"].values():
        for entry in draw.values():
            for s in entry["sets"].values():
                for d in s["donors"]:
                    counts[model[d]] += 1
    total = sum(counts.values()) or 1
    return {m: counts[m] / total for m in sorted(counts, key=lambda m: -counts[m])}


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


def check(pack: Path | None = None, version: str = board.CURRENT) -> list[str]:
    """Problems with the donor traces: missing or changed files (an empty list when all is well)."""
    refs = board.references(version)
    problems = []
    for d, info in refs["donors"].items():
        path = board.donor_path(refs, d, pack, version)
        if not path.is_file():
            problems.append(f"missing: {path}")
        elif sha256(path) != info["sha256"]:
            problems.append(f"changed: {path}")
    return problems


def fetch(dest: Path, version: str = board.CURRENT) -> None:
    refs = board.references(version)
    url, digest = refs["pack"]["url"], refs["pack"]["sha256"]
    if not url:
        raise SystemExit(f"references/{version}.json names no reference pack URL yet")
    with tempfile.TemporaryDirectory() as tmp:
        tgz = Path(tmp) / "pack.tar.gz"
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "agentlens"}), timeout=600) as r, \
                tgz.open("wb") as f:
            shutil.copyfileobj(r, f)
        if sha256(tgz) != digest:
            raise SystemExit(f"{url}: SHA-256 does not match references/{version}.json")
        import verify_submission
        unpacked = Path(tmp) / "unpacked"
        verify_submission.safe_extract(tgz, unpacked, max_bytes=4 << 30)
        top = next(p for p in unpacked.iterdir() if p.is_dir())
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(top), dest)
    problems = check(dest, version)
    if problems:
        raise SystemExit(f"the reference pack has {len(problems)} problem(s), e.g. {problems[:3]}")
    print(f"reference pack ready in {dest}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leaderboard", choices=board.IDS, default=board.CURRENT,
                    help=f"the leaderboard version (default: {board.CURRENT})")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("publish")
    p.add_argument("data", type=Path)
    p.add_argument("--pack", type=Path, help="pack folder (default <data>/agentlens-bench-<version>)")
    p.add_argument("--archive", action="store_true", help="also write the pack's .tar.gz")
    f = sub.add_parser("fetch")
    f.add_argument("--dest", type=Path, default=None)
    c = sub.add_parser("check")
    c.add_argument("--pack", type=Path, default=None)
    args = ap.parse_args()
    v = args.leaderboard
    if args.cmd == "publish":
        publish(args.data, (args.pack or args.data / f"agentlens-bench-{v}").resolve(), args.archive, v)
    elif args.cmd == "fetch":
        fetch(args.dest or board.pack_dir(v), v)
    else:
        problems = check(args.pack, v)
        print("\n".join(problems) if problems else "all donor traces present and unchanged")
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
