"""Score the submissions on the leaderboard under another leaderboard version (maintainers).

A submission is scored under the version current when it was submitted (its metadata.json's
leaderboard_version, its scores.csv). When a new version is released, this script scores every submission
under it too, from the submission's own archive: it downloads the archive, checks its SHA-256 against
metadata.json, extracts it safely, checks the runs as CI does (submit.check_runs), scores them and writes
submissions/<name>/scores-<version>.csv, which build.py uses for that version's page. Pass/fail is the
archive's runs.csv, which CI checked against its own SWE-bench evaluation of every patch before the
submission was merged.

Usage (requires the SDK: pip install ./sdk):
    python leaderboard/rescore_submissions.py --version v1.2
    python leaderboard/rescore_submissions.py --version v1.2 --archives downloads/   # archives already downloaded
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import score_submission as sc
import submit
import verify_submission as vs

HERE = Path(__file__).resolve().parent
SUBMISSIONS = HERE / "submissions"


def scores_file(sub: Path, version: str) -> Path:
    return sub / f"scores-{version}.csv"


def rescore(sub: Path, version: str, archives: Path | None, max_mb: int, workers: int | None) -> Path:
    meta = json.loads((sub / "metadata.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        local = archives / Path(meta["trajectories_url"]).name if archives else tmp / "trajectories.tar.gz"
        if not local.is_file():
            vs.download(meta["trajectories_url"], local, max_mb << 20)
        got = submit.sha256_file(local)
        if got != meta["trajectories_sha256"]:
            raise SystemExit(f"{sub.name}: the archive's SHA-256 is {got}, metadata.json says {meta['trajectories_sha256']}")
        vs.safe_extract(local, tmp / "x", max_mb << 20)
        root = (tmp / "x").resolve()
        submit.BOARD = version   # the checks use that version's tasks (v2: all 100 tasks)
        res, runs = submit.check_runs(root / "runs.csv", meta["format"], require_patches=True)
        if not res.ok:
            raise SystemExit(f"{sub.name}: the archive's runs do not pass the checks: " + "; ".join(res.errors[:5]))
        outside = [r["trajectory"] for r in runs if not Path(r["trajectory"]).resolve().is_relative_to(root)]
        if outside:
            raise SystemExit(f"{sub.name}: runs.csv names files outside the archive, e.g. {outside[0]}")
        runs = sc.read_runs(root / "runs.csv")
        rows = sc.score_runs(runs, meta["format"], sc.load_references(version), version=version, workers=workers,
                             log=lambda m: print(f"{sub.name}: {m}"))
    out = scores_file(sub, version)
    sc.write_scores(out, rows)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True, help="leaderboard version to score under (see versions.json, or v2)")
    ap.add_argument("--archives", type=Path, help="folder of already downloaded archives (named as in the URL)")
    ap.add_argument("--only", nargs="+", help="submission folder names (default: all)")
    ap.add_argument("--workers", type=int, help="parallel scoring processes (default: one per CPU)")
    ap.add_argument("--max-mb", type=int, default=2048)
    args = ap.parse_args()
    if args.version not in {v["id"] for v in sc.VERSIONS["versions"]} | set(sc.BOARDS):
        raise SystemExit(f"unknown version {args.version!r}; see leaderboard/versions.json")
    subs = sorted(p for p in SUBMISSIONS.iterdir() if (p / "metadata.json").is_file()
                  and (not args.only or p.name in args.only))
    for sub in subs:
        meta = json.loads((sub / "metadata.json").read_text(encoding="utf-8"))
        if meta.get("leaderboard_version", "v1") == args.version:
            print(f"{sub.name}: submitted under {args.version}; its scores.csv is used")
            continue
        out = rescore(sub, args.version, args.archives, args.max_mb, args.workers)
        print(f"{sub.name}: wrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
