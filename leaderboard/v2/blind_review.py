"""Blind process review of version 2 runs: a check of the tier cutoffs on runs they were not fitted on.

The cutoffs come from the version 1 runs (cutoffs.py). This review asks the same judges the same question about
passing version 2 runs (the newer models, both harnesses), so it tests the cutoffs on different models and a
different harness.

  sample    passing v2 runs, stratified by mean score into bands split at the cutoffs and in between: every run of
            the two sparse tail bands (up to TAIL) and MIDDLE runs of each middle band, drawn with a fixed seed;
            each run's weight is its band's size over its sample size
  render    blind transcripts in batches: the issue, every step with its output, and the final patch, without
            the model, harness or score, in the version 1 review's format, with its instructions
  evaluate  from the judges' labels: agreement between judges; per band, the mean rating and the shares judged
            bad (mean rating 2.5 or less), not earned (3.5 or less: at least one judge rated it notably
            inefficient) and purposeful and efficient (4.5 or more), with intervals over tasks; the likelihood
            ratios of the cutoffs' bands, the AUROC of the score and the weighted mean rating per band; and the
            ratings of each model family's and harness's runs. "Not earned" is reported because the judges rated
            no version 2 pass 2 or lower, so "judged bad" has no cases on these runs

Everything except the summary stays in <data>/review, outside the repository.

Usage:
    python leaderboard/v2/blind_review.py sample <data>
    python leaderboard/v2/blind_review.py render <data>
    python leaderboard/v2/blind_review.py evaluate <data>     # after labels/<judge>/batch_NN.json exist
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from v2 import cutoffs as C  # noqa: E402

SEED = 2026
TAIL = 60
MIDDLE = 70
BATCH = 10
INSTRUCTIONS = HERE.parent / "v2_research" / "validation" / "judge_instructions.md"


def bands(th: dict) -> list[float]:
    return [th["lucky_max"], 70, 76, th["ideal_min"]]


def band_of(q: float, edges: list[float]) -> int:
    return sum(q >= e for e in edges)


def sample(data: Path, th: dict) -> list[dict]:
    with (HERE.parent / "results" / "v2_scores.csv").open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["source"] == "v2" and r["passed"] == "True" and r["quality_score"] != ""]
    per = defaultdict(list)
    meta = {}
    for r in rows:
        per[r["run"]].append(float(r["quality_score"]))
        meta[r["run"]] = r
    edges = bands(th)
    by_band = defaultdict(list)
    for rid in sorted(per):
        by_band[band_of(mean(per[rid]), edges)].append(rid)
    rng = random.Random(SEED)
    picked = []
    for b in range(len(edges) + 1):
        pool = by_band[b]
        n = min(len(pool), TAIL if b in (0, len(edges)) else MIDDLE)
        for rid in rng.sample(pool, n):
            m = meta[rid]
            picked.append({"run": rid, "task": m["task"], "model": m["model"], "harness": m["harness"],
                           "q": round(mean(per[rid]), 2), "band": b, "w": len(pool) / n})
    rng.shuffle(picked)
    for i, s in enumerate(picked, 1):
        s["sample_id"] = f"V{i:03d}"
    return picked


# harness and model names that paths and outputs give away, replaced by neutral ones (order matters)
BLIND = [
    (r"/tmp/eval-copilot-home[^/\s'\"]*/session-state/[^/\s'\"]*/(?:files/)?", "/tmp/scratch/"),
    (r"/tmp/copilot[^/\s'\"]*/[^\s'\"]*copilot-tool-output[^\s'\"]*", "/tmp/tool-output.txt"),
    (r"eval-copilot-home[^/\s'\"]*", "scratch"),
    (r"/tmp/openhands-agent[^/\s'\"]*", "/tmp/agent-server"),
    (r"oh_editor_history_\w+", "editor_history"),
    (r"copilot-instructions\.md|CLAUDE\.md", "INSTRUCTIONS.md"),
    (r"(?i)claude|copilot|openhands|anthropic|openai|\bcodex\b", "agent"),
]


def blind(text: str) -> str:
    for pattern, repl in BLIND:
        text = re.sub(pattern, repl, text)
    return text


def clip(s, n: int) -> str:
    s = str(s or "").strip()
    return s if len(s) <= n else s[:n] + f" … [{len(s) - n} more chars]"


def render_run(s: dict, data: Path, problems: dict) -> str:
    from swe_trace_sdk import trace as T
    folder = data / "runs" / s["run"].split("/", 1)[0] / s["run"].split("/", 1)[1]
    tr = T.load(str(folder / "trace.json"), format="trace")
    patch = (folder / "patch.diff").read_text(errors="replace") if (folder / "patch.diff").exists() else "(patch not available)"
    st = sorted((x for x in tr.states.values() if x.log_entry), key=lambda x: x.step)
    lines = [f"### RUN {s['sample_id']}  (task: {s['task']}; this run's patch PASSED the official tests)",
             "ISSUE:", clip(problems[s["task"]], 1800), "", f"STEPS ({len(st)}):"]
    for i, x in enumerate(st[:150], 1):
        e = x.log_entry
        a = e.args or {}
        what = a.get("command") if e.tool == "run_in_terminal" else (a.get("filePath") or a.get("query") or "")
        if e.tool in ("replace_string_in_file", "create_file"):
            what = (f"{a.get('filePath', '')} [{a.get('command', 'edit')}] old={clip(a.get('oldString'), 150)!r} "
                    f"new={clip(a.get('newString') or a.get('content'), 200)!r}")
        elif e.tool == "read_file" and a.get("startLine"):
            what += f" lines {a.get('startLine')}-{a.get('endLine')}"
        outp = e.response or (e.raw_data or {}).get("response_preview")
        lines.append(f"[{i}] {e.tool}: {clip(what, 400)}")
        if outp:
            lines.append(f"     -> {clip(' '.join(str(outp).split()), 300)}")
    if len(st) > 150:
        lines.append(f"... ({len(st) - 150} more steps not shown)")
    lines += ["", "FINAL PATCH:", clip(patch, 3500), "", ""]
    return "\n".join(lines)


def problems_of(tasks: set[str]) -> dict:
    from datasets import load_dataset
    ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
    return {r["instance_id"]: r["problem_statement"] for r in ds if r["instance_id"] in tasks}


def current_scores() -> dict[str, float]:
    """Each run's mean score over the draws, from the current scores file (the sample keeps the score bands it was
    drawn by, which fix its weights; the analysis uses the runs' current scores)."""
    per = defaultdict(list)
    with (HERE.parent / "results" / "v2_scores.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["quality_score"] != "":
                per[r["run"]].append(float(r["quality_score"]))
    return {k: mean(v) for k, v in per.items()}


def load_key(review: Path) -> dict:
    q = current_scores()
    return {s["sample_id"]: {**s, "q": round(q[s["run"]], 2)} for s in json.loads((review / "key.json").read_text())}


def evaluate(review: Path, th: dict) -> dict:
    key = load_key(review)
    ratings = defaultdict(dict)
    for f in glob.glob(str(review / "labels" / "*" / "*.json")):
        for x in json.loads(Path(f).read_text()):
            if x["sample_id"] in key:
                ratings[x["sample_id"]][Path(f).parent.name] = float(x["score"])
    judges = sorted({j for v in ratings.values() for j in v})
    xs = [{**key[s], "rating": mean(v.values()), "ratings": v} for s, v in ratings.items() if len(v) == len(judges)]
    for x in xs:
        x["bad"], x["not_earned"], x["purposeful"] = x["rating"] <= 2.5, x["rating"] <= 3.5, x["rating"] >= 4.5
        x["sound"] = not x["not_earned"]
    rng = random.Random(0)
    # the score bands the sample was stratified by (its weights), fixed when it was drawn
    edges = json.loads((review / "design.json").read_text())["edges"]
    out = {"judges": judges, "runs": len(xs), "sampled": len(key), "bands": [], "agreement": {}}
    if len(judges) >= 2:
        a, b = judges[0], judges[1]
        out["agreement"] = {"within_one_point": mean(abs(x["ratings"][a] - x["ratings"][b]) <= 1 for x in xs),
                            "same_label": mean((x["ratings"][a] >= 4) == (x["ratings"][b] >= 4) and
                                               (x["ratings"][a] <= 2) == (x["ratings"][b] <= 2) for x in xs)}
    names = [f"below {edges[0]}"] + [f"{lo}–{hi}" for lo, hi in zip(edges, edges[1:])] + [f"from {edges[-1]}"]
    for b, name in enumerate(names):
        s = [x for x in xs if x["band"] == b]
        if not s:
            continue
        row = {"band": name, "runs": len(s), "rating": mean(x["rating"] for x in s),
               "rating_interval": C.interval(s, lambda y: mean(z["rating"] for z in y), rng, 1000)}
        for lab in ("bad", "not_earned", "purposeful"):
            row[lab] = mean(x[lab] for x in s)
            row[f"{lab}_interval"] = C.interval(s, lambda y, lab=lab: mean(z[lab] for z in y), rng, 1000)
        out["bands"].append(row)
    lucky_band = lambda x: x["q"] < th["lucky_max"]  # noqa: E731
    ideal_band = lambda x: x["q"] >= th["ideal_min"]  # noqa: E731
    out["lucky_cutoff"] = {lab: {**C.band_stats(xs, lambda x, lab=lab: x[lab], lucky_band),
                                 "lr_interval": C.interval(xs, lambda y, lab=lab: C.band_stats(y, lambda x: x[lab], lucky_band)["lr_positive"], rng, 1000)}
                           for lab in ("bad", "not_earned")}
    out["ideal_cutoff"] = {lab: {**C.band_stats(xs, lambda x, lab=lab: x[lab], ideal_band),
                                 "lr_interval": C.interval(xs, lambda y, lab=lab: C.band_stats(y, lambda x: x[lab], ideal_band)["lr_positive"], rng, 1000)}
                           for lab in ("sound", "purposeful")}
    out["auroc"] = {"not_earned": [C.auroc(xs, lambda x: x["not_earned"], True),
                                   *C.interval(xs, lambda y: C.auroc(y, lambda x: x["not_earned"], True), rng, 500)],
                    "purposeful": [C.auroc(xs, lambda x: x["purposeful"], False),
                                   *C.interval(xs, lambda y: C.auroc(y, lambda x: x["purposeful"], False), rng, 500)]}
    # refit on these runs with the same rule: where would the v2 runs put the cutoffs?
    out["refit"] = {"lucky_not_earned": C.lr_cutoff(xs, lambda x: x["not_earned"], True),
                    "ideal_purposeful": C.lr_cutoff(xs, lambda x: x["purposeful"], False)}
    fam = lambda m: "Claude" if "claude" in m else "GPT"  # noqa: E731
    out["by_family"] = {f"{fam_}, band {b}": mean(x["rating"] for x in xs if fam(x["model"]) == fam_ and x["band"] == b)
                        for fam_ in ("Claude", "GPT") for b in range(len(edges) + 1)
                        if any(fam(x["model"]) == fam_ and x["band"] == b for x in xs)}
    out["by_harness"] = {h: mean(x["rating"] for x in xs if x["harness"] == h) for h in sorted({x["harness"] for x in xs})}
    return out


def write_runs(review: Path, path: Path) -> None:
    """Each reviewed run's score, weight and the judges' ratings (no transcripts), for cutoffs.py."""
    key = load_key(review)
    ratings = defaultdict(dict)
    for f in glob.glob(str(review / "labels" / "*" / "*.json")):
        for x in json.loads(Path(f).read_text()):
            ratings[x["sample_id"]][Path(f).parent.name] = x["score"]
    judges = sorted({j for v in ratings.values() for j in v})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "run", "task", "model", "harness", "q", "band", "w", *judges])
        for sid in sorted(key):
            s = key[sid]
            w.writerow([sid, s["run"], s["task"], s["model"], s["harness"], s["q"], s["band"], round(s["w"], 6),
                        *[ratings[sid].get(j, "") for j in judges]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["sample", "render", "evaluate"])
    ap.add_argument("data", type=Path)
    ap.add_argument("--cutoffs", type=Path, default=HERE.parent / "results" / "v2_cutoffs.json")
    args = ap.parse_args()
    th = json.loads(args.cutoffs.read_text(encoding="utf-8"))["cutoffs"]
    review = args.data / "review"
    review.mkdir(parents=True, exist_ok=True)
    if args.step == "sample":
        picked = sample(args.data, th)
        (review / "key.json").write_text(json.dumps(picked, indent=1) + "\n")
        (review / "design.json").write_text(json.dumps({"edges": bands(th), "seed": SEED, "tail": TAIL, "middle": MIDDLE}) + "\n")
        counts = defaultdict(int)
        for s in picked:
            counts[s["band"]] += 1
        print(f"sampled {len(picked)} runs; per band {dict(sorted(counts.items()))}")
    elif args.step == "render":
        key = json.loads((review / "key.json").read_text())
        problems = problems_of({s["task"] for s in key})
        out = review / "batches"
        out.mkdir(exist_ok=True)
        head = INSTRUCTIONS.read_text(encoding="utf-8")
        for i in range(0, len(key), BATCH):
            text = blind("".join(render_run(s, args.data, problems) for s in key[i:i + BATCH]))
            (out / f"batch_{i // BATCH + 1:02d}.txt").write_text(text)
        (review / "instructions.md").write_text(head)
        print(f"rendered {len(key)} runs into {(len(key) + BATCH - 1) // BATCH} batches in {out}")
    else:
        res = evaluate(review, th)
        write_runs(review, HERE.parent / "results" / "v2_blind_review_runs.csv")
        (HERE.parent / "results" / "v2_blind_review.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
        print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
