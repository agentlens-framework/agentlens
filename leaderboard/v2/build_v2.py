"""Build preview pages of the AgentLens-Bench v2 leaderboard from the v2 scores (for review; nothing is published).

Two linked pages, made with the leaderboard's own template (website/leaderboard.html) and entry computation
(build.build_entry), into --out (by default <data>/site, outside the repository):

  leaderboard-v2.html      each model and harness on the 100 tasks; GPT-5.3-Codex on OpenHands combines its v1
                           runs (the 47 v1 tasks) with its v2 runs (the 53 new tasks)
  leaderboard-v2-47.html   every model on the 47 v1 tasks, the older models with their v1 OpenHands runs

Tier cutoffs keep the older models' version 1.3 tier shares on their own runs (evaluate_v2.anchored_cutoffs).

Usage (standard library only):
    python leaderboard/v2/build_v2.py /path/to/agentlens-v2-data
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import build  # noqa: E402
import protocol  # noqa: E402

from v2 import evaluate_v2, pool, references  # noqa: E402

HARNESS_NAMES = {"openhands": "OpenHands", "copilot-cli": "GitHub Copilot CLI"}
NEW_MODELS = {
    "claude-opus-5.5": {"name": "Claude Opus 5.5", "org": "Anthropic"},
    "claude-sonnet-5.5": {"name": "Claude Sonnet 5.5", "org": "Anthropic"},
    "gpt-6.2-sol": {"name": "GPT-6.2 Sol", "org": "OpenAI"},
    "gpt-6.3-astra": {"name": "GPT-6.3 Astra", "org": "OpenAI"},
}
METHOD = ("A run's quality compares it with known-good runs of the same task, without the outcome: 75% from how closely "
          "it follows the steps that at least two of the (up to five) reference runs take, and 25% from how much of the "
          "closest known-good fix it contains. Reference runs come from every model and both harnesses, never from the "
          "model being scored, with older and newer models and the two harnesses taking turns. A blind retry is the same "
          "kind of action on the same target again. The outcome is the pass rate.")
QUALITY_NOTE = ("Average quality (0–100) of the model's passing runs in this harness, with every task counting equally, "
                "and a 95% confidence interval. It compares each run with known-good runs of the task from all models and "
                "both harnesses: 75% from how closely it follows the steps they share, and 25% from whether it changed "
                "the code one of them changed. The outcome is not included.")


def names() -> dict:
    out = {m: {"name": v["name"], "org": v["org"]} for m, v in json.loads(build.MODELS.read_text(encoding="utf-8")).items()}
    out.update(NEW_MODELS)
    return out


def entries_for(rows: list[dict], th: dict, tasks: list[str], key, meta_of, annotations: dict) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        if r["task"] in tasks:
            groups[key(r)].append({"trajectory_id": r["run"], "task_id": r["task"], "passed": r["passed"],
                                   "quality_score": r["quality_score"], "draw": r["draw"],
                                   "reference_score": r["reference_score"], "location_score": r["location_score"],
                                   "fallback": r["fallback"]})
    entries = [build.build_entry(k, g, meta_of(k), annotations, th, True, tasks) for k, g in groups.items()]
    ranks = {name: build._rank({e["id"]: e[field] for e in entries})
             for name, field in (("quality", "quality"), ("pass", "pass_rate"), ("clean", "clean_pass"))}
    for e in entries:
        e["solid"] = round(100 - e["ideal"] - e["lucky"], 1)
        e["quality_rank"], e["pass_rank"] = ranks["quality"][e["id"]], ranks["pass"][e["id"]]
        e["clean_pass_rank"] = e["rank"] = ranks["clean"][e["id"]]
    return sorted(entries, key=lambda e: e["rank"])


def reference_block(tab: dict, runs: dict, tasks: list[str], nm: dict) -> dict:
    """What the page says about the reference runs: the pool by model and harness, and each task's references."""
    donors_by_task = defaultdict(set)
    for draw in tab.values():
        for task, entries in draw.items():
            if task in tasks:
                donors_by_task[task].update(i for e in entries.values() for i in e["donors"])
    every = set().union(*donors_by_task.values()) if donors_by_task else set()
    def label(rid: str) -> str:
        r = runs[rid]
        return f"{nm.get(r['model'], {}).get('name', r['model'])} · {HARNESS_NAMES[r['harness']]}"
    by_label = defaultdict(int)
    for d in every:
        by_label[label(d)] += 1
    org = {label(d): nm.get(runs[d]["model"], {}).get("org", "") for d in every}
    pool_list = [{"name": k.split(" · ")[0], "org": org[k], "agent": k.split(" · ")[1], "runs": n}
                 for k, n in sorted(by_label.items(), key=lambda kv: (-kv[1], kv[0]))]
    per_task = []
    for t in tasks:
        ds = donors_by_task.get(t, set())
        models = defaultdict(int)
        for d in ds:
            models[label(d)] += 1
        sizes = [len(e["donors"]) for draw in tab.values() for e in draw.get(t, {}).values()]
        per_task.append({"task": t, "runs": len(ds), "per_graph": max(sizes) if sizes else 0,
                         "states": median([runs[d]["steps"] for d in ds]) if ds else 0,
                         "models": sorted(([k, v] for k, v in models.items()), key=lambda kv: -kv[1])})
    return {"version": "v2", "tasks": len(tasks), "per_task": per_task, "references_url": "#", "tasks_url": "#",
            "donor_runs": len(every), "k": references.K, "pool": pool_list}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--scores", type=Path, default=HERE.parent / "results" / "v2_scores.csv")
    ap.add_argument("--out", type=Path, help="output folder (default: <data>/site)")
    args = ap.parse_args()
    data = args.data.resolve()
    out = (args.out or data / "site").resolve()
    out.mkdir(parents=True, exist_ok=True)
    runs = {r["id"]: r for r in pool.load(data)}
    rows = evaluate_v2.read(args.scores)
    tab = json.loads(args.scores.with_suffix(".references.json").read_text(encoding="utf-8"))["draws"]
    th = evaluate_v2.anchored_cutoffs(rows)
    nm = names()
    annotations = {r["trajectory_id"]: r for r in protocol.load_annotations()}
    all_tasks = sorted({r["task"] for r in runs.values()})
    v1_tasks = sorted(pool.v1_tasks())

    def meta(key: str) -> dict:
        model, harness = key.split("@")
        harness = harness.replace(" (v1)", "")
        return {**nm.get(model, {"name": model, "org": ""}), "agent": HARNESS_NAMES[harness], "source": "baseline"}

    v2_cover = defaultdict(set)
    for r in rows:
        if r["source"] == "v2":
            v2_cover[(r["model"], r["harness"])].add(r["task"])
    main_rows = [r for r in rows if (r["model"], r["harness"]) in v2_cover
                 and (r["source"] == "v2" or r["task"] not in v2_cover[(r["model"], r["harness"])])]
    pages = {
        "leaderboard-v2.html": {
            "label": "Version 2 · 100 tasks", "tasks": all_tasks,
            "entries": entries_for(main_rows, th, all_tasks, lambda r: f"{r['model']}@{r['harness']}", meta, annotations),
            "lede": "Coding agents in two harnesses, OpenHands and GitHub Copilot CLI, on 100 tasks from <strong>SWE-bench "
                    "Verified</strong>, ranked by how often they solve them through a sound process.",
        },
        "leaderboard-v2-47.html": {
            "label": "Version 2 · 47 v1 tasks, all models", "tasks": v1_tasks,
            "entries": entries_for(rows, th, v1_tasks,
                                   lambda r: f"{r['model']}@{r['harness']}" + (" (v1)" if r["source"] == "v1" else ""),
                                   meta, annotations),
            "lede": "Every model on the 47 tasks of version 1: the newer models in both harnesses, and the older models with "
                    "their version 1 OpenHands runs.",
        },
    }
    nav = [{"id": f, "label": p["label"], "current": False, "url": f} for f, p in pages.items()]
    template = build.PAGE.read_text(encoding="utf-8")
    block = re.compile(r'(<script id="leaderboard-data" type="application/json">)(.*?)(</script>)', re.S)
    for fname, p in pages.items():
        page_nav = [{**n, "current": n["url"] == fname} for n in nav]
        payload = {
            "benchmark": f"AgentLens-Bench v2 ({len(p['tasks'])} SWE-bench Verified tasks)", "nav": page_nav,
            "protocol": {"version": "v2", "k": references.K, "seeds": list(references.SEEDS), "references_url": "#"},
            "repo_url": build.REPO_URL, "hist_bin": build.HIST_BIN,
            "reference": reference_block(tab, runs, p["tasks"], nm),
            "view": {"id": fname, "label": p["label"], "current": True, "current_url": fname},
            "thresholds": th, "method": METHOD, "score_label": "Quality", "quality_note": QUALITY_NOTE,
            "default_sort": "clean_pass", "lede": p["lede"], "unlucky_fail": True, "entries": p["entries"],
            "changes_since": [],
        }
        text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
        page = block.sub(lambda m: m.group(1) + text + m.group(3), template, count=1)
        page = re.sub(r"<title>.*?</title>", f"<title>AgentLens v2 preview · {p['label']}</title>", page, count=1, flags=re.S)
        page = page.replace("runs in total, all with the OpenHands harness)", "runs in total, from both harnesses)")
        page = page.replace("<body>", '<body><div style="background:#fff3cd;color:#5c4400;padding:8px 16px;font:14px/1.4 '
                            'system-ui;text-align:center">Private preview of AgentLens-Bench v2, built from the '
                            'agentlens-v2 branch. Not published. The submission section below still describes version 1.'
                            '</div>', 1)
        (out / fname).write_text(page, encoding="utf-8")
        print(f"wrote {out / fname} ({len(p['entries'])} entries)")
    if (build.SCORING_PAGE).exists():
        shutil.copy(build.SCORING_PAGE, out / "scoring.html")
    print(f"cutoffs: Lucky below {th['lucky_max']}, Ideal from {th['ideal_min']}, Partial-fail from {th['partial_fail_min']}")


if __name__ == "__main__":
    main()
