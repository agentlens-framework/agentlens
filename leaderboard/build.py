"""Build the AgentLens leaderboard pages from leaderboard/templates/ into website/.

The current version (versions.json) is website/leaderboard.html; every earlier
version gets its own page, website/leaderboard-<id>.html, built from the same
template with that version's table, scoring method, and the changes made since.
A version with "board": "v2" (AgentLens-Bench v2: Version 2, 2.1, ...) is built by
v2/build_v2.py from its own files: its board and, when it is the current version, the scoring page (website/scoring.html).
A "Versions" side panel links them all. For each version: baseline scores come from
the version's scores file (written by score.py), and submitted agents from
leaderboard/submissions/<name>/: metadata.json and scores.csv (written by
submit.py) when its leaderboard_version is the version's, or scores-<id>.csv
(written by rescore_submissions.py from the submission's archive) for a version
released after it was submitted. Quality and tier shares are
computed per draw, then averaged over draws, with the version's tier
thresholds. Waste statistics are available for baseline runs only.
Uses only the standard library so it can run in CI without extra dependencies.

Usage:
    python leaderboard/build.py
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, pvariance, stdev

import protocol

HERE = Path(__file__).resolve().parent
ROOT = protocol.ROOT
VERSIONS = HERE / "versions.json"
SUBMISSIONS = HERE / "submissions"
TEMPLATE = HERE / "templates" / "leaderboard.html"            # every leaderboard page is built from it
SCORING_TEMPLATE = HERE / "templates" / "scoring.html"         # the step-by-step explainer
OUT = ROOT / "website"
PAGE = OUT / "leaderboard.html"                                # the current version's page
SCORING_PAGE = OUT / "scoring.html"                            # the explainer of the current version
MODELS = HERE / "models.json"

REPO_URL = "https://github.com/agentlens-framework/agentlens"

HIST_BIN = 5  # histogram bin width in score points
# Different route (version 2): a pass scoring below the Lucky cutoff that changed all the code one known-good run
# changed (edit location of at least ROUTE_LOCATION_MIN) on a task the agent passes steadily (at least ROUTE_STEADY_MIN
# of its runs on the task pass)
ROUTE_LOCATION_MIN = 99.9
ROUTE_STEADY_MIN = 0.8

WASTE_COLUMNS = {
    "regression_loops": "regression_loop_waste",
    "blind_retries": "blind_retry_waste",
    "redundant_steps": "redundant_step_waste",
    "unnecessary_exploration": "unnecessary_exploration_waste",
    "cyclic_patterns": "cyclic_pattern_waste",
}


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _rank(values: dict[str, float]) -> dict[str, int]:
    """Competition ranking, highest value first."""
    ordered = sorted(values.values(), reverse=True)
    return {k: ordered.index(v) + 1 for k, v in values.items()}


def _pct(n: float, d: float) -> float:
    return 100 * n / d if d else 0.0


def build_entry(entry_id: str, rows: list[dict], meta: dict, annotations: dict[str, dict], th: dict,
                unlucky_fail: bool = False, all_tasks: list[str] | None = None, different_route: bool = False,
                run_tiers: bool = False) -> dict:
    """One leaderboard entry from per-trajectory, per-draw score rows.

    ``rows`` need trajectory_id, task_id, passed, quality_score and draw. Waste
    statistics are added when the trajectories are AgentLens-Bench runs. With
    ``unlucky_fail``, failing runs that score in the Ideal band form their own
    tier (Unlucky fail) ahead of Partial-fail.

    With ``all_tasks`` (the benchmark's task list), every task counts equally:
    each task has weight 1, shared by its runs, and a task with no runs counts
    as one failed run. Rates and tier shares use these weights; the run counts
    shown next to them stay plain counts. Without it, all runs are pooled.

    With ``different_route``, a pass below the Lucky cutoff is a Different route
    instead of Lucky when it changed all the code one known-good run changed, on a
    task the agent passes steadily (ROUTE_LOCATION_MIN, ROUTE_STEADY_MIN). A
    Different route counts as a clean pass. Rows then need location_score.

    With ``run_tiers``, a run's tier comes from its mean score over the draws
    (and, for Different route, its best edit location: the closest reference
    run over all draws), so each run has one tier; the quality average and
    its interval still use every draw. Without it, each draw's row is tiered
    on its own score.
    """
    # Draws are grouped by seed. A submission has one draw per seed and reference set
    # ("<seed>/<left-out model>"); its sets are averaged within the seed, so a task with fewer
    # sets still counts as one task.
    draws: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        draws[str(r["draw"]).split("/")[0]].append(r)
    n_draws = len(draws)
    present = {r["task_id"] for r in rows}
    not_run = sorted(set(all_tasks) - present) if all_tasks is not None else []
    n_tasks = len(present) + len(not_run)

    # tasks the agent passes steadily (Different route); each run counted once
    passed_by_run = {r["trajectory_id"]: (r["task_id"], r["passed"] == "True") for r in rows}
    task_passes: dict[str, list[bool]] = defaultdict(list)
    for task, ok in passed_by_run.values():
        task_passes[task].append(ok)
    steady = {t: mean(v) >= ROUTE_STEADY_MIN for t, v in task_passes.items()}

    # the score and edit location a row is tiered on: its own, or with run_tiers its run's means over the draws
    run_q: dict[str, list[float]] = defaultdict(list)
    run_loc: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r["quality_score"] not in ("", None):
            run_q[r["trajectory_id"]].append(float(r["quality_score"]))
        if r.get("location_score") not in ("", None):
            run_loc[r["trajectory_id"]].append(float(r["location_score"]))

    def tier_score(r: dict) -> float:
        return mean(run_q[r["trajectory_id"]]) if run_tiers else float(r["quality_score"])

    def route(r: dict) -> bool:
        """A low-scoring pass that is a Different route rather than Lucky."""
        if not different_route or not steady[r["task_id"]]:
            return False
        if run_tiers:
            # all the code one known-good run changed: the closest reference run over all the draws
            locs = run_loc.get(r["trajectory_id"])
            return bool(locs) and max(locs) >= ROUTE_LOCATION_MIN
        loc = r.get("location_score")
        return loc not in ("", None) and float(loc) >= ROUTE_LOCATION_MIN

    # Per-draw statistics, averaged over draws; "w_" keys are task-weighted
    per_draw = []
    for d_rows in draws.values():
        per_task, task_runs_d = defaultdict(int), defaultdict(set)
        for r in d_rows:
            per_task[r["task_id"]] += 1
            task_runs_d[r["task_id"]].add(r["trajectory_id"])
        stat = defaultdict(float)
        for r in d_rows:
            # one = this row's share of one run (1 / reference sets); w = its share of the task when weighted
            one = len(task_runs_d[r["task_id"]]) / per_task[r["task_id"]]
            w = 1 / per_task[r["task_id"]] if all_tasks is not None else one
            scored = r["quality_score"] not in ("", None)
            if not scored and not (run_tiers and run_q[r["trajectory_id"]]):
                # no reference (no other run of the task passes): it counts as a pass, and as a clean one, since
                # there is nothing to call it Lucky against, or as a fail; it has no score and no tier
                tier = ["passing", "clean", "unscored"] if r["passed"] == "True" else ["failing"]
                for k in tier:
                    stat[k] += one
                    stat["w_" + k] += w
                continue
            # with run_tiers, a draw without a reference still takes the tier of its run's mean score
            xt = tier_score(r)
            if r["passed"] == "True":
                low = xt < th["lucky_max"]
                tier = (["passing"] + (["ideal"] if xt >= th["ideal_min"] else [])
                        + (["different_route", "clean"] if low and route(r) else ["lucky"] if low else ["clean"]))
                if scored:
                    stat["w_quality"] += w * float(r["quality_score"])
                else:
                    stat["w_no_score"] += w
            else:
                band = ("unlucky_fail" if unlucky_fail and xt >= th["ideal_min"]
                        else "partial_fail" if xt >= th["partial_fail_min"] else None)
                tier = ["failing"] + ([band] if band else [])
            for k in tier:
                stat[k] += one
                stat["w_" + k] += w
        stat["w_failing"] += len(not_run)
        total = stat["w_passing"] + stat["w_failing"]
        with_score = stat["w_passing"] - stat["w_unscored"] - stat["w_no_score"]
        stat["quality"] = stat["w_quality"] / with_score if with_score else 0.0
        # share of all runs (tasks, when weighted) that pass and are not Lucky
        stat["clean_pass"] = _pct(stat["w_clean"], total)
        stat["pass_rate"] = _pct(stat["w_passing"], total)
        per_draw.append(stat)
    keys = {k for d in per_draw for k in d}
    avg = {k: mean(d.get(k, 0.0) for d in per_draw) for k in keys}
    seed_quality = [d["quality"] for d in per_draw]

    # Trajectory-level scores (mean over draws) for the interval and histogram
    runs = {r["trajectory_id"]: r for r in rows}
    traj: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r["passed"] == "True" and r["quality_score"] not in ("", None):
            traj[r["trajectory_id"]].append(float(r["quality_score"]))
    traj_means = [mean(v) for v in traj.values()]
    # histogram of passing runs: each run's rows (one per draw and reference set) share its count of 1
    rows_per_run = defaultdict(int)
    for r in rows:
        rows_per_run[r["trajectory_id"]] += 1
    hist = [0.0] * (100 // HIST_BIN)
    for r in rows:
        if r["passed"] == "True" and r["quality_score"] not in ("", None):
            # with run_tiers each run is placed by its mean, the score its tier comes from
            hist[min(int(tier_score(r) // HIST_BIN), len(hist) - 1)] += 1 / rows_per_run[r["trajectory_id"]]

    ann_pass = [annotations[t] for t, r in runs.items() if r["passed"] == "True" and t in annotations]
    counts = {k: round(avg.get(k, 0.0)) for k in ("passing", "failing", "ideal", "lucky", "partial_fail", "unlucky_fail")}
    if different_route:
        counts["different_route"] = round(avg.get("different_route", 0.0))
    counts["solid"] = counts["passing"] - counts["ideal"] - counts["lucky"] - counts.get("different_route", 0)
    counts["off_track"] = counts["failing"] - counts["partial_fail"] - counts["unlucky_fail"]
    # shares from the (weighted) draw averages; the counts above are rounded plain counts
    w = lambda k: avg.get("w_" + k, 0.0)  # noqa: E731
    shares = {k: round(_pct(w(k), w("passing")), 1) for k in ("ideal", "lucky")}
    if different_route:
        shares["different_route"] = round(_pct(w("different_route"), w("passing")), 1)
    shares["solid"] = round(_pct(w("passing") - w("ideal") - w("lucky") - w("different_route"), w("passing")), 1)
    for k in ("partial_fail", "unlucky_fail"):
        shares[k] = round(_pct(w(k), w("failing")), 1)
    shares["off_track"] = round(_pct(w("failing") - w("partial_fail") - w("unlucky_fail"), w("failing")), 1)

    # Interval of the clean pass rate: how much it would move if the model re-ran the same tasks.
    # Each run's clean share over draws; within-task variance over its runs, tasks weighted as above.
    clean_run: dict[str, list[float]] = defaultdict(list)
    task_of: dict[str, str] = {}
    for r in rows:
        has_tier = r["quality_score"] not in ("", None) or (run_tiers and run_q[r["trajectory_id"]])
        clean_run[r["trajectory_id"]].append(r["passed"] == "True" and (not has_tier or tier_score(r) >= th["lucky_max"]
                                                                       or route(r)))
        task_of[r["trajectory_id"]] = r["task_id"]
    by_task_clean: dict[str, list[float]] = defaultdict(list)
    for t, v in clean_run.items():
        by_task_clean[task_of[t]].append(mean(v))
    p_all = mean(x for v in by_task_clean.values() for x in v) if by_task_clean else 0.0
    if all_tasks is not None:
        var = sum((pvariance(v) * len(v) / (len(v) - 1) if len(v) > 1 else p_all * (1 - p_all)) / len(v)
                  for v in by_task_clean.values()) / n_tasks ** 2
    else:
        flat = [x for v in by_task_clean.values() for x in v]
        var = pvariance(flat) / len(flat) if flat else 0.0
    clean_ci = 100 * 1.96 * math.sqrt(var)

    # Unlucky fails by task: failing runs in the Ideal band in most reference draws
    unlucky_tasks: dict[str, int] = defaultdict(int)
    if unlucky_fail:
        in_band: dict[str, list[bool]] = defaultdict(list)
        for r in rows:
            if r["passed"] != "True" and r["quality_score"] not in ("", None):
                in_band[r["trajectory_id"]].append(tier_score(r) >= th["ideal_min"])
        for t, v in in_band.items():
            if sum(v) > len(v) / 2:
                unlucky_tasks[runs[t]["task_id"]] += 1
    # pass rate: per task when weighted (a task not run counts as failed), else over all runs
    task_runs: dict[str, list[bool]] = defaultdict(list)
    for r in runs.values():
        task_runs[r["task_id"]].append(r["passed"] == "True")
    if all_tasks is not None:
        pass_rate = 100 * sum(mean(v) for v in task_runs.values()) / n_tasks
    else:
        pass_rate = _pct(sum(sum(v) for v in task_runs.values()), len(runs))

    # Score parts (v1.1): one value per passing run, averaged over draws for the reference
    parts = None
    if rows and "reference_score" in rows[0]:
        ref_by_run: dict[str, list[float]] = defaultdict(list)
        loc_by_run: dict[str, str] = {}
        for r in rows:
            if r["passed"] == "True" and r["reference_score"] not in ("", None):
                ref_by_run[r["trajectory_id"]].append(float(r["reference_score"]))
                loc_by_run[r["trajectory_id"]] = r["location_score"]
        located = [float(v) for v in loc_by_run.values() if v not in ("", None)]
        parts = {
            "reference": round(mean(mean(v) for v in ref_by_run.values()), 1) if ref_by_run else None,
            "location": round(mean(located), 1) if located else None,
            "no_edit": len(loc_by_run) - len(located),
        }
    return {
        "id": entry_id,
        "model": meta.get("name", entry_id),
        "org": meta.get("org", ""),
        "agent": meta.get("agent", ""),
        "source": meta.get("source", "submission"),
        "date": meta.get("date", ""),
        "trajectories_url": meta.get("trajectories_url", ""),
        "trajectories": len(runs),
        "tasks": len(present),
        "tasks_not_run": not_run,
        "task_weighted": all_tasks is not None,
        "pass_rate": round(pass_rate, 1),
        "quality": round(avg["quality"], 1),
        "ci95": round(1.96 * stdev(traj_means) / math.sqrt(len(traj_means)), 1) if len(traj_means) > 1 else 0.0,
        "draw_sd": round(stdev(seed_quality), 1) if len(seed_quality) > 1 else 0.0,
        "draws": len(seed_quality),
        "ideal": shares["ideal"],
        "lucky": shares["lucky"],
        **({"different_route": shares["different_route"]} if different_route else {}),
        "clean_pass": round(avg["clean_pass"], 1),
        "clean_ci95": round(clean_ci, 1),
        "unlucky_fail": shares["unlucky_fail"] if unlucky_fail else None,
        "unlucky_tasks": [[k, v] for k, v in sorted(unlucky_tasks.items(), key=lambda kv: (-kv[1], kv[0]))],
        "fallback_runs": len({r["trajectory_id"] for r in rows if r.get("fallback") == "True"}),
        "waste": {k: round(mean(float(a[c]) for a in ann_pass), 1) for k, c in WASTE_COLUMNS.items()} if ann_pass else None,
        "counts": counts,
        "shares": shares,
        "hist": [round(h, 2) for h in hist],
        "parts": parts,
    }


def load_versions() -> dict:
    return json.loads(VERSIONS.read_text(encoding="utf-8"))


def collect_entries(version: dict | None = None, submissions_dir: Path = SUBMISSIONS) -> list[dict]:
    """Baseline and submitted entries of one version (default: the current one), in leaderboard order
    (by the version's default_sort: clean pass rate, or quality)."""
    if version is None:
        versions = load_versions()
        version = next(v for v in versions["versions"] if v["id"] == versions["current"])
    if version.get("board") == "v2":
        raise SystemExit("version 2's entries come from v2/build_v2.py (collect_entries there)")
    annotations = {r["trajectory_id"]: r for r in protocol.load_annotations()}
    models = json.loads(MODELS.read_text(encoding="utf-8"))
    th = version["thresholds"]
    uf = bool(version.get("unlucky_fail"))

    scores = HERE / version["scores"]
    if not scores.exists():
        raise SystemExit(f"{scores.relative_to(ROOT)} not found. Run: python leaderboard/score.py --version {version['id']}")
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in _read_csv(scores):
        by_model[r["model"]].append(r)
    # every task counts equally (from version 1.1); v1 pools all runs
    all_tasks = sorted({r["task_id"] for r in annotations.values()}) if version.get("task_weighted") else None
    entries = [build_entry(m, rows, {**models.get(m, {}), "source": "baseline"}, annotations, th, uf, all_tasks)
               for m, rows in by_model.items()]

    for sub in sorted(p for p in submissions_dir.glob("*") if (p / "scores.csv").exists()):
        meta = json.loads((sub / "metadata.json").read_text(encoding="utf-8"))
        # scored under the version it was submitted for (scores.csv), or under a later one (scores-<id>.csv,
        # written by rescore_submissions.py from the submission's archive)
        if meta.get("leaderboard_version", "v1") == version["id"]:
            sub_scores = sub / "scores.csv"
        elif (sub / f"scores-{version['id']}.csv").exists():
            sub_scores = sub / f"scores-{version['id']}.csv"
        else:
            continue
        entries.append(build_entry(f"sub-{sub.name}", _read_csv(sub_scores), {**meta, "source": "submission"},
                                   annotations, th, uf, all_tasks))

    qs_rank = _rank({e["id"]: e["quality"] for e in entries})
    pr_rank = _rank({e["id"]: e["pass_rate"] for e in entries})
    cp_rank = _rank({e["id"]: e["clean_pass"] for e in entries})
    primary = version.get("default_sort", "quality")
    for e in entries:
        e["solid"] = round(100 - e["ideal"] - e["lucky"], 1)
        e["quality_rank"] = qs_rank[e["id"]]
        e["pass_rank"] = pr_rank[e["id"]]
        e["clean_pass_rank"] = cp_rank[e["id"]]
        e["rank"] = cp_rank[e["id"]] if primary == "clean_pass" else qs_rank[e["id"]]
    entries.sort(key=lambda e: e["rank"])
    return entries


def reference_info() -> dict:
    """The fixed task set and the models whose runs make up a submission's reference PTAs."""
    annotations = protocol.load_annotations()
    by_id = {r["trajectory_id"]: r for r in annotations}
    models = json.loads(MODELS.read_text(encoding="utf-8"))
    refs = json.loads((HERE / "references" / f"{protocol.VERSION}.json").read_text(encoding="utf-8"))

    tasks = sorted({r["task_id"] for r in annotations})

    donors = {d for draw in refs["draws"].values() for task_refs in draw.values()
              for _, ids in protocol.submission_references(task_refs) for d in ids}
    runs_by_model: dict[str, int] = defaultdict(int)
    for d in donors:
        runs_by_model[by_id[d]["model"]] += 1
    pool = [{
        "name": models.get(m, {}).get("name", m),
        "org": models.get(m, {}).get("org", ""),
        "agent": models.get(m, {}).get("agent", ""),
        "runs": n,
    } for m, n in sorted(runs_by_model.items(), key=lambda kv: (-kv[1], kv[0]))]
    names = {m: models.get(m, {}).get("name", m) for m in models}
    summary_path = HERE / "references" / f"{protocol.VERSION}_summary.json"
    per_task = []
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))["tasks"]
        per_task = [{
            "task": t,
            "runs": v["reference_runs"],
            "per_graph": v["donors_per_draw"],
            "states": v["states_median"],
            "models": [[names.get(m, m), n] for m, n in v["runs_by_model"].items()],
        } for t, v in sorted(summary.items())]
    return {
        "version": protocol.VERSION,
        "tasks": len(tasks),
        "per_task": per_task,
        "references_url": f"{REPO_URL}/blob/main/leaderboard/references/{protocol.VERSION}.json",
        "tasks_url": f"{REPO_URL}/blob/main/agentlens-bench/annotations/tasks.csv",
        "donor_runs": len(donors),
        "k": protocol.K,
        "pool": pool,
    }


def page_name(version_id: str, current: bool) -> str:
    return "leaderboard.html" if current else f"leaderboard-{version_id}.html"


def nav_items(v: dict, current_id: str) -> list[dict]:
    """A version's entries in the versions side panel."""
    current = v["id"] == current_id
    if v.get("board") == "v2":
        from v2 import build_v2
        return build_v2.v2_nav(page_name(v["id"], current), current, v["id"])
    return [{"id": v["id"], "label": v["label"], "current": current, "url": page_name(v["id"], current)}]


def main() -> None:
    versions = load_versions()
    ordered = versions["versions"]   # newest first
    current_id = versions["current"]
    nav = [item for v in ordered for item in nav_items(v, current_id)]
    common = {
        "benchmark": "AgentLens-Bench (47 SWE-bench Verified tasks)",
        "nav": nav,
        "protocol": {"version": protocol.VERSION, "k": protocol.K, "seeds": list(protocol.SEEDS),
                     "references_url": f"{REPO_URL}/blob/main/leaderboard/references/{protocol.VERSION}.json"},
        "repo_url": REPO_URL,
        "hist_bin": HIST_BIN,
        "reference": reference_info(),
    }

    template = TEMPLATE.read_text(encoding="utf-8")
    pattern = re.compile(r'(<script id="leaderboard-data" type="application/json">)(.*?)(</script>)', re.S)
    if not pattern.search(template):
        raise SystemExit(f"Data block not found in {TEMPLATE}")
    title = re.compile(r"<title>.*?</title>", re.S)

    written = []
    for i, v in enumerate(ordered):
        current = v["id"] == current_id
        if v.get("board") == "v2":
            from v2 import build_v2
            written += build_v2.build_pages(
                OUT, nav, page_name(v["id"], current), version=v["id"], scoring_page=current, current=current,
                current_url=page_name(current_id, True),
                changes_since=[] if current else [{"label": n["label"], "changes": n["changes"]} for n in ordered[:i]])
            continue
        data = {
            **common,
            "view": {"id": v["id"], "label": v["label"], "current": current,
                     "current_url": page_name(current_id, True)},
            "thresholds": v["thresholds"],
            "method": v["method"],
            "score_label": v.get("score_label", "Quality"),
            "quality_note": v.get("quality_note", ""),
            "default_sort": v.get("default_sort", "quality"),
            "lede": v.get("lede", ""),
            "unlucky_fail": bool(v.get("unlucky_fail")),
            "entries": collect_entries(v),
            # what each newer version changed, newest first (shown on earlier versions' pages)
            "changes_since": [] if current else [{"label": n["label"], "changes": n["changes"]} for n in ordered[:i]],
        }
        payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
        page = pattern.sub(lambda m: m.group(1) + payload + m.group(3), template, count=1)
        page = title.sub(f"<title>AgentLens Leaderboard{'' if current else ' · ' + v['label']}</title>", page, count=1)
        out = OUT / page_name(v["id"], current)
        out.write_text(page, encoding="utf-8")
        written.append(f"{out.relative_to(OUT)} ({v['id']}, {len(data['entries'])} entries)")

    # The explainer page shows the current version's tier cutoffs and reference models (version 2 writes its own)
    cur = next(v for v in ordered if v["id"] == current_id)
    if cur.get("board") != "v2":
        info = {"label": cur["label"], "thresholds": cur["thresholds"], "models": [m["name"] for m in common["reference"]["pool"]]}
        block = re.compile(r'(<script id="scoring-data" type="application/json">)(.*?)(</script>)', re.S)
        text = SCORING_TEMPLATE.read_text(encoding="utf-8")
        if not block.search(text):
            raise SystemExit(f"Data block not found in {SCORING_TEMPLATE}")
        payload = json.dumps(info, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
        SCORING_PAGE.write_text(block.sub(lambda m: m.group(1) + payload + m.group(3), text, count=1), encoding="utf-8")
        written.append(f"{SCORING_PAGE.relative_to(OUT)} ({cur['id']})")
    print("Wrote " + ", ".join(written))


if __name__ == "__main__":
    main()
