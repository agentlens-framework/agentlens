"""Build preview pages of the AgentLens-Bench v2 leaderboard from the v2 scores (for review; nothing is published).

Two linked pages, made with the leaderboard's own template (website/leaderboard.html) and entry computation
(build.build_entry), into --out (by default <data>/site, outside the repository):

  leaderboard-v2.html      each model and harness on the 100 tasks; GPT-5.3-Codex on OpenHands combines its v1
                           runs (the 47 v1 tasks) with its v2 runs (the 53 new tasks)
  leaderboard-v2-47.html   every model on the 47 v1 tasks, the older models with their v1 OpenHands runs

Tier cutoffs keep the older models' version 1.3 tier shares on their own runs (evaluate_v2.anchored_cutoffs).

Both pages have filters by harness and by model era, and a section that ranks the harnesses on equal terms: each
model that ran in both harnesses, on the tasks it ran in both, with v2 runs only (harness_block).

Usage (standard library only):
    python leaderboard/v2/build_v2.py /path/to/agentlens-v2-data
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import build  # noqa: E402
import protocol  # noqa: E402

from v2 import evaluate_v2, pool, references  # noqa: E402

HARNESS_NAMES = {"openhands": "OpenHands", "copilot-cli": "GitHub Copilot CLI"}
HARNESS_SHORT = {"openhands": "OpenHands", "copilot-cli": "Copilot CLI"}
ERA_NAMES = {"newer": "Newer models", "older": "Older models (in v1)"}
BOOT = 2000  # task resamples for the intervals of the harness gaps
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
                "both harnesses: 75% from how closely it follows the steps they share, and 25% from how much of the "
                "closest known-good fix it contains. The outcome is not included.")
STEP_DRAWS = ("The five reference runs follow fixed rules: never from the model being scored, in either harness; one run "
              "from each model before any model gives a second; older models (those in version 1) and newer models taking "
              "turns; and within each, the two harnesses taking turns where both have passing runs from at least two "
              "models. Which model and which run come first is shuffled for each task. Every run is scored under five "
              "fixed shuffles, and the table averages them. A model's runs in both harnesses meet the same references.")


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


def task_shares(rows: list[dict], th: dict) -> dict[str, dict[str, float]]:
    """Per task: the share of its runs that pass ("pass") and that pass without being Lucky ("clean"), averaged over
    draws. A run with no reference that passes counts as a clean pass, as on the leaderboard."""
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        ok = r["passed"] == "True"
        clean = ok and (r["quality_score"] == "" or float(r["quality_score"]) >= th["lucky_max"])
        by[r["task"]][str(r["draw"]).split("/")[0]].append((ok, clean))
    return {t: {"pass": mean(mean(p for p, _ in v) for v in d.values()),
                "clean": mean(mean(c for _, c in v) for v in d.values())} for t, d in by.items()}


def interval(gaps: dict[str, dict[str, float]], rng: random.Random) -> list[float]:
    """95% interval of the model-averaged gap when the tasks are resampled (gaps: model -> task -> gap)."""
    tasks = sorted(set().union(*gaps.values()))
    stats = []
    for _ in range(BOOT):
        pick = [rng.choice(tasks) for _ in tasks]
        per_model = [mean(xs) for xs in ([g[t] for t in pick if t in g] for g in gaps.values()) if xs]
        stats.append(mean(per_model))
    stats.sort()
    return [round(stats[int(0.025 * BOOT)], 1), round(stats[int(0.975 * BOOT) - 1], 1)]


def harness_block(rows: list[dict], runs: dict, th: dict, tasks: list[str], meta_of, annotations: dict) -> dict:
    """The harnesses compared on equal terms: each model that ran in every harness, on the tasks it ran in all of
    them, with v2 runs only. Both harnesses' runs are scored against the same references, and every model counts
    equally. Harnesses are ranked by clean pass rate; each gap to the leader has a 95% interval over tasks."""
    names = list(HARNESS_NAMES)
    keep = set(tasks)
    v2 = [r for r in rows if r["source"] == "v2" and r["task"] in keep]
    cover = defaultdict(set)
    for r in v2:
        cover[(r["model"], r["harness"])].add(r["task"])
    models = sorted({m for m, _ in cover if all((m, h) in cover for h in names)})
    if not models:
        return {}
    ents, shares, common, steps = {}, {}, {}, defaultdict(list)
    for m in models:
        common[m] = set.intersection(*(cover[(m, h)] for h in names))
        mrows = [r for r in v2 if r["model"] == m and r["task"] in common[m]]
        for e in entries_for(mrows, th, sorted(common[m]), lambda r: r["harness"], lambda k, m=m: meta_of(f"{m}@{k}"),
                             annotations):
            ents[(m, e["id"])] = e
        for h in names:
            shares[(m, h)] = task_shares([r for r in mrows if r["harness"] == h], th)
        for rid, h in {r["run"]: r["harness"] for r in mrows}.items():
            steps[h].append(runs[rid]["steps"])
    metrics = ("clean_pass", "pass_rate", "quality", "lucky", "unlucky_fail")
    table = sorted(({"id": h, "name": HARNESS_NAMES[h], "short": HARNESS_SHORT[h], "runs": len(steps[h]),
                     "steps": round(median(steps[h])), **{k: round(mean(ents[(m, h)][k] for m in models), 1) for k in metrics}}
                    for h in names), key=lambda x: -x["clean_pass"])
    rng = random.Random(0)

    def gaps(a: str, b: str, key: str, among: list[str]) -> dict:
        return {m: {t: 100 * (shares[(m, a)][t][key] - shares[(m, b)][t][key]) for t in common[m]} for m in among}

    lead, runner = table[0]["id"], table[1]["id"]
    per_model = []
    for m in models:
        g = gaps(lead, runner, "clean", [m])
        ci = interval(g, rng)
        per_model.append({"model": meta_of(f"{m}@{lead}")["name"], "tasks": len(common[m]),
                          "cells": {h: {k: ents[(m, h)][k] for k in ("clean_pass", "pass_rate", "quality")} for h in names},
                          "gap": round(mean(g[m].values()), 1), "ci": ci,
                          "ahead": lead if ci[0] > 0 else runner if ci[1] < 0 else ""})
    for i, row in enumerate(table):
        row["rank"] = i + 1
        row["clearly_ahead"] = sum(p["ahead"] == row["id"] for p in per_model)
        if i:
            for key in ("clean", "pass"):
                g = gaps(lead, row["id"], key, models)
                row[f"{key}_gap"] = round(mean(mean(x.values()) for x in g.values()), 1)
                row[f"{key}_ci"] = interval(g, rng)
    return {"harnesses": table, "models": sorted(per_model, key=lambda p: -p["gap"]), "n_models": len(models),
            "tasks": sorted({len(c) for c in common.values()}), "boot": BOOT}


CSS = """
.filters { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px 26px; }
.fgroup { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
.flabel { color: var(--muted); font-size: var(--tiny); margin-right: 2px; }
.chip { font: inherit; font-size: var(--tiny); padding: 4px 12px; border-radius: 999px; border: 1px solid var(--rule);
        background: var(--bg); color: var(--ink); cursor: pointer; }
.chip:hover { background: var(--row-hover); }
.chip[aria-pressed="true"] { background: var(--primary-bg); border-color: var(--accent); color: var(--accent); font-weight: 600; }
.chip:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
#harnesses h3 { font-size: 1.05rem; margin: 28px 0 0; }
#harnesses p { margin: 10px 0 0; }
table.pool td.num, table.pool th.num { text-align: right; }
.gap-up { color: var(--up); font-weight: 600; }
.gap-down { color: var(--down); font-weight: 600; }
"""

FILTERS = '<div class="filters" id="filters"></div>\n    <div class="table-wrap">'

SECTION = """<section class="narrow" id="harnesses">
    <h2>Harnesses</h2>
    <p id="harness-note"></p>
    <div class="task-wrap">
      <table class="pool" id="harness-rank"><thead><tr></tr></thead><tbody></tbody></table>
    </div>
    <p id="harness-gap"></p>
    <h3>Each model in both harnesses</h3>
    <p id="harness-models-note"></p>
    <div class="task-wrap">
      <table class="pool" id="harness-models"><thead><tr></tr></thead><tbody></tbody></table>
    </div>
  </section>"""

HARNESS_JS = """  var HB = data.harnesses;
  if (HB && HB.harnesses) {
    var H = HB.harnesses, lead = H[0], runner = H[1];
    var num = function (x) { return '<td class="num">' + x + "</td>"; };
    var signed = function (x) { return (x > 0 ? "+" : x < 0 ? "−" : "") + f1(Math.abs(x)); };
    var span = function (ci) { return signed(ci[0]) + " to " + signed(ci[1]); };
    var taskText = HB.tasks.length === 1 ? HB.tasks[0] + " tasks" : HB.tasks[0] + " to " + HB.tasks[HB.tasks.length - 1] + " tasks";
    document.getElementById("harness-note").textContent = "The harnesses are compared on equal terms: the " + HB.n_models +
      " models that ran in both, each on the tasks it ran in both (" + taskText + "), with version 2 runs only. Runs from both " +
      "harnesses are scored against the same reference runs, and every model counts equally. Harnesses are ranked by clean pass rate.";
    document.querySelector("#harness-rank thead tr").innerHTML = ["#", "Harness", "Clean pass %", "Pass %", "Quality", "Lucky %",
      "Unlucky fail %", "Clearly ahead for", "Runs", "Median tool calls"].map(function (h, i) {
        return "<th scope=\\"col\\"" + (i > 1 ? ' class="num"' : "") + ">" + h + "</th>"; }).join("");
    document.querySelector("#harness-rank tbody").innerHTML = H.map(function (h) {
      return "<tr>" + num(h.rank) + "<td><strong>" + esc(h.name) + "</strong></td>" + num(f1(h.clean_pass)) + num(f1(h.pass_rate)) +
        num(f1(h.quality)) + num(f1(h.lucky)) + num(f1(h.unlucky_fail)) + num(h.clearly_ahead + " of " + HB.n_models + " models") +
        num(h.runs) + num(h.steps) + "</tr>";
    }).join("");
    document.getElementById("harness-gap").innerHTML = H.slice(1).map(function (h) {
      var clear = h.clean_ci[0] > 0;
      return "<strong>" + esc(lead.name) + "</strong> is ahead of <strong>" + esc(h.name) + "</strong> by " + f1(h.clean_gap) +
        " points of clean pass rate (95% interval " + span(h.clean_ci) + ") and " + f1(h.pass_gap) + " points of pass rate (" +
        span(h.pass_ci) + "). " + (clear ? "The clean-pass gap is larger than the variation from which tasks are in the benchmark."
        : "The interval includes zero, so the clean-pass gap is within the variation from which tasks are in the benchmark.");
    }).join(" ") + " Intervals come from resampling tasks " + HB.boot + " times.";
    document.getElementById("harness-models-note").textContent = "Clean pass rate and quality of each model in each harness, on " +
      "the tasks it ran in both. The gap is " + lead.short + " minus " + runner.short + " in clean pass rate, with its 95% interval " +
      "over tasks; a harness is clearly ahead for a model when the interval does not include zero.";
    document.querySelector("#harness-models thead tr").innerHTML = "<th scope=\\"col\\">Model</th><th scope=\\"col\\" class=\\"num\\">Tasks</th>" +
      H.map(function (h) { return '<th scope="col" class="num">Clean pass % · ' + esc(h.short) + "</th>"; }).join("") +
      '<th scope="col" class="num">Gap</th><th scope="col" class="num">95% interval</th>' +
      H.map(function (h) { return '<th scope="col" class="num">Quality · ' + esc(h.short) + "</th>"; }).join("") +
      '<th scope="col">Clearly ahead</th>';
    document.querySelector("#harness-models tbody").innerHTML = HB.models.map(function (m) {
      var cls = m.ahead === lead.id ? "gap-up" : m.ahead ? "gap-down" : "";
      return "<tr><td>" + esc(m.model) + "</td>" + num(m.tasks) +
        H.map(function (h) { return num(f1(m.cells[h.id].clean_pass)); }).join("") +
        '<td class="num ' + cls + '">' + signed(m.gap) + "</td>" + num(span(m.ci)) +
        H.map(function (h) { return num(f1(m.cells[h.id].quality)); }).join("") +
        "<td>" + (m.ahead ? esc(H.filter(function (h) { return h.id === m.ahead; })[0].name) : "Neither") + "</td></tr>";
    }).join("");
  } else {
    document.getElementById("harnesses").hidden = true;
  }
"""

FILTER_JS = """  // Filters: by harness and by model era; ranks are recomputed among the entries shown
  var filt = { harness: "", era: "" };
  var fbox = document.getElementById("filters");
  fbox.innerHTML = [["harness", "Harness"], ["era", "Models"]].filter(function (g) { return data.filters[g[0]].length > 1; }).map(function (g) {
    return '<div class="fgroup" role="group" aria-label="' + g[1] + '"><span class="flabel">' + g[1] + "</span>" +
      [["", "All"]].concat(data.filters[g[0]]).map(function (o) {
        return '<button type="button" class="chip" data-group="' + g[0] + '" data-value="' + esc(o[0]) + '" aria-pressed="' +
          (filt[g[0]] === o[0]) + '">' + esc(o[1]) + "</button>";
      }).join("") + "</div>";
  }).join("");
  fbox.addEventListener("click", function (ev) {
    var b = ev.target.closest("button.chip");
    if (!b) return;
    var g = b.getAttribute("data-group");
    filt[g] = b.getAttribute("data-value");
    fbox.querySelectorAll('button[data-group="' + g + '"]').forEach(function (x) { x.setAttribute("aria-pressed", String(x === b)); });
    render();
  });
  function shown(e) { return (!filt.harness || e.harness === filt.harness) && (!filt.era || e.era === filt.era); }

  function render() {"""


def swap(page: str, old: str, new: str) -> str:
    if page.count(old) != 1:
        raise SystemExit(f"template changed: expected one {old[:60]!r}")
    return page.replace(old, new)


def customize(page: str) -> str:
    """The leaderboard template with filters above the table, and the harness comparison in place of the reference
    pool (on this benchmark the references come from every model and both harnesses)."""
    page = swap(page, "</style>", CSS + "</style>")
    page = swap(page, '<div class="table-wrap">', FILTERS)
    page, n = re.subn(r'<section class="narrow" id="reference">.*?</section>', lambda m: SECTION, page, count=1, flags=re.S)
    page, k = re.subn(r'  var ref = data\.reference;\n.*?document\.getElementById\("task-refs"\)\.hidden = true;\n  \}\n',
                      lambda m: HARNESS_JS, page, count=1, flags=re.S)
    if (n, k) != (1, 1):
        raise SystemExit("template changed: reference section not found")
    page = swap(page, '["reference", "submit"]', '["harnesses", "submit"]')
    page = swap(page, "<li>The five reference runs are drawn at random. Every run is scored under five fixed draws, and the table "
                "averages them.</li>", f"<li>{STEP_DRAWS}</li>")
    page = swap(page, '<a id="refs-link" href="#">published</a>', '<span id="refs-link">recorded with the scores</span>')
    page = swap(page, "'<td class=\"rank\">' + e.rank + \"</td>\"", "'<td class=\"rank\">' + (e.shown_rank || e.rank) + \"</td>\"")
    page = swap(page, "  function render() {", FILTER_JS)
    page = swap(page, "    var rows = data.entries.map(function (e) { e.delta = e.pass_rank - e.quality_rank; return e; });",
                "    var rows = data.entries.filter(shown).map(function (e) { e.delta = e.pass_rank - e.quality_rank; return e; });\n"
                "    rows.forEach(function (e) { e.shown_rank = 1 + rows.filter(function (o) { return o.rank < e.rank; }).length; });")
    return page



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
    # the 100-task table has the model and harness pairs with v2 runs on every task: v1 runs come from the version 1
    # setup and do not stand in for missing v2 runs (pairs with partial coverage are in the harness comparison)
    full = {k for k, t in v2_cover.items() if t >= set(all_tasks)}
    main_rows = [r for r in rows if r["source"] == "v2" and (r["model"], r["harness"]) in full]
    partial = [f"{nm.get(m, {}).get('name', m)} on {HARNESS_NAMES[h]} has version 2 runs on {len(t)} of the "
               f"{len(all_tasks)} tasks, so it is in the harness comparison but not on this table."
               for (m, h), t in sorted(v2_cover.items()) if (m, h) not in full]

    def v1_vs_v2(tasks: set) -> str:
        """Pass rates of a model with both v1 and v2 runs on these tasks: the v1 setup against the v2 one."""
        out = []
        for m in sorted({r["model"] for r in runs.values() if r["source"] == "v1"}):
            for h in HARNESS_NAMES:
                a = [r["passed"] for r in runs.values() if r["model"] == m and r["source"] == "v1" and r["task"] in tasks]
                b = [r["passed"] for r in runs.values() if r["model"] == m and r["source"] == "v2" and r["harness"] == h
                     and r["task"] in tasks]
                if a and b:
                    out.append(f"{nm.get(m, {}).get('name', m)} passes {100 * mean(a):.0f}% of these tasks in its version 1 "
                               f"runs and {100 * mean(b):.0f}% in its version 2 {HARNESS_NAMES[h]} runs")
        return "; ".join(out)
    def mark(entries: list[dict], page_rows: list[dict], key) -> list[dict]:
        """Harness and era for the filters, and which runs an entry has when they are not all v2 runs."""
        sources = defaultdict(set)
        for r in page_rows:
            sources[key(r)].add(r["source"])
        for e in entries:
            model, harness = e["id"].split("@")
            e["harness"], e["era"] = harness.replace(" (v1)", ""), runs_era[model]
            got = sources.get(e["id"], set())
            if got == {"v1"}:
                e["agent"] += " · v1 runs"
            elif got == {"v1", "v2"}:
                e["agent"] += " · v1 and v2 runs"
        return entries

    runs_era = {r["model"]: r["era"] for r in runs.values()}
    pages = {
        "leaderboard-v2.html": {
            "label": "Version 2 · 100 tasks", "tasks": all_tasks,
            "rows": main_rows, "key": lambda r: f"{r['model']}@{r['harness']}",
            "lede": "Coding agents in two harnesses, OpenHands and GitHub Copilot CLI, on 100 tasks from <strong>SWE-bench "
                    "Verified</strong>, ranked by how often they solve them through a sound process." +
                    "".join(f" <small>{x}</small>" for x in partial),
        },
        "leaderboard-v2-47.html": {
            "label": "Version 2 · 47 v1 tasks, all models", "tasks": v1_tasks,
            "rows": rows, "key": lambda r: f"{r['model']}@{r['harness']}" + (" (v1)" if r["source"] == "v1" else ""),
            "lede": "Every model on the 47 tasks of version 1: the newer models in both harnesses, and the older models with "
                    "their version 1 OpenHands runs. <small>The version 1 runs come from the version 1 setup, so their "
                    "pass rates are not directly comparable with version 2 runs: " + v1_vs_v2(set(v1_tasks)) + ".</small>",
        },
    }
    for p in pages.values():
        page_rows = [r for r in p["rows"] if r["task"] in set(p["tasks"])]
        p["entries"] = mark(entries_for(page_rows, th, p["tasks"], p["key"], meta, annotations), page_rows, p["key"])
    nav = [{"id": f, "label": p["label"], "current": False, "url": f} for f, p in pages.items()]
    template = customize(build.PAGE.read_text(encoding="utf-8"))
    block = re.compile(r'(<script id="leaderboard-data" type="application/json">)(.*?)(</script>)', re.S)
    for fname, p in pages.items():
        page_nav = [{**n, "current": n["url"] == fname} for n in nav]
        payload = {
            "benchmark": f"AgentLens-Bench v2 ({len(p['tasks'])} SWE-bench Verified tasks)", "nav": page_nav,
            "protocol": {"version": "v2", "k": references.K, "seeds": list(references.SEEDS), "references_url": "#"},
            "repo_url": build.REPO_URL, "hist_bin": build.HIST_BIN,
            "harnesses": harness_block(rows, runs, th, p["tasks"], meta, annotations),
            "filters": {"harness": [[h, HARNESS_NAMES[h]] for h in HARNESS_NAMES if any(e["harness"] == h for e in p["entries"])],
                        "era": [[k, v] for k, v in ERA_NAMES.items() if any(e["era"] == k for e in p["entries"])]},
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
