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
    entries = [build.build_entry(k, g, meta_of(k), annotations, th, True, tasks, different_route=True)
               for k, g in groups.items()]
    ranks = {name: build._rank({e["id"]: e[field] for e in entries})
             for name, field in (("quality", "quality"), ("pass", "pass_rate"), ("clean", "clean_pass"))}
    for e in entries:
        e["solid"] = e["shares"]["solid"]
        e["quality_rank"], e["pass_rank"] = ranks["quality"][e["id"]], ranks["pass"][e["id"]]
        e["clean_pass_rank"] = e["rank"] = ranks["clean"][e["id"]]
    return sorted(entries, key=lambda e: e["rank"])


def task_shares(rows: list[dict], th: dict) -> dict[str, dict[str, float]]:
    """Per task: the share of one agent's runs that pass ("pass") and that pass without being Lucky ("clean"),
    averaged over draws, with the leaderboard's rules: a pass with no reference is clean, and so is a Different route
    (build.ROUTE_LOCATION_MIN, build.ROUTE_STEADY_MIN)."""
    runs = {r["run"]: (r["task"], r["passed"] == "True") for r in rows}
    task_passes = defaultdict(list)
    for task, ok in runs.values():
        task_passes[task].append(ok)
    steady = {t: mean(v) >= build.ROUTE_STEADY_MIN for t, v in task_passes.items()}
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        ok = r["passed"] == "True"
        q, loc = r["quality_score"], r["location_score"]
        route = steady[r["task"]] and loc not in ("", None) and float(loc) >= build.ROUTE_LOCATION_MIN
        clean = ok and (q == "" or float(q) >= th["lucky_max"] or route)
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
#tiers-how h3 { font-size: 1.05rem; margin: 28px 0 0; }
#tiers-how p { margin: 10px 0 0; }
#tiers-how .sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: -1px; }
#tiers-how .sw.uf { background: var(--unlucky); }
#tiers-how .sw.pf { background: var(--faint); }
#tiers-how .sw.ot { background: var(--rule); }
.tiers-table td { white-space: normal; line-height: 1.5; }
.tiers-table td:nth-child(-n+2) { white-space: nowrap; }
.tiers-table td:nth-child(3) { width: 36%; }
table.pool td small { color: var(--faint); }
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


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def tiers_section(ev: dict, th: dict) -> str:
    """The "How tiers are set" section, from tier_evidence.py's results. The statements it makes are checked against
    the numbers, so a change in the evidence that contradicts one stops the build."""
    t, c = ev["tiers"], ev["cutoffs"]
    lo, hi = c["youden_lucky_max"][1], c["youden_lucky_max"][2]
    jb, wp = ev["auroc"]["judged_bad"], ev["auroc"]["wrong_patch"]
    ratio = t["Lucky"]["wrong"][0] / t["Solid"]["wrong"][0]
    lw = t["Lucky"]["wrong_vs_solid"]
    checks = {
        "share-matched Lucky cutoff inside the blind-review interval": lo <= th["lucky_max"] <= hi,
        "the score tells a judged-bad process apart": jb[1] > 0.5,
        "the score does not reliably tell wrong patches apart": wp[1] <= 0.5 or wp[0] < 0.65,
        "Lucky patches are wrong more often than Solid ones": t["Lucky"]["wrong_vs_solid"][1] > 0,
        "Lucky has the lowest average judge rating": min(t, key=lambda k: t[k]["rating"][0]) == "Lucky",
        "Different route differs from Solid in neither wrong patches nor rating":
            all(t["Different route"][f"{k}_vs_solid"][1] <= 0 <= t["Different route"][f"{k}_vs_solid"][2]
                for k in ("wrong", "rating")),
        "Ideal is not more often correct than Solid": t["Ideal"]["wrong_vs_solid"][1] <= 0,
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise SystemExit("the tier evidence no longer supports: " + "; ".join(failed))
    steady = round(100 * build.ROUTE_STEADY_MIN)
    L, I, P = th["lucky_max"], th["ideal_min"], th["partial_fail_min"]
    rules = [
        ("Ideal", "i", "Pass", f"{I} or more", "Solved much like the known-good runs solve the task."),
        ("Solid", "s", "Pass", f"{L} to {I}", "A sound way of solving the task."),
        ("Different route", "r", "Pass", f"below {L}, changed all the code that a known-good run changed, and the agent "
         f"passes the task in at least {steady}% of its runs", "A reproducible fix in the right place, reached by a route "
         "the known-good runs did not take. It counts as a clean pass."),
        ("Lucky", "l", "Pass", f"below {L}, otherwise", "A pass the process does not support: the run got there in a weak "
         "way, and the patch is more often wrong. It does not count as a clean pass."),
        ("Unlucky fail", "uf", "Fail", f"{I} or more", "Went about the fix well, but the final change was wrong."),
        ("Partial-fail", "pf", "Fail", f"{P} to {I}", "Partly on track."),
        ("Off-track", "ot", "Fail", f"below {P}", "Far from how known-good runs solve the task. A task with no runs counts "
         "here."),
    ]
    rule_rows = "".join(f'<tr><td><span class="sw {cls}"></span> {name}</td><td>{res}</td><td>{rule}</td><td>{mean_}</td></tr>'
                        for name, cls, res, rule, mean_ in rules)
    ev_rows = "".join(
        f'<tr><td>{k}</td><td class="num">{pct(v["share_of_v1_passes"])}</td>'
        f'<td class="num">{v["rating"][0]:.2f} <small>({v["rating"][1]:.1f}–{v["rating"][2]:.1f})</small></td>'
        f'<td class="num">{pct(v["wrong"][0])} <small>({pct(v["wrong"][1])}–{pct(v["wrong"][2])})</small></td></tr>'
        for k, v in t.items())
    sh = c["v13_shares"]
    return f"""<section class="narrow" id="tiers-how">
    <h2>How tiers are set</h2>
    <p>Every run gets a tier from whether it passed the task's tests and from its quality score.</p>
    <div class="task-wrap">
      <table class="pool tiers-table"><thead><tr><th scope="col">Tier</th><th scope="col">Tests</th>
      <th scope="col">Quality score</th><th scope="col">What it means</th></tr></thead><tbody>{rule_rows}</tbody></table>
    </div>
    <h3>The cutoffs</h3>
    <p>The cutoffs are share-matched: they give the version 1 runs ({c["models"]} older models, OpenHands) the tier shares
    they have on version 1.3, so a tier keeps its meaning from one version to the next. {pct(sh["lucky"])} of those
    passes score below {L}, {pct(sh["ideal"])} score {I} or more, and {pct(sh["partial_fail"])} of their failures score
    {P} or more.</p>
    <p>A blind review checks the Lucky cutoff. Two Claude judges, who saw neither the model nor the score, rated how
    purposeful and efficient the process was in {c["judged_runs"]} passing version 1 runs. The cutoff that best separates
    the {c["judged_bad_runs"]} runs they judged bad from the rest lies between {lo} and {hi} (95% interval), and {L} is
    within it.</p>
    <h3>What the tiers mean in practice</h3>
    <p>Measured on the version 1 runs, which have evidence that does not depend on the score: the judges' rating
    (1–5), and whether the patch is wrong. A patch is wrong when it fails a test of the issue's behaviour that the
    official fix passes, under either of two sets of tests written from the issue and the official fix by two model
    families ({ev["tested_patches"]} passing patches on {ev["tested_tasks"]} tasks). Ranges are 95% intervals.</p>
    <div class="task-wrap">
      <table class="pool"><thead><tr><th scope="col">Tier</th><th scope="col" class="num">Share of passes</th>
      <th scope="col" class="num">Judge rating</th><th scope="col" class="num">Wrong patches</th></tr></thead>
      <tbody>{ev_rows}</tbody></table>
    </div>
    <p><strong>The quality score measures the process, not correctness.</strong> It separates the runs the judges rated
    bad from the rest well (AUROC {jb[0]:.2f}), but wrong patches from correct ones only weakly (AUROC {wp[0]:.2f},
    interval {wp[1]:.2f}–{wp[2]:.2f}). So Ideal does not mean more often correct: Ideal and Solid patches are wrong at
    similar rates. Lucky passes have the lowest average rating, and their patches are wrong about {ratio:.0f} times as
    often as Solid ones ({100 * lw[0]:.0f} points more, interval {100 * lw[1]:.0f}–{100 * lw[2]:.0f}), which is why they
    do not count as clean passes. Different route passes do not differ from Solid ones in either rating or wrong
    patches, so they count as clean passes.</p>
  </section>"""


def swap(page: str, old: str, new: str) -> str:
    if page.count(old) != 1:
        raise SystemExit(f"template changed: expected one {old[:60]!r}")
    return page.replace(old, new)


def customize(page: str, tiers_html: str) -> str:
    """The leaderboard template with filters above the table, and the harness comparison in place of the reference
    pool (on this benchmark the references come from every model and both harnesses)."""
    page = swap(page, "</style>", CSS + "</style>")
    page = swap(page, '  <section class="narrow" id="reference">', tiers_html + '\n\n  <section class="narrow" id="reference">')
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
    ap.add_argument("--evidence", type=Path, default=HERE.parent / "results" / "v2_tier_evidence.json",
                    help="tier evidence written by tier_evidence.py")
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
    evidence = json.loads(args.evidence.read_text(encoding="utf-8"))
    template = customize(build.PAGE.read_text(encoding="utf-8"), tiers_section(evidence, th))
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
            "thresholds": th, "method": METHOD,
            "different_route": {"steady_pct": round(100 * build.ROUTE_STEADY_MIN), "location_min": build.ROUTE_LOCATION_MIN}, "score_label": "Quality", "quality_note": QUALITY_NOTE,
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
