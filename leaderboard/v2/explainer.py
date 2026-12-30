"""The step-by-step scoring page (website/scoring.html) for AgentLens-Bench version 2.

The page's figures and calculator stay; its text follows version 2: references from every model and both harnesses,
the blind-retry rule, how the reference runs are drawn, one tier per run from its mean score, the Different route
tier, and the evidence for the cutoffs (from build_v2.tiers_section).
"""

from __future__ import annotations

import json
import re

CSS = """
#cutoffs h3 { margin: 30px 0 0; }
#cutoffs p { margin: 12px 0 0; }
.twrap { overflow-x: auto; margin-top: 14px; }
table.pool { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
table.pool th { text-align: left; font-weight: 600; color: var(--muted); border-bottom: 1px solid var(--rule); padding: 6px 8px; }
table.pool td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--rule); vertical-align: middle; }
table.pool .nr { text-align: right; font-variant-numeric: tabular-nums; }
table.pool td small { color: var(--faint); display: block; }
"""

CYCLE_V1 = """  function cycle() {
    var spans = ringSub.querySelectorAll(".mdl");
    spans.forEach(function (s, i) { s.className = "mdl " + (i === subIdx ? "out" : "in-ref"); });
    $("sub-line").textContent = "Set " + (subIdx + 1) + " of " + models.length + ": " + models[subIdx] + " left out.";
    subIdx = (subIdx + 1) % models.length;
  }"""


def swap(page: str, old: str, new: str) -> str:
    if page.count(old) != 1:
        raise SystemExit(f"scoring page changed: expected one {old[:70]!r}")
    return page.replace(old, new)


def build(page: str, th: dict, models: list[str], evidence: str, steady_pct: int, scored_model: str,
          main_page: str = "leaderboard.html") -> str:
    L = th["lucky_max"]
    block = re.compile(r'(<script id="scoring-data" type="application/json">)(.*?)(</script>)', re.S)
    data = json.dumps({"label": "Version 2", "thresholds": th, "models": models}, ensure_ascii=False).replace("</", "<\\/")
    page, n = block.subn(lambda m: m.group(1) + data + m.group(3), page, count=1)
    if n != 1:
        raise SystemExit("scoring page: data block not found")
    page = swap(page, "</style>", CSS + "</style>")
    page = page.replace('href="leaderboard.html"', f'href="{main_page}"')
    page = swap(page, "For each task, five passing runs by <em>other</em> models (fewer on the few tasks with fewer "
                      "passing runs) are merged into one graph (a PTA).",
                "For each task, five passing runs by <em>other</em> models, from both harnesses (fewer on the few "
                "tasks with fewer passing runs), are merged into one graph (a PTA).")
    page = swap(page, "Repeating the same action on the same file three or more times in a row also lowers it.",
                "Repeating the same kind of action on the same target three or more times in a row, in separate "
                "calls, also lowers it: the same search, file view or script, or the same tool on the same file. "
                "Three different commands in a row are not a repeat, and neither are the pieces of one chained command.")
    page = swap(page, "For example, Claude Opus 4.6's references come from the other 7 models only. On two tasks that "
                      "only one other model solved, 7 runs of Opus 4.5 and Sonnet 4.5 have to use a fallback reference "
                      "that includes their own model's runs.",
                f"For example, {scored_model}'s references never include its own runs, in either harness. On the few "
                "tasks where fewer than two runs of other models pass, a fallback reference includes the model's own "
                "runs, and the model's details say how many runs this affects.")
    page = swap(page, "It is scored against each model's set in turn (one model left out each time; 7 sets on a few "
                      "tasks), and the scores are averaged.",
                "Its references come from every model on the table, drawn by the same rules.")
    page = swap(page, "Which five runs make up each reference is a random pick. Every run is scored under five fixed "
                      "picks, the same for everyone, and the scores are averaged.",
                "The five runs of a reference follow fixed rules: one run per model before any model gives a second, "
                "older models (those in version 1) and newer ones taking turns, and the two harnesses taking turns "
                "where both have passing runs from at least two models. Which model and which run come first is "
                "shuffled for each task. Every run is scored under five fixed shuffles, the same for everyone: its "
                "score is the average of the five, and its tier comes from that average.")
    page = swap(page, CYCLE_V1, '  function cycle() { $("sub-line").textContent = ""; }')
    page = swap(page, 'models.indexOf("Claude Opus 4.6")', f'models.indexOf({json.dumps(scored_model)})')
    page = swap(page, '<p class="sub">Each run gets a tier from its outcome and its quality.</p>',
                '<p class="sub">Each run gets one tier, from its outcome and its quality averaged over the five '
                'reference draws.</p>')
    old_cols = re.search(r'<div class="col"><h3 style="color: var\(--lucky\)">Lucky pass</h3>.*?</div>\s*'
                         r'<div class="col"><h3 style="color: var\(--unlucky\)">Unlucky fail</h3>.*?</div>', page, re.S)
    if not old_cols:
        raise SystemExit("scoring page: tier columns not found")
    page = page.replace(old_cols.group(0), (
        '<div class="col"><h3 style="color: var(--ideal)">Ideal pass</h3><p>A sound process: runs that score like '
        'this are judged sound, with at most minor waste, far more often than other runs.</p></div>\n'
        '        <div class="col"><h3 style="color: #3d8fb8">Different route</h3><p>Scores below ' + str(L) +
        ', but changed all the code a known-good run changed, on a task the agent passes in at least ' +
        str(steady_pct) + '% of its runs. It counts as a clean pass.</p></div>\n'
        '        <div class="col"><h3 style="color: var(--lucky)">Lucky pass</h3><p>Every other pass below ' + str(L) +
        ': the process does not support the pass, and such patches are far more often wrong.</p></div>\n'
        '        <div class="col"><h3 style="color: var(--unlucky)">Unlucky fail</h3><p>Went about the fix soundly, '
        'but the final change was wrong.</p></div>'))
    cap = re.search(r'<p class="caption">The cutoffs are set so that.*?</p>\s*</div>', page, re.S)
    if not cap:
        raise SystemExit("scoring page: tier caption not found")
    # this page uses .num for its step badges, so the tables' number cells take .nr
    page = page.replace(cap.group(0), "</div>\n    " + evidence.replace('class="num"', 'class="nr"'))
    page = swap(page, "A submitted agent runs every task 5 times; the models on the table have 1 to 6 runs per task. "
                      "Every task counts equally, however many runs it has.",
                "Every entry on the table has 5 runs of every task, and a submitted agent runs every task 5 times "
                "too. Every task counts equally.")
    page = swap(page, "Share of runs that pass and are not Lucky. The table is ranked by it.",
                "Share of runs that pass and are not Lucky (a Different route counts as clean). The table is ranked "
                "by it.")
    return page
