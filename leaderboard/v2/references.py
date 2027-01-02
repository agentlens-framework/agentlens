"""Which passing runs form each reference in AgentLens-Bench v2.

A run is scored against a reference built from K passing runs of the same task (the donors). Version 2 draws the
donors from every model and both harnesses, balanced so that no group of runs sets the style:

  never its own model   a model is never scored against its own runs, in either harness
  older and newer       where a task has passing runs of both older models (those with v1 runs) and newer models,
                        donors alternate between the two eras, starting with a randomly chosen one in each draw
  both harnesses        within an era, donors alternate between the harnesses when each harness has passing runs
                        of at least two of the era's models; otherwise the era's runs are drawn as one group, so a
                        single model cannot take a harness's turn in every reference
  one per model         each donor comes from the model with the fewest donors so far in this reference, and while
                        any model is still unused only eras and harnesses that offer one take turns, so a reference
                        spans as many models as the task allows; a model gives a second run only when every model
                        with passing runs has given one
  one shared order      for each task and draw, one shuffled order of models and of each model's runs, shared by
                        every scored model, so different models are scored against overlapping references
  five draws            every run is scored under the draws SEEDS and the scores are averaged
  fallback              with fewer than MIN_DONORS passing runs of other models, the reference also uses the scored
                        model's own runs, and the run is flagged

An era or harness without passing runs on a task is skipped, so a task that only newer models pass gets references
from the newer models on both harnesses.

Standard library only.
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict

K = 5
MIN_DONORS = 2
SEEDS = (42, 1, 2, 3, 4)
ERAS = ("older", "newer")
HARNESSES = ("openhands", "copilot-cli")


def _order(seed: int, task: str, runs: list[dict]) -> tuple[list[str], dict[str, list[dict]], list[str], list[str],
                                                            list[dict]]:
    """The draw's shared order: models shuffled, each model's runs shuffled (both from sorted lists), the order in
    which the eras and the harnesses take turns, and all runs shuffled together (for selection by run order)."""
    rng = random.Random(int(hashlib.sha256(f"{seed}|{task}".encode()).hexdigest(), 16))
    models = sorted({r["model"] for r in runs})
    rng.shuffle(models)
    by_model = defaultdict(list)
    for r in sorted(runs, key=lambda r: r["id"]):
        by_model[r["model"]].append(r)
    for m in sorted(by_model):
        rng.shuffle(by_model[m])
    eras, harnesses = list(ERAS), list(HARNESSES)
    rng.shuffle(eras)
    rng.shuffle(harnesses)
    run_order = sorted(runs, key=lambda r: r["id"])
    rng.shuffle(run_order)
    return models, by_model, eras, harnesses, run_order


def select(passing: list[dict], scored_model: str | None, seed: int, task: str, k: int = K,
           one_per_model: bool = True, exclude: frozenset = frozenset()) -> tuple[list[dict], bool]:
    """(donors, fallback) for a run of scored_model (None for a submission's own model) on task under one draw.

    passing: the task's passing runs. exclude: run ids that may not be donors (the scored run itself, which only
    matters in a fallback). With one_per_model, runs are taken model by model (unused models first); without it, in
    the draw's run order, as version 1 does. The selection is deterministic.
    """
    models, by_model, era_order, harness_order, run_order = _order(seed, task, passing)
    rank = {m: i for i, m in enumerate(models)}
    others = [r for r in passing if r["model"] != scored_model]
    fallback = len(others) < MIN_DONORS
    pool = {r["id"] for r in (passing if fallback else others)} - set(exclude)
    ordered = [r for m in models for r in by_model[m]] if one_per_model else run_order
    groups: dict[tuple, list[dict]] = defaultdict(list)     # (era, harness or "any") -> runs, in the draw's order
    for era in era_order:
        era_runs = [r for r in ordered if r["id"] in pool and r["era"] == era]
        split = all(len({r["model"] for r in era_runs if r["harness"] == h}) >= 2 for h in harness_order)
        for r in era_runs:
            groups[(era, r["harness"] if split else "any")].append(r)
    eras = [e for e in era_order if any(g[0] == e and runs for g, runs in groups.items())]
    turns = {e: [g for g in ([(e, h) for h in harness_order] + [(e, "any")]) if groups.get(g)] for e in eras}
    picked: list[dict] = []
    per_model: dict[str, int] = defaultdict(int)
    turn = {e: 0 for e in eras}
    i = 0

    def fresh(g) -> bool:
        return one_per_model and any(per_model[r["model"]] == 0 for r in groups[g])

    while len(picked) < k and any(groups.values()):
        # while some model is unused, only groups that still offer one take turns
        want_fresh = any(fresh(g) for g in groups if groups[g])
        usable = {e: [g for g in turns[e] if groups[g] and (fresh(g) or not want_fresh)] for e in eras}
        for _ in range(len(eras)):
            era = eras[i % len(eras)]
            i += 1
            if usable[era]:
                break
        live = usable[era]
        group = groups[live[turn[era] % len(live)]]
        turn[era] += 1
        # the model with the fewest donors so far; ties by the draw's order
        best = min(group, key=lambda r: (per_model[r["model"]], rank[r["model"]])) if one_per_model else group[0]
        group.remove(best)
        picked.append(best)
        per_model[best["model"]] += 1
    return picked, fallback


def table(runs: list[dict], seeds=SEEDS, k: int = K, one_per_model: bool = True, donors: list[dict] | None = None) -> dict:
    """Donor ids for every draw, task and scored model: {seed: {task: {model: {"donors": [...], "fallback": bool}}}}.
    Every model with runs on a task gets an entry; the donors are the passing runs among donors (default: runs)."""
    passing = defaultdict(list)
    models_on = defaultdict(set)
    for r in runs:
        models_on[r["task"]].add(r["model"])
    for r in (runs if donors is None else donors):
        if r["passed"]:
            passing[r["task"]].append(r)
    out = {}
    for seed in seeds:
        out[str(seed)] = {}
        for task in sorted(models_on):
            out[str(seed)][task] = {}
            for model in sorted(models_on[task]) + [None]:
                donors, fallback = select(passing[task], model, seed, task, k, one_per_model)
                out[str(seed)][task][model or "_submission"] = {"donors": [d["id"] for d in donors], "fallback": fallback}
    return out
