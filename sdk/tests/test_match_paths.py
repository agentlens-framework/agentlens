"""Path enumeration over merged reference graphs (match._enumerate_paths)."""

from __future__ import annotations

import time

from swe_trace_sdk import match
from swe_trace_sdk.models import State, Trace, Transition


def _graph(edges: list[tuple[str, str]], terminals: list[str]) -> Trace:
    names = sorted({a for a, _ in edges} | {b for _, b in edges})
    tr = Trace(initial_state="s0", metadata={"real_terminal_ids": terminals})
    for i, n in enumerate(names):
        tr.states[n] = State(state_id=n, step=i, observation="", resulting_state=n)
    tr.transitions = [Transition(f"t{i:05d}", a, b, "tool", {}, i) for i, (a, b) in enumerate(edges)]
    return tr


def test_branches_that_cannot_reach_a_terminal_are_not_explored():
    # s0 -> end is the only path to a real terminal; s0 also leads into a 30-level ladder of diamonds
    # (2^30 paths) that reaches no terminal. Exploring it would never finish.
    edges = [("s0", "a00"), ("s0", "end")]
    for i in range(30):
        edges += [(f"a{i:02d}", f"l{i:02d}"), (f"a{i:02d}", f"r{i:02d}"),
                  (f"l{i:02d}", f"a{i + 1:02d}"), (f"r{i:02d}", f"a{i + 1:02d}")]
    tr = _graph(edges, ["end"])
    start = time.time()
    paths = match._enumerate_paths(tr, max_paths=200)
    assert time.time() - start < 5
    assert [[s.state_id for s in p] for p in paths] == [["s0", "end"]]


def test_paths_and_order_are_kept():
    edges = [("s0", "a"), ("s0", "b"), ("a", "end1"), ("a", "c"), ("c", "end2"), ("b", "end2"), ("b", "dead")]
    tr = _graph(edges, ["end1", "end2"])
    got = [[s.state_id for s in p] for p in match._enumerate_paths(tr, max_paths=200)]
    assert got == [["s0", "a", "end1"], ["s0", "a", "c", "end2"], ["s0", "b", "end2"]]
    assert [[s.state_id for s in p] for p in match._enumerate_paths(tr, max_paths=2)] == got[:2]


def test_a_terminal_in_the_middle_of_a_path_is_kept_and_passed_through():
    tr = _graph([("s0", "mid"), ("mid", "end")], ["mid", "end"])
    got = [[s.state_id for s in p] for p in match._enumerate_paths(tr, max_paths=200)]
    assert got == [["s0", "mid"], ["s0", "mid", "end"]]
