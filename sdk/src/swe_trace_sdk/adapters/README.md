# Trajectory adapters

Each harness writes its own log format. An adapter reads one format and returns a `Trace`.
Everything after that (intent labels, merging, matching, scoring) is shared and never needs to
know which harness ran.

## Files

| File | Holds |
|------|-------|
| `base.py` | The `TrajectoryAdapter` contract, `Document` (lazy file reading for detection) and the registry. `BUILTIN_MODULES` lists the built-in readers in detection order. |
| `builder.py` | `build_trace(entries, metadata, state_metadata)`: canonical log entries to a `Trace`. The Copilot reader uses it, and new readers should too. The older chat-log, OpenHands and ATIF readers build their traces themselves from the same `canonical` helpers. |
| `canonical.py` | The helpers that derive a state from a canonical entry: resulting state, observation, files touched, content hash, edit location. |
| `conventions.py` | SWE-bench container conventions shared by readers: the `/testbed` checkout, the `/workspace/<repo>` link and the conda setup prefix. |
| `patches.py` | Parses `*** Begin Patch` (V4A) and unified-diff patches into per-file operations and hunks. |
| `saved.py` | `trace`: traces saved with `Trace.save`. |
| `atif.py` | `atif`: Harbor's Agent Trajectory Interchange Format. |
| `chatlog.py` | `chatlog`: VS Code Copilot Chat exports. |
| `openhands.py` | `openhands`: OpenHands V0 events, V1 histories and `output.jsonl` records. |
| `copilot.py` | `copilot`: GitHub Copilot CLI and Copilot SDK sessions (`events.jsonl` or the JSON stream). |
| `builtin.py` | Re-exports the built-in adapter classes for older imports. |

`swe_trace_sdk._generator_openhands` and `_generator_atif` are aliases of `openhands` and `atif`.
`swe_trace_sdk._generator` re-exports `TraceGenerator` and the `canonical` helpers. They keep older
imports working.

## Adding a reader for a new harness

1. **Get real logs first.** Note which file holds the tool calls, how a call and its result are
   paired, how edits are expressed and where the model name and token counts are.
2. **Write `<harness>.py` here.** Subclass `TrajectoryAdapter`, set `name`, `description` and
   `filenames`, and implement `sniff` and `load`.
   - `sniff` must reject every other built-in format. Detection takes the first adapter that
     accepts a file, so formats have to be disjoint.
   - `load` maps each tool call to the canonical tools and argument keys listed in the SDK README
     ("Writing an adapter"), then calls `build_trace`. Split a multi-file patch into one step per
     hunk with `patches.parse_patch`, so edits are located per function.
   - Rewrite paths with the helpers in `conventions.py` when the harness runs in SWE-bench
     containers, so its commands and paths compare with other harnesses'.
   - Put tool names that are not steps (planning, sub-agent orchestration) in a skip list and
     count them in `metadata["skipped_tools"]`.
3. **Register it.** Add `("<harness>", "<Class>")` to `BUILTIN_MODULES` in `base.py`. A package
   outside the SDK uses the `swe_trace_sdk.adapters` entry-point group instead.
4. **Add fixtures and tests.** Put small, trimmed, synthetic sessions under
   `sdk/tests/fixtures/<harness>/` with a README, and tests in `sdk/tests/test_adapters.py`:
   detection, each tool mapping, edits, failed calls, tokens and the model name.
5. **Document it.** Add a row to the "Trajectory formats" table in the SDK README.

To score the harness on the leaderboard, also add a harness module under `leaderboard/harnesses/`
(see `docs/EXTENDING.md`).
