"""The stage logic's tool sets come from the tool registry (intent._build_tool_sets)."""

from swe_trace_sdk import intent


def test_edit_tools_are_the_registry_edit_tools():
    # a later module-level assignment to one of these names would silently change every stage classification
    names = ("_EXPLORATION_TOOLS", "_VERIFICATION_TOOLS", "_ORCHESTRATION_TOOLS", "_EDIT_TOOLS", "_READ_TOOLS",
             "_TERMINAL_TOOLS")
    for name, built in zip(names, intent._build_tool_sets()):
        assert set(getattr(intent, name)) == set(built), name


def test_every_registry_edit_tool_is_an_edit_step():
    assert {"delete_file", "apply_patch", "edit_file", "replace_string_in_file", "create_file"} <= set(intent._EDIT_TOOLS)
