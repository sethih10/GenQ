"""`litbench chat` -- the conversational front end.

The tools are tested directly here, not through the model. That is deliberate:
the tools are the part that must be correct, and a test that needs a live LLM
is a test that goes red when someone else's GPU is busy.

What is pinned: every tool returns JSON-serialisable data, a refusal comes back
as *data* rather than an exception, and nothing in the tool surface can spend
allocation.
"""

from __future__ import annotations

import json

import pytest

from litbench import chat as chat_module
from litbench.chat import TOOL_SCHEMAS, TOOLS, call_tool


def test_every_tool_has_a_schema_and_every_schema_has_a_tool():
    """A schema without an implementation makes the model call something that
    does not exist; an implementation without a schema is unreachable."""
    schema_names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    assert schema_names == set(TOOLS)


def test_every_schema_describes_what_the_tool_is_for():
    # The description is how the model decides. A blank one makes tool choice
    # a coin flip.
    for schema in TOOL_SCHEMAS:
        assert len(schema["function"]["description"]) > 40, schema["function"]["name"]


def test_a_bad_tool_name_returns_data_not_an_exception():
    """A model will invent a tool name eventually. The loop must survive it and
    let the model see what went wrong."""
    result = call_tool("summon_a_gpu", {})
    assert "error" in result
    assert "available" in result["error"]


def test_bad_arguments_return_data_not_an_exception():
    result = call_tool("assess_spec", {"wrong_kwarg": 1})
    assert "error" in result


def test_a_missing_spec_is_reported_not_raised():
    result = call_tool("assess_spec", {"spec_id": "no-such-paper"})
    assert "error" in result


def test_tool_results_are_json_serialisable():
    """They are sent back to the model as JSON. A dataclass or a Path in the
    payload breaks the turn."""
    for name in ("list_specs", "list_potentials"):
        json.dumps(call_tool(name, {}), default=None)


def test_no_tool_can_spend_allocation():
    """The model must not be able to submit. Confirmation happens in the
    terminal, outside its control (S8: ask before spending a real GPU
    allocation)."""
    forbidden = ("submit", "sbatch", "execute", "run_task", "compile")
    assert not [name for name in TOOLS if any(f in name for f in forbidden)]


def test_the_system_prompt_forbids_the_dangerous_claim():
    """The one claim litbench must never make: that a deviation IS model error.
    The extraction bound does not exist, so the split is `indeterminate`."""
    prompt = chat_module.SYSTEM_PROMPT
    assert "indeterminate" in prompt
    assert "model error" in prompt


def test_the_system_prompt_forbids_generalising_from_a_pilot():
    assert "one or two papers" in chat_module.SYSTEM_PROMPT


@pytest.mark.network
def test_resolve_structure_returns_a_refusal_as_data():
    """Si in spacegroup 227 is both diamond silicon and a 34-atom clathrate.
    The tool must hand the model a refusal it can report, not raise."""
    result = call_tool("resolve_structure", {"formula": "Si", "spacegroup": 227})
    assert result["resolved"] is False
    assert result["refused"] == "ambiguous"
    assert len(result["candidates"]) >= 2


@pytest.mark.network
def test_resolve_structure_resolves_when_given_a_discriminant():
    result = call_tool(
        "resolve_structure", {"formula": "Si", "spacegroup": 227, "lattice_a": 5.431}
    )
    assert result["resolved"] is True
    assert result["entry"] == "mp:mp-149"
