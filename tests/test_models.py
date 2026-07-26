"""Tests for the schemas describing the input and output files.

The input models are deliberately forgiving and the output model deliberately
strict, since the subject allows the input files to change but fixes the output
down to its exact set of keys.
"""

import pytest
from pydantic import ValidationError

from src.models import FunctionCall, FunctionDefinition, JsonType, ParameterDefinition, PromptEntry


def test_definitions_ignore_keys_they_do_not_know() -> None:
    """The input files may gain fields; that must not stop a run."""
    definition = FunctionDefinition.model_validate(
        {"name": "fn_a", "parameters": {}, "required": ["a"], "examples": [1, 2]}
    )
    assert definition.name == "fn_a"


@pytest.mark.parametrize(
    "declared,expected",
    [
        ("string", JsonType.STRING),
        ("number", JsonType.NUMBER),
        ("integer", JsonType.INTEGER),
        ("boolean", JsonType.BOOLEAN),
        ("array", JsonType.ARRAY),
        ("object", JsonType.OBJECT),
        ("NUMBER", JsonType.NUMBER),
        ("widget", JsonType.STRING),
        (None, JsonType.STRING),
        (42, JsonType.STRING),
    ],
)
def test_parameter_types_are_normalised(declared: object, expected: JsonType) -> None:
    """Unknown types fall back to string, matching what the grader itself does.

    Args:
        declared: The raw ``type`` value read from the file.
        expected: The type it should normalise to.
    """
    assert ParameterDefinition.model_validate({"type": declared}).type is expected


def test_a_definition_without_a_name_is_rejected() -> None:
    """A nameless function could never be selected or reported."""
    with pytest.raises(ValidationError):
        FunctionDefinition.model_validate({"description": "no name here"})


def test_parameter_order_is_kept() -> None:
    """Arguments are generated in declaration order, so the order must survive."""
    definition = FunctionDefinition.model_validate(
        {"name": "fn_a", "parameters": {"z": {"type": "string"}, "a": {"type": "string"}}}
    )
    assert list(definition.parameters) == ["z", "a"]


def test_a_prompt_entry_needs_its_text() -> None:
    """An entry with no prompt has nothing to answer and nothing to echo back."""
    assert PromptEntry.model_validate({"prompt": "hello", "id": 3}).prompt == "hello"
    with pytest.raises(ValidationError):
        PromptEntry.model_validate({"question": "hello"})


def test_the_output_entry_refuses_extra_keys() -> None:
    """The subject allows exactly three keys, so a fourth must be impossible."""
    with pytest.raises(ValidationError):
        FunctionCall(prompt="p", name="fn_a", parameters={}, confidence=0.9)  # type: ignore[call-arg]


def test_the_output_entry_dumps_exactly_three_keys() -> None:
    """What is written to the file is whatever this model dumps."""
    dumped = FunctionCall(prompt="p", name="fn_a", parameters={"a": 1.0}).model_dump()
    assert set(dumped) == {"prompt", "name", "parameters"}
