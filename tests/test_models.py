"""Tests for the pydantic models.

Input models have to survive whatever the files hold; the output model has to
refuse anything that is not the shape the subject asks for.
"""

import pytest
from pydantic import ValidationError

from src.models import FunctionCall, FunctionDefinition, JsonType, ParameterDefinition, PromptEntry


def test_unknown_parameter_type_becomes_a_string() -> None:
    """A type this program cannot generate degrades instead of failing."""
    assert ParameterDefinition.model_validate({"type": "array"}).type is JsonType.STRING
    assert ParameterDefinition.model_validate({"type": 42}).type is JsonType.STRING
    assert ParameterDefinition.model_validate({}).type is JsonType.STRING


def test_known_parameter_types_are_kept() -> None:
    """Every supported type survives validation."""
    for name in ("string", "number", "integer", "boolean"):
        assert ParameterDefinition.model_validate({"type": name}).type.value == name


def test_extra_fields_of_the_input_are_ignored() -> None:
    """Fields the program does not use, such as returns, are dropped quietly."""
    definition = FunctionDefinition.model_validate(
        {"name": "fn_greet", "parameters": {"name": {"type": "string"}}, "returns": {"type": "string"}}
    )
    assert definition.name == "fn_greet"
    assert set(definition.parameters) == {"name"}


def test_a_function_needs_a_name() -> None:
    """A definition without a usable name is refused."""
    with pytest.raises(ValidationError):
        FunctionDefinition.model_validate({"name": ""})
    with pytest.raises(ValidationError):
        FunctionDefinition.model_validate({"parameters": {}})


def test_a_prompt_entry_needs_its_prompt() -> None:
    """An entry of the prompts file must hold a prompt."""
    assert PromptEntry.model_validate({"prompt": "Greet shrek", "id": 3}).prompt == "Greet shrek"
    with pytest.raises(ValidationError):
        PromptEntry.model_validate({"question": "Greet shrek"})


def test_the_output_holds_exactly_three_fields() -> None:
    """The written call is prompt, name and parameters, nothing else."""
    call = FunctionCall(prompt="Greet shrek", name="fn_greet", parameters={"name": "shrek"})
    assert call.model_dump() == {"prompt": "Greet shrek", "name": "fn_greet", "parameters": {"name": "shrek"}}
    with pytest.raises(ValidationError):
        FunctionCall(prompt="p", name="fn_greet", parameters={}, confidence=0.5)  # type: ignore[call-arg]
