"""Tests for the two stages and for what ends up in the results file.

The pipeline is run end to end against a model made of noise. That checks
everything except whether the answers are any good: one entry per prompt, a
declared function name, arguments of the declared types, and a fallback that
holds even when the model is broken.
"""

from typing import Any, List, Tuple

from conftest import BiasedModel, BrokenModel, FakeModel

from src.decoder import ConstrainedDecoder
from src.models import FunctionDefinition, JsonType
from src.pipeline import Pipeline, _as_type

PROMPTS = ["What is the sum of 2 and 3?", "Greet shrek", "Is 16 even?"]


def build(
    token_bytes: Tuple[bytes, ...],
    definitions: List[FunctionDefinition],
    llm: Any = None,
    stop_ids: Tuple[int, ...] = (),
) -> Pipeline:
    """Assemble a pipeline over a fake vocabulary and a fake model.

    Args:
        token_bytes: The bytes of every token id.
        definitions: The functions that may be chosen.
        llm: The fake model to drive, or None for one made of noise.
        stop_ids: The ids the fake model ends a turn with.

    Returns:
        The pipeline to test.
    """
    model = llm if llm is not None else FakeModel(len(token_bytes))
    decoder = ConstrainedDecoder(llm=model, token_bytes=token_bytes, stop_ids=stop_ids)
    return Pipeline(decoder=decoder, definitions=tuple(definitions))


def test_one_call_per_prompt(token_bytes: Tuple[bytes, ...], definitions: List[FunctionDefinition]) -> None:
    """The results file holds exactly one entry per prompt, in order."""
    calls = build(token_bytes, definitions).run(PROMPTS)

    assert [call.prompt for call in calls] == PROMPTS


def test_the_chosen_function_is_always_declared(
    token_bytes: Tuple[bytes, ...],
    definitions: List[FunctionDefinition],
) -> None:
    """Noise cannot make the pipeline name a function that does not exist."""
    names = {definition.name for definition in definitions}
    calls = build(token_bytes, definitions).run(PROMPTS)

    assert all(call.name in names for call in calls)


def test_the_arguments_match_the_declared_types(
    token_bytes: Tuple[bytes, ...],
    definitions: List[FunctionDefinition],
) -> None:
    """Every parameter is present, with the exact Python type it declares."""
    by_name = {definition.name: definition for definition in definitions}
    expected = {JsonType.STRING: str, JsonType.NUMBER: float, JsonType.INTEGER: int, JsonType.BOOLEAN: bool}

    for call in build(token_bytes, definitions).run(PROMPTS):
        declared = by_name[call.name].parameters
        assert set(call.parameters) == set(declared)
        for name, parameter in declared.items():
            assert isinstance(call.parameters[name], expected[parameter.type])


def test_a_broken_model_still_produces_an_answer(
    token_bytes: Tuple[bytes, ...],
    definitions: List[FunctionDefinition],
) -> None:
    """A prompt that fails falls back instead of ending the run."""
    pipeline = build(token_bytes, definitions, BrokenModel(len(token_bytes)))
    calls = pipeline.run(PROMPTS)

    assert [call.prompt for call in calls] == PROMPTS
    assert all(call.name == definitions[0].name for call in calls)
    assert all(call.parameters == {"a": 0.0, "b": 0.0} for call in calls)


def test_a_name_that_begins_another_can_still_be_chosen(token_bytes: Tuple[bytes, ...]) -> None:
    """A short name is reachable even when a longer one starts with it.

    Both names begin with fn_add, so nothing else can be written before it. The
    model is rigged to want the id ending its turn, which it may only be given
    once a whole name stands, so the short name comes out.
    """
    declared = [
        {
            "name": "fn_add",
            "description": "Add two numbers together and return their sum.",
            "parameters": {"a": {"type": "number"}, "b": {"type": "number"}},
        },
        {
            "name": "fn_add_numbers_and_double",
            "description": "Add two numbers then double the result.",
            "parameters": {"a": {"type": "number"}, "b": {"type": "number"}},
        },
    ]
    definitions = [FunctionDefinition.model_validate(entry) for entry in declared]
    end_of_turn = len(token_bytes)
    llm = BiasedModel(end_of_turn + 1, favourite=end_of_turn)

    pipeline = build(token_bytes, definitions, llm, stop_ids=(end_of_turn,))
    assert pipeline.answer(PROMPTS[0]).name == "fn_add"


def test_values_are_given_the_type_their_parameter_declares() -> None:
    """A number written as 16 is written back as 16.0, and so on."""
    assert _as_type(16, JsonType.NUMBER) == 16.0
    assert isinstance(_as_type(16, JsonType.NUMBER), float)
    assert _as_type(16.0, JsonType.INTEGER) == 16
    assert _as_type("shrek", JsonType.STRING) == "shrek"
    assert _as_type(True, JsonType.BOOLEAN) is True
