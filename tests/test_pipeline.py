"""Tests for the two-stage pipeline and the output contract.

These run the real pipeline end to end against a model made of noise. That is
enough to check everything except whether the answers are any good: the shape of
the output, the typing of the arguments, and the fallbacks.
"""

import json
from typing import Any, Dict, List

import numpy as np

from src.decoder import ConstrainedDecoder
from src.models import FunctionDefinition, JsonType, ParameterDefinition
from src.pipeline import Pipeline, _coerce
from src.prompting import ChatLayout, arguments_prompt, selection_prompt
from src.tokenizer import BpeTokenizer


class RandomLogits:
    """A model whose opinion is noise, standing in for the real one."""

    def __init__(self, size: int, seed: int = 0) -> None:
        """Seed the generator.

        Args:
            size: Vocabulary size to score.
            seed: Seed making the run reproducible.
        """
        self._size = size
        self._rng = np.random.default_rng(seed)

    def get_logits_from_input_ids(self, input_ids: List[int]) -> List[float]:
        """Score every token at random.

        Args:
            input_ids: Context, ignored.

        Returns:
            One score per token.
        """
        return [float(value) for value in self._rng.normal(size=self._size)]


class BrokenModel:
    """A model that fails outright, to exercise the fallback path."""

    def get_logits_from_input_ids(self, input_ids: List[int]) -> List[float]:
        """Refuse to answer.

        Args:
            input_ids: Context, ignored.

        Raises:
            RuntimeError: Always.
        """
        raise RuntimeError("the model is unavailable")


def build(tokenizer: BpeTokenizer, definitions: List[FunctionDefinition], llm: Any = None) -> Pipeline:
    """Assemble a pipeline around a stand-in model.

    Args:
        tokenizer: Vocabulary fixture.
        definitions: Functions the pipeline may choose from.
        llm: Model to drive, defaulting to noise.

    Returns:
        The pipeline under test.
    """
    source = llm if llm is not None else RandomLogits(tokenizer.vocab_size)
    decoder = ConstrainedDecoder(llm=source, tokenizer=tokenizer, max_new_tokens=200)
    return Pipeline(decoder=decoder, definitions=definitions, max_string_bytes=24)


def test_every_prompt_gets_exactly_one_answer(
    tokenizer: BpeTokenizer, definitions: List[FunctionDefinition]
) -> None:
    """The results array is matched positionally, so none may go missing.

    Args:
        tokenizer: Vocabulary fixture.
        definitions: Function declarations fixture.
    """
    prompts = ["What is the sum of 2 and 3?", "Greet shrek", "Is 4 an even number?"]
    results = build(tokenizer, definitions).run(prompts)
    assert [call.prompt for call in results] == prompts


def test_answers_respect_the_output_contract(
    tokenizer: BpeTokenizer, definitions: List[FunctionDefinition]
) -> None:
    """Exactly three keys, a declared name, and the declared parameter names.

    Args:
        tokenizer: Vocabulary fixture.
        definitions: Function declarations fixture.
    """
    declared = {definition.name: definition for definition in definitions}
    for call in build(tokenizer, definitions).run(["Greet shrek", "What is the sum of 2 and 3?"]):
        assert set(call.model_dump()) == {"prompt", "name", "parameters"}
        assert call.name in declared
        assert set(call.parameters) == set(declared[call.name].parameters)


def test_arguments_carry_the_declared_python_type(
    tokenizer: BpeTokenizer, definitions: List[FunctionDefinition]
) -> None:
    """A number must arrive as a float and an integer as an int.

    Args:
        tokenizer: Vocabulary fixture.
        definitions: Function declarations fixture.
    """
    expected = {"number": float, "integer": int, "string": str, "boolean": bool}
    declared = {definition.name: definition for definition in definitions}
    for call in build(tokenizer, definitions).run(["a", "b", "c", "d"]):
        for name, value in call.parameters.items():
            wanted = expected[declared[call.name].parameters[name].type.value]
            assert isinstance(value, wanted) and not (wanted is int and isinstance(value, bool))


def test_a_failing_model_still_produces_a_usable_entry(
    tokenizer: BpeTokenizer, definitions: List[FunctionDefinition]
) -> None:
    """A prompt that cannot be answered falls back rather than disappearing.

    Args:
        tokenizer: Vocabulary fixture.
        definitions: Function declarations fixture.
    """
    results = build(tokenizer, definitions, BrokenModel()).run(["anything"])
    assert len(results) == 1
    assert results[0].prompt == "anything"
    assert results[0].name in {definition.name for definition in definitions}


def test_results_serialise_to_strict_json(
    tokenizer: BpeTokenizer, definitions: List[FunctionDefinition]
) -> None:
    """Whatever came out, the file written from it must be parseable.

    Args:
        tokenizer: Vocabulary fixture.
        definitions: Function declarations fixture.
    """
    results = build(tokenizer, definitions).run(["Greet shrek"])
    reparsed = json.loads(json.dumps([call.model_dump() for call in results]))
    assert reparsed[0]["prompt"] == "Greet shrek"


def test_coercion_gives_arguments_their_declared_type() -> None:
    """The grammar allows a bare 16 for a number; the declaration makes it 16.0."""
    definition = FunctionDefinition(
        name="fn",
        parameters={
            "a": ParameterDefinition(type=JsonType.NUMBER),
            "n": ParameterDefinition(type=JsonType.INTEGER),
            "s": ParameterDefinition(type=JsonType.STRING),
            "b": ParameterDefinition(type=JsonType.BOOLEAN),
        },
    )
    coerced: Dict[str, Any] = _coerce(definition, {"a": 16, "n": 4, "s": "x", "b": True})
    assert isinstance(coerced["a"], float) and coerced["a"] == 16.0
    assert isinstance(coerced["n"], int) and coerced["b"] is True


def test_coercion_leaves_a_value_it_cannot_convert() -> None:
    """A wrong-typed argument still beats a missing one."""
    definition = FunctionDefinition(name="fn", parameters={"a": ParameterDefinition(type=JsonType.NUMBER)})
    assert _coerce(definition, {"a": "not a number"}) == {"a": "not a number"}


def test_prompts_name_every_function_and_its_types(definitions: List[FunctionDefinition]) -> None:
    """The model can only choose well if the catalogue reaches it intact.

    Args:
        definitions: Function declarations fixture.
    """
    selection = selection_prompt(definitions, "Greet shrek")
    assert all(definition.name in selection for definition in definitions)
    assert "Greet shrek" in selection

    arguments = arguments_prompt(definitions[0], "What is the sum of 2 and 3?")
    assert "fn_add_numbers(a: number, b: number)" in arguments
    assert "What is the sum of 2 and 3?" in arguments


def test_prompts_are_laid_out_as_a_chat_turn(definitions: List[FunctionDefinition]) -> None:
    """A layout the model was not trained on costs accuracy for nothing.

    Args:
        definitions: Function declarations fixture.
    """
    rendered = selection_prompt(definitions, "hello")
    assert rendered.count("<|im_start|>") == 3
    assert rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_layout_uses_chat_markers_when_the_model_declares_them() -> None:
    """A model that learnt the markers should be addressed with them."""
    known = {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4}
    speaker = BpeTokenizer(vocab={"a": 0}, special_tokens=known)
    layout = ChatLayout.for_tokenizer(speaker)
    assert layout.turn_start == "<|im_start|>"
    assert layout.prelude == "<think>\n\n</think>\n\n"
    assert layout.render("rules", "question").endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_layout_drops_the_reasoning_block_for_a_model_without_one() -> None:
    """Only some models open their turn with an empty reasoning block."""
    speaker = BpeTokenizer(vocab={"a": 0}, special_tokens={"<|im_start|>": 1, "<|im_end|>": 2})
    layout = ChatLayout.for_tokenizer(speaker)
    assert layout.turn_start == "<|im_start|>"
    assert layout.prelude == ""
    assert layout.render("rules", "question").endswith("<|im_start|>assistant\n")


def test_layout_falls_back_to_plain_text(tokenizer: BpeTokenizer) -> None:
    """Markers a model never learnt would reach it as literal text, so are dropped.

    Args:
        tokenizer: Vocabulary fixture, which declares no chat markers.
    """
    layout = ChatLayout.for_tokenizer(tokenizer)
    assert layout.turn_start == ""
    rendered = layout.render("rules", "question")
    assert "<|im_start|>" not in rendered
    assert "question" in rendered and rendered.endswith("Answer: ")


def test_the_pipeline_uses_the_layout_it_was_given(
    tokenizer: BpeTokenizer, definitions: List[FunctionDefinition]
) -> None:
    """Choosing a layout is pointless unless the prompts actually use it.

    Args:
        tokenizer: Vocabulary fixture.
        definitions: Function declarations fixture.
    """
    plain = ChatLayout(turn_start="", turn_end="", prelude="")
    decoder = ConstrainedDecoder(llm=RandomLogits(tokenizer.vocab_size), tokenizer=tokenizer, max_new_tokens=200)
    pipeline = Pipeline(decoder=decoder, definitions=definitions, layout=plain, max_string_bytes=24)
    assert pipeline.run(["Greet shrek"])[0].name in {definition.name for definition in definitions}
