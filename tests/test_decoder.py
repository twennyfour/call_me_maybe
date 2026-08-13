"""Tests for the generation loop.

What is under test is the guarantee the program rests on: whatever the model
wants to say, what comes out follows the rule. So the models here are noise, or
are rigged to want exactly the token that would break the answer.
"""

import json
from typing import Any, Dict, Tuple

import pytest
from conftest import BiasedModel, BrokenModel, FakeModel

from src.decoder import ConstrainedDecoder, DecoderError
from src.grammar import Choice, parameters_template
from src.models import JsonType, ParameterDefinition

PARAMETERS = {
    "name": ParameterDefinition(type=JsonType.STRING),
    "a": ParameterDefinition(type=JsonType.NUMBER),
    "n": ParameterDefinition(type=JsonType.INTEGER),
    "loud": ParameterDefinition(type=JsonType.BOOLEAN),
}
EXPECTED_TYPES: Dict[str, Tuple[type, ...]] = {
    "name": (str,),
    "a": (int, float),
    "n": (int,),
    "loud": (bool,),
}


def build(
    token_bytes: Tuple[bytes, ...],
    llm: Any,
    budget: int = 128,
    stop_ids: Tuple[int, ...] = (),
) -> ConstrainedDecoder:
    """Assemble a decoder over a fake vocabulary and a fake model.

    Args:
        token_bytes: The bytes of every token id.
        llm: The fake model to drive.
        budget: How many tokens one answer may take.
        stop_ids: The ids the fake model ends a turn with.

    Returns:
        The decoder to test.
    """
    return ConstrainedDecoder(llm=llm, token_bytes=token_bytes, stop_ids=stop_ids, max_new_tokens=budget)


@pytest.mark.parametrize("seed", range(5))
def test_noise_still_writes_the_declared_object(token_bytes: Tuple[bytes, ...], seed: int) -> None:
    """A model with no opinion at all still cannot write invalid JSON.

    The budget is generous here: a real model closes a string quickly, while
    noise keeps rambling until it happens to pick a closing quote.
    """
    decoder = build(token_bytes, FakeModel(len(token_bytes), seed), budget=4096)
    written = decoder.generate("anything", parameters_template(PARAMETERS))

    values = json.loads(written)
    assert list(values) == list(PARAMETERS)
    for name, expected in EXPECTED_TYPES.items():
        assert isinstance(values[name], expected)


def test_the_answer_is_always_one_of_the_declared_names(token_bytes: Tuple[bytes, ...]) -> None:
    """Choosing a function cannot invent one."""
    options = ("fn_greet", "fn_add_numbers", "fn_is_even")
    for seed in range(5):
        decoder = build(token_bytes, FakeModel(len(token_bytes), seed))
        assert decoder.generate("anything", Choice(options=options)) in options


def test_a_model_set_on_breaking_the_rule_cannot(token_bytes: Tuple[bytes, ...]) -> None:
    """The favourite token is illegal everywhere, so it is never taken."""
    hello = token_bytes.index(b"hello")
    decoder = build(token_bytes, BiasedModel(len(token_bytes), favourite=hello))

    written = decoder.generate("anything", parameters_template({"a": ParameterDefinition(type=JsonType.NUMBER)}))
    assert "hello" not in written
    assert isinstance(json.loads(written)["a"], (int, float))


def test_a_token_that_writes_nothing_is_never_taken(token_bytes: Tuple[bytes, ...]) -> None:
    """Ids the vocabulary does not describe would stall the loop, so they are skipped."""
    table = token_bytes + (b"",)
    decoder = build(table, BiasedModel(len(table), favourite=len(table) - 1))

    written = decoder.generate("anything", Choice(options=("fn_greet",)))
    assert written == "fn_greet"


def test_the_model_may_end_an_answer_the_rule_would_let_grow(token_bytes: Tuple[bytes, ...]) -> None:
    """A name that begins a longer one is answerable, because the turn can end.

    Both options share fn_greet, so the model reaches it whatever it wants. From
    there it prefers its ending marker to spelling the longer name out.
    """
    end_of_turn = len(token_bytes)
    llm = BiasedModel(end_of_turn + 1, favourite=end_of_turn)
    decoder = build(token_bytes, llm, stop_ids=(end_of_turn,))

    assert decoder.generate("anything", Choice(options=("fn_greet", "fn_greet_loudly"))) == "fn_greet"


def test_the_ending_marker_cannot_cut_an_answer_short(token_bytes: Tuple[bytes, ...]) -> None:
    """Wanting to stop counts for nothing while the rule is still unsatisfied."""
    end_of_turn = len(token_bytes)
    llm = BiasedModel(end_of_turn + 1, favourite=end_of_turn)
    decoder = build(token_bytes, llm, budget=4096, stop_ids=(end_of_turn,))

    written = decoder.generate("anything", parameters_template(PARAMETERS))
    assert list(json.loads(written)) == list(PARAMETERS)


def test_without_an_ending_marker_the_rule_alone_decides(token_bytes: Tuple[bytes, ...]) -> None:
    """A model whose markers are unknown is driven by the rule, as before."""
    end_of_turn = len(token_bytes)
    llm = BiasedModel(end_of_turn + 1, favourite=end_of_turn)
    decoder = build(token_bytes, llm)

    assert decoder.generate("anything", Choice(options=("fn_greet", "fn_greet_loudly"))) == "fn_greet_loudly"


def test_a_budget_too_small_is_reported(token_bytes: Tuple[bytes, ...]) -> None:
    """An answer that cannot finish in time raises instead of being truncated."""
    decoder = build(token_bytes, FakeModel(len(token_bytes)), budget=2)
    with pytest.raises(DecoderError):
        decoder.generate("anything", parameters_template(PARAMETERS))


def test_a_vocabulary_with_no_usable_token_is_reported(token_bytes: Tuple[bytes, ...]) -> None:
    """If nothing legal can be written at all, the decoder says so."""
    decoder = build((b"z",), FakeModel(1))
    with pytest.raises(DecoderError):
        decoder.generate("anything", Choice(options=("fn_greet",)))


def test_a_failing_model_is_not_swallowed(token_bytes: Tuple[bytes, ...]) -> None:
    """The decoder lets the failure through; handling it is the pipeline's job."""
    decoder = build(token_bytes, BrokenModel(len(token_bytes)))
    with pytest.raises(RuntimeError):
        decoder.generate("anything", Choice(options=("fn_greet",)))


def test_one_score_lookup_per_token_written(token_bytes: Tuple[bytes, ...]) -> None:
    """The context grows one token at a time, and each step costs one lookup."""
    model = FakeModel(len(token_bytes))
    decoder = build(token_bytes, model)

    decoder.generate("anything", Choice(options=("fn_greet",)))
    assert 1 <= model.calls <= len("fn_greet")
