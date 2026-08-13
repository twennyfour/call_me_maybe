"""Tests for the report of the generation.

Two things matter. The trace has to be honest: what it calls blocked really is
refused by the rule, and what it calls taken really is what was written. And it
has to be free of consequence: turning it on must not change one byte of the
answer, since it only looks at what the decoder has already decided.
"""

from typing import Any, Tuple

import pytest
from conftest import BiasedModel, FakeModel

from src.decoder import ConstrainedDecoder, DecoderError
from src.grammar import Choice, parameters_template
from src.models import JsonType, ParameterDefinition
from src.trace import NO_TEXT, STOP_TEXT, Candidate, Tracer

PARAMETERS = {"a": ParameterDefinition(type=JsonType.NUMBER)}


def build(
    token_bytes: Tuple[bytes, ...],
    llm: Any,
    tracer: Any = None,
    stop_ids: Tuple[int, ...] = (),
    budget: int = 128,
) -> ConstrainedDecoder:
    """Assemble a decoder over a fake vocabulary and a fake model.

    Args:
        token_bytes: The bytes of every token id.
        llm: The fake model to drive.
        tracer: Where to report the steps, or None to say nothing.
        stop_ids: The ids the fake model ends a turn with.
        budget: How many tokens one answer may take.

    Returns:
        The decoder to test.
    """
    return ConstrainedDecoder(
        llm=llm,
        token_bytes=token_bytes,
        stop_ids=stop_ids,
        tracer=tracer,
        max_new_tokens=budget,
    )


def test_a_traced_run_writes_the_same_answer(token_bytes: Tuple[bytes, ...], capsys: Any) -> None:
    """Watching the decoder must not change what it does."""
    quiet = build(token_bytes, FakeModel(len(token_bytes), seed=3), budget=4096)
    loud = build(token_bytes, FakeModel(len(token_bytes), seed=3), tracer=Tracer(), budget=4096)

    assert loud.generate("anything", parameters_template(PARAMETERS)) == quiet.generate(
        "anything", parameters_template(PARAMETERS)
    )
    assert capsys.readouterr().err != ""


def test_nothing_is_said_when_no_tracer_is_given(token_bytes: Tuple[bytes, ...], capsys: Any) -> None:
    """The trace is opt-in, so an ordinary run stays silent."""
    build(token_bytes, FakeModel(len(token_bytes))).generate("anything", Choice(options=("fn_greet",)))

    assert capsys.readouterr().err == ""


def test_the_trace_reports_the_label_the_steps_and_the_answer(
    token_bytes: Tuple[bytes, ...],
    capsys: Any,
) -> None:
    """One header, one block per token written, one closing line."""
    decoder = build(token_bytes, FakeModel(len(token_bytes)), tracer=Tracer())

    decoder.generate("anything", Choice(options=("fn_greet",)), "choosing a function")

    reported = capsys.readouterr().err
    assert reported.startswith("trace: choosing a function\n")
    assert "  step 0  so far \"\"\n" in reported
    assert "  done \"fn_greet\" (the rule allows nothing more)" in reported


def test_only_the_asked_for_number_of_tokens_is_described(
    token_bytes: Tuple[bytes, ...],
    capsys: Any,
) -> None:
    """A step describes the best-scoring few, plus the one taken if it sat deeper.

    The model here is noise, so the token the rule ends up taking is almost
    never among the best three, and each step costs one line more than asked.
    """
    decoder = build(token_bytes, FakeModel(len(token_bytes)), tracer=Tracer(top_k=3))

    decoder.generate("anything", Choice(options=("fn_greet",)))

    lines = capsys.readouterr().err.splitlines()
    steps = sum(line.startswith("  step ") for line in lines)
    described = sum(line.startswith("    ") for line in lines)
    assert steps > 0
    assert 3 * steps <= described <= 4 * steps


def test_the_token_the_model_wanted_is_shown_as_blocked(
    token_bytes: Tuple[bytes, ...],
    capsys: Any,
) -> None:
    """The rigged model ranks an illegal piece first, and the trace says so."""
    hello = token_bytes.index(b"hello")
    decoder = build(token_bytes, BiasedModel(len(token_bytes), favourite=hello), tracer=Tracer())

    decoder.generate("anything", Choice(options=("fn_greet",)))

    first = capsys.readouterr().err.splitlines()[2]
    assert first.startswith("    blocked")
    assert first.endswith('"hello"')


def test_exactly_one_token_per_step_is_taken(token_bytes: Tuple[bytes, ...], capsys: Any) -> None:
    """Whatever the model wants, every step names the one token it acted on."""
    decoder = build(token_bytes, FakeModel(len(token_bytes)), tracer=Tracer())

    decoder.generate("anything", Choice(options=("fn_greet",)))

    lines = capsys.readouterr().err.splitlines()
    assert sum(line.startswith("    taken") for line in lines) == sum(
        line.startswith("  step ") for line in lines
    )


def test_ending_the_turn_is_shown_as_a_choice_of_its_own(
    token_bytes: Tuple[bytes, ...],
    capsys: Any,
) -> None:
    """The marker writes no text, so it is named rather than quoted."""
    end_of_turn = len(token_bytes)
    llm = BiasedModel(end_of_turn + 1, favourite=end_of_turn)
    decoder = build(token_bytes, llm, tracer=Tracer(), stop_ids=(end_of_turn,))

    decoder.generate("anything", Choice(options=("fn_greet", "fn_greet_loudly")))

    reported = capsys.readouterr().err
    marker = [line.split() for line in reported.splitlines() if line.endswith(STOP_TEXT)]

    assert all(fields[3] == str(end_of_turn) for fields in marker)
    assert marker[0][0] == "blocked"
    assert marker[-1][0] == "taken"
    assert "(the model ended its turn)" in reported


def test_a_token_that_writes_nothing_is_named_too(token_bytes: Tuple[bytes, ...], capsys: Any) -> None:
    """An id the vocabulary does not describe cannot be quoted, only named."""
    table = token_bytes + (b"",)
    decoder = build(table, BiasedModel(len(table), favourite=len(table) - 1), tracer=Tracer())

    decoder.generate("anything", Choice(options=("fn_greet",)))

    assert NO_TEXT in capsys.readouterr().err


def test_a_failure_is_traced_before_it_is_raised(token_bytes: Tuple[bytes, ...], capsys: Any) -> None:
    """Why an answer stopped is worth seeing most when it stopped badly."""
    decoder = build(token_bytes, FakeModel(len(token_bytes)), tracer=Tracer(), budget=2)

    with pytest.raises(DecoderError):
        decoder.generate("anything", parameters_template(PARAMETERS))

    assert "(the budget of 2 tokens ran out)" in capsys.readouterr().err


def test_a_candidate_names_what_became_of_it() -> None:
    """The three outcomes a token may meet are told apart."""
    taken = Candidate(token_id=1, text='"a"', score=1.0, legal=True, chosen=True)
    passed = Candidate(token_id=2, text='"b"', score=0.5, legal=True)
    refused = Candidate(token_id=3, text='"c"', score=0.1)

    assert (taken.status, passed.status, refused.status) == ("taken", "allowed", "blocked")


def test_a_long_answer_is_shown_by_its_end(token_bytes: Tuple[bytes, ...], capsys: Any) -> None:
    """The step follows on from the end of the answer, so that is what is kept."""
    decoder = build(token_bytes, FakeModel(len(token_bytes), seed=1), tracer=Tracer(), budget=4096)

    decoder.generate("anything", parameters_template({f"p{index}": ParameterDefinition() for index in range(8)}))

    assert '  step 60  so far "...' in capsys.readouterr().err
