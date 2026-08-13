"""Tests for the rules saying which byte may come next.

Each rule is checked on its own, then the whole parameters object is checked as
one: what it accepts has to be exactly what the subject asks the program to
write, and what it refuses has to be everything else.
"""

from typing import Any, Optional

import pytest

from src.grammar import Choice, Fixed, Number, Quoted, Spaces, Template, parameters_template, utf8, value_part
from src.models import JsonType, ParameterDefinition

NUMBERS = {"a": ParameterDefinition(type=JsonType.NUMBER), "b": ParameterDefinition(type=JsonType.NUMBER)}
MIXED = {
    "name": ParameterDefinition(type=JsonType.STRING),
    "n": ParameterDefinition(type=JsonType.INTEGER),
    "loud": ParameterDefinition(type=JsonType.BOOLEAN),
}


def feed(constraint: Any, text: str) -> Optional[Any]:
    """Write text into a rule, one byte at a time.

    Args:
        constraint: The rule to write into.
        text: The text to write.

    Returns:
        The progress after the last byte, or None if some byte was refused.
    """
    state = constraint.start()
    for byte in text.encode("utf-8"):
        state = constraint.advance(state, byte)
        if state is None:
            return None
    return state


def accepts(constraint: Any, text: str) -> bool:
    """Tell whether a rule accepts the text and considers it finished.

    Args:
        constraint: The rule to test.
        text: The text to write into it.

    Returns:
        True if every byte was accepted and the answer is complete.
    """
    state = feed(constraint, text)
    return state is not None and constraint.is_complete(state)


def test_fixed_text_must_be_written_exactly() -> None:
    """A literal accepts itself and nothing else."""
    fixed = Fixed(text='{"a":')
    assert accepts(fixed, '{"a":')
    assert not accepts(fixed, '{"b":')
    assert feed(fixed, '{"a":x') is None
    assert not accepts(fixed, '{"a')


def test_blanks_are_allowed_but_never_required() -> None:
    """Space is optional, and cannot run away with the whole answer."""
    spaces = Spaces(limit=2)
    assert spaces.is_complete(spaces.start())
    assert accepts(spaces, " ")
    assert accepts(spaces, "  ")
    assert feed(spaces, "   ") is None
    assert feed(spaces, "x") is None


def test_a_choice_must_be_spelled_to_the_end() -> None:
    """Only whole options count, and only options that exist."""
    choice = Choice(options=("fn_greet", "fn_add_numbers"))
    assert accepts(choice, "fn_greet")
    assert accepts(choice, "fn_add_numbers")
    assert not accepts(choice, "fn_")
    assert feed(choice, "fn_reverse") is None


def test_a_string_runs_from_quote_to_quote() -> None:
    """A JSON string opens with a quote, closes with one, and escapes what it must."""
    quoted = Quoted()
    assert accepts(quoted, '"hello"')
    assert accepts(quoted, '""')
    assert accepts(quoted, '"say \\"hi\\""')
    assert accepts(quoted, '"\\\\d+"')
    assert accepts(quoted, '"été"')
    assert not accepts(quoted, '"unfinished')
    assert feed(quoted, "hello") is None
    assert feed(quoted, '"a\nb"') is None
    assert feed(quoted, '"\\q"') is None


def test_a_number_is_a_number_and_an_integer_has_no_point() -> None:
    """The declared type decides which literals may even be written."""
    number = Number(allow_fraction=True)
    integer = Number(allow_fraction=False)

    assert accepts(number, "2.0")
    assert accepts(number, "16")
    assert accepts(number, "-0.5")
    assert accepts(number, "0")
    assert not accepts(number, "1.")
    assert not accepts(number, "-")
    assert feed(number, "01") is None
    assert feed(number, "1e5") is None

    assert accepts(integer, "144")
    assert accepts(integer, "-7")
    assert feed(integer, "1.5") is None


def test_each_declared_type_gets_its_own_rule() -> None:
    """The type in the definitions file picks the rule for that value."""
    number = value_part(JsonType.NUMBER)
    integer = value_part(JsonType.INTEGER)

    assert isinstance(value_part(JsonType.STRING), Quoted)
    assert isinstance(number, Number) and number.allow_fraction
    assert isinstance(integer, Number) and not integer.allow_fraction
    assert accepts(value_part(JsonType.BOOLEAN), "true")
    assert feed(value_part(JsonType.BOOLEAN), "True") is None


@pytest.mark.parametrize(
    "written",
    ['{"a": 2.0, "b": 3.0}', '{"a":2.0,"b":3.0}', '{ "a" : -1, "b": 0.5 }', '{\n  "a": 1,\n  "b": 2\n}'],
)
def test_the_object_may_be_written_the_way_the_model_prefers(written: str) -> None:
    """Blank space is optional wherever JSON allows it."""
    assert accepts(parameters_template(NUMBERS), written)


@pytest.mark.parametrize(
    "written",
    ['{"b": 2.0, "a": 3.0}', '{"a": 2.0}', '{"a": "2.0", "b": 3.0}', '{"a": 2.0, "b": 3.0, "c": 1.0}', '{"a": 2.0'],
)
def test_anything_but_the_declared_object_is_refused(written: str) -> None:
    """Wrong order, missing key, wrong type and half an object all fail."""
    assert not accepts(parameters_template(NUMBERS), written)


def test_every_type_can_be_written_in_one_object() -> None:
    """Strings, integers and booleans live together in the same skeleton."""
    assert accepts(parameters_template(MIXED), '{"name": "shrek", "n": 16, "loud": false}')
    assert feed(parameters_template(MIXED), '{"name": "shrek", "n": 16.5') is None


def test_a_function_without_parameters_gets_an_empty_object() -> None:
    """No parameter means the model can only write the empty object."""
    template = parameters_template({})
    assert accepts(template, "{}")
    assert accepts(template, "{ }")
    assert feed(template, '{"a"') is None


def test_a_template_is_only_complete_at_its_very_end() -> None:
    """Stopping halfway is never a finished answer."""
    template = parameters_template(NUMBERS)
    halfway = feed(template, '{"a": 2.0')
    assert halfway is not None
    assert not template.is_complete(halfway)


def test_a_template_needs_at_least_one_part() -> None:
    """An empty template would accept nothing and is refused outright."""
    with pytest.raises(ValueError):
        Template(parts=())


def test_the_same_text_is_only_converted_once() -> None:
    """The bytes of a text are remembered, since the rules ask for them per byte."""
    first = utf8("fn_add_numbers")

    assert first == b"fn_add_numbers"
    assert utf8("fn_add_numbers") is first
