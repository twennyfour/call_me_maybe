"""Tests for the constraint engines.

The property that matters most is not that invalid text is refused but that
valid text is never cut off early: if the grammar killed a path that could still
have completed, generation would strand itself half way through an answer.
"""

import json
import random
import string
from typing import Any, List, Optional, Union

import pytest

from src.grammar import ChoiceConstraint, JsonValueConstraint, TemplateConstraint, consume
from src.models import JsonType, ParameterDefinition


def accepts(constraint: Any, text: Union[str, bytes]) -> bool:
    """Tell whether *text* is a whole, valid answer for *constraint*.

    Args:
        constraint: Machine to run.
        text: Candidate answer.

    Returns:
        ``True`` if every byte was legal and emission may stop at the end.
    """
    payload = text.encode("utf-8") if isinstance(text, str) else text
    state = consume(constraint, constraint.start(), payload)
    return state is not None and constraint.is_complete(state)


def random_value(rng: random.Random, depth: int = 0) -> Any:
    """Build a random JSON value, nested a few levels deep.

    Args:
        rng: Source of randomness.
        depth: Current nesting depth.

    Returns:
        A value that :func:`json.dumps` can serialise.
    """
    roll = rng.random()
    if depth > 2 or roll < 0.35:
        alphabet = string.printable[:95] + "é漢🚀"
        return rng.choice(
            [
                rng.randint(-999, 999),
                round(rng.uniform(-100, 100), 3),
                "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12))),
                True,
                False,
                None,
            ]
        )
    if roll < 0.68:
        return [random_value(rng, depth + 1) for _ in range(rng.randint(0, 4))]
    return {f"k{index}": random_value(rng, depth + 1) for index in range(rng.randint(0, 4))}


def test_accepts_every_canonical_json_value() -> None:
    """Anything json.dumps produces must be accepted when no type is imposed."""
    rng = random.Random(7)
    constraint = JsonValueConstraint()
    for _ in range(500):
        text = json.dumps(random_value(rng), separators=(",", ":"), ensure_ascii=False)
        assert accepts(constraint, text), text


def test_never_kills_a_live_prefix() -> None:
    """Every prefix of a valid value must stay reachable, or generation strands."""
    rng = random.Random(11)
    constraint = JsonValueConstraint()
    for _ in range(200):
        raw = json.dumps(random_value(rng), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        for cut in range(1, len(raw)):
            assert consume(constraint, constraint.start(), raw[:cut]) is not None, raw[:cut]


@pytest.mark.parametrize(
    "text",
    ["", "{", "[1,", '"unterminated', "01", "1.", ".5", "-", "+1", "1e5", "NaN", "tru",
     '{"a"}', '{"a":}', "[,]", "[1]]", "{}{}", "1 2", '{"a":1,}', "'a'", "--1", "1..2",
     '"\\x"', '"\\u12"', '"\\ud800"'],
)
def test_refuses_malformed_json(text: str) -> None:
    """Text that json.loads would reject must not be accepted either.

    Args:
        text: The malformed candidate.
    """
    assert not accepts(JsonValueConstraint(), text)


@pytest.mark.parametrize(
    "payload",
    [b'"\xbe"', b'"\xc3"', b'"\xc0\xaf"', b'"\xed\xa0\x80"', b'"\xf5\x80\x80\x80"', b'"\xe0\x80\x80"'],
)
def test_refuses_strings_that_are_not_utf8(payload: bytes) -> None:
    """A token may carry any byte, so the grammar is what keeps strings decodable.

    Args:
        payload: A quoted string holding malformed UTF-8.
    """
    assert not accepts(JsonValueConstraint(), payload)


def test_accepts_multibyte_characters() -> None:
    """Two, three and four byte characters must survive the UTF-8 check."""
    assert accepts(JsonValueConstraint(), '"é漢🚀"')


@pytest.mark.parametrize(
    "declared,text,expected",
    [
        (JsonType.NUMBER, "16", True),
        (JsonType.NUMBER, "16.0", True),
        (JsonType.NUMBER, "-0.5", True),
        (JsonType.NUMBER, '"16"', False),
        (JsonType.NUMBER, "true", False),
        (JsonType.INTEGER, "4", True),
        (JsonType.INTEGER, "-7", True),
        (JsonType.INTEGER, "4.0", False),
        (JsonType.STRING, '"hi"', True),
        (JsonType.STRING, '""', True),
        (JsonType.STRING, "hi", False),
        (JsonType.STRING, "5", False),
        (JsonType.BOOLEAN, "true", True),
        (JsonType.BOOLEAN, "false", True),
        (JsonType.BOOLEAN, "True", False),
        (JsonType.BOOLEAN, "1", False),
        (JsonType.ARRAY, "[]", True),
        (JsonType.ARRAY, '["a",{"b":null}]', True),
        (JsonType.ARRAY, "{}", False),
        (JsonType.OBJECT, '{"a":[1,{"b":2}]}', True),
        (JsonType.OBJECT, "[]", False),
    ],
)
def test_enforces_the_declared_type(declared: JsonType, text: str, expected: bool) -> None:
    """The declared type must decide what a value is allowed to look like.

    Args:
        declared: Type imposed on the value.
        text: Candidate value.
        expected: Whether it should be accepted.
    """
    assert accepts(JsonValueConstraint(json_type=declared), text) is expected


def test_integer_refuses_to_grow_a_decimal_point() -> None:
    """An integer parameter must never be handed a float."""
    constraint = JsonValueConstraint(json_type=JsonType.INTEGER)
    after_digit = consume(constraint, constraint.start(), b"4")
    assert constraint.is_complete(after_digit)
    assert constraint.advance(after_digit, ord(".")) is None


def test_string_length_bound_never_splits_a_character() -> None:
    """The bound applies between characters, so multi-byte ones stay whole."""
    assert accepts(JsonValueConstraint(json_type=JsonType.STRING, max_string_bytes=4), '"abcd"')
    assert not accepts(JsonValueConstraint(json_type=JsonType.STRING, max_string_bytes=4), '"abcde"')
    assert accepts(JsonValueConstraint(json_type=JsonType.STRING, max_string_bytes=2), '"é"')


def parameters(**types: str) -> Any:
    """Build a parameter declaration mapping.

    Args:
        **types: Parameter name to declared JSON type.

    Returns:
        A mapping usable by :meth:`TemplateConstraint.for_parameters`.
    """
    return {name: ParameterDefinition.model_validate({"type": declared}) for name, declared in types.items()}


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"a":2.0,"b":3}', True),
        ('{"a": 2.0, "b": 3}', True),
        ('{\n  "a": 2.0,\n  "b": 3\n}', True),
        ('{"a" : 2 , "b" : 3 }', True),
        ('{"a":2.0}', False),
        ('{"b":2.0,"a":3.0}', False),
        ('{"a":2.0,"b":3.0,"c":1.0}', False),
        ('{"a b":2.0,"b":3.0}', False),
        ('{"a":' + " " * 20 + "2.0,\"b\":3.0}", False),
        ('{"a":"x","b":3.0}', False),
    ],
)
def test_template_pins_keys_order_and_types(text: str, expected: bool) -> None:
    """The skeleton fixes the keys and their order; only the values are free.

    Args:
        text: Candidate parameters object.
        expected: Whether it should be accepted.
    """
    constraint = TemplateConstraint.for_parameters(parameters(a="number", b="number"))
    assert accepts(constraint, text) is expected


def test_template_handles_a_function_without_parameters() -> None:
    """A function taking nothing must still produce a valid empty object."""
    constraint = TemplateConstraint.for_parameters({})
    assert accepts(constraint, "{}")
    assert accepts(constraint, "{ }")
    assert not accepts(constraint, '{"a":1}')


def test_template_rejects_a_mismatched_shape() -> None:
    """A skeleton needs exactly one more literal than it has holes."""
    with pytest.raises(ValueError):
        TemplateConstraint(literals=[b"{"], types=[JsonType.STRING])


@pytest.mark.parametrize("name", ["fn_add_numbers", "fn_greet", "fn_is_even"])
def test_choice_accepts_each_declared_name(name: str) -> None:
    """Every declared name must be reachable through the trie.

    Args:
        name: The declared function name.
    """
    constraint = ChoiceConstraint(choices=["fn_add_numbers", "fn_greet", "fn_is_even"])
    assert accepts(constraint, name)


@pytest.mark.parametrize("text", ["fn_nope", "fn_greetX", "fn_", "", "FN_GREET"])
def test_choice_refuses_anything_else(text: str) -> None:
    """A name the definitions never declared must be unreachable.

    Args:
        text: The rejected candidate.
    """
    assert not accepts(ChoiceConstraint(choices=["fn_add_numbers", "fn_greet", "fn_is_even"]), text)


def test_choice_keeps_a_shared_prefix_alive() -> None:
    """A prefix shared by several names is legal but not yet an answer."""
    constraint = ChoiceConstraint(choices=["fn_add_numbers", "fn_greet"])
    state: Optional[Any] = consume(constraint, constraint.start(), b"fn_")
    assert state is not None
    assert not constraint.is_complete(state)


def test_names_holding_one_another_are_both_reachable() -> None:
    """One name being a prefix of another must not hide either of them."""
    constraint = ChoiceConstraint(choices=["fn_get", "fn_get_square_root"])
    both: List[str] = ["fn_get", "fn_get_square_root"]
    assert all(accepts(constraint, name) for name in both)
