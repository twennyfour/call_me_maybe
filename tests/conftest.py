"""Fixtures shared by the test suite.

Nothing here downloads a model or touches the network. A tokenizer is built from
a vocabulary made up on the spot, which is enough to exercise the parts that
matter: byte-level pieces, multi-byte tokens produced by merges, and the fact
that a single token can carry several characters at once.
"""

from typing import Dict, List, Tuple

import pytest

from src.models import FunctionDefinition
from src.tokenizer import BpeTokenizer, byte_to_unicode

#: Multi-character tokens the fake vocabulary knows, chosen to mirror the ones a
#: real vocabulary holds around JSON: openers, separators, and whole words.
SAMPLE_PIECES = (
    '{"',
    '":',
    '": ',
    '",',
    '"}',
    ", ",
    "true",
    "false",
    "null",
    "hello",
    "world",
    "shrek",
    "fn_",
    "add",
    "greet",
    "16",
    "144",
    "2.0",
    "été",
)


def _register(vocab: Dict[str, int], merges: List[Tuple[str, str]], text: str) -> None:
    """Teach the fake vocabulary a token, along with the merges building it.

    Args:
        vocab: Vocabulary being filled, mapping piece to id.
        merges: Merge list being filled, in priority order.
        text: Text the new token should emit.
    """
    table = byte_to_unicode()
    mapped = "".join(table[byte] for byte in text.encode("utf-8"))
    for size in range(2, len(mapped) + 1):
        left, right = mapped[: size - 1], mapped[size - 1]
        if mapped[:size] not in vocab:
            vocab[mapped[:size]] = len(vocab)
            merges.append((left, right))


@pytest.fixture(scope="session")
def tokenizer() -> BpeTokenizer:
    """Build a byte-level tokenizer over a small made-up vocabulary.

    Returns:
        A tokenizer able to emit any byte, plus a handful of longer pieces.
    """
    vocab: Dict[str, int] = {char: index for index, char in enumerate(byte_to_unicode().values())}
    merges: List[Tuple[str, str]] = []
    for piece in SAMPLE_PIECES:
        _register(vocab, merges, piece)
    return BpeTokenizer(vocab=vocab, merges=merges, special_tokens={"<|end|>": len(vocab)})


@pytest.fixture()
def definitions() -> List[FunctionDefinition]:
    """Provide a small set of function declarations covering every scalar type.

    Returns:
        Declarations usable wherever the code expects the parsed input file.
    """
    return [
        FunctionDefinition.model_validate(
            {
                "name": "fn_add_numbers",
                "description": "Add two numbers together and return their sum.",
                "parameters": {"a": {"type": "number"}, "b": {"type": "number"}},
                "returns": {"type": "number"},
            }
        ),
        FunctionDefinition.model_validate(
            {
                "name": "fn_greet",
                "description": "Generate a greeting message for a person by name.",
                "parameters": {"name": {"type": "string"}},
                "returns": {"type": "string"},
            }
        ),
        FunctionDefinition.model_validate(
            {
                "name": "fn_is_even",
                "description": "Check if an integer is even.",
                "parameters": {"n": {"type": "integer"}},
                "returns": {"type": "boolean"},
            }
        ),
    ]
