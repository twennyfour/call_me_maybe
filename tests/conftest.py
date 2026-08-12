"""Fixtures shared by the test suite.

Nothing here downloads a model or touches the network. The vocabulary is made
up on the spot: every single byte, plus a few longer pieces of the kind a real
vocabulary holds around JSON, so that tokens carrying several characters at
once are exercised too. The models are fakes whose scores are noise or are
rigged, which is what proves the rules alone shape the answer.
"""

from typing import Any, List, Sequence, Tuple

import numpy as np
import pytest

from src.models import FunctionDefinition

# Longer pieces the fake vocabulary knows, chosen to mirror what a real one
# holds around JSON: openers, separators and whole words.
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
    "numbers",
    "greet",
    "16",
    "144",
    "2.0",
    "été",
)


class FakeModel:
    """A stand-in for the real model, scoring tokens at random.

    Attributes:
        calls: How many times scores have been asked for.
    """

    def __init__(self, size: int, seed: int = 0) -> None:
        """Set up the fake.

        Args:
            size: How many tokens to score.
            seed: Seed making the noise reproducible.
        """
        self.size = size
        self.calls = 0
        self._rng = np.random.default_rng(seed)

    def encode(self, text: str) -> Any:
        """Turn text into token ids, one per byte.

        Args:
            text: The text to encode.

        Returns:
            The ids, shaped the way the real SDK shapes them.
        """
        return np.asarray([list(text.encode("utf-8"))], dtype=np.int64)

    def get_logits_from_input_ids(self, input_ids: Sequence[int]) -> List[float]:
        """Score every token.

        Args:
            input_ids: The context, ignored.

        Returns:
            One score per token.
        """
        self.calls += 1
        return [float(value) for value in self._rng.normal(size=self.size)]


class BiasedModel(FakeModel):
    """A fake that always wants one particular piece, however illegal it is."""

    def __init__(self, size: int, favourite: int, seed: int = 0) -> None:
        """Set up the fake.

        Args:
            size: How many tokens to score.
            favourite: The token id to rank first every time.
            seed: Seed making the rest of the noise reproducible.
        """
        super().__init__(size, seed)
        self.favourite = favourite

    def get_logits_from_input_ids(self, input_ids: Sequence[int]) -> List[float]:
        """Score every token, the favourite highest.

        Args:
            input_ids: The context, ignored.

        Returns:
            One score per token.
        """
        scores = super().get_logits_from_input_ids(input_ids)
        scores[self.favourite] = 100.0
        return scores


class BrokenModel(FakeModel):
    """A fake that refuses to answer, to exercise the fallback."""

    def get_logits_from_input_ids(self, input_ids: Sequence[int]) -> List[float]:
        """Fail instead of scoring.

        Args:
            input_ids: The context, ignored.

        Raises:
            RuntimeError: Always.
        """
        raise RuntimeError("the model is unavailable")


@pytest.fixture(scope="session")
def token_bytes() -> Tuple[bytes, ...]:
    """Build the byte table of a small made-up vocabulary.

    Returns:
        The bytes of every token id: one per byte value, then the longer pieces.
    """
    single = [bytes([value]) for value in range(256)]
    return tuple(single + [piece.encode("utf-8") for piece in SAMPLE_PIECES])


@pytest.fixture()
def definitions() -> List[FunctionDefinition]:
    """Provide function declarations covering every supported type.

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
                "description": "Tell whether an integer is even.",
                "parameters": {"n": {"type": "integer"}, "loud": {"type": "boolean"}},
                "returns": {"type": "boolean"},
            }
        ),
    ]
