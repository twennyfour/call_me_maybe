"""The generation loop: the model chooses, but only among legal tokens.

At every step the model scores every token of its vocabulary. Instead of taking
the best one, the decoder walks the scores from best to worst and takes the
first token whose bytes the rule accepts. So the rule decides what may be said,
and the model still decides what is said.

Walking a sorted list is what keeps this cheap: the first candidate is almost
always legal, so the search stops immediately.

Where the answer ends is also the model's call. A rule that is satisfied may
still allow more, as a list of names does when one name begins another. There
the decoder offers the model a way out: the marker it ends a turn with, such as
Qwen's <|im_end|>. That marker writes no text, so it can never be found in the
vocabulary the way an ordinary token is; its id is handed to the decoder. Once
the rule is satisfied and the model scores that id above every legal
continuation, the answer is finished.
"""

from typing import Any, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from .grammar import Constraint

_BYTE_VALUES = 256


class DecoderError(Exception):
    """Raised when no legal token exists, or the answer never finishes."""


class ConstrainedDecoder(BaseModel):
    """Writes one answer, one token at a time, under one rule.

    Attributes:
        llm: The model, used for its scores and its tokenizer.
        token_bytes: The bytes every token id stands for, indexed by id.
        stop_ids: The ids this model ends a turn with, which it may pick once
            the rule is satisfied. Empty leaves the rule alone in deciding.
        max_new_tokens: How many tokens a single answer may take.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    llm: Any
    token_bytes: Tuple[bytes, ...]
    stop_ids: Tuple[int, ...] = ()
    max_new_tokens: int = Field(default=128, gt=0)

    def generate(self, prompt: str, constraint: Constraint) -> str:
        """Continue the prompt with text the rule accepts.

        Args:
            prompt: The text the model is asked to continue.
            constraint: The rule the answer must follow.

        Returns:
            The generated text, which the rule guarantees is well formed.

        Raises:
            DecoderError: If no legal token exists, or the answer is still
                unfinished after max_new_tokens tokens.
        """
        context = [int(token_id) for token_id in self.llm.encode(prompt)[0].tolist()]
        state = constraint.start()
        written = bytearray()

        for _ in range(self.max_new_tokens):
            if constraint.is_complete(state) and not _can_grow(constraint, state):
                return written.decode("utf-8", errors="replace")

            scores = np.asarray(self.llm.get_logits_from_input_ids(context), dtype=np.float64)
            order = np.argsort(-scores)
            chosen = self._best_legal_token(order, constraint, state)
            if constraint.is_complete(state) and self._would_rather_stop(order, chosen):
                return written.decode("utf-8", errors="replace")
            if chosen is None:
                raise DecoderError("no token of the vocabulary can continue the answer")

            token_id, piece, state = chosen
            context.append(token_id)
            written.extend(piece)

        if not constraint.is_complete(state):
            raise DecoderError(f"the answer was unfinished after {self.max_new_tokens} tokens")
        return written.decode("utf-8", errors="replace")

    def _best_legal_token(
        self,
        order: NDArray[np.intp],
        constraint: Constraint,
        state: Any,
    ) -> Optional[Tuple[int, bytes, Any]]:
        """Find the best-scoring token the rule still accepts.

        Args:
            order: The token ids, best-scoring first.
            constraint: The rule being enforced.
            state: How far the answer has got.

        Returns:
            The token id, the bytes it writes and the progress after it, or
            None if the whole vocabulary is illegal here.
        """
        for token_id in order:
            piece = self._bytes_of(int(token_id))
            if not piece:
                continue
            advanced = _consume(constraint, state, piece)
            if advanced is not None:
                return int(token_id), piece, advanced
        return None

    def _would_rather_stop(
        self,
        order: NDArray[np.intp],
        chosen: Optional[Tuple[int, bytes, Any]],
    ) -> bool:
        """Tell whether the model prefers ending its turn to writing more.

        Only asked once the rule is satisfied, so stopping is always allowed
        here. Since the ids come best-scoring first, an ending marker met before
        the chosen token is one the model wanted more.

        Args:
            order: The token ids, best-scoring first.
            chosen: The best legal continuation, or None if there is none.

        Returns:
            True if the answer should end where it stands.
        """
        if not self.stop_ids:
            return False
        for token_id in order:
            if int(token_id) in self.stop_ids:
                return True
            if chosen is not None and int(token_id) == chosen[0]:
                return False
        return chosen is None

    def _bytes_of(self, token_id: int) -> bytes:
        """Return the bytes a token id writes.

        Args:
            token_id: The id to look up.

        Returns:
            Its bytes, or nothing for an id the vocabulary does not describe,
            such as a conversation marker.
        """
        if token_id < len(self.token_bytes):
            return self.token_bytes[token_id]
        return b""


def _consume(constraint: Constraint, state: Any, piece: bytes) -> Optional[Any]:
    """Feed a whole token to the rule, byte by byte.

    Args:
        constraint: The rule being enforced.
        state: How far the answer has got.
        piece: The bytes the token would write.

    Returns:
        The progress after the token, or None if any of its bytes is illegal.
    """
    for byte in piece:
        advanced = constraint.advance(state, byte)
        if advanced is None:
            return None
        state = advanced
    return state


def _can_grow(constraint: Constraint, state: Any) -> bool:
    """Tell whether a finished answer could still legally grow.

    Args:
        constraint: The rule being enforced.
        state: How far the answer has got.

    Returns:
        True if any byte at all may still be written.
    """
    return any(constraint.advance(state, byte) is not None for byte in range(_BYTE_VALUES))
