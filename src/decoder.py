"""Token-by-token generation under a constraint.

This is the loop the subject describes. At every step the model scores every
token in the vocabulary; the scores of tokens that would break the required
structure are set to negative infinity; the highest remaining score wins. The
model therefore decides *what* to say and the constraint decides *what may be
said*, which is why a 0.6B model can be relied upon for 100% valid output.

The decoder never touches the SDK's ``encode`` or ``decode``: it works from
logits plus the byte string each token would emit, as :class:`LogitsProvider`
and :class:`~src.tokenizer.BpeTokenizer` provide them.
"""

from typing import Any, List, Optional, Protocol, Sequence, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from .grammar import Constraint, consume
from .tokenizer import BpeTokenizer

_BYTE_VALUES = 256


class DecoderError(Exception):
    """Raised when no token can complete the required structure."""


@runtime_checkable
class LogitsProvider(Protocol):
    """The single capability the decoder needs from a language model."""

    def get_logits_from_input_ids(self, input_ids: List[int]) -> List[float]:
        """Return the raw scores of every vocabulary token following *input_ids*."""


class ConstrainedDecoder(BaseModel):
    """Generates the tokens that satisfy a constraint, most likely ones first.

    Attributes:
        llm: Source of next-token logits.
        tokenizer: Maps token ids to the bytes they emit.
        top_k: How many of the best-scoring tokens to test before falling back
            to the whole vocabulary. The fallback makes the shortcut exact.
        max_new_tokens: Safety bound on the length of one generation.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    llm: LogitsProvider
    tokenizer: BpeTokenizer
    top_k: int = Field(default=256, ge=1)
    max_new_tokens: int = Field(default=128, ge=1)

    _by_first_byte: List[NDArray[np.int64]] = PrivateAttr(default_factory=list)

    def model_post_init(self, context: Any) -> None:
        """Bucket the vocabulary by the first byte each token emits.

        A token can only be legal if its first byte is, so the fallback scan
        never has to look past the buckets whose leading byte the constraint
        currently accepts.

        Args:
            context: Validation context supplied by pydantic; unused.
        """
        buckets: List[List[int]] = [[] for _ in range(_BYTE_VALUES)]
        for token_id, piece in self.tokenizer.emitting_tokens():
            buckets[piece[0]].append(token_id)
        self._by_first_byte = [np.asarray(bucket, dtype=np.int64) for bucket in buckets]

    def generate(self, prompt_ids: Sequence[int], constraint: Constraint) -> bytes:
        """Generate the bytes of one complete, constraint-satisfying answer.

        Args:
            prompt_ids: Token ids of the context to continue.
            constraint: Structure the answer must have.

        Returns:
            The emitted bytes, which the constraint guarantees are well formed.

        Raises:
            DecoderError: If the structure cannot be completed within
                ``max_new_tokens`` tokens.
        """
        context = list(prompt_ids)
        state = constraint.start()
        emitted = bytearray()

        for _ in range(self.max_new_tokens):
            if constraint.is_complete(state):
                return bytes(emitted)

            logits = np.asarray(self.llm.get_logits_from_input_ids(context), dtype=np.float64)
            token_id = self._select_token(logits, constraint, state)
            if token_id is None:
                raise DecoderError("no vocabulary token can continue the required structure")

            piece = self.tokenizer.token_bytes(token_id)
            advanced = consume(constraint, state, piece)
            if advanced is None:
                raise DecoderError("the selected token broke the required structure")

            context.append(token_id)
            state = advanced
            emitted.extend(piece)

        if not constraint.is_complete(state):
            raise DecoderError(f"structure still unfinished after {self.max_new_tokens} tokens")
        return bytes(emitted)

    def _select_token(self, logits: NDArray[np.float64], constraint: Constraint, state: Any) -> Optional[int]:
        """Pick the highest-scoring token that keeps the structure valid.

        Only the ``top_k`` best-scoring tokens are examined first. That shortcut
        is exact rather than approximate: if any legal token is among the best
        ``top_k``, so is the best legal one, since it scores at least as high.
        Only when every one of them is illegal is the search widened, and even
        then it skips every token whose very first byte the constraint refuses.

        Args:
            logits: Raw next-token scores.
            constraint: Structure being enforced.
            state: Current constraint state.

        Returns:
            The chosen token id, or ``None`` if the vocabulary holds no legal token.
        """
        bound = min(self.top_k, int(logits.shape[0]))
        shortlist = np.argpartition(-logits, bound - 1)[:bound]

        chosen = self._masked_argmax(logits, shortlist, constraint, state)
        if chosen is not None:
            return chosen
        return self._masked_argmax(logits, self._plausible_tokens(constraint, state), constraint, state)

    def _plausible_tokens(self, constraint: Constraint, state: Any) -> NDArray[np.int64]:
        """List every token whose first byte the constraint would accept.

        Args:
            constraint: Structure being enforced.
            state: Current constraint state.

        Returns:
            The token ids still worth testing in full.
        """
        buckets = [
            self._by_first_byte[byte]
            for byte in range(_BYTE_VALUES)
            if constraint.advance(state, byte) is not None
        ]
        if not buckets:
            return np.empty(0, dtype=np.int64)
        return np.concatenate(buckets)

    def _masked_argmax(
        self,
        logits: NDArray[np.float64],
        candidates: NDArray[np.int64],
        constraint: Constraint,
        state: Any,
    ) -> Optional[int]:
        """Mask out every illegal candidate, then take the best of the rest.

        Args:
            logits: Raw next-token scores.
            candidates: Token ids worth testing.
            constraint: Structure being enforced.
            state: Current constraint state.

        Returns:
            The best legal token id, or ``None`` if none of the candidates is legal.
        """
        masked = np.full(logits.shape, -np.inf, dtype=np.float64)
        legal = False
        for token_id in candidates:
            index = int(token_id)
            piece = self.tokenizer.token_bytes(index)
            if not piece:
                continue
            if consume(constraint, state, piece) is not None:
                masked[index] = logits[index]
                legal = True

        if not legal:
            return None
        return int(np.argmax(masked))
