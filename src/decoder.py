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

import sys
from typing import Any, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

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
        trace: Whether to report each step on stderr, showing what the model
            wanted, what the constraint allowed, and what was chosen.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    llm: LogitsProvider
    tokenizer: BpeTokenizer
    top_k: int = Field(default=256, ge=1)
    max_new_tokens: int = Field(default=128, ge=1)
    trace: bool = False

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

        A finished structure is not always a finished answer: when one function
        name is a prefix of another, ``fn_get`` is complete and ``fn_get_square_root``
        is still reachable, and stopping at the first would silently hide the
        second. So where the structure could still grow, whether it does is the
        model's call, taken the same way every other one is — by asking what it
        wants to say next and stopping unless that is a legal continuation.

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

        for step in range(self.max_new_tokens):
            if constraint.is_complete(state) and not self._extendable(constraint, state):
                return bytes(emitted)

            logits = np.asarray(self.llm.get_logits_from_input_ids(context), dtype=np.float64)
            if constraint.is_complete(state) and not self._wants_more(logits, constraint, state):
                return bytes(emitted)

            token_id = self._select_token(logits, constraint, state, step)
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

    def _extendable(self, constraint: Constraint, state: Any) -> bool:
        """Tell whether a complete structure could still legally grow.

        Args:
            constraint: Structure being enforced.
            state: Current constraint state.

        Returns:
            ``True`` if any byte at all may still be appended.
        """
        return any(constraint.advance(state, byte) is not None for byte in range(_BYTE_VALUES))

    def _wants_more(self, logits: NDArray[np.float64], constraint: Constraint, state: Any) -> bool:
        """Tell whether the model would rather keep going than stop here.

        The test is the token it ranks first out of the whole vocabulary, before
        any masking. A model with more to say puts a legal continuation there; a
        model that considers the answer finished puts an end-of-turn marker
        there, and those emit no text, so they can never continue anything.

        Args:
            logits: Raw next-token scores.
            constraint: Structure being enforced.
            state: Current constraint state.

        Returns:
            ``True`` if the model's favourite token extends the structure.
        """
        piece = self.tokenizer.token_bytes(int(np.argmax(logits)))
        return bool(piece) and consume(constraint, state, piece) is not None

    def _select_token(
        self,
        logits: NDArray[np.float64],
        constraint: Constraint,
        state: Any,
        step: int = 0,
    ) -> Optional[int]:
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
            step: Index of this step, reported when tracing.

        Returns:
            The chosen token id, or ``None`` if the vocabulary holds no legal token.
        """
        bound = min(self.top_k, int(logits.shape[0]))
        shortlist = np.argpartition(-logits, bound - 1)[:bound]

        chosen, masked = self._masked_argmax(logits, shortlist, constraint, state)
        if chosen is None:
            widened = self._plausible_tokens(constraint, state)
            chosen, masked = self._masked_argmax(logits, widened, constraint, state)
        if self.trace:
            self._report(step, logits, masked, chosen)
        return chosen

    def _report(
        self,
        step: int,
        logits: NDArray[np.float64],
        masked: NDArray[np.float64],
        chosen: Optional[int],
    ) -> None:
        """Show what the model wanted, what survived masking, and what was picked.

        Args:
            step: Index of this generation step.
            logits: Raw next-token scores.
            masked: The same scores with every illegal token set to ``-inf``.
            chosen: The selected token id, if there was one.
        """
        def describe(token_id: int, scores: NDArray[np.float64]) -> str:
            piece = self.tokenizer.token_bytes(int(token_id)).decode("utf-8", errors="replace")
            return f"{piece!r}({scores[token_id]:.1f})"

        legal = int(np.isfinite(masked).sum())
        wanted = np.argsort(-logits)[:3]
        allowed = np.argsort(-masked)[:3] if legal else np.empty(0, dtype=np.int64)
        picked = describe(chosen, logits) if chosen is not None else "<none>"
        print(
            f"  step {step:>3}  picked {picked:<24}"
            f"  legal {legal:>6}/{logits.shape[0]}"
            f"  model wanted {' '.join(describe(int(t), logits) for t in wanted)}"
            f"  allowed {' '.join(describe(int(t), logits) for t in allowed[:legal])}",
            file=sys.stderr,
        )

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
    ) -> Tuple[Optional[int], NDArray[np.float64]]:
        """Mask out every illegal candidate, then take the best of the rest.

        Args:
            logits: Raw next-token scores.
            candidates: Token ids worth testing.
            constraint: Structure being enforced.
            state: Current constraint state.

        Returns:
            The best legal token id and the masked scores it was chosen from;
            the id is ``None`` when no candidate is legal.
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

        return (int(np.argmax(masked)) if legal else None, masked)
