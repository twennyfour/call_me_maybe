"""Showing what the rules do, one step at a time.

Constrained decoding is invisible from the results file: a well formed answer
looks the same whether the rule shaped it or the model happened to get it
right. This module makes the difference visible. At every step it reports the
tokens the model scored highest, which of them the rule turned down, and which
one was written in the end.

Nothing here decides anything. The decoder hands over what it has already
computed, and this only prints it, so a traced run and a silent one write the
same answer.
"""

import json
import sys
from typing import Sequence

from pydantic import BaseModel, ConfigDict, Field

STOP_TEXT = "<end of turn>"
NO_TEXT = "<no text>"
_TAIL = 48


def readable(piece: bytes, stop: bool) -> str:
    """Describe what a token would write, short enough for one line.

    Args:
        piece: The bytes of the token, empty for an id the vocabulary does not
            describe.
        stop: Whether the id is one the model ends a turn with.

    Returns:
        A quoted rendering of the bytes, or a marker for a token writing none.
    """
    if stop:
        return STOP_TEXT
    if not piece:
        return NO_TEXT
    return json.dumps(piece.decode("utf-8", errors="replace"))


class Candidate(BaseModel):
    """One token the model wanted at one step.

    Attributes:
        token_id: The id the model scored.
        text: What writing it would print.
        score: The score the model gave it.
        legal: Whether the rule accepts it here.
        chosen: Whether it is the one the decoder acted on.
    """

    model_config = ConfigDict(frozen=True)

    token_id: int
    text: str
    score: float
    legal: bool = False
    chosen: bool = False

    @property
    def status(self) -> str:
        """Name what became of this token.

        Returns:
            "taken" for the one written, "allowed" for a legal token passed
            over, "blocked" for one the rule refused.
        """
        if self.chosen:
            return "taken"
        return "allowed" if self.legal else "blocked"


class Tracer(BaseModel):
    """Reports every step of a generation on stderr.

    Standard output stays clean, so a traced run can still be piped.

    Attributes:
        top_k: How many of the best-scoring tokens to show per step.
    """

    model_config = ConfigDict(frozen=True)

    top_k: int = Field(default=5, gt=0)

    def begin(self, label: str) -> None:
        """Announce the generation that is starting.

        Args:
            label: What is being written, such as "choosing a function".
        """
        print(f"trace: {label}" if label else "trace:", file=sys.stderr)

    def step(self, index: int, written: str, candidates: Sequence[Candidate]) -> None:
        """Report one step: the answer so far, then the best-scoring tokens.

        Args:
            index: Which step this is, counted from zero.
            written: The answer as it stands before this step.
            candidates: The best-scoring tokens, best first.
        """
        print(f"  step {index}  so far {json.dumps(_tail(written))}", file=sys.stderr)
        for candidate in candidates:
            line = (
                f"    {candidate.status:<8}{candidate.score:9.2f}"
                f"  id {candidate.token_id:>7}  {candidate.text}"
            )
            print(line, file=sys.stderr)

    def end(self, answer: str, reason: str) -> None:
        """Report how the generation finished.

        Args:
            answer: The text that was written.
            reason: Why it stopped there.
        """
        print(f"  done {json.dumps(answer)} ({reason})", file=sys.stderr)


def _tail(written: str) -> str:
    """Keep the end of a long answer, which is what the next step follows on.

    Args:
        written: The answer as it stands.

    Returns:
        The whole text, or its last characters behind an ellipsis.
    """
    if len(written) <= _TAIL:
        return written
    return f"...{written[-_TAIL:]}"
