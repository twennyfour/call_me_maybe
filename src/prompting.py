"""Writing the two questions the model is asked.

The rules in grammar.py decide what the model may say; the wording here decides
what it wants to say, and that is what accuracy depends on.

How a conversation is written out differs between models, and using a layout a
model was never trained on costs accuracy for nothing. So the layout is read off
the model itself rather than assumed: a marker it really knows comes back from
its tokenizer as a single token, and one it has never seen does not.
"""

from typing import Any, Optional, Sequence

from pydantic import BaseModel, ConfigDict

from .models import FunctionDefinition

CHAT_START = "<|im_start|>"
CHAT_END = "<|im_end|>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
PRELUDE = f"{THINK_OPEN}\n\n{THINK_CLOSE}\n\n"

_SELECTION_TASK = (
    "You match a user request to exactly one function from the list below.\n"
    "Answer with the name of the function, and nothing else."
)

# Telling the model not to apply the function is what this question lives or
# dies on. Asked for the argument of fn_reverse_string on "Reverse the string
# 'hello'", a helpful model answers olleh; the answer wanted is hello. The line
# about patterns is the counterweight: a regex has to be written, not copied,
# and without it the model copies the word "numbers" out of the request. The
# line about quotes is a second counterweight: asked to copy Say "hello" the
# model rewrites the quotes as ', since spelling a double quote inside a JSON
# string costs it an escape it would rather not pay.
_ARGUMENTS_TASK = (
    "You extract the arguments of a function call from a user request.\n"
    "The function has already been chosen; your only job is to fill in its parameters.\n"
    "Copy each value out of the request exactly as it appears there. Never apply the\n"
    "function, never compute a result, never answer the request itself.\n"
    "Punctuation inside a value is part of the value: a quote character in the request\n"
    "stays that same character in the answer, a double quote written as \\\".\n"
    "A parameter that asks for a pattern or an expression is written, not copied:\n"
    "supply the one that matches what the request describes.\n"
    "Answer with a JSON object holding every parameter, and nothing else."
)


class ChatLayout(BaseModel):
    """How one model expects a conversation to be written out.

    Attributes:
        turn_start: The marker opening a turn, empty for a model that has none.
        turn_end: The marker closing a turn.
        prelude: What the answer opens with, such as the empty reasoning block
            Qwen3 uses to say it is answering straight away.
    """

    model_config = ConfigDict(frozen=True)

    turn_start: str = CHAT_START
    turn_end: str = CHAT_END
    prelude: str = PRELUDE

    @classmethod
    def for_model(cls, llm: Any) -> "ChatLayout":
        """Work out the layout from the markers the model actually knows.

        A marker the model never learnt would be read as ordinary text, so it
        is only used when the model turns it into one token of its own.

        Args:
            llm: The model to ask.

        Returns:
            The layout to write its contexts with.
        """
        chats = _is_one_token(llm, CHAT_START) and _is_one_token(llm, CHAT_END)
        thinks = _is_one_token(llm, THINK_OPEN) and _is_one_token(llm, THINK_CLOSE)
        return cls(
            turn_start=CHAT_START if chats else "",
            turn_end=CHAT_END if chats else "",
            prelude=PRELUDE if thinks else "",
        )

    def render(self, system: str, request: str) -> str:
        """Lay out one conversation, up to where the answer begins.

        Args:
            system: The instructions describing the task.
            request: The user request to answer.

        Returns:
            The text the model is asked to continue.
        """
        if not self.turn_start:
            return f"{system}\n\nRequest: {request}\nAnswer: {self.prelude}"
        return (
            f"{self.turn_start}system\n{system}{self.turn_end}\n"
            f"{self.turn_start}user\n{request}{self.turn_end}\n"
            f"{self.turn_start}assistant\n{self.prelude}"
        )


def _is_one_token(llm: Any, marker: str) -> bool:
    """Tell whether the model knows a marker as a token of its own.

    Args:
        llm: The model to ask.
        marker: The text to encode.

    Returns:
        True if the marker encodes to exactly one token.
    """
    try:
        return len(llm.encode(marker)[0].tolist()) == 1
    except Exception:  # noqa: BLE001 - a model that cannot encode it does not know it
        return False


def signature(definition: FunctionDefinition) -> str:
    """Describe a function the way an annotated signature reads.

    Args:
        definition: The function to describe.

    Returns:
        A line such as "fn_add_numbers(a: number, b: number)".
    """
    parameters = ", ".join(f"{name}: {parameter.type.value}" for name, parameter in definition.parameters.items())
    return f"{definition.name}({parameters})"


def selection_prompt(
    definitions: Sequence[FunctionDefinition],
    request: str,
    layout: Optional[ChatLayout] = None,
) -> str:
    """Build the question asking which function answers the request.

    Args:
        definitions: Every function that may be chosen.
        request: The user request.
        layout: The layout to write with, or None for the default one.

    Returns:
        The text the model is asked to continue with a function name.
    """
    catalogue = "\n".join(f"- {signature(definition)}: {definition.description}" for definition in definitions)
    return (layout or ChatLayout()).render(f"{_SELECTION_TASK}\n\nFunctions:\n{catalogue}", request)


def arguments_prompt(
    definition: FunctionDefinition,
    request: str,
    layout: Optional[ChatLayout] = None,
) -> str:
    """Build the question asking for the arguments of the chosen function.

    Args:
        definition: The function whose arguments are wanted.
        request: The user request.
        layout: The layout to write with, or None for the default one.

    Returns:
        The text the model is asked to continue with a JSON object.
    """
    parameters = "\n".join(f"- {name}: {parameter.type.value}" for name, parameter in definition.parameters.items())
    system = (
        f"{_ARGUMENTS_TASK}\n\n"
        f"Function: {signature(definition)}\n"
        f"Purpose: {definition.description}\n"
        f"Parameters:\n{parameters or '- none'}"
    )
    return (layout or ChatLayout()).render(system, request)
