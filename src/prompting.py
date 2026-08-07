"""Building the contexts the model is asked to continue.

Constrained decoding decides what the model *may* say; the prompt still decides
what it *wants* to say, and that is what the accuracy target depends on. Two
contexts are built here, one per stage: the first asks which function fits the
request, the second asks for that function's arguments.

How a conversation is laid out differs between models, and using a layout a
model was never trained on costs accuracy for nothing. :class:`ChatLayout` reads
the layout off the model's own vocabulary rather than assuming one, which is
what lets a model other than Qwen3 be driven without touching the code.
"""

from typing import Any, Sequence

from pydantic import BaseModel, ConfigDict

from .models import FunctionDefinition
from .tokenizer import BpeTokenizer

CHATML_START = "<|im_start|>"
CHATML_END = "<|im_end|>"
THINKING_OPEN = "<think>"
THINKING_CLOSE = "</think>"

_SELECTION_TASK = (
    "You match a user request to exactly one function from the list below.\n"
    "Answer with the name of the function, and nothing else."
)

#: Telling the model not to apply the function is what this stage lives or dies
#: on. Asked for the argument of ``fn_reverse_string`` on "Reverse the string
#: 'hello'", a helpful model answers ``olleh``; the answer wanted is ``hello``.
#: The line about patterns is the counterweight: a regex has to be written, not
#: copied, and without it the model copies the word "numbers" out of the request.
#: The line about quotes is a second counterweight: asked to copy ``Say "hello"``
#: the model rewrites the quotes as ``'``, since spelling a double quote inside a
#: JSON string costs it an escape it would rather not pay.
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
        turn_start: Marker opening a turn, empty when the model declares none.
        turn_end: Marker closing a turn.
        prelude: Text the assistant's turn opens with, such as the empty
            reasoning block Qwen3 uses to signal a direct answer.
    """

    model_config = ConfigDict(frozen=True)

    turn_start: str = CHATML_START
    turn_end: str = CHATML_END
    prelude: str = f"{THINKING_OPEN}\n\n{THINKING_CLOSE}\n\n"

    @classmethod
    def for_tokenizer(cls, tokenizer: BpeTokenizer) -> "ChatLayout":
        """Work out the layout a model wants from the markers it declares.

        A model that never learnt ``<|im_start|>`` would read it as literal text,
        so the markers are only used when its vocabulary holds them. The empty
        reasoning block is likewise only added by models that have one.

        Args:
            tokenizer: Tokenizer holding the model's vocabulary.

        Returns:
            The layout to render contexts with.
        """
        speaks_chatml = all(tokenizer.special_id(marker) is not None for marker in (CHATML_START, CHATML_END))
        thinks = all(tokenizer.special_id(marker) is not None for marker in (THINKING_OPEN, THINKING_CLOSE))
        return cls(
            turn_start=CHATML_START if speaks_chatml else "",
            turn_end=CHATML_END if speaks_chatml else "",
            prelude=f"{THINKING_OPEN}\n\n{THINKING_CLOSE}\n\n" if thinks else "",
        )

    def render(self, system: str, user: str) -> str:
        """Lay a system message and a user message out for this model.

        Args:
            system: Instructions describing the task.
            user: The request to answer.

        Returns:
            The full context, ending where the assistant's answer begins.
        """
        if not self.turn_start:
            return f"{system}\n\nRequest: {user}\nAnswer: {self.prelude}"
        return (
            f"{self.turn_start}system\n{system}{self.turn_end}\n"
            f"{self.turn_start}user\n{user}{self.turn_end}\n"
            f"{self.turn_start}assistant\n{self.prelude}"
        )


def describe_signature(definition: FunctionDefinition) -> str:
    """Render a function the way a type-annotated signature reads.

    Args:
        definition: The function to describe.

    Returns:
        A single line such as ``fn_add_numbers(a: number, b: number)``.
    """
    parameters = ", ".join(f"{name}: {parameter.type.value}" for name, parameter in definition.parameters.items())
    return f"{definition.name}({parameters})"


def selection_prompt(
    definitions: Sequence[FunctionDefinition],
    request: str,
    layout: Any = None,
) -> str:
    """Build the context asking which function answers *request*.

    Args:
        definitions: Every function that may be chosen.
        request: The natural-language request.
        layout: Conversation layout to render with; ``None`` means the default.

    Returns:
        The context to continue with a function name.
    """
    catalogue = "\n".join(
        f"- {describe_signature(definition)}: {definition.description}" for definition in definitions
    )
    return (layout or ChatLayout()).render(f"{_SELECTION_TASK}\n\nFunctions:\n{catalogue}", request)


def arguments_prompt(definition: FunctionDefinition, request: str, layout: Any = None) -> str:
    """Build the context asking for the arguments of one chosen function.

    Args:
        definition: The function whose arguments are wanted.
        request: The natural-language request.
        layout: Conversation layout to render with; ``None`` means the default.

    Returns:
        The context to continue with a JSON object.
    """
    if definition.parameters:
        parameters = "\n".join(
            f"- {name}: {parameter.type.value}" for name, parameter in definition.parameters.items()
        )
    else:
        parameters = "- none"
    system = (
        f"{_ARGUMENTS_TASK}\n\n"
        f"Function: {describe_signature(definition)}\n"
        f"Purpose: {definition.description}\n"
        f"Parameters:\n{parameters}"
    )
    return (layout or ChatLayout()).render(system, request)
