"""Building the contexts the model is asked to continue.

Constrained decoding decides what the model *may* say; the prompt still decides
what it *wants* to say, and that is what the accuracy target depends on. Two
contexts are built here, one per stage: the first asks which function fits the
request, the second asks for that function's arguments.

Both follow the chat layout Qwen3 was trained on, including the empty
``<think></think>`` block that marks a direct answer. Matching the training
layout costs nothing and keeps the model in familiar territory.
"""

from typing import Sequence

from .models import FunctionDefinition

_TURN_START = "<|im_start|>"
_TURN_END = "<|im_end|>"
_NO_THINKING = "<think>\n\n</think>\n\n"

_SELECTION_TASK = (
    "You match a user request to exactly one function from the list below.\n"
    "Answer with the name of the function, and nothing else."
)

#: Telling the model not to apply the function is what this stage lives or dies
#: on. Asked for the argument of ``fn_reverse_string`` on "Reverse the string
#: 'hello'", a helpful model answers ``olleh``; the answer wanted is ``hello``.
_ARGUMENTS_TASK = (
    "You extract the arguments of a function call from a user request.\n"
    "The function has already been chosen; your only job is to fill in its parameters.\n"
    "Copy each value out of the request exactly as it appears there. Never apply the\n"
    "function, never compute a result, never answer the request itself.\n"
    "A parameter that asks for a pattern or an expression is written, not copied:\n"
    "supply the one that matches what the request describes.\n"
    "Answer with a JSON object holding every parameter, and nothing else."
)


def render_chat(system: str, user: str) -> str:
    """Lay a system message and a user message out as a chat the model continues.

    Args:
        system: Instructions describing the task.
        user: The request to answer.

    Returns:
        The full context, ending where the assistant's answer begins.
    """
    return (
        f"{_TURN_START}system\n{system}{_TURN_END}\n"
        f"{_TURN_START}user\n{user}{_TURN_END}\n"
        f"{_TURN_START}assistant\n{_NO_THINKING}"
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


def selection_prompt(definitions: Sequence[FunctionDefinition], request: str) -> str:
    """Build the context asking which function answers *request*.

    Args:
        definitions: Every function that may be chosen.
        request: The natural-language request.

    Returns:
        The context to continue with a function name.
    """
    catalogue = "\n".join(
        f"- {describe_signature(definition)}: {definition.description}" for definition in definitions
    )
    return render_chat(f"{_SELECTION_TASK}\n\nFunctions:\n{catalogue}", request)


def arguments_prompt(definition: FunctionDefinition, request: str) -> str:
    """Build the context asking for the arguments of one chosen function.

    Args:
        definition: The function whose arguments are wanted.
        request: The natural-language request.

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
    return render_chat(system, request)
