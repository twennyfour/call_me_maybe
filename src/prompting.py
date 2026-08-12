"""Writing the two questions the model is asked.

The rules in grammar.py decide what the model may say; the wording here decides
what it wants to say, and that is what accuracy depends on. The layout is the
one Qwen3 was trained on: turns wrapped in ChatML markers, and an empty
reasoning block so the model answers straight away instead of thinking aloud.
"""

from typing import Sequence

from .models import FunctionDefinition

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


def render(system: str, request: str) -> str:
    """Lay out one conversation, up to where the answer begins.

    Args:
        system: The instructions describing the task.
        request: The user request to answer.

    Returns:
        The text the model is asked to continue.
    """
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{request}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def signature(definition: FunctionDefinition) -> str:
    """Describe a function the way an annotated signature reads.

    Args:
        definition: The function to describe.

    Returns:
        A line such as "fn_add_numbers(a: number, b: number)".
    """
    parameters = ", ".join(f"{name}: {parameter.type.value}" for name, parameter in definition.parameters.items())
    return f"{definition.name}({parameters})"


def selection_prompt(definitions: Sequence[FunctionDefinition], request: str) -> str:
    """Build the question asking which function answers the request.

    Args:
        definitions: Every function that may be chosen.
        request: The user request.

    Returns:
        The text the model is asked to continue with a function name.
    """
    catalogue = "\n".join(f"- {signature(definition)}: {definition.description}" for definition in definitions)
    return render(f"{_SELECTION_TASK}\n\nFunctions:\n{catalogue}", request)


def arguments_prompt(definition: FunctionDefinition, request: str) -> str:
    """Build the question asking for the arguments of the chosen function.

    Args:
        definition: The function whose arguments are wanted.
        request: The user request.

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
    return render(system, request)
