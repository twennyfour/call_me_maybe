"""Tests for the two questions the model is asked.

Wording is not something a test can judge, but the parts that must be there can
be checked: the markers the model was trained on, every function it may pick
from, and every parameter it has to fill in.
"""

from typing import List

from src.models import FunctionDefinition
from src.prompting import arguments_prompt, render, selection_prompt, signature


def test_a_conversation_carries_the_markers_and_ends_on_the_answer() -> None:
    """The layout is the one the model expects, stopping where it must write."""
    written = render("do this", "Greet shrek")

    assert written.startswith("<|im_start|>system\ndo this<|im_end|>")
    assert "<|im_start|>user\nGreet shrek<|im_end|>" in written
    assert written.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_a_signature_shows_the_parameters_and_their_types(definitions: List[FunctionDefinition]) -> None:
    """Functions are described the way an annotated signature reads."""
    assert signature(definitions[0]) == "fn_add_numbers(a: number, b: number)"
    assert signature(definitions[1]) == "fn_greet(name: string)"


def test_the_first_question_lists_every_function(definitions: List[FunctionDefinition]) -> None:
    """The model can only choose from what it is shown."""
    written = selection_prompt(definitions, "Greet shrek")

    assert "Greet shrek" in written
    for definition in definitions:
        assert definition.name in written
        assert definition.description in written


def test_the_second_question_describes_only_the_chosen_function(
    definitions: List[FunctionDefinition],
) -> None:
    """Once the function is chosen, the other ones are none of the model's business."""
    written = arguments_prompt(definitions[1], "Greet shrek")

    assert "fn_greet" in written
    assert "fn_add_numbers" not in written
    assert "- name: string" in written


def test_a_function_without_parameters_says_so() -> None:
    """An empty parameter list is spelled out rather than left blank."""
    written = arguments_prompt(FunctionDefinition(name="fn_now"), "What time is it?")

    assert "- none" in written
