"""Tests for the two questions the model is asked.

Wording is not something a test can judge, but the parts that must be there can
be checked: the layout the model expects, every function it may pick from, and
every parameter it has to fill in.
"""

from typing import Any, Dict, Iterable, List

import numpy as np

from src.models import FunctionDefinition
from src.prompting import ChatLayout, arguments_prompt, selection_prompt, signature, stop_token_ids


class ModelKnowing:
    """A model that knows some markers as single tokens and not others.

    Attributes:
        ids: The id every known marker encodes to, one each.
    """

    def __init__(self, markers: Iterable[str]) -> None:
        """Set up the fake.

        Args:
            markers: The markers this model was trained on.
        """
        self.ids: Dict[str, int] = {marker: 1000 + rank for rank, marker in enumerate(markers)}

    def encode(self, text: str) -> Any:
        """Encode text, as one token when it is a marker this model knows.

        Args:
            text: The text to encode.

        Returns:
            The ids, shaped the way the real SDK shapes them.
        """
        ids = [self.ids[text]] if text in self.ids else list(text.encode("utf-8"))
        return np.asarray([ids], dtype=np.int64)


def test_a_conversation_carries_the_markers_and_ends_on_the_answer() -> None:
    """The layout is the one the model expects, stopping where it must write."""
    written = ChatLayout().render("do this", "Greet shrek")

    assert written.startswith("<|im_start|>system\ndo this<|im_end|>")
    assert "<|im_start|>user\nGreet shrek<|im_end|>" in written
    assert written.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_the_layout_is_read_off_the_model() -> None:
    """A model gets the markers it knows, and only those."""
    qwen = ChatLayout.for_model(ModelKnowing(["<|im_start|>", "<|im_end|>", "<think>", "</think>"]))
    chatty = ChatLayout.for_model(ModelKnowing(["<|im_start|>", "<|im_end|>"]))
    plain = ChatLayout.for_model(ModelKnowing([]))

    assert qwen.turn_start == "<|im_start|>" and "<think>" in qwen.prelude
    assert chatty.turn_start == "<|im_start|>" and chatty.prelude == ""
    assert plain.turn_start == "" and plain.prelude == ""


def test_the_ending_markers_are_read_off_the_model() -> None:
    """The ids a turn may end on are the markers this model really knows."""
    qwen = ModelKnowing(["<|im_end|>", "<|endoftext|>"])
    chatty = ModelKnowing(["<|im_end|>"])

    assert stop_token_ids(qwen) == (qwen.ids["<|im_end|>"], qwen.ids["<|endoftext|>"])
    assert stop_token_ids(chatty) == (chatty.ids["<|im_end|>"],)
    assert stop_token_ids(ModelKnowing([])) == ()


def test_a_model_without_markers_is_asked_in_plain_text() -> None:
    """Writing markers a model never learnt would only be noise to it."""
    written = ChatLayout.for_model(ModelKnowing([])).render("do this", "Greet shrek")

    assert "<|im_start|>" not in written
    assert written == "do this\n\nRequest: Greet shrek\nAnswer: "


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
