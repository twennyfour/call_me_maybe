"""Tests for the constrained generation loop.

The guarantee under test is that the output is valid whatever the model says.
Rather than trust a real model to behave, these use logits that are random, and
logits deliberately rigged to favour the tokens that would break the structure.
"""

import json
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

from src.decoder import ConstrainedDecoder, DecoderError
from src.grammar import ChoiceConstraint, TemplateConstraint
from src.models import JsonType, ParameterDefinition
from src.tokenizer import BpeTokenizer, byte_to_unicode

#: What each declared type may parse back to straight out of the decoder. A
#: ``number`` is allowed to arrive as ``16`` here: the grammar permits an integer
#: literal on purpose, and turning it into a float is the pipeline's job.
PYTHON_TYPES: Dict[str, Tuple[type, ...]] = {
    "number": (int, float),
    "integer": (int,),
    "string": (str,),
    "boolean": (bool,),
}


class RandomLogits:
    """A model whose opinion is pure noise, so only the constraint shapes output."""

    def __init__(self, size: int, seed: int) -> None:
        """Seed the generator.

        Args:
            size: Vocabulary size to score.
            seed: Seed making the run reproducible.
        """
        self._size = size
        self._rng = np.random.default_rng(seed)
        self.calls = 0

    def get_logits_from_input_ids(self, input_ids: List[int]) -> List[float]:
        """Score every token at random.

        Args:
            input_ids: Context, ignored.

        Returns:
            One score per token.
        """
        self.calls += 1
        return [float(value) for value in self._rng.normal(size=self._size)]


class HostileLogits:
    """A model that always wants the characters most likely to break the JSON."""

    def __init__(self, tokenizer: BpeTokenizer, size: int) -> None:
        """Pick out the tokens worth favouring.

        Args:
            tokenizer: Source of the vocabulary.
            size: Vocabulary size to score.
        """
        self._size = size
        wanted = ('"', "{", "}", ",", ":", "e", "null", "true")
        self._favoured = [tokenizer.vocab[piece] for piece in wanted if piece in tokenizer.vocab]

    def get_logits_from_input_ids(self, input_ids: List[int]) -> List[float]:
        """Score the structure-breaking tokens far above everything else.

        Args:
            input_ids: Context, ignored.

        Returns:
            One score per token.
        """
        scores = np.full(self._size, -10.0)
        scores[self._favoured] = 50.0
        return [float(value) for value in scores]


def schemas() -> List[Dict[str, ParameterDefinition]]:
    """List the parameter shapes worth generating under test.

    Returns:
        Declarations covering every scalar type, several parameters, and none.
    """
    def declare(**types: str) -> Dict[str, ParameterDefinition]:
        """Build a parameter mapping from plain type names.

        Args:
            **types: Parameter name to declared JSON type.

        Returns:
            The declarations.
        """
        return {name: ParameterDefinition.model_validate({"type": declared}) for name, declared in types.items()}

    return [
        declare(a="number", b="number"),
        declare(n="integer"),
        declare(s="string"),
        declare(flag="boolean"),
        declare(source_string="string", regex="string", replacement="string"),
        declare(principal="number", rate="number", years="integer"),
        {},
    ]


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_output_is_always_valid_whatever_the_model_says(tokenizer: BpeTokenizer, seed: int) -> None:
    """Random logits must still yield parseable, schema-shaped JSON.

    Args:
        tokenizer: Vocabulary fixture.
        seed: Seed for the noise.
    """
    size = tokenizer.vocab_size
    decoder = ConstrainedDecoder(llm=RandomLogits(size, seed), tokenizer=tokenizer, max_new_tokens=400)
    for schema in schemas():
        emitted = decoder.generate([1, 2, 3], TemplateConstraint.for_parameters(schema, 24))
        parsed = json.loads(emitted.decode("utf-8"))
        assert list(parsed) == list(schema)
        for name, declaration in schema.items():
            declared = declaration.type.value
            expected = PYTHON_TYPES[declared]
            assert isinstance(parsed[name], expected), (name, parsed[name])
            if declared != "boolean":
                assert not isinstance(parsed[name], bool), (name, parsed[name])


def test_output_survives_a_model_pushing_for_broken_json(tokenizer: BpeTokenizer) -> None:
    """Even logits chosen to break the structure cannot break it.

    Args:
        tokenizer: Vocabulary fixture.
    """
    llm = HostileLogits(tokenizer, tokenizer.vocab_size)
    decoder = ConstrainedDecoder(llm=llm, tokenizer=tokenizer, max_new_tokens=400)
    for schema in schemas():
        emitted = decoder.generate([1], TemplateConstraint.for_parameters(schema, 24))
        assert json.loads(emitted.decode("utf-8")) is not None


def test_generated_name_is_always_one_that_was_declared(tokenizer: BpeTokenizer) -> None:
    """Stage one can pick freely, but only among the declared names.

    Args:
        tokenizer: Vocabulary fixture.
    """
    names = ["fn_add_numbers", "fn_greet", "fn_is_even"]
    for seed in range(6):
        decoder = ConstrainedDecoder(llm=RandomLogits(tokenizer.vocab_size, seed), tokenizer=tokenizer)
        assert decoder.generate([1], ChoiceConstraint(choices=names)).decode("utf-8") in names


class Speller:
    """A model spelling one fixed answer out, then asking to stop.

    Once the answer is written it scores the token emitting nothing above all
    others, which is what a real model does with its end-of-turn marker.
    """

    def __init__(self, tokenizer: BpeTokenizer, answer: str, stop: int) -> None:
        """Work out which token to demand at each step.

        Args:
            tokenizer: Source of the vocabulary.
            answer: Text the model insists on spelling, one byte per step.
            stop: Id of a token that emits no text.
        """
        self._size = tokenizer.vocab_size
        table = byte_to_unicode()
        self._wanted = [tokenizer.vocab[table[byte]] for byte in answer.encode("utf-8")]
        self._stop = stop
        self.calls = 0

    def get_logits_from_input_ids(self, input_ids: List[int]) -> List[float]:
        """Score the next character of the answer above everything else.

        Args:
            input_ids: Context, ignored.

        Returns:
            One score per token.
        """
        scores: Any = np.full(self._size, 0.0)
        scores[self._wanted[self.calls] if self.calls < len(self._wanted) else self._stop] = 99.0
        self.calls += 1
        return [float(value) for value in scores]


@pytest.mark.parametrize("wanted", ["fn_get", "fn_get_square_root"])
def test_a_name_holding_another_does_not_hide_it(tokenizer: BpeTokenizer, wanted: str) -> None:
    """Whether to stop at a shorter name must be the model's call, not the trie's.

    Args:
        tokenizer: Vocabulary fixture.
        wanted: The name the model is rigged to spell.
    """
    stop = tokenizer.special_id("<|end|>")
    assert stop is not None

    decoder = ConstrainedDecoder(llm=Speller(tokenizer, wanted, stop), tokenizer=tokenizer)
    constraint = ChoiceConstraint(choices=["fn_get", "fn_get_square_root"])
    assert decoder.generate([1], constraint).decode("utf-8") == wanted


def test_a_finished_template_needs_no_further_word_from_the_model(tokenizer: BpeTokenizer) -> None:
    """A closed parameter object is done, whatever the model would say next.

    Args:
        tokenizer: Vocabulary fixture.
    """
    stop = tokenizer.special_id("<|end|>")
    assert stop is not None

    llm = Speller(tokenizer, "{}", stop)
    decoder = ConstrainedDecoder(llm=llm, tokenizer=tokenizer)
    emitted = decoder.generate([1], TemplateConstraint.for_parameters({}))

    assert emitted == b"{}"
    assert llm.calls == 2, "one step per emitted byte, and none spent asking whether to stop"


def test_shortlist_is_a_shortcut_and_not_an_approximation(tokenizer: BpeTokenizer) -> None:
    """Looking at the best few tokens must give the same answer as looking at all.

    Args:
        tokenizer: Vocabulary fixture.
    """
    schema = {"a": ParameterDefinition(type=JsonType.NUMBER), "s": ParameterDefinition(type=JsonType.STRING)}
    constraint = TemplateConstraint.for_parameters(schema, 24)
    narrow = ConstrainedDecoder(llm=RandomLogits(tokenizer.vocab_size, 5), tokenizer=tokenizer, top_k=1)
    wide = ConstrainedDecoder(
        llm=RandomLogits(tokenizer.vocab_size, 5), tokenizer=tokenizer, top_k=tokenizer.vocab_size
    )
    assert narrow.generate([1], constraint) == wide.generate([1], constraint)


def test_running_out_of_budget_is_reported_not_crashed(tokenizer: BpeTokenizer) -> None:
    """An answer that will not fit must raise, so the caller can fall back.

    Args:
        tokenizer: Vocabulary fixture.
    """
    decoder = ConstrainedDecoder(llm=RandomLogits(tokenizer.vocab_size, 0), tokenizer=tokenizer, max_new_tokens=2)
    with pytest.raises(DecoderError):
        decoder.generate([1], TemplateConstraint.for_parameters({"s": ParameterDefinition(type=JsonType.STRING)}))


def test_special_tokens_are_never_selected(tokenizer: BpeTokenizer) -> None:
    """A token emitting no text could be chosen forever without progressing.

    Args:
        tokenizer: Vocabulary fixture.
    """
    special = tokenizer.special_id("<|end|>")
    assert special is not None

    class OnlyWantsTheSpecialToken:
        """A model convinced the answer is a token that emits nothing."""

        def get_logits_from_input_ids(self, input_ids: List[int]) -> List[float]:
            """Score the special token above all others.

            Args:
                input_ids: Context, ignored.

            Returns:
                One score per token.
            """
            scores: Any = np.full(tokenizer.vocab_size, 0.0)
            scores[special] = 99.0
            return [float(value) for value in scores]

    decoder = ConstrainedDecoder(llm=OnlyWantsTheSpecialToken(), tokenizer=tokenizer, max_new_tokens=40)
    schema = {"n": ParameterDefinition(type=JsonType.INTEGER)}
    emitted = decoder.generate([1], TemplateConstraint.for_parameters(schema))
    assert json.loads(emitted.decode("utf-8")).keys() == {"n"}
