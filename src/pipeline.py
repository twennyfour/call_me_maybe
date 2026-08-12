"""Answering the prompts: pick the function, then fill in its arguments.

Every prompt takes two constrained generations. The first is written under a
rule that only allows the declared function names, so the answer is always a
real function. The second is written under a rule built from that function's
parameters, so the answer is always a JSON object of the right shape and types.

A prompt that fails anyway falls back to a call with empty values, because the
results file has to hold exactly one entry per prompt.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field

from .decoder import ConstrainedDecoder
from .grammar import Choice, parameters_template
from .io_utils import warn
from .models import FunctionCall, FunctionDefinition, JsonType
from .prompting import arguments_prompt, selection_prompt
from .vocab import load_token_bytes

_EMPTY_VALUES: Dict[JsonType, Any] = {
    JsonType.STRING: "",
    JsonType.NUMBER: 0.0,
    JsonType.INTEGER: 0,
    JsonType.BOOLEAN: False,
}


class PipelineError(Exception):
    """Raised when the model cannot be loaded."""


class Pipeline(BaseModel):
    """Turns prompts into function calls.

    Attributes:
        decoder: The constrained generation loop to drive.
        definitions: Every function that may be chosen.
        verbose: Whether to report each answer on stderr.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    decoder: ConstrainedDecoder
    definitions: Tuple[FunctionDefinition, ...] = Field(min_length=1)
    verbose: bool = False

    def run(self, prompts: Sequence[str]) -> List[FunctionCall]:
        """Answer every prompt, in order.

        Args:
            prompts: The requests to answer.

        Returns:
            One call per prompt.
        """
        calls = []
        for index, prompt in enumerate(prompts, start=1):
            call = self.answer(prompt)
            if self.verbose:
                print(f"[{index}/{len(prompts)}] {call.name} {call.parameters}", file=sys.stderr)
            calls.append(call)
        return calls

    def answer(self, prompt: str) -> FunctionCall:
        """Answer one prompt, falling back rather than failing.

        Args:
            prompt: The request to answer.

        Returns:
            The call to write to the results file.
        """
        definition = self.definitions[0]
        try:
            definition = self._choose_function(prompt)
            parameters = self._extract_arguments(definition, prompt)
        except Exception as error:  # noqa: BLE001 - one bad prompt must not end the run
            warn(f"falling back to empty arguments for {prompt!r}: {error}")
            parameters = {name: _EMPTY_VALUES[p.type] for name, p in definition.parameters.items()}
        return FunctionCall(prompt=prompt, name=definition.name, parameters=parameters)

    def _choose_function(self, prompt: str) -> FunctionDefinition:
        """Ask the model which function answers the prompt.

        Args:
            prompt: The request to answer.

        Returns:
            The chosen function, which is always one of the declared ones.
        """
        names = tuple(definition.name for definition in self.definitions)
        chosen = self.decoder.generate(selection_prompt(self.definitions, prompt), Choice(options=names))
        return next(definition for definition in self.definitions if definition.name == chosen)

    def _extract_arguments(self, definition: FunctionDefinition, prompt: str) -> Dict[str, Any]:
        """Ask the model for the arguments of the chosen function.

        Args:
            definition: The function whose arguments are wanted.
            prompt: The request to answer.

        Returns:
            The arguments, one per declared parameter.
        """
        written = self.decoder.generate(
            arguments_prompt(definition, prompt),
            parameters_template(definition.parameters),
        )
        values: Dict[str, Any] = json.loads(written)
        return {name: _as_type(values[name], parameter.type) for name, parameter in definition.parameters.items()}


def build_pipeline(
    definitions: Sequence[FunctionDefinition],
    verbose: bool = False,
) -> Pipeline:
    """Load the model and assemble everything needed to answer prompts.

    Args:
        definitions: Every function that may be chosen.
        verbose: Whether to report each answer on stderr.

    Returns:
        The ready pipeline.

    Raises:
        PipelineError: If the model or its vocabulary cannot be loaded.
    """
    llm = _load_model()
    try:
        table = load_token_bytes(Path(llm.get_path_to_vocab_file()))
    except (OSError, ValueError) as error:
        raise PipelineError(f"the vocabulary could not be read: {error}") from None

    decoder = ConstrainedDecoder(llm=llm, token_bytes=tuple(table))
    return Pipeline(decoder=decoder, definitions=tuple(definitions), verbose=verbose)


def _load_model() -> Any:
    """Load the language model on the fastest device that works.

    The graphics card comes first, then whatever the SDK picks by itself, then
    the processor. The card is asked for by number: plain "cuda" makes the SDK
    spread the weights across devices, which needs a package we do not have.

    Returns:
        The loaded model.

    Raises:
        PipelineError: If no device works.
    """
    from llm_sdk import Small_LLM_Model

    failure = "no device was tried"
    for device in ("cuda:0", None, "cpu"):
        try:
            return Small_LLM_Model() if device is None else Small_LLM_Model(device=device)
        except Exception as error:  # noqa: BLE001 - any failure here is worth another device
            failure = str(error)
    raise PipelineError(f"the model could not be loaded: {failure}")


def _as_type(value: Any, parameter_type: JsonType) -> Any:
    """Give a generated value the exact Python type its parameter declares.

    The rules already guarantee the shape, so this only turns a number written
    without a decimal point, such as 16, into 16.0 where a number is expected.

    Args:
        value: The value read back from the generated JSON.
        parameter_type: The declared type of the parameter.

    Returns:
        The value, converted.
    """
    if parameter_type is JsonType.NUMBER:
        return float(value)
    if parameter_type is JsonType.INTEGER:
        return int(value)
    if parameter_type is JsonType.BOOLEAN:
        return bool(value)
    return str(value)
