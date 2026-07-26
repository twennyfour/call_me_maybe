"""Turning prompts into function calls, one prompt at a time.

The pipeline runs two constrained generations per request. The first picks the
function name out of a trie of the declared names, so the choice is the model's
and can still only ever be a real function. The second fills that function's
parameter object under the schema, so the arguments are the model's and can
still only ever have the declared shape and types.

Nothing here can raise its way out: a request the model cannot answer falls back
to a well-typed placeholder call, because the output file must hold one entry per
prompt no matter what. That net is deliberately wide, since a GPU running out of
memory half way through should cost one prompt rather than the other ten.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field

from .decoder import ConstrainedDecoder, LogitsProvider
from .grammar import ChoiceConstraint, TemplateConstraint
from .models import FunctionCall, FunctionDefinition, JsonType
from .prompting import ChatLayout, arguments_prompt, selection_prompt
from .tokenizer import BpeTokenizer, TokenizerError

DEFAULT_MAX_STRING_BYTES = 512
DEFAULT_MAX_NEW_TOKENS = 256

#: Devices to try, best first. ``"cuda:0"`` names the same hardware as ``"cuda"``
#: but is not the literal string the SDK reacts to by sharding the weights, so
#: the model reaches the GPU through a plain move and no extra package is
#: required. ``None`` means letting the SDK choose, which is what an Apple
#: machine needs to reach its own accelerator.
_DEVICE_PREFERENCE: Tuple[Optional[str], ...] = ("cuda:0", None, "cpu")

_PLACEHOLDERS: Dict[JsonType, Any] = {
    JsonType.STRING: "",
    JsonType.NUMBER: 0.0,
    JsonType.INTEGER: 0,
    JsonType.BOOLEAN: False,
    JsonType.ARRAY: [],
    JsonType.OBJECT: {},
}


class PipelineError(Exception):
    """Raised when the model or its vocabulary cannot be loaded."""


class Pipeline(BaseModel):
    """Answers requests with function calls, under constraint at every step.

    Attributes:
        decoder: Constrained generation loop to drive.
        definitions: Functions the model may choose from.
        layout: How this model expects a conversation to be written out.
        max_string_bytes: Length after which a generated string must close.
        verbose: Whether to report progress on stderr.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    decoder: ConstrainedDecoder
    definitions: List[FunctionDefinition] = Field(min_length=1)
    layout: ChatLayout = Field(default_factory=ChatLayout)
    max_string_bytes: int = Field(default=DEFAULT_MAX_STRING_BYTES, ge=1)
    verbose: bool = False

    def run(self, prompts: Sequence[str]) -> List[FunctionCall]:
        """Answer every prompt, in order.

        Args:
            prompts: The natural-language requests.

        Returns:
            One function call per prompt, in the same order.
        """
        results: List[FunctionCall] = []
        for index, prompt in enumerate(prompts, start=1):
            started = time.perf_counter()
            call = self.answer(prompt)
            if self.verbose:
                elapsed = time.perf_counter() - started
                print(
                    f"[{index}/{len(prompts)}] {elapsed:5.1f}s  {call.name}({json.dumps(call.parameters)})",
                    file=sys.stderr,
                )
            results.append(call)
        return results

    def answer(self, prompt: str) -> FunctionCall:
        """Answer a single prompt, falling back rather than failing.

        Args:
            prompt: The natural-language request.

        Returns:
            The function call to record for this prompt.
        """
        definition = self.definitions[0]
        try:
            chosen = self._generate(selection_prompt(self.definitions, prompt, self.layout), self._name_constraint())
            definition = self._definition_named(chosen.decode("utf-8")) or definition
        except Exception as error:  # noqa: BLE001 - one bad prompt must not end the run
            self._warn(f"could not choose a function for {prompt!r}: {_first_line(error)}")
            return self._placeholder(prompt, definition)

        constraint = TemplateConstraint.for_parameters(definition.parameters, self.max_string_bytes)
        try:
            emitted = self._generate(arguments_prompt(definition, prompt, self.layout), constraint)
            parameters = json.loads(emitted.decode("utf-8"))
        except Exception as error:  # noqa: BLE001 - fall back to a typed placeholder instead
            self._warn(f"could not extract arguments for {prompt!r}: {_first_line(error)}")
            return self._placeholder(prompt, definition)

        return FunctionCall(prompt=prompt, name=definition.name, parameters=_coerce(definition, parameters))

    def _generate(self, context: str, constraint: Any) -> bytes:
        """Continue *context* under *constraint*.

        Args:
            context: Chat context the model completes.
            constraint: Structure the answer must have.

        Returns:
            The generated bytes.
        """
        return self.decoder.generate(self.decoder.tokenizer.encode(context), constraint)

    def _name_constraint(self) -> ChoiceConstraint:
        """Build the constraint restricting generation to a declared name.

        Returns:
            A trie over every declared function name.
        """
        return ChoiceConstraint(choices=[definition.name for definition in self.definitions])

    def _definition_named(self, name: str) -> Optional[FunctionDefinition]:
        """Find the definition the model named.

        Args:
            name: Generated function name.

        Returns:
            The matching definition, or ``None`` if there is none.
        """
        return next((definition for definition in self.definitions if definition.name == name), None)

    def _placeholder(self, prompt: str, definition: FunctionDefinition) -> FunctionCall:
        """Build a well-typed call for a request that could not be answered.

        Args:
            prompt: The request, reproduced verbatim.
            definition: Function to name in the fallback call.

        Returns:
            A call whose arguments are the empty value of each declared type.
        """
        parameters = {name: _PLACEHOLDERS[parameter.type] for name, parameter in definition.parameters.items()}
        return FunctionCall(prompt=prompt, name=definition.name, parameters=parameters)

    def _warn(self, message: str) -> None:
        """Report a recovered failure on stderr.

        Args:
            message: Text to report.
        """
        print(f"warning: {message}", file=sys.stderr)


def _first_line(error: Exception, limit: int = 160) -> str:
    """Condense an exception into one short line.

    The libraries underneath raise messages several paragraphs long; a user
    reading a failed run wants the first sentence of each attempt, not all of them.

    Args:
        error: The exception to describe.
        limit: Maximum length of the result.

    Returns:
        The first line of the message, shortened if need be.
    """
    head = str(error).strip().splitlines()
    text = head[0] if head else error.__class__.__name__
    return text if len(text) <= limit else f"{text[:limit - 1]}…"


def _coerce(definition: FunctionDefinition, parameters: Dict[str, Any]) -> Dict[str, Any]:
    """Give every argument the Python type its declaration calls for.

    The grammar lets a ``number`` come out as ``16`` because that is what a model
    naturally writes; the declaration says it is a number, so it is written back
    out as ``16.0``. Anything that cannot be converted is left as generated
    rather than dropped, since a wrong-typed argument still beats a missing one.

    Args:
        definition: Declaration the arguments belong to.
        parameters: Arguments as generated.

    Returns:
        The arguments, retyped where the declaration asks for it.
    """
    converters = {JsonType.NUMBER: float, JsonType.INTEGER: int}
    retyped: Dict[str, Any] = {}
    for name, value in parameters.items():
        declaration = definition.parameters.get(name)
        converter = converters.get(declaration.type) if declaration else None
        try:
            retyped[name] = converter(value) if converter and not isinstance(value, bool) else value
        except (TypeError, ValueError):
            retyped[name] = value
    return retyped


def build_pipeline(
    definitions: List[FunctionDefinition],
    model_name: str,
    device: Optional[str] = None,
    verbose: bool = False,
    trace: bool = False,
) -> Pipeline:
    """Load the model and its vocabulary, and assemble a ready pipeline.

    Args:
        definitions: Functions the model may choose from.
        model_name: Identifier of the model to load.
        device: Device to pin the model to, or ``None`` to try the fastest
            one available and fall back until one works.
        verbose: Whether the pipeline should report progress.
        trace: Whether the decoder should report every generation step.

    Returns:
        The assembled pipeline.

    Raises:
        PipelineError: If the model or its vocabulary files cannot be loaded.
    """
    llm = _load_model(model_name, device, verbose)
    tokenizer = _load_tokenizer(llm)
    decoder = ConstrainedDecoder(
        llm=llm,
        tokenizer=tokenizer,
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        trace=trace,
    )
    layout = ChatLayout.for_tokenizer(tokenizer)
    if verbose:
        style = "chat markers" if layout.turn_start else "plain text"
        thinking = " with an empty reasoning block" if layout.prelude else ""
        print(f"prompting this model with {style}{thinking}", file=sys.stderr)
    return Pipeline(decoder=decoder, definitions=definitions, layout=layout, verbose=verbose)


def _load_model(model_name: str, device: Optional[str], verbose: bool) -> LogitsProvider:
    """Load the language model through the SDK, on the best device that works.

    Args:
        model_name: Identifier of the model to load.
        device: Device to insist on, or ``None`` to try each in turn.
        verbose: Whether to report which device was reached.

    Returns:
        The loaded model.

    Raises:
        PipelineError: If the SDK is unavailable or no device can host the model.
    """
    try:
        from llm_sdk import Small_LLM_Model
    except ImportError as error:
        raise PipelineError(f"the llm_sdk package is not installed: {error}") from None

    candidates = (device,) if device is not None else _DEVICE_PREFERENCE
    failures: List[str] = []
    for candidate in candidates:
        options = {} if candidate is None else {"device": candidate}
        try:
            llm: LogitsProvider = Small_LLM_Model(model_name=model_name, **options)
        except Exception as error:
            failures.append(f"{candidate or 'auto'}: {_first_line(error)}")
            continue
        if verbose:
            print(f"model '{model_name}' loaded on {candidate or 'auto'}", file=sys.stderr)
        return llm

    detail = "; ".join(failures)
    raise PipelineError(f"model '{model_name}' could not be loaded on any device ({detail})")


def _load_tokenizer(llm: Any) -> BpeTokenizer:
    """Rebuild the model's tokenizer from the vocabulary files it ships.

    Args:
        llm: The loaded model, queried for its vocabulary file paths.

    Returns:
        The tokenizer.

    Raises:
        PipelineError: If the vocabulary files cannot be located or parsed.
    """
    try:
        vocab = Path(llm.get_path_to_vocab_file())
        merges = Path(llm.get_path_to_merges_file())
        tokenizer_file = Path(llm.get_path_to_tokenizer_file())
    except Exception as error:
        raise PipelineError(f"the model's vocabulary files could not be located: {error}") from None

    try:
        return BpeTokenizer.from_files(vocab, merges, tokenizer_file)
    except TokenizerError as error:
        raise PipelineError(str(error)) from None
