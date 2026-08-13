"""The rules saying which byte may come next.

Constrained decoding needs one question answered at every step: if the model
writes this byte, is the answer still on its way to a valid result? Four small
machines answer it, one per shape of text, and all four expose the same three
methods, so the decoder is written once against any of them.

Every machine keeps its progress in a plain immutable value. That is what lets
the decoder try a candidate token and throw the result away when it does not
fit, without ever having to undo anything.

The rules judge bytes, while what they are built from is text, so the two
machines comparing against text turn it into bytes over and over: once per byte
of every candidate token the decoder tries. There are only ever a handful of
such texts in a run — the braces, the parameter names, the function names — so
they are converted once and remembered.
"""

import json
from functools import lru_cache
from typing import Any, List, Mapping, Optional, Protocol, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field

from .models import JsonType, ParameterDefinition

_QUOTE = ord('"')
_BACKSLASH = ord("\\")
_MINUS = ord("-")
_DOT = ord(".")
_ZERO = ord("0")
_DIGITS = frozenset(b"0123456789")
_ESCAPABLE = frozenset(b'"\\/bfnrt')
_BLANKS = frozenset(b" \t\n\r")
_FIRST_PRINTABLE = 0x20


@lru_cache(maxsize=None)
def utf8(text: str) -> bytes:
    """Return the bytes of a piece of text, remembered between calls.

    Args:
        text: The text to convert.

    Returns:
        Its UTF-8 bytes.
    """
    return text.encode("utf-8")


class Constraint(Protocol):
    """What the decoder needs from any rule it enforces."""

    def start(self) -> Any:
        """Return the progress before anything is written."""

    def advance(self, state: Any, byte: int) -> Optional[Any]:
        """Return the progress after one byte, or None if that byte is illegal."""

    def is_complete(self, state: Any) -> bool:
        """Tell whether what is written so far is a finished answer."""


class Fixed(BaseModel):
    """Text that has to be written exactly as it stands.

    Progress is the number of bytes written so far.

    Attributes:
        text: The expected text.
    """

    model_config = ConfigDict(frozen=True)

    text: str

    def start(self) -> int:
        """Return the progress before anything is written.

        Returns:
            Zero bytes written.
        """
        return 0

    def advance(self, state: int, byte: int) -> Optional[int]:
        """Accept the byte only if it is the next one of the text.

        Args:
            state: How many bytes are written.
            byte: The byte the model wants to write.

        Returns:
            The new count, or None if the byte does not match.
        """
        expected = utf8(self.text)
        if state < len(expected) and expected[state] == byte:
            return state + 1
        return None

    def is_complete(self, state: int) -> bool:
        """Tell whether the whole text is written.

        Args:
            state: How many bytes are written.

        Returns:
            True once every byte has been written.
        """
        return state == len(utf8(self.text))


class Choice(BaseModel):
    """One word out of a fixed set, spelled to the end.

    Progress is the bytes written so far. This is what forces the model to name
    a function that really exists, and what spells out true and false.

    Attributes:
        options: The words allowed.
    """

    model_config = ConfigDict(frozen=True)

    options: Tuple[str, ...] = Field(min_length=1)

    def start(self) -> bytes:
        """Return the progress before anything is written.

        Returns:
            No bytes written.
        """
        return b""

    def advance(self, state: bytes, byte: int) -> Optional[bytes]:
        """Accept the byte only if some option still starts with the result.

        Args:
            state: The bytes written so far.
            byte: The byte the model wants to write.

        Returns:
            The bytes written after it, or None if no option matches.
        """
        written = state + bytes([byte])
        if any(utf8(option).startswith(written) for option in self.options):
            return written
        return None

    def is_complete(self, state: bytes) -> bool:
        """Tell whether a whole option is written.

        Args:
            state: The bytes written so far.

        Returns:
            True if they spell one of the options.
        """
        return any(state == utf8(option) for option in self.options)


class Quoted(BaseModel):
    """A JSON string: an opening quote, its contents, a closing quote.

    Progress is the name of the step reached. Only the short escapes are
    allowed (\\n, \\" and the like); \\uXXXX is not, which just means the model
    has to spell the character itself.
    """

    model_config = ConfigDict(frozen=True)

    def start(self) -> str:
        """Return the progress before anything is written.

        Returns:
            The step waiting for the opening quote.
        """
        return "open"

    def advance(self, state: str, byte: int) -> Optional[str]:
        """Take one byte of the string.

        Args:
            state: The step reached.
            byte: The byte the model wants to write.

        Returns:
            The next step, or None if the byte would break the string.
        """
        if state == "open":
            return "body" if byte == _QUOTE else None
        if state == "body":
            if byte == _QUOTE:
                return "done"
            if byte == _BACKSLASH:
                return "escape"
            return "body" if byte >= _FIRST_PRINTABLE else None
        if state == "escape":
            return "body" if byte in _ESCAPABLE else None
        return None

    def is_complete(self, state: str) -> bool:
        """Tell whether the closing quote is written.

        Args:
            state: The step reached.

        Returns:
            True once the string is closed.
        """
        return state == "done"


class Number(BaseModel):
    """A JSON number, with or without a decimal part.

    Progress is the name of the step reached. Leading zeros are refused, since
    a value such as 007 is not valid JSON.

    Attributes:
        allow_fraction: Whether a decimal point may be written, which is what
            tells a number apart from an integer.
    """

    model_config = ConfigDict(frozen=True)

    allow_fraction: bool = True

    def start(self) -> str:
        """Return the progress before anything is written.

        Returns:
            The step waiting for a sign or a first digit.
        """
        return "start"

    def advance(self, state: str, byte: int) -> Optional[str]:
        """Take one byte of the number.

        Args:
            state: The step reached.
            byte: The byte the model wants to write.

        Returns:
            The next step, or None if the byte would break the number.
        """
        if state == "start" and byte == _MINUS:
            return "sign"
        if state in ("start", "sign"):
            if byte == _ZERO:
                return "zero"
            return "integer" if byte in _DIGITS else None
        if state == "zero":
            return "point" if byte == _DOT and self.allow_fraction else None
        if state == "integer":
            if byte in _DIGITS:
                return "integer"
            return "point" if byte == _DOT and self.allow_fraction else None
        if state in ("point", "fraction"):
            return "fraction" if byte in _DIGITS else None
        return None

    def is_complete(self, state: str) -> bool:
        """Tell whether the number could stop here.

        Args:
            state: The step reached.

        Returns:
            True if the last byte written was a digit.
        """
        return state in ("zero", "integer", "fraction")


class Spaces(BaseModel):
    """Blank space where JSON allows it, none of it required.

    Progress is how many blanks are written. This matters more than it sounds:
    a model writes {"a": 2.0}, so a rule refusing that one space would turn down
    the token it really wants and leave only poor ones behind, while a rule
    demanding the space would do the same to a model that writes {"a":2.0}.

    Attributes:
        limit: How many blanks in a row are tolerated, so that a model cannot
            spend its whole budget on them.
    """

    model_config = ConfigDict(frozen=True)

    limit: int = Field(default=8, gt=0)

    def start(self) -> int:
        """Return the progress before anything is written.

        Returns:
            No blanks written.
        """
        return 0

    def advance(self, state: int, byte: int) -> Optional[int]:
        """Accept another blank, up to the limit.

        Args:
            state: How many blanks are written.
            byte: The byte the model wants to write.

        Returns:
            The new count, or None for anything that is not a blank.
        """
        if byte in _BLANKS and state < self.limit:
            return state + 1
        return None

    def is_complete(self, state: int) -> bool:
        """Tell whether the blanks could stop here, which they always can.

        Args:
            state: How many blanks are written.

        Returns:
            True.
        """
        return True


Part = Union[Fixed, Spaces, Choice, Quoted, Number]


class Template(BaseModel):
    """Several rules written one after another.

    Progress is which part is being written, and how far that part has got.
    Moving on happens as soon as the current part is finished and refuses the
    byte, which the next part then takes instead.

    Attributes:
        parts: The parts, in the order they must appear.
    """

    model_config = ConfigDict(frozen=True)

    parts: Tuple[Part, ...] = Field(min_length=1)

    def start(self) -> Tuple[int, Any]:
        """Return the progress before anything is written.

        Returns:
            The first part, at its own start.
        """
        return 0, self.parts[0].start()

    def advance(self, state: Tuple[int, Any], byte: int) -> Optional[Tuple[int, Any]]:
        """Give the byte to the current part, or to the one after it.

        Args:
            state: Which part is being written and how far it has got.
            byte: The byte the model wants to write.

        Returns:
            The new progress, or None if no part accepts the byte.
        """
        index, inner = state
        while True:
            advanced = self.parts[index].advance(inner, byte)
            if advanced is not None:
                return index, advanced
            if not self.parts[index].is_complete(inner) or index + 1 == len(self.parts):
                return None
            index += 1
            inner = self.parts[index].start()

    def is_complete(self, state: Tuple[int, Any]) -> bool:
        """Tell whether the last part is finished.

        Args:
            state: Which part is being written and how far it has got.

        Returns:
            True once every part is written.
        """
        index, inner = state
        return index == len(self.parts) - 1 and self.parts[index].is_complete(inner)


def value_part(parameter_type: JsonType) -> Part:
    """Return the rule generating one value of the given type.

    Args:
        parameter_type: The declared type of the parameter.

    Returns:
        The rule the model has to follow for that value.
    """
    if parameter_type is JsonType.STRING:
        return Quoted()
    if parameter_type is JsonType.INTEGER:
        return Number(allow_fraction=False)
    if parameter_type is JsonType.NUMBER:
        return Number(allow_fraction=True)
    return Choice(options=("true", "false"))


def parameters_template(parameters: Mapping[str, ParameterDefinition]) -> Template:
    """Build the rule generating a whole parameters object.

    The braces, the keys and the commas are fixed text, so the model only ever
    chooses the values, and each value only in its declared type. Blank space is
    allowed wherever JSON allows it, so that the model may write the object the
    way it prefers.

    Args:
        parameters: The parameters of the chosen function.

    Returns:
        The rule for the object, such as {"a": <number>, "b": <number>}.
    """
    parts: List[Part] = [Fixed(text="{")]
    for index, (name, parameter) in enumerate(parameters.items()):
        if index:
            parts += [Spaces(), Fixed(text=",")]
        parts += [Spaces(), Fixed(text=json.dumps(name)), Spaces(), Fixed(text=":")]
        parts += [Spaces(), value_part(parameter.type)]
    parts += [Spaces(), Fixed(text="}")]
    return Template(parts=tuple(parts))
