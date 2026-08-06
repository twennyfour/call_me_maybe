"""Byte-level state machines saying which characters may come next.

Constrained decoding needs one question answered at every generation step: given
what has been emitted so far, is this candidate token still on a path to a valid,
schema-compliant result? Two machines answer it here.

:class:`ChoiceConstraint` is a trie over a fixed set of strings, used to force
the generated function name to be one of the declared ones.

:class:`JsonValueConstraint` is a pushdown automaton accepting exactly one JSON
value of a declared type, nested arrays and objects included. The declared type
does real work: a parameter typed ``string`` can only open with a quote, and one
typed ``integer`` refuses a decimal point outright. A ``number`` accepts either
an integer or a decimal literal, exactly as the subject describes; turning the
former into a float is the caller's job, and demanding a decimal point here
would only strand the model when it wants to write ``16`` and stop.

Both expose the same three operations, so the decoder is written once against
:class:`Constraint`. States are immutable, which lets the decoder probe a
candidate token and throw the resulting state away at no cost.
"""

import json
from typing import Any, Dict, FrozenSet, List, Optional, Protocol, Tuple

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from .models import JsonType, ParameterDefinition

#: A parser state: an immutable stack of frames, innermost last.
State = Tuple[Any, ...]

_VALUE = "value"
_STRING = "string"
_ESCAPE = "escape"
_UNICODE = "unicode"
_NUMBER = "number"
_LITERAL = "literal"
_ARRAY = "array"
_OBJECT = "object"

_QUOTE = ord('"')
_BACKSLASH = ord("\\")
_MINUS = ord("-")
_DOT = ord(".")
_ZERO = ord("0")
_COMMA = ord(",")
_COLON = ord(":")
_OPEN_ARRAY = ord("[")
_CLOSE_ARRAY = ord("]")
_OPEN_OBJECT = ord("{")
_CLOSE_OBJECT = ord("}")

_WHITESPACE = frozenset(b" \t\n\r")
_MAX_GAP_WHITESPACE = 8

_DIGITS = frozenset(b"0123456789")
_HEX_DIGITS = frozenset(b"0123456789abcdefABCDEF")
_SHORT_ESCAPES = frozenset(b'"\\/bfnrt')
_CONTROL_LIMIT = 0x20
_CONTINUATION = (0x80, 0xBF)


def _utf8_leads() -> Dict[int, Tuple[int, int, int]]:
    """Describe every byte that may open a multi-byte UTF-8 character.

    Byte-level BPE lets a token carry any byte at all, so nothing but this table
    stops a generated string from holding text that is not valid UTF-8. The
    narrowed ranges are what rule out overlong encodings and surrogates.

    Returns:
        Mapping of leading byte to the number of continuation bytes it needs and
        the range the first of them must fall in.
    """
    leads: Dict[int, Tuple[int, int, int]] = {}
    for byte in range(0xC2, 0xE0):
        leads[byte] = (1, *_CONTINUATION)
    for byte in range(0xE0, 0xF0):
        leads[byte] = (2, *_CONTINUATION)
    leads[0xE0] = (2, 0xA0, 0xBF)
    leads[0xED] = (2, 0x80, 0x9F)
    for byte in range(0xF0, 0xF5):
        leads[byte] = (3, *_CONTINUATION)
    leads[0xF0] = (3, 0x90, 0xBF)
    leads[0xF4] = (3, 0x80, 0x8F)
    return leads


_UTF8_LEADS = _utf8_leads()


class Constraint(Protocol):
    """What the decoder needs from a constraint: start, advance, and stop."""

    def start(self) -> Any:
        """Return the state holding before anything has been emitted."""

    def advance(self, state: Any, byte: int) -> Optional[Any]:
        """Return the state reached by emitting *byte*, or ``None`` if illegal."""

    def is_complete(self, state: Any) -> bool:
        """Tell whether emission may legally stop in *state*."""


def consume(constraint: Constraint, state: Any, data: bytes) -> Optional[Any]:
    """Advance *state* through every byte of *data*.

    Args:
        constraint: Machine to step.
        state: State to start from.
        data: Bytes a candidate token would emit.

    Returns:
        The resulting state, or ``None`` if any byte is illegal.
    """
    current = state
    for byte in data:
        current = constraint.advance(current, byte)
        if current is None:
            return None
    return current


class ChoiceConstraint(BaseModel):
    """Accepts exactly one string out of a fixed set, matched byte by byte.

    Attributes:
        choices: The accepted strings, typically the declared function names.
    """

    model_config = ConfigDict(frozen=True)

    choices: List[str] = Field(min_length=1)

    _children: List[Dict[int, int]] = PrivateAttr(default_factory=list)
    _terminal: List[bool] = PrivateAttr(default_factory=list)

    def model_post_init(self, context: Any) -> None:
        """Build the trie backing the constraint.

        Args:
            context: Validation context supplied by pydantic; unused.
        """
        self._children = [{}]
        self._terminal = [False]
        for choice in self.choices:
            node = 0
            for byte in choice.encode("utf-8"):
                child = self._children[node].get(byte)
                if child is None:
                    child = len(self._children)
                    self._children.append({})
                    self._terminal.append(False)
                    self._children[node][byte] = child
                node = child
            self._terminal[node] = True

    def start(self) -> Any:
        """Return the trie root.

        Returns:
            The state before any byte has been matched.
        """
        return 0

    def advance(self, state: Any, byte: int) -> Optional[Any]:
        """Follow the edge labelled *byte*.

        Args:
            state: Current trie node.
            byte: Byte to match.

        Returns:
            The child node, or ``None`` if no choice continues that way.
        """
        return self._children[state].get(byte)

    def is_complete(self, state: Any) -> bool:
        """Tell whether the bytes matched so far spell a whole choice.

        Args:
            state: Current trie node.

        Returns:
            ``True`` if the node ends one of the choices.
        """
        return bool(self._terminal[state])


class JsonValueConstraint(BaseModel):
    """Accepts exactly one JSON value, optionally pinned to a declared type.

    Attributes:
        json_type: Type the value must have; ``None`` accepts any JSON value,
            which is what nested array elements and object members use.
        max_string_bytes: Length after which a string must close, or ``None``
            for no bound. Bounding strings is what guarantees that generation
            terminates even if the model never chooses a closing quote.
    """

    model_config = ConfigDict(frozen=True)

    json_type: Optional[JsonType] = None
    max_string_bytes: Optional[int] = Field(default=None, ge=1)

    def start(self) -> Any:
        """Return the state expecting the first character of the value.

        Returns:
            The initial stack.
        """
        return ((_VALUE, self.json_type, self.max_string_bytes),)

    def advance(self, state: Any, byte: int) -> Optional[Any]:
        """Return the state reached by emitting *byte*.

        Args:
            state: Current stack.
            byte: Byte to emit.

        Returns:
            The resulting stack, or ``None`` if the byte breaks the grammar.
        """
        return _advance(state, byte)

    def is_complete(self, state: Any) -> bool:
        """Tell whether the value is finished and nothing is left open.

        Args:
            state: Current stack.

        Returns:
            ``True`` if emission may stop here.
        """
        return _is_complete(state)


class TemplateConstraint(BaseModel):
    """Accepts a fixed skeleton whose holes are typed JSON values.

    Used to generate the whole ``parameters`` object in one pass: the braces,
    the quoted key names and the separators are literal text the model has no
    choice about, while each hole is a value constrained to its declared type.
    Generating the object as a whole is what makes a number's end unambiguous,
    since the ``,`` or ``}`` that follows it is itself part of the skeleton.

    Wherever JSON tolerates whitespace the skeleton tolerates it too, which
    matters more than it sounds: a model writes ``{"a": 2.0}``, and a skeleton
    refusing that single space would reject the token it overwhelmingly wants
    and leave only badly-scored ones behind. Whitespace is refused inside the
    quoted key names, where it would change the key.

    Attributes:
        literals: The fixed segments; there is always one more than there are
            holes, as a hole sits between two literals.
        types: Declared type of each hole, ``None`` meaning any JSON value.
        max_string_bytes: Length after which a generated string must close.
    """

    model_config = ConfigDict(frozen=True)

    literals: List[bytes] = Field(min_length=1)
    types: List[Optional[JsonType]] = Field(default_factory=list)
    max_string_bytes: Optional[int] = Field(default=None, ge=1)

    _values: List[JsonValueConstraint] = PrivateAttr(default_factory=list)
    _spaceable: List[FrozenSet[int]] = PrivateAttr(default_factory=list)

    @model_validator(mode="after")
    def _check_shape(self) -> "TemplateConstraint":
        """Reject a skeleton whose literals and holes do not interleave.

        Returns:
            The validated constraint.

        Raises:
            ValueError: If there is not exactly one more literal than holes.
        """
        if len(self.literals) != len(self.types) + 1:
            raise ValueError("a template needs exactly one more literal than it has holes")
        return self

    def model_post_init(self, context: Any) -> None:
        """Build one value machine per hole.

        Args:
            context: Validation context supplied by pydantic; unused.
        """
        self._values = [
            JsonValueConstraint(json_type=declared, max_string_bytes=self.max_string_bytes)
            for declared in self.types
        ]
        self._spaceable = [_spaceable_offsets(literal) for literal in self.literals]

    @classmethod
    def for_parameters(
        cls,
        parameters: Dict[str, ParameterDefinition],
        max_string_bytes: Optional[int] = None,
    ) -> "TemplateConstraint":
        """Build the skeleton of a function's ``parameters`` object.

        Args:
            parameters: Declared parameters, in the order they must be emitted.
            max_string_bytes: Length after which a generated string must close.

        Returns:
            A constraint accepting exactly ``{"first":<value>,"second":<value>}``.
        """
        if not parameters:
            return cls(literals=[b"{}"], types=[], max_string_bytes=max_string_bytes)

        literals: List[bytes] = []
        types: List[Optional[JsonType]] = []
        for index, (name, declaration) in enumerate(parameters.items()):
            opener = b"{" if index == 0 else b","
            literals.append(opener + json.dumps(name).encode("utf-8") + b":")
            types.append(declaration.type)
        literals.append(b"}")
        return cls(literals=literals, types=types, max_string_bytes=max_string_bytes)

    def start(self) -> Any:
        """Return the state expecting the first byte of the skeleton.

        Returns:
            The initial ``(segment, offset, value state, whitespace run)`` tuple.
        """
        return (0, 0, None, 0)

    def advance(self, state: Any, byte: int) -> Optional[Any]:
        """Return the state reached by emitting *byte*.

        Args:
            state: Current ``(segment, offset, value state, whitespace run)`` tuple.
            byte: Byte to emit.

        Returns:
            The resulting tuple, or ``None`` if the byte leaves the skeleton.
        """
        index, offset, inner, blanks = state
        while True:
            if inner is None:
                if self._accepts_blank(byte, blanks) and offset in self._spaceable[index]:
                    return (index, offset, None, blanks + 1)
                literal = self.literals[index]
                if offset >= len(literal) or byte != literal[offset]:
                    return None
                offset += 1
                if offset == len(literal) and index < len(self._values):
                    return (index, offset, self._values[index].start(), 0)
                return (index, offset, None, 0)

            value = self._values[index]
            if self._accepts_blank(byte, blanks) and inner == value.start():
                return (index, offset, inner, blanks + 1)
            advanced = value.advance(inner, byte)
            if advanced is not None:
                return (index, offset, advanced, 0)
            if not value.is_complete(inner):
                return None
            index, offset, inner, blanks = index + 1, 0, None, 0

    def is_complete(self, state: Any) -> bool:
        """Tell whether the whole skeleton has been emitted.

        Args:
            state: Current ``(segment, offset, value state, whitespace run)`` tuple.

        Returns:
            ``True`` if the closing literal is finished.
        """
        index, offset, inner, _ = state
        return inner is None and index == len(self.literals) - 1 and offset == len(self.literals[index])

    @staticmethod
    def _accepts_blank(byte: int, blanks: int) -> bool:
        """Tell whether one more whitespace byte may be inserted here.

        The run is bounded so that a model which keeps choosing newlines runs
        out of room rather than out of its token budget.

        Args:
            byte: Byte being emitted.
            blanks: Length of the whitespace run already inserted at this point.

        Returns:
            ``True`` if the byte is whitespace and the run may still grow.
        """
        return byte in _WHITESPACE and blanks < _MAX_GAP_WHITESPACE


def _spaceable_offsets(literal: bytes) -> FrozenSet[int]:
    """List the offsets of *literal* where whitespace may be inserted.

    The offset past the last byte is deliberately left out. It is only ever
    reached on the closing literal, where the skeleton is already finished, and
    admitting trailing whitespace there would make a complete template look like
    it could still grow — which is the one thing the decoder reads to know that
    a template needs no further word from the model.

    Args:
        literal: A fixed segment of a skeleton, such as ``,"rate":``.

    Returns:
        Every offset inside the literal that does not fall in a quoted key name.
    """
    offsets = set()
    inside = False
    for offset, char in enumerate(literal):
        if not inside:
            offsets.add(offset)
        if char == _QUOTE:
            inside = not inside
    return frozenset(offsets)


def _advance(state: State, byte: int) -> Optional[State]:
    """Step the JSON automaton by one byte.

    The loop only ever runs twice: a number has no closing character, so the
    byte that ends it belongs to the enclosing array or object and has to be
    re-dispatched once the number frame is popped.

    Args:
        state: Current stack.
        byte: Byte to emit.

    Returns:
        The resulting stack, or ``None`` if the byte is illegal.
    """
    while state:
        frame = state[-1]
        stack = state[:-1]
        kind = frame[0]

        if kind == _VALUE:
            return _start_value(stack, frame[1], byte, frame[2])

        if kind == _STRING:
            return _advance_string(stack, frame, byte)

        if kind == _ESCAPE:
            if byte in _SHORT_ESCAPES:
                return stack
            return stack + ((_UNICODE, 0, 0),) if byte == ord("u") else None

        if kind == _UNICODE:
            if byte not in _HEX_DIGITS:
                return None
            seen = frame[1] + 1
            value = frame[2] * 16 + int(chr(byte), 16)
            if seen == 2 and 0xD8 <= value <= 0xDF:
                return None
            return stack if seen == 4 else stack + ((_UNICODE, seen, value),)

        if kind == _NUMBER:
            advanced = _advance_number(stack, frame, byte)
            if advanced is not None:
                return advanced
            if not _is_number_complete(frame):
                return None
            state = stack
            continue

        if kind == _LITERAL:
            word, index = frame[1], frame[2]
            if byte != word[index]:
                return None
            index += 1
            return stack if index == len(word) else stack + ((_LITERAL, word, index),)

        if kind == _ARRAY:
            return _advance_array(stack, frame[1], byte, frame[2])

        if kind == _OBJECT:
            return _advance_object(stack, frame[1], byte, frame[2])

        return None
    return None


def _start_value(stack: State, declared: Optional[JsonType], byte: int, limit: Optional[int]) -> Optional[State]:
    """Open a value whose first byte is *byte*.

    Args:
        stack: Stack with the value frame already removed.
        declared: Type the value must have, or ``None`` for any.
        byte: First byte of the value.
        limit: Maximum length of any string opened here, or ``None``.

    Returns:
        The stack with the value's frame pushed, or ``None`` if the byte cannot
        start a value of the declared type.
    """
    if byte == _QUOTE and _permits(declared, JsonType.STRING):
        return stack + ((_STRING, 0, limit, 0, 0, 0),)
    if byte == _OPEN_ARRAY and _permits(declared, JsonType.ARRAY):
        return stack + ((_ARRAY, "first", limit),)
    if byte == _OPEN_OBJECT and _permits(declared, JsonType.OBJECT):
        return stack + ((_OBJECT, "first", limit),)
    if byte in (ord("t"), ord("f")) and _permits(declared, JsonType.BOOLEAN):
        return stack + ((_LITERAL, b"true" if byte == ord("t") else b"false", 1),)
    if byte == ord("n") and declared is None:
        return stack + ((_LITERAL, b"null", 1),)
    if byte == _MINUS or byte in _DIGITS:
        if declared is None or declared in (JsonType.NUMBER, JsonType.INTEGER):
            allows_dot = declared is not JsonType.INTEGER
            empty = (_NUMBER, allows_dot, False, 0, False, False, 0)
            return _advance_number(stack, empty, byte)
    return None


def _advance_string(stack: State, frame: Tuple[Any, ...], byte: int) -> Optional[State]:
    """Extend a string body by one byte, keeping it valid UTF-8.

    The length bound is only applied between characters, so a string can never
    be cut in the middle of a multi-byte one.

    Args:
        stack: Stack with the string frame removed.
        frame: The string frame being extended.
        byte: Byte to append.

    Returns:
        The stack with the updated string frame, or ``None`` if the byte is illegal.
    """
    _, length, limit, pending, low, high = frame

    if pending:
        if not low <= byte <= high:
            return None
        remaining = pending - 1
        following = _CONTINUATION if remaining else (0, 0)
        return stack + ((_STRING, length + 1, limit, remaining, *following),)

    if byte == _QUOTE:
        return stack
    if byte < _CONTROL_LIMIT:
        return None
    if limit is not None and length >= limit:
        return None

    if byte < 0x80:
        grown = stack + ((_STRING, length + 1, limit, 0, 0, 0),)
        return grown + ((_ESCAPE,),) if byte == _BACKSLASH else grown

    lead = _UTF8_LEADS.get(byte)
    if lead is None:
        return None
    return stack + ((_STRING, length + 1, limit, *lead),)


def _permits(declared: Optional[JsonType], candidate: JsonType) -> bool:
    """Tell whether a value of type *candidate* satisfies the declaration.

    Args:
        declared: Declared type, or ``None`` for any.
        candidate: Type the emitted byte would open.

    Returns:
        ``True`` if the value is allowed here.
    """
    return declared is None or declared is candidate


def _advance_number(stack: State, frame: Tuple[Any, ...], byte: int) -> Optional[State]:
    """Extend a number literal by one byte.

    Args:
        stack: Stack with the number frame removed.
        frame: The number frame being extended.
        byte: Byte to append.

    Returns:
        The stack with the updated number frame, or ``None`` if *byte* does not
        belong to the literal.
    """
    _, allows_dot, signed, integer_digits, leading_zero, dotted, fraction_digits = frame

    if byte == _MINUS:
        if signed or integer_digits or dotted:
            return None
        return stack + ((_NUMBER, allows_dot, True, 0, False, False, 0),)

    if byte in _DIGITS:
        if dotted:
            grown = fraction_digits + 1
            return stack + ((_NUMBER, allows_dot, signed, integer_digits, leading_zero, True, grown),)
        if leading_zero:
            return None
        starts_with_zero = integer_digits == 0 and byte == _ZERO
        return stack + ((_NUMBER, allows_dot, signed, integer_digits + 1, starts_with_zero, False, 0),)

    if byte == _DOT:
        if not allows_dot or dotted or integer_digits == 0:
            return None
        return stack + ((_NUMBER, allows_dot, signed, integer_digits, leading_zero, True, 0),)

    return None


def _is_number_complete(frame: Tuple[Any, ...]) -> bool:
    """Tell whether a number frame spells a finished literal.

    Args:
        frame: The number frame to inspect.

    Returns:
        ``True`` if the literal may end here.
    """
    _, _, _, integer_digits, _, dotted, fraction_digits = frame
    if integer_digits == 0:
        return False
    return not (dotted and fraction_digits == 0)


def _advance_array(stack: State, position: str, byte: int, limit: Optional[int]) -> Optional[State]:
    """Step an array frame by one byte.

    Args:
        stack: Stack with the array frame removed.
        position: ``"first"`` before any element, ``"after"`` between them.
        byte: Byte to emit.
        limit: Maximum string length inherited by the elements.

    Returns:
        The resulting stack, or ``None`` if the byte is illegal.
    """
    if byte == _CLOSE_ARRAY:
        return stack
    if position == "first":
        return _start_value(stack + ((_ARRAY, "after", limit),), None, byte, limit)
    if byte == _COMMA:
        return stack + ((_ARRAY, "after", limit), (_VALUE, None, limit))
    return None


def _advance_object(stack: State, position: str, byte: int, limit: Optional[int]) -> Optional[State]:
    """Step an object frame by one byte.

    Args:
        stack: Stack with the object frame removed.
        position: ``"first"``, ``"key"``, ``"colon"`` or ``"after"``.
        byte: Byte to emit.
        limit: Maximum string length inherited by the keys and members.

    Returns:
        The resulting stack, or ``None`` if the byte is illegal.
    """
    if position in ("first", "key"):
        if byte == _QUOTE:
            return stack + ((_OBJECT, "colon", limit), (_STRING, 0, limit, 0, 0, 0))
        return stack if byte == _CLOSE_OBJECT and position == "first" else None
    if position == "colon":
        return stack + ((_OBJECT, "after", limit), (_VALUE, None, limit)) if byte == _COLON else None
    if byte == _COMMA:
        return stack + ((_OBJECT, "key", limit),)
    return stack if byte == _CLOSE_OBJECT else None


def _is_complete(state: State) -> bool:
    """Tell whether the automaton has finished a whole value.

    Args:
        state: Current stack.

    Returns:
        ``True`` if nothing is left open. A bare number counts as finished
        because no closing character announces its end.
    """
    if not state:
        return True
    if len(state) == 1 and state[0][0] == _NUMBER:
        return _is_number_complete(state[0])
    return False
