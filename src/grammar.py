"""Byte-level state machines saying which characters may come next.

Constrained decoding needs one question answered at every generation step: given
what has been emitted so far, is this candidate token still on a path to a valid,
schema-compliant result? Two machines answer it here.

:class:`ChoiceConstraint` is a trie over a fixed set of strings, used to force
the generated function name to be one of the declared ones.

:class:`JsonValueConstraint` is a pushdown automaton accepting exactly one JSON
value of a declared type, nested arrays and objects included. The declared type
does real work: ``integer`` refuses a decimal point, while ``number`` refuses to
stop before it has seen one, so a parameter typed ``number`` can only ever come
out as ``2.0`` and never as ``2``.

Both expose the same three operations, so the decoder is written once against
:class:`Constraint`. States are immutable, which lets the decoder probe a
candidate token and throw the resulting state away at no cost.
"""

from typing import Any, Dict, List, Optional, Protocol, Tuple

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from .models import JsonType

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

_DIGITS = frozenset(b"0123456789")
_HEX_DIGITS = frozenset(b"0123456789abcdefABCDEF")
_SHORT_ESCAPES = frozenset(b'"\\/bfnrt')
_CONTROL_LIMIT = 0x20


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
    """

    model_config = ConfigDict(frozen=True)

    json_type: Optional[JsonType] = None

    def start(self) -> Any:
        """Return the state expecting the first character of the value.

        Returns:
            The initial stack.
        """
        return ((_VALUE, self.json_type),)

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
            return _start_value(stack, frame[1], byte)

        if kind == _STRING:
            if byte == _QUOTE:
                return stack
            if byte == _BACKSLASH:
                return state + ((_ESCAPE,),)
            return None if byte < _CONTROL_LIMIT else state

        if kind == _ESCAPE:
            if byte in _SHORT_ESCAPES:
                return stack
            return stack + ((_UNICODE, 0),) if byte == ord("u") else None

        if kind == _UNICODE:
            if byte not in _HEX_DIGITS:
                return None
            seen = frame[1] + 1
            return stack if seen == 4 else stack + ((_UNICODE, seen),)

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
            return _advance_array(stack, frame[1], byte)

        if kind == _OBJECT:
            return _advance_object(stack, frame[1], byte)

        return None
    return None


def _start_value(stack: State, declared: Optional[JsonType], byte: int, /) -> Optional[State]:
    """Open a value whose first byte is *byte*.

    Args:
        stack: Stack with the value frame already removed.
        declared: Type the value must have, or ``None`` for any.
        byte: First byte of the value.

    Returns:
        The stack with the value's frame pushed, or ``None`` if the byte cannot
        start a value of the declared type.
    """
    if byte == _QUOTE and _permits(declared, JsonType.STRING):
        return stack + ((_STRING,),)
    if byte == _OPEN_ARRAY and _permits(declared, JsonType.ARRAY):
        return stack + ((_ARRAY, "first"),)
    if byte == _OPEN_OBJECT and _permits(declared, JsonType.OBJECT):
        return stack + ((_OBJECT, "first"),)
    if byte in (ord("t"), ord("f")) and _permits(declared, JsonType.BOOLEAN):
        return stack + ((_LITERAL, b"true" if byte == ord("t") else b"false", 1),)
    if byte == ord("n") and declared is None:
        return stack + ((_LITERAL, b"null", 1),)
    if byte == _MINUS or byte in _DIGITS:
        if declared is None or declared in (JsonType.NUMBER, JsonType.INTEGER):
            requires_dot = declared is JsonType.NUMBER
            allows_dot = declared is not JsonType.INTEGER
            empty = (_NUMBER, requires_dot, allows_dot, False, 0, False, False, 0)
            return _advance_number(stack, empty, byte)
    return None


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
    _, requires_dot, allows_dot, signed, integer_digits, leading_zero, dotted, fraction_digits = frame

    if byte == _MINUS:
        if signed or integer_digits or dotted:
            return None
        return stack + ((_NUMBER, requires_dot, allows_dot, True, 0, False, False, 0),)

    if byte in _DIGITS:
        if dotted:
            grown = fraction_digits + 1
            updated = (_NUMBER, requires_dot, allows_dot, signed, integer_digits, leading_zero, True, grown)
            return stack + (updated,)
        if leading_zero:
            return None
        starts_with_zero = integer_digits == 0 and byte == _ZERO
        updated = (_NUMBER, requires_dot, allows_dot, signed, integer_digits + 1, starts_with_zero, False, 0)
        return stack + (updated,)

    if byte == _DOT:
        if not allows_dot or dotted or integer_digits == 0:
            return None
        return stack + ((_NUMBER, requires_dot, allows_dot, signed, integer_digits, leading_zero, True, 0),)

    return None


def _is_number_complete(frame: Tuple[Any, ...]) -> bool:
    """Tell whether a number frame spells a finished literal.

    Args:
        frame: The number frame to inspect.

    Returns:
        ``True`` if the literal may end here.
    """
    _, requires_dot, _, _, integer_digits, _, dotted, fraction_digits = frame
    if integer_digits == 0:
        return False
    if dotted and fraction_digits == 0:
        return False
    return not (requires_dot and not dotted)


def _advance_array(stack: State, position: str, byte: int) -> Optional[State]:
    """Step an array frame by one byte.

    Args:
        stack: Stack with the array frame removed.
        position: ``"first"`` before any element, ``"after"`` between them.
        byte: Byte to emit.

    Returns:
        The resulting stack, or ``None`` if the byte is illegal.
    """
    if byte == _CLOSE_ARRAY and (position == "first" or position == "after"):
        return stack
    if position == "first":
        return _start_value(stack + ((_ARRAY, "after"),), None, byte)
    if byte == _COMMA:
        return stack + ((_ARRAY, "after"), (_VALUE, None))
    return None


def _advance_object(stack: State, position: str, byte: int) -> Optional[State]:
    """Step an object frame by one byte.

    Args:
        stack: Stack with the object frame removed.
        position: ``"first"``, ``"key"``, ``"colon"`` or ``"after"``.
        byte: Byte to emit.

    Returns:
        The resulting stack, or ``None`` if the byte is illegal.
    """
    if position in ("first", "key"):
        if byte == _QUOTE:
            return stack + ((_OBJECT, "colon"), (_STRING,))
        return stack if byte == _CLOSE_OBJECT and position == "first" else None
    if position == "colon":
        return stack + ((_OBJECT, "after"), (_VALUE, None)) if byte == _COLON else None
    if byte == _COMMA:
        return stack + ((_OBJECT, "key"),)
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
