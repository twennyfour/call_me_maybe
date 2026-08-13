"""Tests for reading the bytes behind every token id, and the text behind ids.

The mapping the vocabulary file uses has to be undone exactly: one wrong byte
and the rules would judge text the model is not really writing.
"""

import json
from pathlib import Path
from typing import Tuple

import pytest

from src.vocab import byte_to_character, decode, load_token_bytes


def test_every_byte_gets_its_own_character() -> None:
    """The mapping covers all 256 bytes and never reuses a character."""
    mapping = byte_to_character()
    assert len(mapping) == 256
    assert len(set(mapping.values())) == 256


def test_printable_bytes_stand_for_themselves() -> None:
    """Readable bytes keep their own character, which is the point of it."""
    mapping = byte_to_character()
    assert mapping[ord("a")] == "a"
    assert mapping[ord("{")] == "{"
    assert mapping[ord(" ")] != " "


def test_tokens_are_read_back_as_the_bytes_they_write(tmp_path: Path) -> None:
    """A token stored mapped comes back as the bytes it really writes."""
    mapping = byte_to_character()
    pieces = {"hello": 0, "".join(mapping[byte] for byte in b" world"): 1, "".join(mapping[byte] for byte in b'{"'): 2}
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(pieces), encoding="utf-8")

    assert load_token_bytes(path) == [b"hello", b" world", b'{"']


def test_a_tokenizer_file_holds_the_same_table(tmp_path: Path) -> None:
    """A model shipping only a tokenizer.json keeps its vocabulary under "model"."""
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps({"model": {"type": "BPE", "vocab": {"hello": 0}}}), encoding="utf-8")

    assert load_token_bytes(path) == [b"hello"]


def test_a_file_holding_no_vocabulary_is_refused(tmp_path: Path) -> None:
    """Rather than return an empty table, the reader says so."""
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps({"model": {"type": "BPE"}}), encoding="utf-8")

    with pytest.raises(ValueError):
        load_token_bytes(path)


def test_ids_the_file_skips_are_left_empty(tmp_path: Path) -> None:
    """Markers added on top of the vocabulary have no bytes of their own."""
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps({"a": 0, "b": 3}), encoding="utf-8")

    table = load_token_bytes(path)
    assert table == [b"a", b"", b"", b"b"]


def test_ids_are_read_back_as_the_text_they_write() -> None:
    """Reading ids back is what turns a generation into an answer."""
    table = [b"{", b'"a"', b": ", b"2.0", b"}"]

    assert decode(table, [0, 1, 2, 3, 4]) == '{"a": 2.0}'


def test_nothing_at_all_reads_back_as_nothing() -> None:
    """A generation that wrote no token wrote no text either."""
    assert decode([b"a"], []) == ""


def test_an_id_the_table_does_not_hold_writes_nothing() -> None:
    """An ending marker has no bytes, and neither has an id out of range."""
    table = [b"hello", b""]

    assert decode(table, [0, 1, 7, -1]) == "hello"


def test_a_character_split_across_tokens_is_put_back_together(token_bytes: Tuple[bytes, ...]) -> None:
    """A token may carry half a character, so the bytes are read as text only once."""
    halves = "é".encode("utf-8")

    assert decode(token_bytes, [halves[0], halves[1]]) == "é"


def test_bytes_that_spell_nothing_do_not_raise(token_bytes: Tuple[bytes, ...]) -> None:
    """Half a character left over is shown, not thrown, since ids come from a model."""
    assert decode(token_bytes, ["é".encode("utf-8")[0]]) == "�"
