"""Tests for reading the bytes behind every token id.

The mapping the vocabulary file uses has to be undone exactly: one wrong byte
and the rules would judge text the model is not really writing.
"""

import json
from pathlib import Path

import pytest

from src.vocab import byte_to_character, load_token_bytes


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
