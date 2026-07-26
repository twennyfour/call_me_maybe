"""Tests for the hand-built byte-level BPE tokenizer.

The decoder asks the tokenizer one question over and over: what bytes would this
token add? Everything here checks that the answer is right, that encoding and
decoding agree, and that a broken vocabulary file is reported rather than
silently producing nonsense.
"""

import json
from pathlib import Path
from typing import List

import pytest

from src.tokenizer import (
    DEFAULT_PRETOKENIZER_PATTERN,
    BpeTokenizer,
    TokenizerError,
    byte_to_unicode,
    token_pieces,
)


def test_byte_table_is_a_reversible_map_of_every_byte() -> None:
    """All 256 bytes must map to distinct single characters."""
    table = byte_to_unicode()
    assert len(table) == 256
    assert len(set(table.values())) == 256
    assert all(len(char) == 1 for char in table.values())


@pytest.mark.parametrize(
    "text",
    ["hello world", "Greet shrek", '{"a": 2.0}', "don't", "C:\\Users\\john\\config.ini",
     "line1\nline2\r\n\n", "  leading and  trailing  ", "été 漢 🚀", "", "1234567890",
     "Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS"],
)
def test_encoding_then_decoding_returns_the_original(tokenizer: BpeTokenizer, text: str) -> None:
    """Encoding must lose nothing, whatever the characters involved.

    Args:
        tokenizer: Vocabulary fixture.
        text: Text to round-trip.
    """
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_token_bytes_rebuild_exactly_what_was_encoded(tokenizer: BpeTokenizer) -> None:
    """The decoder relies on per-token bytes concatenating back to the text.

    Args:
        tokenizer: Vocabulary fixture.
    """
    text = "hello world 16"
    rebuilt = b"".join(tokenizer.token_bytes(token_id) for token_id in tokenizer.encode(text))
    assert rebuilt.decode("utf-8") == text


def test_merges_produce_multi_character_tokens(tokenizer: BpeTokenizer) -> None:
    """Without merges every token would be one byte and nothing would be tested.

    Args:
        tokenizer: Vocabulary fixture.
    """
    assert len(tokenizer.encode("hello")) == 1
    assert tokenizer.token_bytes(tokenizer.encode("hello")[0]) == b"hello"


def test_multibyte_characters_survive_the_byte_mapping(tokenizer: BpeTokenizer) -> None:
    """A character wider than one byte must encode and come back unchanged.

    Args:
        tokenizer: Vocabulary fixture.
    """
    assert tokenizer.decode(tokenizer.encode("漢🚀")) == "漢🚀"


def test_special_tokens_are_single_tokens_emitting_no_text(tokenizer: BpeTokenizer) -> None:
    """Markers such as an end-of-turn token carry no text of their own.

    Args:
        tokenizer: Vocabulary fixture.
    """
    marker = tokenizer.special_id("<|end|>")
    assert marker is not None
    assert tokenizer.encode("<|end|>") == [marker]
    assert tokenizer.token_bytes(marker) == b""
    assert tokenizer.decode([marker]) == ""
    assert tokenizer.decode([marker], skip_special=False) == "<|end|>"


def test_special_markers_can_be_read_as_plain_text(tokenizer: BpeTokenizer) -> None:
    """Turning the markers off must encode them character by character instead.

    Args:
        tokenizer: Vocabulary fixture.
    """
    assert len(tokenizer.encode("<|end|>", allow_special=False)) > 1
    assert tokenizer.decode(tokenizer.encode("<|end|>", allow_special=False)) == "<|end|>"


def test_emitting_tokens_leaves_out_the_ones_carrying_no_text(tokenizer: BpeTokenizer) -> None:
    """The decoder buckets these, and a token emitting nothing never progresses.

    Args:
        tokenizer: Vocabulary fixture.
    """
    emitting = tokenizer.emitting_tokens()
    assert all(data for _, data in emitting)
    assert tokenizer.special_id("<|end|>") not in {token_id for token_id, _ in emitting}


def test_token_pieces_render_a_generation_readably(tokenizer: BpeTokenizer) -> None:
    """Tracing a run means showing the text each chosen token contributed.

    Args:
        tokenizer: Vocabulary fixture.
    """
    ids: List[int] = tokenizer.encode("hello world")
    assert "".join(token_pieces(tokenizer, ids)) == "hello world"


def test_reading_a_missing_vocabulary_is_reported(tmp_path: Path) -> None:
    """A missing file must raise the module's own error, not an OSError.

    Args:
        tmp_path: Directory provided by pytest.
    """
    with pytest.raises(TokenizerError):
        BpeTokenizer.from_files(tmp_path / "absent.json", tmp_path / "merges.txt")


def test_reading_a_malformed_vocabulary_is_reported(tmp_path: Path) -> None:
    """Truncated JSON must be reported rather than half-loaded.

    Args:
        tmp_path: Directory provided by pytest.
    """
    vocab = tmp_path / "vocab.json"
    vocab.write_text('{"a": 0', encoding="utf-8")
    (tmp_path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    with pytest.raises(TokenizerError):
        BpeTokenizer.from_files(vocab, tmp_path / "merges.txt")


def test_an_uncompilable_pattern_is_reported() -> None:
    """A model declaring a pattern we cannot compile must say so clearly."""
    with pytest.raises(TokenizerError):
        BpeTokenizer(vocab={"a": 0}, pretokenizer_pattern="[unclosed")


def test_the_pretokenizer_pattern_is_read_from_the_model(tmp_path: Path) -> None:
    """Following the model's own splitting rules is what allows other models.

    Args:
        tmp_path: Directory provided by pytest.
    """
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({char: index for index, char in enumerate(byte_to_unicode().values())}))
    (tmp_path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")

    declared = r"\p{L}+|\p{N}|\s+|."
    config = tmp_path / "tokenizer.json"
    config.write_text(
        json.dumps(
            {
                "added_tokens": [{"id": 999, "content": "<|stop|>"}],
                "pre_tokenizer": {
                    "type": "Sequence",
                    "pretokenizers": [{"type": "Split", "pattern": {"Regex": declared}}],
                },
            }
        )
    )

    built = BpeTokenizer.from_files(vocab, tmp_path / "merges.txt", config)
    assert built.pretokenizer_pattern == declared
    assert built.special_id("<|stop|>") == 999


def test_a_model_without_a_declared_pattern_falls_back(tmp_path: Path) -> None:
    """A tokenizer file shaped differently must not stop the run.

    Args:
        tmp_path: Directory provided by pytest.
    """
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({char: index for index, char in enumerate(byte_to_unicode().values())}))
    (tmp_path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    config = tmp_path / "tokenizer.json"
    config.write_text(json.dumps({"added_tokens": []}))

    built = BpeTokenizer.from_files(vocab, tmp_path / "merges.txt", config)
    assert built.pretokenizer_pattern == DEFAULT_PRETOKENIZER_PATTERN
