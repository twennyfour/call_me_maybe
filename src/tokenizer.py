"""A byte-level BPE tokenizer rebuilt from the model's own vocabulary files.

The SDK exposes ``encode``/``decode``, but the subject awards the bonus for
driving generation purely from ``get_logits_from_input_ids`` plus the vocabulary
file. This module therefore reimplements the three stages Qwen3 uses:

1. NFC normalisation, then a pre-tokenizer that cuts the text into words;
2. a byte-level mapping turning each UTF-8 byte into one printable character;
3. BPE merges applied in the order given by ``merges.txt``.

Reimplementing it is not only for the bonus: constrained decoding needs the
exact bytes each candidate token would emit, which is what :meth:`token_bytes`
provides.
"""

import json
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import regex
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

#: Pre-tokenizer pattern Qwen3 declares in ``tokenizer.json``, used when a model
#: does not ship one. Its alternatives, in order: English contractions; a word
#: with its optional leading character; a single digit; punctuation with its
#: optional leading space; blank space ending on a line break; a blank run less
#: the space owned by the next word; any remaining blank run.
DEFAULT_PRETOKENIZER_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


class TokenizerError(Exception):
    """Raised when the vocabulary files cannot be read or parsed."""


@lru_cache(maxsize=1)
def byte_to_unicode() -> Dict[int, str]:
    """Build the reversible byte-to-character table used by byte-level BPE.

    Bytes that are already printable map to themselves; the remaining ones are
    shifted into an unused Unicode range so that every byte becomes a single
    character no BPE merge can confuse with whitespace.

    Returns:
        Mapping of each of the 256 byte values to its representative character.
    """
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    codes = list(printable)
    shifted = 0
    for value in range(256):
        if value not in printable:
            printable.append(value)
            codes.append(256 + shifted)
            shifted += 1
    return {value: chr(code) for value, code in zip(printable, codes)}


class BpeTokenizer(BaseModel):
    """Byte-level BPE tokenizer driven by ``vocab.json`` and ``merges.txt``.

    Attributes:
        vocab: Mapping of token piece to token id.
        merges: Ordered BPE merge rules; earlier rules win.
        special_tokens: Mapping of special token text to token id.
        pretokenizer_pattern: Pattern cutting text into the words BPE merges
            apply within, declared by the model itself.
    """

    model_config = ConfigDict(frozen=True)

    vocab: Dict[str, int] = Field(min_length=1)
    merges: List[Tuple[str, str]] = Field(default_factory=list)
    special_tokens: Dict[str, int] = Field(default_factory=dict)
    pretokenizer_pattern: str = Field(default=DEFAULT_PRETOKENIZER_PATTERN, min_length=1)

    _pretokenizer: "regex.Pattern[str]" = PrivateAttr()
    _ranks: Dict[Tuple[str, str], int] = PrivateAttr(default_factory=dict)
    _id_to_piece: Dict[int, str] = PrivateAttr(default_factory=dict)
    _token_bytes: Dict[int, bytes] = PrivateAttr(default_factory=dict)
    _bpe_cache: Dict[str, List[str]] = PrivateAttr(default_factory=dict)

    def model_post_init(self, context: Any) -> None:
        """Precompute the lookup tables derived from the validated fields.

        Args:
            context: Validation context supplied by pydantic; unused.

        Raises:
            TokenizerError: If the pre-tokenizer pattern does not compile.
        """
        try:
            self._pretokenizer = regex.compile(self.pretokenizer_pattern)
        except regex.error as error:
            raise TokenizerError(f"pre-tokenizer pattern could not be compiled: {error}") from None

        self._ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._id_to_piece = {token_id: piece for piece, token_id in self.vocab.items()}
        self._id_to_piece.update({token_id: piece for piece, token_id in self.special_tokens.items()})

        decoder = {char: value for value, char in byte_to_unicode().items()}
        special_ids = set(self.special_tokens.values())
        for token_id, piece in self._id_to_piece.items():
            if token_id in special_ids:
                self._token_bytes[token_id] = b""
            else:
                self._token_bytes[token_id] = bytes(decoder[char] for char in piece if char in decoder)

    @classmethod
    def from_files(cls, vocab_path: Path, merges_path: Path, tokenizer_path: Optional[Path] = None) -> "BpeTokenizer":
        """Build a tokenizer from the files shipped with the model.

        Args:
            vocab_path: Path to ``vocab.json``.
            merges_path: Path to ``merges.txt``.
            tokenizer_path: Optional path to ``tokenizer.json``, read for the
                special tokens and the pre-tokenizer pattern, neither of which
                appears in ``vocab.json``.

        Returns:
            The ready-to-use tokenizer.

        Raises:
            TokenizerError: If a file is missing or malformed.
        """
        vocab = _read_vocab(vocab_path)
        merges = _read_merges(merges_path)
        if tokenizer_path is None:
            return cls(vocab=vocab, merges=merges)

        payload = _read_json(tokenizer_path, "tokenizer")
        if not isinstance(payload, dict):
            raise TokenizerError(f"tokenizer file must contain a JSON object: {tokenizer_path}")
        return cls(
            vocab=vocab,
            merges=merges,
            special_tokens=_read_special_tokens(payload),
            pretokenizer_pattern=_read_pretokenizer_pattern(payload) or DEFAULT_PRETOKENIZER_PATTERN,
        )

    @property
    def vocab_size(self) -> int:
        """Number of distinct token ids, special tokens included.

        Returns:
            The token count.
        """
        return len(self._id_to_piece)

    def token_bytes(self, token_id: int) -> bytes:
        """Return the raw bytes a token appends to the generated text.

        Special tokens carry no text and yield an empty result.

        Args:
            token_id: Token id to look up.

        Returns:
            The bytes emitted by that token, empty if the id is unknown.
        """
        return self._token_bytes.get(token_id, b"")

    def emitting_tokens(self) -> List[Tuple[int, bytes]]:
        """Return every token that appends text, paired with the bytes it appends.

        Special tokens are left out: they emit nothing, so a decoder driving
        generation byte by byte can never make progress with them.

        Returns:
            Pairs of token id and emitted bytes.
        """
        return [(token_id, data) for token_id, data in self._token_bytes.items() if data]

    def special_id(self, text: str) -> Optional[int]:
        """Return the id of a special token such as ``<|im_end|>``.

        Args:
            text: Literal text of the special token.

        Returns:
            Its id, or ``None`` if the model does not define it.
        """
        return self.special_tokens.get(text)

    def encode(self, text: str, allow_special: bool = True) -> List[int]:
        """Turn *text* into the token ids the model expects.

        Args:
            text: Text to encode.
            allow_special: Whether markers such as ``<|im_start|>`` should be
                encoded as their single special token rather than as literal text.

        Returns:
            The token ids.
        """
        ids: List[int] = []
        for chunk, special in self._split_specials(text, allow_special):
            if special:
                ids.append(self.special_tokens[chunk])
                continue
            normalised = unicodedata.normalize("NFC", chunk)
            table = byte_to_unicode()
            for match in self._pretokenizer.finditer(normalised):
                mapped = "".join(table[byte] for byte in match.group().encode("utf-8"))
                ids.extend(self.vocab[symbol] for symbol in self._bpe(mapped) if symbol in self.vocab)
        return ids

    def decode(self, token_ids: Iterable[int], skip_special: bool = True) -> str:
        """Turn token ids back into text.

        Args:
            token_ids: Ids to decode.
            skip_special: Whether to drop special tokens instead of printing them.

        Returns:
            The decoded text, with undecodable bytes replaced.
        """
        special_ids = set(self.special_tokens.values())
        raw = bytearray()
        for token_id in token_ids:
            if token_id in special_ids:
                if not skip_special:
                    raw.extend(self._id_to_piece[token_id].encode("utf-8"))
                continue
            raw.extend(self.token_bytes(token_id))
        return raw.decode("utf-8", errors="replace")

    def _split_specials(self, text: str, allow_special: bool) -> List[Tuple[str, bool]]:
        """Cut *text* around the special tokens it contains.

        Args:
            text: Text to split.
            allow_special: When ``False`` the text is returned untouched.

        Returns:
            Pairs of ``(chunk, is_special)`` whose chunks rebuild *text*.
        """
        if not allow_special or not self.special_tokens:
            return [(text, False)] if text else []

        chunks: List[Tuple[str, bool]] = []
        pending = 0
        cursor = 0
        while cursor < len(text):
            match = next((token for token in self.special_tokens if text.startswith(token, cursor)), None)
            if match is None:
                cursor += 1
                continue
            if cursor > pending:
                chunks.append((text[pending:cursor], False))
            chunks.append((match, True))
            cursor += len(match)
            pending = cursor
        if pending < len(text):
            chunks.append((text[pending:], False))
        return chunks

    def _bpe(self, word: str) -> List[str]:
        """Apply the BPE merges to one byte-mapped word.

        Args:
            word: The word, already mapped through the byte table.

        Returns:
            The word split into vocabulary pieces.
        """
        cached = self._bpe_cache.get(word)
        if cached is not None:
            return cached

        symbols = list(word)
        while len(symbols) > 1:
            best_rank = len(self._ranks)
            best_pair: Optional[Tuple[str, str]] = None
            for left, right in zip(symbols, symbols[1:]):
                rank = self._ranks.get((left, right))
                if rank is not None and rank < best_rank:
                    best_rank, best_pair = rank, (left, right)
            if best_pair is None:
                break
            symbols = _merge_pair(symbols, best_pair)

        self._bpe_cache[word] = symbols
        return symbols


def _merge_pair(symbols: List[str], pair: Tuple[str, str]) -> List[str]:
    """Merge every occurrence of *pair* in *symbols*.

    Args:
        symbols: Current split of the word.
        pair: The adjacent symbols to join.

    Returns:
        The updated split.
    """
    merged: List[str] = []
    cursor = 0
    while cursor < len(symbols):
        if cursor + 1 < len(symbols) and (symbols[cursor], symbols[cursor + 1]) == pair:
            merged.append(symbols[cursor] + symbols[cursor + 1])
            cursor += 2
        else:
            merged.append(symbols[cursor])
            cursor += 1
    return merged


def _read_vocab(path: Path) -> Dict[str, int]:
    """Read ``vocab.json``.

    Args:
        path: Path to the file.

    Returns:
        Mapping of token piece to token id.

    Raises:
        TokenizerError: If the file is missing or malformed.
    """
    payload = _read_json(path, "vocabulary")
    if not isinstance(payload, dict) or not payload:
        raise TokenizerError(f"vocabulary file must contain a non-empty JSON object: {path}")
    return {str(piece): int(token_id) for piece, token_id in payload.items()}


def _read_merges(path: Path) -> List[Tuple[str, str]]:
    """Read ``merges.txt``, skipping its version header and blank lines.

    Args:
        path: Path to the file.

    Returns:
        The merge rules in priority order.

    Raises:
        TokenizerError: If the file cannot be read.
    """
    try:
        with path.open(encoding="utf-8") as stream:
            lines = stream.read().split("\n")
    except OSError as error:
        raise TokenizerError(f"merges file could not be read: {path} ({error})") from None

    merges: List[Tuple[str, str]] = []
    for line in lines:
        if not line or line.startswith("#version"):
            continue
        parts = line.split(" ")
        if len(parts) == 2:
            merges.append((parts[0], parts[1]))
    return merges


def _read_special_tokens(payload: Dict[str, Any]) -> Dict[str, int]:
    """Collect the added tokens declared in a decoded ``tokenizer.json``.

    Args:
        payload: Decoded contents of the file.

    Returns:
        Mapping of special token text to id; empty if none are declared.
    """
    specials: Dict[str, int] = {}
    for entry in payload.get("added_tokens", []):
        if isinstance(entry, dict) and isinstance(entry.get("content"), str) and isinstance(entry.get("id"), int):
            specials[entry["content"]] = entry["id"]
    return specials


def _read_pretokenizer_pattern(payload: Dict[str, Any]) -> Optional[str]:
    """Find the pre-tokenizer pattern a model declares in ``tokenizer.json``.

    Reading it rather than assuming Qwen3's is what lets the tokenizer follow
    another model's word-splitting rules.

    Args:
        payload: Decoded contents of the file.

    Returns:
        The declared pattern, or ``None`` if the file holds no usable one.
    """
    pending: List[Any] = [payload.get("pre_tokenizer")]
    while pending:
        node = pending.pop(0)
        if not isinstance(node, dict):
            continue
        pattern = node.get("pattern")
        if isinstance(pattern, dict) and isinstance(pattern.get("Regex"), str):
            return str(pattern["Regex"])
        pending.extend(node.get("pretokenizers", []))
    return None


def _read_json(path: Path, kind: str) -> Any:
    """Read and decode a JSON file belonging to the tokenizer.

    Args:
        path: Path to the file.
        kind: Human-readable description used in error messages.

    Returns:
        The decoded payload.

    Raises:
        TokenizerError: If the file is missing or not valid JSON.
    """
    try:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise TokenizerError(f"{kind} file could not be read: {path} ({error})") from None


def token_pieces(tokenizer: BpeTokenizer, token_ids: Sequence[int]) -> List[str]:
    """Return the printable piece of each token, for debugging and visualisation.

    Args:
        tokenizer: Tokenizer holding the vocabulary.
        token_ids: Ids to describe.

    Returns:
        One readable piece per id.
    """
    return [tokenizer.token_bytes(token_id).decode("utf-8", errors="replace") for token_id in token_ids]
