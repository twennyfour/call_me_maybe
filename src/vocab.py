"""Learning which bytes hide behind every token id.

The model scores token ids, but the rules in grammar.py judge bytes, so the
decoder needs to know what bytes a candidate token would print before accepting
it. The model ships that in vocab.json, with one catch: tokens are stored with
every byte mapped to a printable character, so that the file stays readable
text. That mapping is undone here.
"""

import json
from pathlib import Path
from typing import Dict, List


def byte_to_character() -> Dict[int, str]:
    """Build the mapping the vocabulary file uses to stay printable.

    Bytes that are already printable stand for themselves; the other 68 are
    given an unused character above them, in order.

    Returns:
        One character for each of the 256 byte values.
    """
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    mapping = {byte: chr(byte) for byte in printable}
    for offset, byte in enumerate(byte for byte in range(256) if byte not in mapping):
        mapping[byte] = chr(256 + offset)
    return mapping


def load_token_bytes(vocab_path: Path) -> List[bytes]:
    """Read the vocabulary and return the bytes each token id prints.

    Both shapes a model may ship are accepted: a vocab.json, which is the table
    itself, and a tokenizer.json, which keeps the same table under "model".
    Ids the file does not describe, such as markers added on top of the
    vocabulary, are left empty; the decoder treats those as unusable.

    Args:
        vocab_path: The vocab.json or tokenizer.json file of the model.

    Returns:
        A table indexed by token id.

    Raises:
        ValueError: If the file holds no vocabulary at all.
    """
    payload = json.loads(vocab_path.read_text(encoding="utf-8"))
    if isinstance(payload.get("model"), dict):
        payload = payload["model"].get("vocab")
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"no vocabulary found in {vocab_path}")

    vocabulary: Dict[str, int] = payload
    character_to_byte = {character: byte for byte, character in byte_to_character().items()}

    table = [b""] * (max(vocabulary.values(), default=-1) + 1)
    for token, token_id in vocabulary.items():
        if all(character in character_to_byte for character in token):
            table[token_id] = bytes(character_to_byte[character] for character in token)
    return table
