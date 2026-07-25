"""Reading the input files and writing the results file, without ever crashing.

Every failure that the caller cannot recover from is reported as an
:class:`InputError` carrying a message meant to be shown to the user; malformed
individual entries are skipped with a warning instead of aborting the run.
"""

import json
import sys
from pathlib import Path
from typing import Any, List, Sequence

from pydantic import ValidationError

from .models import FunctionCall, FunctionDefinition, PromptEntry


class InputError(Exception):
    """Raised when an input file is missing, unreadable or not usable JSON."""


class OutputError(Exception):
    """Raised when the results file cannot be written."""


def warn(message: str) -> None:
    """Print a warning on stderr.

    Args:
        message: Text to report.
    """
    print(f"warning: {message}", file=sys.stderr)


def _load_json_array(path: Path, kind: str) -> List[Any]:
    """Read *path* and return its top-level JSON array.

    Args:
        path: File to read.
        kind: Human-readable description of the file, used in error messages.

    Returns:
        The decoded list.

    Raises:
        InputError: If the file is missing, unreadable, not valid JSON, or does
            not hold a JSON array at the top level.
    """
    try:
        with path.open(encoding="utf-8") as stream:
            payload = json.load(stream)
    except FileNotFoundError:
        raise InputError(f"{kind} file not found: {path}") from None
    except IsADirectoryError:
        raise InputError(f"{kind} path is a directory, not a file: {path}") from None
    except PermissionError:
        raise InputError(f"{kind} file is not readable: {path}") from None
    except UnicodeDecodeError as error:
        raise InputError(f"{kind} file is not valid UTF-8 text: {path} ({error})") from None
    except json.JSONDecodeError as error:
        raise InputError(f"{kind} file is not valid JSON: {path} (line {error.lineno}: {error.msg})") from None
    except OSError as error:
        raise InputError(f"{kind} file could not be read: {path} ({error})") from None

    if not isinstance(payload, list):
        raise InputError(f"{kind} file must contain a JSON array, found {type(payload).__name__}: {path}")
    return payload


def load_function_definitions(path: Path) -> List[FunctionDefinition]:
    """Load the callable function definitions.

    Entries that do not validate are skipped with a warning; duplicate names
    keep their first occurrence.

    Args:
        path: Path to ``functions_definition.json``.

    Returns:
        The usable function definitions, in file order.

    Raises:
        InputError: If the file cannot be read or holds no usable definition.
    """
    definitions: List[FunctionDefinition] = []
    seen: set[str] = set()

    for index, entry in enumerate(_load_json_array(path, "functions definition")):
        try:
            definition = FunctionDefinition.model_validate(entry)
        except ValidationError as error:
            warn(f"skipping unusable function definition at index {index} in {path}: {_summarise(error)}")
            continue
        if definition.name in seen:
            warn(f"skipping duplicate function definition '{definition.name}' at index {index} in {path}")
            continue
        seen.add(definition.name)
        definitions.append(definition)

    if not definitions:
        raise InputError(f"no usable function definition found in {path}")
    return definitions


def load_prompts(path: Path) -> List[str]:
    """Load the natural-language prompts to process.

    Args:
        path: Path to ``function_calling_tests.json``.

    Returns:
        The prompts, in file order.

    Raises:
        InputError: If the file cannot be read.
    """
    prompts: List[str] = []

    for index, entry in enumerate(_load_json_array(path, "prompts")):
        try:
            prompts.append(PromptEntry.model_validate(entry).prompt)
        except ValidationError as error:
            warn(f"skipping unusable prompt at index {index} in {path}: {_summarise(error)}")

    if not prompts:
        warn(f"no usable prompt found in {path}, the results file will be empty")
    return prompts


def write_results(path: Path, results: Sequence[FunctionCall]) -> None:
    """Write the results as a single JSON array, creating parent directories.

    Args:
        path: Destination file, typically ``data/output/function_calling_results.json``.
        results: Function calls to serialise, one per prompt.

    Raises:
        OutputError: If the destination cannot be created or written.
    """
    payload = [result.model_dump() for result in results]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
    except OSError as error:
        raise OutputError(f"results file could not be written: {path} ({error})") from None


def _summarise(error: ValidationError) -> str:
    """Condense a pydantic validation error into a single line.

    Args:
        error: The error raised while validating one entry.

    Returns:
        A short ``field: message`` description of the first problem found.
    """
    first = error.errors()[0]
    location = ".".join(str(part) for part in first["loc"]) or "<entry>"
    return f"{location}: {first['msg']}"
