"""Reading the two input files and writing the results file.

A problem with a whole file is fatal and raises. A problem with one entry is
not: it is reported on stderr and the entry is skipped.
"""

import json
import sys
from pathlib import Path
from typing import Any, List, Sequence

from pydantic import ValidationError

from .models import FunctionCall, FunctionDefinition, PromptEntry


class InputError(Exception):
    """Raised when an input file cannot be read or is not a JSON array."""


class OutputError(Exception):
    """Raised when the results file cannot be written."""


def warn(message: str) -> None:
    """Report a non-fatal problem on stderr.

    Args:
        message: The text to show.
    """
    print(f"warning: {message}", file=sys.stderr)


def load_json_array(path: Path, kind: str) -> List[Any]:
    """Read a file that must hold a JSON array.

    Args:
        path: The file to read.
        kind: How to name the file in error messages.

    Returns:
        The entries of the array.

    Raises:
        InputError: If the file cannot be read, is not JSON, or is not an array.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise InputError(f"{kind} file could not be read: {path} ({error})") from None
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise InputError(f"{kind} file is not valid JSON: {path} ({error})") from None

    if not isinstance(payload, list):
        raise InputError(f"{kind} file must hold a JSON array: {path}")
    return payload


def load_function_definitions(path: Path) -> List[FunctionDefinition]:
    """Load the functions the model may choose from.

    Args:
        path: The functions definition file.

    Returns:
        The usable definitions, in file order.

    Raises:
        InputError: If the file holds no usable definition.
    """
    definitions: List[FunctionDefinition] = []
    for index, entry in enumerate(load_json_array(path, "functions definition")):
        try:
            definitions.append(FunctionDefinition.model_validate(entry))
        except ValidationError as error:
            warn(f"skipping function definition {index} in {path}: {_first_problem(error)}")

    if not definitions:
        raise InputError(f"no usable function definition in {path}")
    return definitions


def load_prompts(path: Path) -> List[str]:
    """Load the requests to answer.

    Args:
        path: The prompts file.

    Returns:
        The prompts, in file order.

    Raises:
        InputError: If the file cannot be read.
    """
    prompts: List[str] = []
    for index, entry in enumerate(load_json_array(path, "prompts")):
        try:
            prompts.append(PromptEntry.model_validate(entry).prompt)
        except ValidationError as error:
            warn(f"skipping prompt {index} in {path}: {_first_problem(error)}")
    return prompts


def write_results(path: Path, results: Sequence[FunctionCall]) -> None:
    """Write every answer as one JSON array, creating the directory if needed.

    Args:
        path: The results file to write.
        results: One call per prompt.

    Raises:
        OutputError: If the file cannot be written.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps([result.model_dump() for result in results], indent=2, ensure_ascii=False)
        path.write_text(payload + "\n", encoding="utf-8")
    except OSError as error:
        raise OutputError(f"results file could not be written: {path} ({error})") from None


def _first_problem(error: ValidationError) -> str:
    """Condense a validation error into one line.

    Args:
        error: The error raised while validating one entry.

    Returns:
        A short "field: message" description of the first problem.
    """
    first = error.errors()[0]
    field = ".".join(str(part) for part in first["loc"]) or "entry"
    return f"{field}: {first['msg']}"
