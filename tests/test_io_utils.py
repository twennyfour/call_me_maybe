"""Tests for reading the input files and writing the results file.

The rule under test is where the line sits: a broken file stops the run, a
broken entry only costs a warning.
"""

import json
from pathlib import Path
from typing import Any, List

import pytest

from src.io_utils import (
    InputError,
    OutputError,
    load_function_definitions,
    load_prompts,
    write_results,
)
from src.models import FunctionCall

GOOD_FUNCTIONS: List[Any] = [
    {"name": "fn_greet", "parameters": {"name": {"type": "string"}}},
    {"name": "fn_add_numbers", "parameters": {"a": {"type": "number"}}},
]


def write_json(path: Path, payload: Any) -> Path:
    """Write a JSON file for a test to read back.

    Args:
        path: Where to write.
        payload: What to write.

    Returns:
        The path written to.
    """
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_definitions_are_read_in_file_order(tmp_path: Path) -> None:
    """The definitions come back in the order the file lists them."""
    path = write_json(tmp_path / "functions.json", GOOD_FUNCTIONS)
    assert [d.name for d in load_function_definitions(path)] == ["fn_greet", "fn_add_numbers"]


def test_one_broken_definition_is_skipped(tmp_path: Path) -> None:
    """An unusable entry costs a warning, not the run."""
    path = write_json(tmp_path / "functions.json", [{"name": ""}, *GOOD_FUNCTIONS, "not an object"])
    assert len(load_function_definitions(path)) == 2


def test_a_file_without_a_usable_definition_stops_the_run(tmp_path: Path) -> None:
    """With nothing to choose from there is no point going on."""
    path = write_json(tmp_path / "functions.json", [{"name": ""}])
    with pytest.raises(InputError):
        load_function_definitions(path)


def test_a_missing_file_stops_the_run(tmp_path: Path) -> None:
    """A file that is not there is reported as such."""
    with pytest.raises(InputError):
        load_function_definitions(tmp_path / "absent.json")


def test_a_file_that_is_not_json_stops_the_run(tmp_path: Path) -> None:
    """Text that is not JSON is reported as such."""
    path = tmp_path / "functions.json"
    path.write_text("{ not json", encoding="utf-8")
    with pytest.raises(InputError):
        load_function_definitions(path)


def test_a_file_that_is_not_an_array_stops_the_run(tmp_path: Path) -> None:
    """Both input files are arrays; anything else is refused."""
    path = write_json(tmp_path / "functions.json", {"functions": GOOD_FUNCTIONS})
    with pytest.raises(InputError):
        load_function_definitions(path)


def test_prompts_are_read_and_broken_entries_skipped(tmp_path: Path) -> None:
    """Usable prompts come back in order, the rest are dropped."""
    path = write_json(tmp_path / "prompts.json", [{"prompt": "Greet shrek"}, {"nope": 1}, {"prompt": "Greet john"}])
    assert load_prompts(path) == ["Greet shrek", "Greet john"]


def test_a_prompts_file_without_usable_entries_is_empty(tmp_path: Path) -> None:
    """No prompt is not a fatal problem, unlike no function."""
    path = write_json(tmp_path / "prompts.json", [{"nope": 1}])
    assert load_prompts(path) == []


def test_results_are_written_as_one_array(tmp_path: Path) -> None:
    """The results file holds one object per call, in order."""
    path = tmp_path / "nested" / "results.json"
    calls = [
        FunctionCall(prompt="Greet shrek", name="fn_greet", parameters={"name": "shrek"}),
        FunctionCall(prompt="Add 1 and 2", name="fn_add_numbers", parameters={"a": 1.0, "b": 2.0}),
    ]
    write_results(path, calls)

    written = json.loads(path.read_text(encoding="utf-8"))
    assert written == [call.model_dump() for call in calls]


def test_an_unwritable_destination_is_reported(tmp_path: Path) -> None:
    """A destination that cannot be created raises rather than crashing."""
    blocker = tmp_path / "blocker"
    blocker.write_text("", encoding="utf-8")
    with pytest.raises(OutputError):
        write_results(blocker / "results.json", [])
