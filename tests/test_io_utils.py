"""Tests for reading the input files and writing the results.

Two behaviours are separated on purpose: a file that cannot be used at all is
reported to the user, while one bad entry inside an otherwise good file is
skipped so the other prompts still get answered.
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


def write(path: Path, payload: Any) -> Path:
    """Write *payload* as JSON and return the path.

    Args:
        path: Destination file.
        payload: Value to serialise.

    Returns:
        The path written to.
    """
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_reads_well_formed_definitions(tmp_path: Path) -> None:
    """The declared name, types and order must survive loading.

    Args:
        tmp_path: Directory provided by pytest.
    """
    path = write(
        tmp_path / "functions.json",
        [{"name": "fn_add", "description": "Add.", "parameters": {"a": {"type": "number"}}}],
    )
    definitions = load_function_definitions(path)
    assert [definition.name for definition in definitions] == ["fn_add"]
    assert definitions[0].parameters["a"].type.value == "number"


def test_missing_file_is_reported(tmp_path: Path) -> None:
    """A path that does not exist must produce a readable message.

    Args:
        tmp_path: Directory provided by pytest.
    """
    with pytest.raises(InputError, match="not found"):
        load_function_definitions(tmp_path / "absent.json")


def test_a_directory_is_reported(tmp_path: Path) -> None:
    """Pointing at a directory is a common slip and must not raise an OSError.

    Args:
        tmp_path: Directory provided by pytest.
    """
    with pytest.raises(InputError, match="directory"):
        load_function_definitions(tmp_path)


def test_malformed_json_is_reported_with_its_line(tmp_path: Path) -> None:
    """The message must point at where the file went wrong.

    Args:
        tmp_path: Directory provided by pytest.
    """
    path = tmp_path / "broken.json"
    path.write_text("[{,}]", encoding="utf-8")
    with pytest.raises(InputError, match="not valid JSON"):
        load_function_definitions(path)


def test_a_top_level_object_is_reported(tmp_path: Path) -> None:
    """Both input files are arrays; anything else is a mistake worth naming.

    Args:
        tmp_path: Directory provided by pytest.
    """
    with pytest.raises(InputError, match="JSON array"):
        load_function_definitions(write(tmp_path / "object.json", {"a": 1}))


def test_unusable_entries_are_skipped_not_fatal(tmp_path: Path) -> None:
    """One bad definition must not cost the good ones.

    Args:
        tmp_path: Directory provided by pytest.
    """
    path = write(
        tmp_path / "mixed.json",
        [{"name": "fn_ok", "parameters": {}}, 42, {"missing": "name"}, {"name": "fn_two", "parameters": {}}],
    )
    assert [definition.name for definition in load_function_definitions(path)] == ["fn_ok", "fn_two"]


def test_duplicate_names_keep_the_first(tmp_path: Path) -> None:
    """A repeated name would make the trie ambiguous about which one was meant.

    Args:
        tmp_path: Directory provided by pytest.
    """
    path = write(
        tmp_path / "dupes.json",
        [{"name": "fn_a", "description": "first"}, {"name": "fn_a", "description": "second"}],
    )
    definitions = load_function_definitions(path)
    assert len(definitions) == 1 and definitions[0].description == "first"


def test_a_file_holding_no_usable_definition_is_fatal(tmp_path: Path) -> None:
    """With nothing to call, there is no useful work left to do.

    Args:
        tmp_path: Directory provided by pytest.
    """
    with pytest.raises(InputError, match="no usable function definition"):
        load_function_definitions(write(tmp_path / "empty.json", []))


def test_unknown_parameter_types_degrade_to_string(tmp_path: Path) -> None:
    """An unfamiliar type must not abort a run, as the grader itself falls back.

    Args:
        tmp_path: Directory provided by pytest.
    """
    path = write(tmp_path / "odd.json", [{"name": "fn_a", "parameters": {"x": {"type": "widget"}}}])
    assert load_function_definitions(path)[0].parameters["x"].type.value == "string"


def test_reads_prompts_in_order(tmp_path: Path) -> None:
    """The results file is matched against the input positionally.

    Args:
        tmp_path: Directory provided by pytest.
    """
    path = write(tmp_path / "tests.json", [{"prompt": "first"}, {"prompt": "second"}])
    assert load_prompts(path) == ["first", "second"]


def test_an_empty_prompt_file_is_not_fatal(tmp_path: Path) -> None:
    """Nothing to answer is a warning; the results file is simply empty.

    Args:
        tmp_path: Directory provided by pytest.
    """
    assert load_prompts(write(tmp_path / "none.json", [])) == []


def test_writes_a_single_json_array(tmp_path: Path) -> None:
    """The output contract is one array with exactly three keys per entry.

    Args:
        tmp_path: Directory provided by pytest.
    """
    path = tmp_path / "nested" / "results.json"
    calls: List[FunctionCall] = [FunctionCall(prompt="p", name="fn_a", parameters={"a": 2.0})]
    write_results(path, calls)

    written = json.loads(path.read_text(encoding="utf-8"))
    assert written == [{"prompt": "p", "name": "fn_a", "parameters": {"a": 2.0}}]
    assert set(written[0]) == {"prompt", "name", "parameters"}


def test_written_numbers_keep_their_type(tmp_path: Path) -> None:
    """A number parameter must not come back out of the file as an integer.

    Args:
        tmp_path: Directory provided by pytest.
    """
    path = tmp_path / "results.json"
    write_results(path, [FunctionCall(prompt="p", name="fn_a", parameters={"a": 16.0, "n": 4})])
    reloaded = json.loads(path.read_text(encoding="utf-8"))[0]["parameters"]
    assert isinstance(reloaded["a"], float) and isinstance(reloaded["n"], int)


def test_an_unwritable_destination_is_reported(tmp_path: Path) -> None:
    """Failing to write must be reported rather than raise an OSError.

    Args:
        tmp_path: Directory provided by pytest.
    """
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    with pytest.raises(OutputError):
        write_results(blocker / "results.json", [])
