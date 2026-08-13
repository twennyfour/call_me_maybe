"""Tests for the command line.

Two things matter here: the mandated flags are understood, and no failure ever
reaches the terminal as a traceback.
"""

import json
from pathlib import Path

from src.cli import DEFAULT_INPUT, DEFAULT_OUTPUT, main, parse_args
from src.pipeline import DEFAULT_MODEL


def test_the_defaults_are_the_mandated_paths() -> None:
    """Run with no flag at all and the subject's paths and model are used."""
    config = parse_args([])

    assert config.input_path == DEFAULT_INPUT
    assert config.output_path == DEFAULT_OUTPUT
    assert config.model_name == DEFAULT_MODEL
    assert not config.verbose
    assert not config.trace


def test_another_model_can_be_asked_for() -> None:
    """The program is not tied to the model the subject names."""
    assert parse_args(["--model", "HuggingFaceTB/SmolLM2-135M-Instruct"]).model_name == (
        "HuggingFaceTB/SmolLM2-135M-Instruct"
    )


def test_every_flag_is_understood(tmp_path: Path) -> None:
    """The three mandated flags, plus the optional one, are read."""
    config = parse_args(
        [
            "--functions_definition",
            str(tmp_path / "functions.json"),
            "--input",
            str(tmp_path / "prompts.json"),
            "--output",
            str(tmp_path / "results.json"),
            "--verbose",
            "--trace",
        ]
    )

    assert config.functions_definition == tmp_path / "functions.json"
    assert config.input_path == tmp_path / "prompts.json"
    assert config.output_path == tmp_path / "results.json"
    assert config.verbose
    assert config.trace


def test_a_missing_input_file_fails_without_a_traceback(tmp_path: Path, capsys: object) -> None:
    """A file that is not there ends the run cleanly, before any model is loaded."""
    status = main(["--functions_definition", str(tmp_path / "absent.json")])

    assert status == 1


def test_an_unusable_definitions_file_fails_cleanly(tmp_path: Path) -> None:
    """A file holding nothing usable is refused the same way."""
    path = tmp_path / "functions.json"
    path.write_text(json.dumps([{"name": ""}]), encoding="utf-8")

    assert main(["--functions_definition", str(path)]) == 1
