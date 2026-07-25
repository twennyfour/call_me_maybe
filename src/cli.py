"""Command-line interface: argument parsing and validated runtime configuration.

The spec mandates the following invocation::

    uv run python -m src [--functions_definition <file>] [--input <file>] [--output <file>]
"""

import argparse
from pathlib import Path
from typing import Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_FUNCTIONS_DEFINITION = Path("data/input/functions_definition.json")
DEFAULT_INPUT = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT = Path("data/output/function_calling_results.json")
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


class RunConfig(BaseModel):
    """Validated runtime configuration for a single program run.

    Attributes:
        functions_definition: Path to the JSON file describing callable functions.
        input_path: Path to the JSON file holding the natural-language prompts.
        output_path: Path of the JSON array of function calls to write.
        model_name: Hugging Face identifier of the model to drive.
        verbose: Whether to report per-prompt progress on stderr.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    functions_definition: Path = Field(default=DEFAULT_FUNCTIONS_DEFINITION)
    input_path: Path = Field(default=DEFAULT_INPUT)
    output_path: Path = Field(default=DEFAULT_OUTPUT)
    model_name: str = Field(default=DEFAULT_MODEL, min_length=1)
    verbose: bool = Field(default=False)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the program.

    Returns:
        The configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Translate natural-language prompts into structured JSON function calls.",
    )
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=DEFAULT_FUNCTIONS_DEFINITION,
        metavar="<file>",
        help=f"function definitions file (default: {DEFAULT_FUNCTIONS_DEFINITION})",
    )
    parser.add_argument(
        "--input",
        dest="input_path",
        type=Path,
        default=DEFAULT_INPUT,
        metavar="<file>",
        help=f"prompts file (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        dest="output_path",
        type=Path,
        default=DEFAULT_OUTPUT,
        metavar="<file>",
        help=f"results file (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--model",
        dest="model_name",
        type=str,
        default=DEFAULT_MODEL,
        metavar="<name>",
        help=f"model identifier to use (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="report per-prompt progress on stderr",
    )
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> RunConfig:
    """Parse command-line arguments into a validated configuration.

    Args:
        argv: Argument vector to parse; ``None`` means ``sys.argv[1:]``.

    Returns:
        The validated :class:`RunConfig`.
    """
    namespace = build_parser().parse_args(argv)
    return RunConfig.model_validate(vars(namespace))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the program.

    Args:
        argv: Argument vector to parse; ``None`` means ``sys.argv[1:]``.

    Returns:
        Process exit status: ``0`` on success, non-zero on failure.
    """
    config = parse_args(argv)
    print(f"functions_definition: {config.functions_definition}")
    print(f"input:                {config.input_path}")
    print(f"output:               {config.output_path}")
    print(f"model:                {config.model_name}")
    return 0
