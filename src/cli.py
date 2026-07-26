"""Command-line interface: argument parsing and validated runtime configuration.

The spec mandates the following invocation::

    uv run python -m src [--functions_definition <file>] [--input <file>] [--output <file>]
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .io_utils import InputError, OutputError, load_function_definitions, load_prompts, write_results
from .pipeline import PipelineError, build_pipeline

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
        device: Device to pin the model to, or ``None`` to pick the best that works.
        verbose: Whether to report per-prompt progress on stderr.
        trace: Whether to report every generation step on stderr.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    functions_definition: Path = Field(default=DEFAULT_FUNCTIONS_DEFINITION)
    input_path: Path = Field(default=DEFAULT_INPUT)
    output_path: Path = Field(default=DEFAULT_OUTPUT)
    model_name: str = Field(default=DEFAULT_MODEL, min_length=1)
    device: Optional[str] = Field(default=None)
    verbose: bool = Field(default=False)
    trace: bool = Field(default=False)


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
        "--device",
        type=str,
        default=None,
        metavar="<device>",
        help="device to run the model on, e.g. cpu or cuda:0 (default: the fastest that works)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="report per-prompt progress on stderr",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="show every generation step: what the model wanted, what the constraint allowed",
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
    """Read the input files, answer every prompt, and write the results.

    Every foreseeable failure is reported as one line on stderr; the catch-all
    is there so that an unforeseen one is reported the same way rather than as a
    traceback, since a crash counts as a non-functional program.

    Args:
        argv: Argument vector to parse; ``None`` means ``sys.argv[1:]``.

    Returns:
        Process exit status: ``0`` on success, non-zero on failure.
    """
    try:
        config = parse_args(argv)
        definitions = load_function_definitions(config.functions_definition)
        prompts = load_prompts(config.input_path)
        pipeline = build_pipeline(
            definitions, config.model_name, config.device, config.verbose, config.trace
        )
        write_results(config.output_path, pipeline.run(prompts))
    except (InputError, OutputError, PipelineError) as error:
        return _fail(str(error))
    except ValidationError as error:
        return _fail(f"invalid configuration: {error.errors()[0]['msg']}")
    except KeyboardInterrupt:
        return _fail("interrupted")
    except Exception as error:  # noqa: BLE001 - a crash would count as non-functional
        return _fail(f"unexpected failure: {type(error).__name__}: {error}")

    print(f"wrote {config.output_path}")
    return 0


def _fail(message: str) -> int:
    """Report a fatal problem on stderr.

    Args:
        message: Explanation to show the user.

    Returns:
        The exit status to return from :func:`main`.
    """
    print(f"error: {message}", file=sys.stderr)
    return 1
