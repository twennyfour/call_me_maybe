"""The command line: parse the arguments, run everything, report failures.

The mandated invocation is:

    uv run python -m src [--functions_definition <file>] [--input <file>] [--output <file>]

main catches everything, because a traceback on the terminal counts as a
program that does not work.
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from .io_utils import InputError, OutputError, load_function_definitions, load_prompts, write_results
from .pipeline import DEFAULT_MODEL, PipelineError, build_pipeline

DEFAULT_FUNCTIONS_DEFINITION = Path("data/input/functions_definition.json")
DEFAULT_INPUT = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT = Path("data/output/function_calling_results.json")


class RunConfig(BaseModel):
    """Everything one run needs to know.

    Attributes:
        functions_definition: The file describing the callable functions.
        input_path: The file holding the prompts.
        output_path: The file to write the calls to.
        model_name: The model to drive.
        verbose: Whether to report each answer on stderr.
        trace: Whether to report every step of every generation on stderr.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    functions_definition: Path = Field(default=DEFAULT_FUNCTIONS_DEFINITION)
    input_path: Path = Field(default=DEFAULT_INPUT)
    output_path: Path = Field(default=DEFAULT_OUTPUT)
    model_name: str = Field(default=DEFAULT_MODEL, min_length=1)
    verbose: bool = False
    trace: bool = False


def parse_args(argv: Optional[Sequence[str]] = None) -> RunConfig:
    """Read the command line.

    Args:
        argv: The arguments to parse, or None for the real command line.

    Returns:
        The configuration for this run.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Turn natural-language prompts into JSON function calls.",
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
        help=f"model to drive (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="report each answer on stderr",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="report every step of every generation on stderr",
    )
    return RunConfig.model_validate(vars(parser.parse_args(argv)))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Read the inputs, answer every prompt, write the results.

    Args:
        argv: The arguments to parse, or None for the real command line.

    Returns:
        Zero on success, one on failure.
    """
    try:
        config = parse_args(argv)
        definitions = load_function_definitions(config.functions_definition)
        prompts = load_prompts(config.input_path)
        pipeline = build_pipeline(definitions, config.model_name, config.verbose, config.trace)
        write_results(config.output_path, pipeline.run(prompts))
    except (InputError, OutputError, PipelineError) as error:
        return _fail(str(error))
    except KeyboardInterrupt:
        return _fail("interrupted")
    except Exception as error:
        return _fail(f"unexpected failure: {type(error).__name__}: {error}")

    print(f"wrote {config.output_path}")
    return 0


def _fail(message: str) -> int:
    """Report a fatal problem on stderr.

    Args:
        message: What went wrong.

    Returns:
        The exit status to end the program with.
    """
    print(f"error: {message}", file=sys.stderr)
    return 1
