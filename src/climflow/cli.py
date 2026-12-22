"""Command-line interface for climflow."""

import argparse
import logging
import sys
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import yaml
from pydantic import ValidationError

from climflow.config import load_config


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="climflow",
        description="Compute climate indices from station CSV or NetCDF data.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("validate", "Validate a YAML run configuration file."),
        ("run", "Run climate index calculations from a YAML configuration file."),
    ):
        subparser = subparsers.add_parser(name, help=help_text)
        subparser.add_argument(
            "config",
            type=Path,
            help="Path to the YAML configuration file.",
        )
    return parser


@contextmanager
def _quiet_cli_imports() -> Iterator[None]:
    pint_logger = logging.getLogger("pint")
    previous_level = pint_logger.level
    pint_logger.setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Import\(s\) unavailable to set up matplotlib support",
                category=UserWarning,
            )
            yield
    finally:
        pint_logger.setLevel(previous_level)


def _format_error(error: ValueError | OSError | yaml.YAMLError) -> str:
    if isinstance(error, ValidationError):
        lines: list[str] = []
        for item in error.errors():
            loc = ".".join(str(part) for part in item["loc"])
            msg = item["msg"]
            if not loc:
                loc = (
                    "config.indices"
                    if "duplicate index" in msg.lower()
                    else "config"
                )
            lines.append(f"{loc}: {msg}")
        return "\n".join(lines)
    return str(error)


def _load_runner() -> Callable[[Path], Path]:
    with _quiet_cli_imports():
        from climate_indices import logging_config

        from climflow import runner

    logging_config.configure_logging(log_level="WARNING")
    logging.getLogger("climate_indices").setLevel(logging.WARNING)
    return runner.run


def main(argv: Sequence[str] | None = None) -> int:
    """Run the climflow command-line interface."""
    args = _build_parser().parse_args(argv)
    action = load_config if args.command == "validate" else _load_runner()
    try:  # boundary: ui
        result = action(args.config)
    except (ValueError, OSError, yaml.YAMLError) as error:
        print(_format_error(error), file=sys.stderr)
        return 1
    if isinstance(result, Path):
        print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
