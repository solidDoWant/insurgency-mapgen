"""The `mapgen-trace` command: check a human trace, or write the Parquet copy of a version 2 trace."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from mapgen_trace.fields import TraceError
from mapgen_trace.reader import convert_trace, read_trace


def _check(arguments: argparse.Namespace) -> int:
    read_trace(arguments.file)
    print(f"{arguments.file}: ok")
    return 0


def _convert(arguments: argparse.Namespace) -> int:
    for path in convert_trace(arguments.source, arguments.prefix):
        print(path)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mapgen-trace", description="Check and convert human traces.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    check = commands.add_parser(
        "check",
        help="check a human trace",
        description="Check a human trace of either version (gzip or plain JSON, or a Parquet copy). "
        "Prints one line and exits 0 when it is valid; prints the first problem and exits 1 when not.",
    )
    check.add_argument("file", type=Path, help="the trace, or one file of its Parquet copy")
    check.set_defaults(handler=_check)
    convert = commands.add_parser(
        "convert",
        help="check a version 2 human trace and write its Parquet copy",
        description="Read and check a version 2 human trace (gzip or plain JSON), then write its Parquet copy as "
        "PREFIX.samples.parquet, PREFIX.events.parquet and PREFIX.players.parquet. PREFIX may also end in "
        ".trace.parquet.",
    )
    convert.add_argument("source", type=Path, help="the trace, <round>.trace.json.gz")
    convert.add_argument("prefix", type=Path, help="the prefix of the three Parquet files")
    convert.set_defaults(handler=_convert)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command; 0 on success, 1 when the trace is refused."""
    arguments = _parser().parse_args(argv)
    try:
        code: int = arguments.handler(arguments)
    except TraceError as error:
        print(f"mapgen-trace: {error}", file=sys.stderr)
        return 1
    return code


if __name__ == "__main__":
    sys.exit(main())
