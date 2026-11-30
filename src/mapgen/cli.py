"""The mapgen command line."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from mapgen import __version__
from mapgen.corpus import CORPUS_ENV, DEFAULT_CORPUS, default_corpus_dir
from mapgen.corpus.manifest import ManifestError, verify


def _corpus_verify(arguments: argparse.Namespace) -> int:
    corpus: Path = arguments.dir if arguments.dir is not None else default_corpus_dir()
    try:
        count, problems = verify(corpus)
    except ManifestError as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    if problems:
        print(f"mapgen: {corpus}: {len(problems)} of {count} files do not match the manifest:", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1
    print(f"{corpus}: all {count} files match the manifest")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mapgen", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    corpus = commands.add_parser("corpus", help="work with the official map corpus")
    corpus_commands = corpus.add_subparsers(dest="corpus_command", required=True, metavar="COMMAND")
    verify_parser = corpus_commands.add_parser(
        "verify",
        help="check every file MANIFEST.json lists against its size and sha256",
        description=(
            "Check every file MANIFEST.json lists against its size and sha256. "
            "Exits 1 and lists the problems when any file is missing or differs."
        ),
    )
    verify_parser.add_argument(
        "dir",
        nargs="?",
        type=Path,
        help=f"the corpus directory (default: ${CORPUS_ENV}, else {DEFAULT_CORPUS})",
    )
    verify_parser.set_defaults(handler=_corpus_verify)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    result: int = arguments.handler(arguments)
    return result


if __name__ == "__main__":
    sys.exit(main())
