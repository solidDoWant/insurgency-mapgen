"""`mapgen corpus run` keeps its worker count small unless the caller asks for more."""

from mapgen.cli import build_parser


def test_corpus_run_defaults_to_two_jobs() -> None:
    args = build_parser().parse_args(["corpus", "run"])
    assert args.jobs == 2


def test_corpus_run_jobs_flag_overrides_the_default() -> None:
    args = build_parser().parse_args(["corpus", "run", "--jobs", "5"])
    assert args.jobs == 5
