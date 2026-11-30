# insurgency-mapgen for developers

For: people who change the code. You know Python and this repository.

insurgency-mapgen is one Python package, `mapgen`, with a command line tool of the same name. [`SPEC.md`](../../SPEC.md) describes the architecture: the corpus, the map model, the nav graph, the objective graph and the analyzers.

The pages on the data model, the metric definitions and how to add an analyzer are not written yet. The metric definitions will be in `docs/dev/metrics.md`, made from the code.

## Getting started

Run `nix develop`, or let `direnv` load `.envrc`. The dev shell has Python 3.12, uv, ruff, shellcheck and the other tools. It does not have the Python packages. uv installs them into `.venv` from `uv.lock`, and every `make` target runs them through `uv run`.

Run `make help` for the full list of commands. The ones you need most:

- `make fmt`: format the code and sort the imports.
- `make lint`: run ruff, mypy in strict mode, shellcheck and the repository checks. It reports every failure before it stops.
- `make test`: run the unit and property tests, and the tests of the scripts.
- `make corpus-check`: run the corpus tests on the official maps. Set `MAPS` to run only some maps, for example `make corpus-check MAPS="ministry_coop"`.

To add a Python package, run `uv add <package>` and commit `pyproject.toml` and `uv.lock`.

## Test tiers

- Unit and property tests use pytest and hypothesis on data made in the tests. `make test` runs them, and CI runs them on every pull request.
- Fixture maps are small maps that this project wrote. The operator compiles them and adds them to `tests/fixtures/`. Their tests are unit tests and run in CI.
- Corpus tests run on the official maps. They have the `corpus` marker and take the `corpus_dir` or `corpus_maps` fixture from `tests/conftest.py`. When the corpus is missing, they skip with a message. They do not run in CI, because CI has no game files.

## Acceptance tests

The checklist for a phase is `docs/acceptance/phase-N.md`. Each scenario names its tests on a `Tests:` line, as pytest node IDs. `make scoreboard` runs those tests and prints which scenarios pass. A test name describes the behaviour that the test checks. It never names a scenario number.
