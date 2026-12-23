"""The CI stages share one compile cache on a volume of limited size, so its limit still holds a full run."""

import re
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

from tests import conftest

CI_YAML = Path(__file__).resolve().parents[2] / "ci.yaml"
MIB = 1024 * 1024
MB = 1_000_000
# What one full master run of a stage uses, in MB. The programs come from the runs of 2026-12-21 that started with
# empty caches; their size comes from what the full runs of 2026-12-22 added, because newer code compiles to larger
# programs. Where the caches held more than that product, the largest cache counts. The stages had a cache each then, so
# a program that several stages use counts several times here.
# The `sim` shards are estimates since the splits into 30 and 40: each file takes the share of its old stage's
# cache that it has of the stage's time.
FULL_RUN_MB = {
    "unit": 1,
    "sim": 7,
    "sim-2": 41,
    "sim-3": 23,
    "sim-4": 40,
    "sim-5": 31,
    "sim-6": 19,
    "sim-7": 48,
    "sim-8": 62,
    "sim-9": 25,
    "sim-10": 37,
    "sim-11": 36,
    "sim-12": 40,
    "sim-13": 42,
    "sim-14": 53,
    "sim-15": 44,
    "sim-16": 34,
    "sim-17": 42,
    "sim-18": 43,
    "sim-19": 44,
    "sim-20": 40,
    "sim-21": 39,
    "sim-22": 46,
    "sim-23": 40,
    "sim-24": 43,
    "sim-25": 36,
    "sim-26": 45,
    "sim-27": 40,
    "sim-28": 45,
    "sim-29": 44,
    "sim-30": 45,
    "sim-31": 43,
    "sim-32": 43,
    "sim-33": 43,
    "sim-34": 47,
    "sim-35": 46,
    "sim-36": 38,
    "sim-37": 45,
    "sim-38": 41,
    "sim-39": 45,
    "sim-40": 41,
    "sim-pipeline": 60,
    "sim-slow": 8,
    "sim-slow-3": 50,
}
# The volume as `df` counts it: 29.4 GiB, less the 5% that ext4 reserves.
VOLUME_BYTES = int(27.9 * 1024 * MIB)
FREE_BYTES = 10 * 1024 * MIB
# Everything else on the volume at its largest: the images of a run (4.0 GB), Docker's build cache at the budget that
# the cleanup trims it to (8 GB), and uv's packages, the kept environment and the saved test results (2.5 GB).
OTHER_BYTES = 14_500 * MB


# How many stages can add programs between two prunes: more than the memory gate ever starts at the same time.
STAGES_AT_ONCE = 6


def _cache_commands() -> dict[str, str]:
    """The commands of ci.yaml that use a compile cache, by stage and key."""
    commands = {}
    for name, stage in yaml.safe_load(CI_YAML.read_text())["stages"].items():
        for key in ("run", "run-pull-request"):
            if "JAX_COMPILATION_CACHE_DIR" in stage.get(key, ""):
                commands[f"{name} {key}"] = stage[key]
    return commands


def _limit() -> int:
    """The one limit that every command sets."""
    limits = {re.search(rf"{conftest.JAX_CACHE_LIMIT_ENV}=(\d+) ", c) for c in _cache_commands().values()}
    assert None not in limits
    values = {int(found.group(1)) for found in limits if found is not None}
    assert len(values) == 1, sorted(values)
    return values.pop()


def test_every_stage_uses_the_shared_cache_without_the_limit_of_jax() -> None:
    commands = _cache_commands()
    assert {f"{stage} run" for stage in FULL_RUN_MB} <= set(commands)
    for name, command in commands.items():
        folder = re.search(r'JAX_COMPILATION_CACHE_DIR="\$\(uv cache dir\)/([^"]+)"', command)
        assert folder is not None, name
        assert folder.group(1) == "jax/shared", name
        assert "JAX_COMPILATION_CACHE_MAX_SIZE" not in command, name


def test_the_shared_cache_holds_a_full_run_with_room_for_changed_code() -> None:
    assert _limit() >= 1.5 * sum(FULL_RUN_MB.values()) * MB


def test_the_cache_at_its_limit_leaves_room_on_the_volume() -> None:
    added = STAGES_AT_ONCE * max(FULL_RUN_MB.values()) * MB
    assert VOLUME_BYTES - OTHER_BYTES - _limit() - added >= FREE_BYTES


def test_the_cache_line_counts_the_programs_that_the_limit_counts(tmp_path: Path) -> None:
    (tmp_path / "a-cache").write_bytes(b"x" * 70)
    (tmp_path / "b-cache").write_bytes(b"x" * 30)
    (tmp_path / "a-atime").write_bytes(b"x" * 8)
    (tmp_path / "compile-misses").mkdir()
    (tmp_path / "compile-misses" / "sim.json").write_text("{}")
    line = conftest.jax_cache_summary(tmp_path, "100")
    assert line == f"jax compilation cache {tmp_path}: 2 programs, 100 bytes (limit 100 bytes)"


@pytest.mark.parametrize("limit", [None, ""])
def test_the_cache_line_names_no_limit_when_none_is_set(tmp_path: Path, limit: str | None) -> None:
    assert conftest.jax_cache_summary(tmp_path, limit).endswith(": 0 programs, 0 bytes (no limit)")


def test_a_program_dropped_while_the_line_is_built_is_left_out(tmp_path: Path) -> None:
    (tmp_path / "a-cache").write_bytes(b"x" * 70)
    # A dangling link is listed but has no file to measure, like a program removed after the folder was listed.
    (tmp_path / "gone-cache").symlink_to(tmp_path / "missing")
    assert ": 1 programs, 70 bytes" in conftest.jax_cache_summary(tmp_path, None)
