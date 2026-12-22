"""The compile caches of the CI stages share one volume, so each has a limit that still holds a full run."""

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
# programs. Where the caches held more than that product, the largest cache counts.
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


def _stage_limits() -> dict[str, set[int]]:
    """The limits that the commands of ci.yaml give each cache folder."""
    limits: dict[str, set[int]] = {}
    for name, stage in yaml.safe_load(CI_YAML.read_text())["stages"].items():
        for key in ("run", "run-pull-request"):
            command = stage.get(key, "")
            folder = re.search(r'JAX_COMPILATION_CACHE_DIR="\$\(uv cache dir\)/([^"]+)"', command)
            if folder is None:
                continue
            limit = re.search(r"JAX_COMPILATION_CACHE_MAX_SIZE=(\d+) ", command)
            assert limit, f"{name}: {key} sets no limit on its compile cache"
            limits.setdefault(folder.group(1), set()).add(int(limit.group(1)))
    return limits


def test_every_stage_cache_holds_a_full_run_with_room_for_changed_code() -> None:
    limits = _stage_limits()
    assert {f"jax/{stage}" for stage in FULL_RUN_MB} <= set(limits)
    for folder, found in limits.items():
        # A pull request run and a push run of a stage start from the same saved folder.
        assert len(found) == 1, f"{folder}: its commands set different limits {sorted(found)}"
    for stage, used in FULL_RUN_MB.items():
        assert min(limits[f"jax/{stage}"]) >= 1.5 * used * MB, stage


def test_all_stage_caches_at_their_limit_leave_room_on_the_volume() -> None:
    caches = sum(max(found) for found in _stage_limits().values())
    assert VOLUME_BYTES - OTHER_BYTES - caches >= FREE_BYTES


def test_the_cache_line_counts_the_programs_that_the_limit_counts(tmp_path: Path) -> None:
    (tmp_path / "a-cache").write_bytes(b"x" * 70)
    (tmp_path / "b-cache").write_bytes(b"x" * 30)
    (tmp_path / "a-atime").write_bytes(b"x" * 8)
    (tmp_path / "compile-misses").mkdir()
    (tmp_path / "compile-misses" / "sim.json").write_text("{}")
    line = conftest.jax_cache_summary(tmp_path, "100")
    assert line == f"jax compilation cache {tmp_path}: 2 programs, 100 bytes (limit 100 bytes)"


@pytest.mark.parametrize("limit", [None, "", "-1"])
def test_the_cache_line_names_no_limit_when_none_is_set(tmp_path: Path, limit: str | None) -> None:
    assert conftest.jax_cache_summary(tmp_path, limit).endswith(": 0 programs, 0 bytes (no limit)")


def test_a_program_dropped_while_the_line_is_built_is_left_out(tmp_path: Path) -> None:
    (tmp_path / "a-cache").write_bytes(b"x" * 70)
    # A dangling link is listed but has no file to measure, like a program removed after the folder was listed.
    (tmp_path / "gone-cache").symlink_to(tmp_path / "missing")
    assert ": 1 programs, 70 bytes" in conftest.jax_cache_summary(tmp_path, None)
