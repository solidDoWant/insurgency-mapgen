"""The compile caches of the CI stages share one volume, so each has a limit that still holds a full run."""

import re
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

from tests import conftest

CI_YAML = Path(__file__).resolve().parents[2] / "ci.yaml"
MIB = 1024 * 1024
# The largest cache that one full master run wrote from empty, measured on the `sim-5` stage. Below this size, a
# run evicts programs that it needs again on the next run.
LARGEST_RUN_BYTES = 86_484_525
# All the caches together, a tenth of the 29.4 GiB volume.
ALL_CACHES_BYTES = 3 * 1024 * MIB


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


def test_every_stage_cache_holds_a_full_run_with_room_for_growth() -> None:
    limits = _stage_limits()
    assert "jax/sim-5" in limits
    for folder, found in limits.items():
        # A pull request run and a push run of a stage start from the same saved folder.
        assert len(found) == 1, f"{folder}: its commands set different limits {sorted(found)}"
        assert min(found) >= 1.5 * LARGEST_RUN_BYTES, folder


def test_all_stage_caches_at_their_limit_take_a_tenth_of_the_volume() -> None:
    assert sum(max(found) for found in _stage_limits().values()) <= ALL_CACHES_BYTES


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
