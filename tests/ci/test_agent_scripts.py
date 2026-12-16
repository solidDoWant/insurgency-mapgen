"""The pre-handback check and the model-hash script that agents run."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

from mapgen.sim import model_versions as mv

ROOT = Path(__file__).resolve().parents[2]


def load(name: str, file: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "agents" / file)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


precheck = load("precheck", "precheck.py")
model_hashes = load("model_hashes", "model-hashes.py")

MAKEFILE = (
    "SIM_2_TESTS :=\nSIM_2_TESTS += tests/sim/test_named.py\nUNIT_TESTS_IN_SPLIT_DIRS := tests/sim/test_unit.py\n"
)


def test_precheck_reports_a_new_sim_test_that_is_in_no_group() -> None:
    new = ["tests/sim/test_named.py", "tests/sim/test_unit.py", "tests/sim/test_loose.py", "tests/unit/test_other.py"]
    assert precheck.ungrouped(new, MAKEFILE) == ["tests/sim/test_loose.py"]


def test_precheck_does_not_match_a_group_name_in_a_comment_or_a_longer_path() -> None:
    text = MAKEFILE + "# tests/sim/test_loose.py\nSIM_3_TESTS += tests/sim/test_loose.py.bak\n"
    assert precheck.ungrouped(["tests/sim/test_loose.py"], text) == ["tests/sim/test_loose.py"]


def test_precheck_accepts_a_timings_section_with_a_measured_time() -> None:
    assert precheck.has_measured_timings("## Summary\nx\n## Timings\nstep_games 3.98 s vs 12 ms\n## Other\n")


@pytest.mark.parametrize(
    "body",
    [
        "## Summary\nit took 3.98 s\n",
        "## Timings\nfaster than before\n",
        "## Timings\n\n## Other\n3.98 s\n",
        "## Timings\nran 3 tests\n",
        "## Timings\n3.98 s\n",
        "",
    ],
)
def test_precheck_rejects_a_body_without_a_measured_timings_section(body: str) -> None:
    assert not precheck.has_measured_timings(body)


def test_precheck_accepts_a_crlf_body_with_a_measured_timings_section() -> None:
    body, _reason = precheck.read_pr_body(0, "## Summary\r\nx\r\n## Timings\r\nstep_games: 3.98 s\r\n", "")
    assert body is not None
    assert precheck.has_measured_timings(body)


@pytest.mark.parametrize("unit", ["second", "seconds", "minute", "minutes", "hour", "hours", "ms", "min", "h"])
def test_precheck_accepts_every_spelling_of_a_time_unit(unit: str) -> None:
    assert precheck.has_measured_timings(f"## Timings\nstartup: 1 {unit}\n")


def test_precheck_skips_with_gh_stderr_when_gh_pr_view_fails() -> None:
    body, reason = precheck.read_pr_body(1, "", "error connecting to api.github.com\n")
    assert body is None
    assert "error connecting to api.github.com" in reason


def test_precheck_says_no_open_pr_when_the_branch_has_none() -> None:
    body, reason = precheck.read_pr_body(1, "", 'no pull requests found for branch "x"\n')
    assert body is None
    assert reason == "no open PR yet"


def test_the_real_makefile_names_every_group_file_the_check_reads() -> None:
    named = (ROOT / "Makefile").read_text()
    assert precheck.ungrouped(["tests/sim/test_model_versions.py"], named) == []


def test_model_hashes_adds_the_current_version_and_keeps_older_ones(tmp_path: Path) -> None:
    sim = tmp_path / "sim"
    sim.mkdir()
    (sim / "a.py").write_bytes(b"one\r\ntwo\n")
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({"m": {"1": "old1", "2": "stale", "3": "future"}}, indent=2) + "\n")
    assert model_hashes.rewrite(pins, {"m": 2}, {"m": ("a.py",)}, sim)
    data = json.loads(pins.read_text())
    assert data == {"m": {"1": "old1", "2": model_hashes.source_hash(sim, ("a.py",))}}
    assert not model_hashes.rewrite(pins, {"m": 2}, {"m": ("a.py",)}, sim)


def test_model_hashes_agrees_with_the_version_test_on_the_committed_file(tmp_path: Path) -> None:
    pins = tmp_path / "pins.json"
    pins.write_text((ROOT / "tests" / "sim" / "model_source_hashes.json").read_text())
    versions = {
        "movement": mv.MOVEMENT_VERSION,
        "gun": mv.GUN_VERSION,
        "recoil": mv.RECOIL_VERSION,
        "hit_model": mv.HIT_MODEL_VERSION,
        "ladders": mv.LADDERS_VERSION,
        "turn_aim_limits": mv.TURN_AIM_LIMITS_VERSION,
        "weapon_lowering": mv.WEAPON_LOWERING_VERSION,
        "pickup": mv.PICKUP_VERSION,
    }
    assert not model_hashes.rewrite(pins, versions, mv.MODEL_SOURCES, Path(mv.__file__).parent)


@pytest.mark.parametrize(
    ("changed", "added", "expected"),
    [
        (["ci.yaml"], [], True),
        (["Makefile"], [], True),
        ([".tekton/pipeline.yaml"], [], True),
        (["scripts/ci/builder-image-tag.sh"], [], True),
        (["src/mapgen/x.py"], ["tests/unit/test_new.py"], True),
        (["src/mapgen/x.py", "tests/unit/test_old.py"], [], False),
        (["scripts/cipher.py", "ci.yaml.bak"], [], False),
    ],
)
def test_precheck_runs_the_ci_tests_only_for_ci_config_or_a_new_test_file(
    changed: list[str], added: list[str], expected: bool
) -> None:
    assert precheck.needs_ci_tests(changed, added) is expected
