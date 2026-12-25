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


def test_precheck_skips_paused_test_files_and_names_them() -> None:
    paused = frozenset({"tests/sim/test_paused.py"})
    run, skipped = precheck.split_paused(["tests/sim/test_paused.py", "tests/ci/test_other.py"], paused)
    assert run == ["tests/ci/test_other.py"]
    assert skipped == ["tests/sim/test_paused.py"]


def test_precheck_runs_every_file_when_none_is_paused() -> None:
    files = ["tests/ci/test_a.py", "tests/sim/test_b.py"]
    assert precheck.split_paused(files, frozenset()) == (files, [])


def test_precheck_reads_the_paused_list_from_the_shared_file() -> None:
    listed = precheck.sim_groups.paused(precheck.ROOT)
    assert listed
    assert precheck.split_paused(sorted(listed), listed) == ([], sorted(listed))


def test_precheck_asks_for_the_ledger_owners_only_when_the_ledger_changed(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[list[str]] = []

    def run(cmd: list[str]) -> tuple[bool, str]:
        ran.append(cmd)
        return False, "a.b: not_modelled, and its owner is closed"

    monkeypatch.setattr(precheck, "run", run)
    assert precheck.ledger_owners_check(["src/mapgen/sim/ledger.py"])[0]
    assert ran == []
    ok, detail = precheck.ledger_owners_check(["src/mapgen/sim/ledger/01_movement.yaml"])
    assert not ok
    assert "a.b" in detail
    assert ran[0][-2:] == ["mapgen.sim.ledger", "--owners"]
