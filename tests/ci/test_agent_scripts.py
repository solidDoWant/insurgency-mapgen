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
