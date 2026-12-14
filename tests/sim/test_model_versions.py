"""A simulator model's source cannot change without its version number changing."""

import hashlib
import json
from pathlib import Path

import pytest

from mapgen.sim import model_versions

PINS = Path(__file__).with_name("model_source_hashes.json")
SIM = Path(model_versions.__file__).parent
VERSIONS = {
    "movement": model_versions.MOVEMENT_VERSION,
    "gun": model_versions.GUN_VERSION,
    "recoil": model_versions.RECOIL_VERSION,
    "hit_model": model_versions.HIT_MODEL_VERSION,
    "ladders": model_versions.LADDERS_VERSION,
    "turn_aim_limits": model_versions.TURN_AIM_LIMITS_VERSION,
    "weapon_lowering": model_versions.WEAPON_LOWERING_VERSION,
    "pickup": model_versions.PICKUP_VERSION,
}


def source_hash(model: str) -> str:
    digest = hashlib.sha256()
    for name in model_versions.MODEL_SOURCES[model]:
        digest.update(name.encode() + b"\0" + (SIM / name).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def test_every_versioned_model_has_sources() -> None:
    assert set(model_versions.MODEL_SOURCES) == set(VERSIONS)


@pytest.mark.parametrize("model", sorted(VERSIONS))
def test_model_source_change_comes_with_a_version_bump(model: str) -> None:
    """`model_source_hashes.json` keeps, for each model, the hash of its source at each version. Add an entry for a
    new version; never edit an old one."""
    history = {int(v): h for v, h in json.loads(PINS.read_text(encoding="utf-8"))[model].items()}
    version, current = VERSIONS[model], source_hash(model)
    hint = f"bump the {model} version in mapgen/sim/model_versions.py and add `{version + 1}: {current}` to {PINS.name}"
    assert max(history) == version, f"the pinned history ends at version {max(history)}, the code says {version}"
    assert history[version] == current, f"the {model} source changed without a version bump: {hint}"
    assert [v for v, h in history.items() if h == current] == [version], f"an earlier version has this hash: {hint}"
