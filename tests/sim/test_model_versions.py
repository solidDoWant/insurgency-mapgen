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
    pinned = json.loads(PINS.read_text(encoding="utf-8"))[model]
    assert pinned == {"version": VERSIONS[model], "sha256": source_hash(model)}, (
        f"the {model} model's source or version changed: bump its version in mapgen/sim/model_versions.py "
        f"and put the new version and hash {source_hash(model)} in {PINS.name}"
    )
