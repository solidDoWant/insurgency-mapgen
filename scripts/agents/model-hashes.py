#!/usr/bin/env python3
"""Rewrites tests/sim/model_source_hashes.json from the current model versions and sources.

For each model it sets the entry for the version in `mapgen/sim/model_versions.py` to the hash of the current source,
and drops entries for versions above it. Older entries stay. Run it (`make model-hashes`) after merging master into a
branch that bumped a version, instead of editing the file by hand: master may have bumped the same model, so take
the next free version number in `model_versions.py` first.
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINS = ROOT / "tests" / "sim" / "model_source_hashes.json"


def source_hash(sim: Path, sources: tuple[str, ...]) -> str:
    """The same digest `tests/sim/test_model_versions.py` computes."""
    digest = hashlib.sha256()
    for name in sources:
        digest.update(name.encode() + b"\0" + (sim / name).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def rewrite(pins: Path, versions: dict[str, int], sources: dict[str, tuple[str, ...]], sim: Path) -> bool:
    """Updates `pins` in place; returns whether the file changed."""
    old = pins.read_text(encoding="utf-8")
    history: dict[str, dict[str, str]] = json.loads(old)
    for model, version in versions.items():
        kept = {v: h for v, h in history.get(model, {}).items() if int(v) < version}
        kept[str(version)] = source_hash(sim, tuple(sources[model]))
        history[model] = dict(sorted(kept.items(), key=lambda item: int(item[0])))
    new = json.dumps(dict(sorted(history.items())), indent=2) + "\n"
    pins.write_text(new, encoding="utf-8")
    return new != old


def main() -> int:
    from mapgen.sim import model_versions as mv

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
    changed = rewrite(PINS, versions, mv.MODEL_SOURCES, Path(mv.__file__).parent)
    print(f"{PINS.relative_to(ROOT)}: {'rewritten' if changed else 'already current'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
