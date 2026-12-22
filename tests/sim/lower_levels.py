"""Small untrained checkpoints of level 1 and level 0, in run folders as training writes them, for tests of level 2."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from mapgen.sim import fingerprint, level1run
from mapgen.sim.level1pin import Level0Spec
from mapgen.sim.level1trainer import default_net, initial_params, save_params
from tests.sim.test_level1env import _region_world, _tables
from tests.sim.test_level1pinnedlevel0 import _checkpoint

# A level 1 with orders from above, all heads and every reading a stage with grenades has.
LEVEL1: dict[str, Any] = {
    "stage": "level1-4-many-v-many-fire",
    "area_rows": 6,
    "heads": True,
    "contract": True,
    "level0_state": True,
    "kit_stats": True,
    "live_grenades": True,
    "team_counts": True,
}


def level1_checkpoint(root: Path, seed: int = 1, level0: Level0Spec | None = None, **level1: Any) -> Level0Spec:
    """A level-1 checkpoint with fresh weights of `seed`, trained (as its files say) over `level0`."""
    values = {**LEVEL1, **level1}
    config, _ = level1run.settings_of(values)
    run = root / "level1"
    path = run / "checkpoints" / "level1-00001.msgpack"
    path.parent.mkdir(parents=True)
    (run / "config.yaml").write_text(json.dumps({"curriculum": "level1", "level1": values}), encoding="utf-8")
    params = initial_params([_region_world()], config, default_net(config), seed, tables_for=lambda _m: _tables())
    save_params(path, params)
    below = None if level0 is None or level0.path is None else fingerprint.read_sidecar(level0.path)
    fingerprint.write_sidecar(path, fingerprint.level1_fingerprint(config, below, params))
    return Level0Spec(path, hashlib.sha256(path.read_bytes()).hexdigest())


def level0_checkpoint(root: Path, move_x: float = 1.0) -> Level0Spec:
    """A level-0 checkpoint that always walks along x, whatever its order."""
    return _checkpoint(root / "level0", move_x, False)
