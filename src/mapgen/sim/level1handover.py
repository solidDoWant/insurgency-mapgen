"""What a level-1 stage takes over from the stage before it.

A stage starts from the network of an earlier stage's checkpoint (`level1.start_from` of the config, or the chain
`level1.stages`). The rules are those of level 0 (`mapgen.sim.trainer.stage_start`, `mapgen.sim.rehearsal`):

- the whole network carries over but the value layer, which starts fresh: another stage pays another return, and its
  critic can read another team;
- the value layer trains alone until it explains no more of the return (`rehearsal.stopped_rising`), then the whole
  network trains with a new optimiser state. The policy does not move before that;
- a checkpoint whose inputs, heads, model versions or level 0 are not those of the stage is refused.

Level 1 has no action noise to reset: its actions are choices from lists.
"""

from __future__ import annotations

import copy
import itertools
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import fingerprint
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.level1env import Level1Config

# The key of a level-1 checkpoint's fingerprint file that names the stage that trained it.
STAGE_NAME_KEY: Final = "stage"
# The one layer of `level1areanet.AreaNet` that only the critic has.
VALUE_LAYER: Final = "value"
# What a run writes when it has finished, and where its checkpoints lie (`level1trainer`).
SUMMARY_FILE: Final = "level1_train.json"
CHECKPOINTS: Final = "checkpoints/level1-*.msgpack"
# What a stage may have otherwise than the one before it: no column of the policy's input has another meaning by it.
_OF_THE_STAGE: Final = ("launcher_rows", "team_critic")
STAGE_NAMES: Final = tuple(d.stage.name for d in LEVEL1)


class HandoverError(ValueError):
    """A stage cannot start from the checkpoint it was given."""


def checkpoint_at(path: Path) -> Path:
    """The checkpoint that `path` names: the file itself, or the last one of a finished run's folder."""
    if path.is_dir():
        if not (path / SUMMARY_FILE).is_file():
            raise HandoverError(f"the level-1 run in {path} has not finished, so no stage can start from it")
        found = sorted(path.glob(CHECKPOINTS))
        if not found:
            raise HandoverError(f"the level-1 run in {path} has no checkpoint")
        return found[-1]
    if not path.is_file():
        raise HandoverError(f"there is no level-1 checkpoint at {path}")
    return path


def _of_every_stage(stored: Mapping[str, Any]) -> dict[str, Any]:
    """The fingerprint `stored` without what may differ from stage to stage. The team sizes may only where the network
    input has a fixed number of player rows."""
    kept = copy.deepcopy(dict(stored))
    layout = kept.get("layout", {})
    observation = layout.get("observation", {})
    for name in (*_OF_THE_STAGE, *(("team_sizes",) if observation.get("player_slots") else ())):
        observation.pop(name, None)
    layout.get("input_widths", {}).pop(VALUE_LAYER, None)
    return kept


def _differing(stored: Any, now: Any, where: str = "") -> list[str]:
    """The names of the entries of two nested documents that are not equal."""
    if isinstance(stored, Mapping) and isinstance(now, Mapping):
        return [
            line
            for k in sorted(set(stored) | set(now))
            for line in _differing(stored.get(k), now.get(k), f"{where}.{k}" if where else str(k))
        ]
    return [] if stored == now else [where]


def refusal(stored: Mapping[str, Any] | None, now: Mapping[str, Any]) -> str | None:
    """Why a stage with the fingerprint `now` cannot take over a network with the fingerprint `stored` (None when it
    can)."""
    if stored is None:
        return "it has no fingerprint file, so nothing says which inputs it reads"
    before, after = _of_every_stage(stored), _of_every_stage(now)
    for part, meaning in (("layout", "its inputs or heads are not the stage's"), ("models", "the simulator changed")):
        if changed := _differing(before.get(part, {}), after.get(part, {})):
            return f"{meaning}: {', '.join(changed)} differ"
    return None


def check_order(path: Path, stored: Mapping[str, Any], level1: Level1Config) -> None:
    """Refuse a checkpoint of a stage that does not come before the one of `level1`."""
    before, now = stored.get(STAGE_NAME_KEY), level1.stage.name
    if before not in STAGE_NAMES:
        raise HandoverError(f"the fingerprint file of {path} does not name the level-1 stage that trained it")
    if now in STAGE_NAMES and STAGE_NAMES.index(before) >= STAGE_NAMES.index(now):
        raise HandoverError(f"{path} comes from the stage {before}, which is not before {now}")


def take_over(path: Path, saved: Any, fresh: Any, level1: Level1Config, level0: fingerprint.Fingerprint | None) -> Any:
    """The parameters the stage of `level1` starts from: `saved` (the checkpoint at `path`) with the value layer of
    `fresh`, the stage's own new network. `level0` is the fingerprint of the level 0 that plays under the stage."""
    stored = fingerprint.read_sidecar(path)
    now = fingerprint.level1_fingerprint(level1, level0, fresh)
    if (why := refusal(stored, now)) is not None:
        raise HandoverError(f"the stage {level1.stage.name} cannot start from {path}: {why}")
    check_order(path, stored or {}, level1)
    layers = {**saved["params"], VALUE_LAYER: fresh["params"][VALUE_LAYER]}
    taken = {**saved, "params": layers}
    shapes = [jax.tree_util.tree_map(np.shape, x, is_leaf=lambda v: hasattr(v, "shape")) for x in (taken, fresh)]
    if shapes[0] != shapes[1]:
        changed = _differing(*shapes)
        raise HandoverError(f"the network in {path} has other layers than the stage's: {', '.join(changed)}")
    return jax.tree.map(jnp.asarray, taken)


def check_chain(configs: list[Level1Config]) -> None:
    """Refuse a chain of stages that a hand-over would refuse later, before anything trains."""
    names = [c.stage.name for c in configs]
    first = STAGE_NAMES.index(names[0]) if names and names[0] in STAGE_NAMES else 0
    if tuple(names) != STAGE_NAMES[first : first + len(names)]:
        raise HandoverError(f"the stages must follow each other as in {', '.join(STAGE_NAMES)}, not {', '.join(names)}")
    for before, after in itertools.pairwise(configs):
        why = refusal(fingerprint.level1_fingerprint(before), fingerprint.level1_fingerprint(after))
        if why is not None:
            hint = "; set player_slots to the largest team of the chain" if "team_sizes" in why else ""
            raise HandoverError(f"the stage {after.stage.name} cannot follow {before.stage.name}: {why}{hint}")


__all__ = [
    "STAGE_NAMES",
    "STAGE_NAME_KEY",
    "VALUE_LAYER",
    "HandoverError",
    "check_chain",
    "check_order",
    "checkpoint_at",
    "refusal",
    "take_over",
]
