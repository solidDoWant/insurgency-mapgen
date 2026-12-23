"""Loads the frozen lower levels of a level-2 run from their checkpoint files (`mapgen.sim.level2lower` plays them)."""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path

from mapgen.sim.level1learned import LearnedLevel1Policy
from mapgen.sim.level1pin import Level0PinError, Level0Spec, played_level0
from mapgen.sim.level1run import settings_of
from mapgen.sim.level1trainer import default_net, load_params
from mapgen.sim.level2lower import LowerLevelError, PlayedLower
from mapgen.sim.level2pin import LowerLevels
from mapgen.sim.trainer import TrainerError, read_config


def _checked(spec: Level0Spec, level: str) -> Path:
    """The checkpoint file of `spec`, which must still be the one that was named."""
    assert spec.path is not None
    try:
        data = spec.path.read_bytes()
    except OSError as problem:
        raise LowerLevelError(f"the {level} checkpoint {spec.path} cannot be read: {problem}") from problem
    found = hashlib.sha256(data).hexdigest()
    if found != spec.sha256:
        raise LowerLevelError(
            f"the {level} checkpoint {spec.path} has sha256 {found}, but the config names {spec.sha256}"
        )
    return spec.path


@functools.lru_cache(maxsize=4)
def load_lower(lower: LowerLevels) -> PlayedLower:
    """The lower levels that `lower` names, loaded from their files."""
    level0 = None
    if lower.level0.path is not None:
        path = _checked(lower.level0, "level-0")
        try:
            level0 = played_level0({"path": str(path), "sha256": lower.level0.sha256})
        except Level0PinError as error:
            raise LowerLevelError(str(error)) from error
    if lower.level1.path is None:
        return PlayedLower(level0=level0)
    path = _checked(lower.level1, "level-1")
    try:
        config, _ = settings_of(read_config(path.parent.parent / "config.yaml").level1)
    except TrainerError as error:
        raise LowerLevelError(
            f"the level-1 checkpoint {path} cannot be played: its run folder needs the config.yaml it was trained with "
            f"({error})"
        ) from error
    if not config.contract:
        raise LowerLevelError(f"the level-1 checkpoint {path} reads no orders from above (its run has `contract` off)")
    if not config.combat:
        raise LowerLevelError(f"the level-1 checkpoint {path} was trained without combat, which level 2 always plays")
    return PlayedLower(config, LearnedLevel1Policy(load_params(path), default_net(config)), level0)


__all__ = ["load_lower"]
