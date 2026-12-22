"""Which settings are on in the final configuration of each level: `trainer/config.yaml`, `trainer/level1.yaml` and
`trainer/level2.yaml`. The mechanics ledger and the tests ask it whether a rule that sits behind a setting is played."""

from __future__ import annotations

import dataclasses
import functools
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

TRAINER: Final = Path(__file__).resolve().parents[3] / "trainer"
# The configurations, by the name that `settings` takes. Level 0 has two: the run's own settings, and those of its
# stages.
CONFIGURATIONS: Final = ("level0 run", "level0 stages", "level1", "level2")


def is_off(value: Any) -> bool:
    if isinstance(value, bool | int | float):
        return not value
    return value is None or value in ("off", "none") or (isinstance(value, tuple | Mapping) and not value)


def _settings(value: Any, prefix: str = "") -> dict[str, bool]:
    """The settings of `value` and of the settings classes inside it, by dotted name, and whether each is on."""
    from mapgen.sim.explosive_use import ExplosiveFeatures  # noqa: PLC0415 - the ledger's page needs no simulator
    from mapgen.sim.features import ClimbFeatures, CurriculumStage, DoorFeatures, Features  # noqa: PLC0415
    from mapgen.sim.settings import Concealment, Darkness, Glare, PositionNoise  # noqa: PLC0415

    nested = (
        *(CurriculumStage, Features, DoorFeatures, ClimbFeatures, ExplosiveFeatures),
        *(PositionNoise, Concealment, Darkness, Glare),
    )
    names = type(value).model_fields if hasattr(type(value), "model_fields") else dataclasses.fields(value)
    out: dict[str, bool] = {}
    for name in (n if isinstance(n, str) else n.name for n in names):
        inner = getattr(value, name)
        if isinstance(inner, nested):
            out |= _settings(inner, f"{prefix}{name}.")
        else:
            out[prefix + name] = not is_off(inner)
    return out


@functools.cache
def settings(configuration: str) -> dict[str, bool]:
    """Every setting of the final configuration, and whether it is on. Each level-0 stage trains one skill, so a
    setting of the stages counts as on when one stage has it on."""
    from mapgen.sim.curriculum_run import environments  # noqa: PLC0415
    from mapgen.sim.level1run import settings_of, stage_mappings  # noqa: PLC0415
    from mapgen.sim.level2stage import LEVEL2, Level2Environment  # noqa: PLC0415
    from mapgen.sim.trainer import read_config  # noqa: PLC0415

    if configuration == "level0 run":
        return _settings(read_config(TRAINER / "config.yaml"))
    if configuration == "level1":
        return _settings(settings_of(stage_mappings(read_config(TRAINER / "level1.yaml").level1)[-1])[0])
    with tempfile.TemporaryDirectory() as folder:
        if configuration == "level0 stages":
            stages = [
                _settings(getattr(e, "train_config", None) or vars(e)["trainer"].env)
                for e in environments(read_config(TRAINER / "config.yaml"), Path(folder)).values()
            ]
            return {name: any(s[name] for s in stages) for name in stages[0]}
        maps = {"level2_train_maps": ("a.bsp",), "level2_holdout_maps": ("b.bsp",)}
        config = read_config(TRAINER / "level2.yaml").model_copy(update=maps)
        return _settings(Level2Environment(config, Path(folder), len(LEVEL2) - 1).env)


def switch_is_on(level: str, name: str) -> bool:
    """Whether the setting `name` is on in the final configuration of `level`. `name` may be a group of settings, such
    as `position_noise`: it is on when its settings are there. An unknown name is a KeyError."""
    known = settings("level0 stages" if level == "level0" else level)
    if name in known:
        return known[name]
    if any(k.startswith(f"{name}.") for k in known):
        return True
    group = name.rpartition(".")[0]
    if group and not switch_is_on(level, group):
        return False
    raise KeyError(name)


__all__ = ["CONFIGURATIONS", "is_off", "settings", "switch_is_on"]
