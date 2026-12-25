"""The charge stage of level 1 (`level1-6-charges`): every kit holds one charge (C4) and no other explosive.

Half of the rounds are about a weapon cache that only the charge can destroy (`mapgen.sim.level1cache`), in the regions
that have a place for one. In the others the first team must take an area X with the order to use its charge at X, and
the second team holds X. The exam of the stage is `mapgen.sim.level1chargeexam`."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Final

import numpy as np

from mapgen.sim.explosive_use import C4

if TYPE_CHECKING:
    from mapgen.sim.features import CurriculumStage
    from mapgen.sim.kit_table import KitTable

# The name of the stage (`mapgen.sim.curriculum`).
CHARGE_STAGE: Final = "level1-6-charges"
# The share of the rounds about a weapon cache. A model choice.
CACHE_SHARE: Final = 0.5
# What each bot carries when the kits are not drawn (`Level1Config.kit`).
CHARGE_KIT: Final = (("c4", 1),)


def is_charge_stage(stage: CurriculumStage) -> bool:
    """Whether the kits of `stage` hold a charge and no other explosive."""
    return stage.name == CHARGE_STAGE


def charges_only(kits: KitTable) -> KitTable:
    """`kits` with one charge in each and no other explosive."""
    from mapgen.sim.kit_table import NO_UNDER  # noqa: PLC0415

    held = np.zeros_like(kits.explosives)
    held[:, C4] = 1
    none = np.zeros_like(kits.launchers)
    return replace(kits, explosives=held, launchers=none, under=np.full_like(kits.under, NO_UNDER))


__all__ = ["CACHE_SHARE", "CHARGE_KIT", "CHARGE_STAGE", "charges_only", "is_charge_stage"]
