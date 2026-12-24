"""What each explosive takes from a weapon cache: the theater's damage x (1 - distance / radius), for each kind and each
launcher of the launcher table. A cache has 200 health. The fires are measured apart (`test_explosive_use`).

`LAUNCHERS` has a line for each row of the table. A launcher that is "not playable yet" is one that no kit can carry:
only its theater values are played through the formula, so nothing here says that a bot can use it."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from mapgen.sim import explosives
from mapgen.sim.explosive_use import ExplosiveCommand, ExplosiveFeatures
from mapgen.sim.grenadeenv import BLAST_RISE, REST_HEIGHT
from mapgen.sim.jaxexplosives import CACHE_MIDDLE
from mapgen.sim.launcher_flight import KIT_LAUNCHERS
from mapgen.sim.launchers import load_table
from tests.sim.support import BACKENDS
from tests.sim.test_explosive_use import ALL_ON, USUAL_FRAG, _batch, _cache_loss, _cache_map

pytestmark = pytest.mark.parametrize("backend", BACKENDS)

NOT_PLAYABLE = None
# Each row of the launcher table: the kit's weapon that fires it, or NOT_PLAYABLE (not playable yet).
LAUNCHERS = {
    "weapon_rpg7": "weapon_rpg7",
    "weapon_at4": "weapon_at4",
    "weapon_m79": NOT_PLAYABLE,
    "weapon_m79+magazine_m79_napalm": NOT_PLAYABLE,
    "weapon_m79+magazine_m79_smoke": NOT_PLAYABLE,
    "weapon_m203_he+underbarrel_m203_he": NOT_PLAYABLE,
    "weapon_m203_he+underbarrel_gp25_he": NOT_PLAYABLE,
    "weapon_m203_he+underbarrel_ugl_he": NOT_PLAYABLE,
    "weapon_m203_incid+underbarrel_m203_incid": NOT_PLAYABLE,
    "weapon_m203_smoke+underbarrel_m203_smoke": NOT_PLAYABLE,
    "weapon_m203_smoke+underbarrel_gp25_smoke": NOT_PLAYABLE,
    "weapon_m203_smoke+underbarrel_ugl_smoke": NOT_PLAYABLE,
    "weapon_rifle_grenade+underbarrel_rifle_grenade": NOT_PLAYABLE,
}
# The thrown items and the charge that blow up, by their theater entry. The IED is the C4's entry.
THROWN = ("grenade_m67", "grenade_f1", "grenade_geballteladung", "grenade_c4")
DISTANCE = 250.0


def _blast(row: str) -> tuple[float, float] | None:
    """The damage and the radius of a row that blows up; None for smoke and for the incendiary rounds, which burn."""
    blast = load_table()[row]["blast"]
    if "detonatedamage" not in blast or "areadamageamount" in blast:
        return None
    return float(blast["detonatedamage"]["value"]), float(blast["detonatedamageradius"]["value"])


def _lost(backend: str, damage: float, radius: float) -> float:
    """What a cache `DISTANCE` units away loses to a blast of `damage` and `radius`."""
    facts = explosives.explosive_facts()
    frag = facts[USUAL_FRAG]  # the entry that a frag plays where no kit names its item
    values = {
        **facts,
        USUAL_FRAG: {
            **frag,
            "damage": replace(frag["damage"], value=damage),
            "radius": replace(frag["radius"], value=radius),
        },
    }
    batch, _ = _batch(
        backend,
        _cache_map(x=550.0 - DISTANCE, z=8.0),
        # The two players stand on the other side of the blast, so nobody is in its way.
        (10, 9),
        [{"frag": 1}, {}],
        [ExplosiveCommand(0, 1, 0, "frag", 6)],
        rules=True,
        features=ExplosiveFeatures(frag=True),
        facts=values,
    )
    return _cache_loss(batch)


def _expected(damage: float, radius: float) -> float:
    away = math.hypot(DISTANCE, 8.0 + CACHE_MIDDLE - REST_HEIGHT - BLAST_RISE)
    return min(200.0, damage * max(0.0, 1.0 - away / radius))


def test_every_row_of_the_launcher_table_has_its_line(backend: str) -> None:
    assert set(LAUNCHERS) == set(load_table())
    for row, kit in LAUNCHERS.items():
        assert kit is NOT_PLAYABLE or kit in KIT_LAUNCHERS, row
    # The LAW has no row: it still flies and hits as the rockets do (row w55.launcher_rounds).
    assert set(KIT_LAUNCHERS) - set(LAUNCHERS.values()) == {"weapon_law"}


@pytest.mark.parametrize("row", [r for r in LAUNCHERS if _blast(r) is not None])
def test_a_cache_loses_the_damage_of_a_launcher_round_by_its_distance(backend: str, row: str) -> None:
    # For a row that is not playable yet this plays its values alone.
    blast = _blast(row)
    assert blast is not None
    assert _lost(backend, *blast) == pytest.approx(_expected(*blast), abs=0.5)
    if LAUNCHERS[row] is not NOT_PLAYABLE:
        rocket = explosives.explosive_facts()["rocket_rpg7"]
        assert (rocket["damage"].value, rocket["radius"].value) == blast


def test_the_incendiary_rounds_of_the_table_are_not_playable_yet(backend: str) -> None:
    # They burn (`areadamageamount`), so a blast's formula is not theirs. What they take from a cache is not tested.
    burning = [r for r, row in load_table().items() if "areadamageamount" in row["blast"]]
    assert burning
    assert all(LAUNCHERS[r] is NOT_PLAYABLE for r in burning)


@pytest.mark.parametrize("definition", THROWN)
def test_a_cache_loses_the_damage_of_a_thrown_item_or_a_charge_by_its_distance(backend: str, definition: str) -> None:
    facts = explosives.explosive_facts()[definition]
    blast = facts["damage"].value, facts["radius"].value
    assert _lost(backend, *blast) == pytest.approx(_expected(*blast), abs=0.5)


@pytest.mark.parametrize("launcher", KIT_LAUNCHERS)
def test_a_round_of_each_playable_launcher_takes_health_from_a_cache(backend: str, launcher: str) -> None:
    batch, _ = _batch(
        backend,
        _cache_map(),
        (1, 10),
        [{"launcher": 1}, {}],
        [ExplosiveCommand(0, 1, 0, "launcher", 6)],
        rules=True,
        features=ALL_ON,
        definitions={"launcher": "rocket_rpg7"},
        launcher_range=1000.0,
    )
    # The launcher of the attacker's kit, as a drawn kit states it.
    batch.state["kit_launcher"] = np.full((1, 2), KIT_LAUNCHERS.index(launcher), np.int32)
    assert _cache_loss(batch) == 200.0
