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
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.explosive_use import ExplosiveCommand, ExplosiveFeatures
from mapgen.sim.grenadeenv import BLAST_RISE, REST_HEIGHT
from mapgen.sim.jaxexplosives import CACHE_MIDDLE
from mapgen.sim.jaxkits import JaxKits
from mapgen.sim.kit_draw import DrawnKit
from mapgen.sim.kit_table import table
from mapgen.sim.launcher_flight import KIT_LAUNCHERS
from mapgen.sim.launchers import load_table
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.jax_support import ATTACK, DEFEND
from tests.sim.support import BACKENDS, checkpoint_rules, new_batch
from tests.sim.test_explosive_use import ALL_ON, USUAL_FRAG, _batch, _cache_loss, _cache_map, _hook, _tables
from tests.sim.test_kit_table import POOL, RIFLEMAN

pytestmark = pytest.mark.parametrize("backend", BACKENDS)

NOT_PLAYABLE = None
# Each row of the launcher table: the kit's weapon that fires it, or NOT_PLAYABLE (not playable yet).
LAUNCHERS = {
    "weapon_rpg7": "weapon_rpg7",
    "weapon_at4": "weapon_at4",
    "weapon_law": "weapon_law",
    "weapon_m79": "weapon_m79",
    "weapon_m79_napalm": "weapon_m79_napalm",
    "weapon_m79_smoke": "weapon_m79_smoke",
    "weapon_m203_he+underbarrel_m203_he": NOT_PLAYABLE,
    "weapon_gp25_he+underbarrel_gp25_he": NOT_PLAYABLE,
    "weapon_m203_he+underbarrel_ugl_he": NOT_PLAYABLE,
    "weapon_m203_incid+underbarrel_m203_incid": NOT_PLAYABLE,
    "weapon_m203_smoke+underbarrel_m203_smoke": NOT_PLAYABLE,
    "weapon_gp25_smoke+underbarrel_gp25_smoke": NOT_PLAYABLE,
    "weapon_m203_smoke+underbarrel_ugl_smoke": NOT_PLAYABLE,
    "weapon_rifle_grenade+underbarrel_rifle_grenade": NOT_PLAYABLE,
}
# The thrown items and the charge that blow up, by their theater entry. The IED is the C4's entry.
THROWN = ("grenade_m67", "grenade_f1", "grenade_geballteladung", "grenade_c4")
DISTANCE = 250.0
TICKS = 25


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
    assert set(KIT_LAUNCHERS) == set(LAUNCHERS.values()) - {NOT_PLAYABLE}


@pytest.mark.parametrize("row", [r for r in LAUNCHERS if _blast(r) is not None])
def test_a_cache_loses_the_damage_of_a_launcher_round_by_its_distance(backend: str, row: str) -> None:
    # For a row that is not playable yet this plays its values alone.
    blast = _blast(row)
    assert blast is not None
    assert _lost(backend, *blast) == pytest.approx(_expected(*blast), abs=0.5)


@pytest.mark.parametrize("definition", THROWN)
def test_a_cache_loses_the_damage_of_a_thrown_item_or_a_charge_by_its_distance(backend: str, definition: str) -> None:
    facts = explosives.explosive_facts()[definition]
    blast = facts["damage"].value, facts["radius"].value
    assert _lost(backend, *blast) == pytest.approx(_expected(*blast), abs=0.5)


def test_a_round_of_each_playable_launcher_takes_health_from_a_cache_by_its_own_values(backend: str) -> None:
    sim = _cache_map()
    held = [DrawnKit(RIFLEMAN, "security", explosives=((name, 1),)) for name in KIT_LAUNCHERS]
    count = len(held)
    lives = np.array([[[k], [count]] for k in range(count)])
    kits = table(POOL, [*held, DrawnKit(RIFLEMAN, "security")], lives, np.zeros((count, 2)))
    commands = [ExplosiveCommand(r, 1, 0, "launcher", 7) for r in range(count)]
    on = replace(ALL_ON, fire=True)
    hook = _hook(backend, _tables(sim), [{}, {}], commands, features=on, definitions={"launcher": "rocket_rpg7"})
    batch = new_batch(
        backend,
        sim,
        [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))],
        seed=1,
        rounds=count,
        time_limit=30.0,
        hooks=(JaxKits(kits), hook, checkpoint_rules(backend, sim, ROUND_SERVER)),
        ends_on_arrival=False,
    )
    for _ in range(TICKS):
        batch.step()
    rules = batch.hook_state[2]
    gone = np.asarray(rules["stage"]) > 0
    lost = np.where(gone, 200.0, 200.0 - np.asarray(rules["cache_health"]))
    middle = [550.0, 50.0, CACHE_MIDDLE - BLAST_RISE]
    for r, name in enumerate(KIT_LAUNCHERS):
        if "areadamageamount" in load_table()[name]["blast"]:
            continue
        damage, radius = _blast(name) or (0.0, 1.0)
        away = float(np.linalg.norm(np.asarray(batch.hook_state[1]["launch_point"])[r, 0] - middle))
        assert lost[r] == pytest.approx(min(200.0, damage * (1.0 - away / radius)), abs=1.0), name
    # The napalm burns: 17 damage every 0.44 s, less by the distance to a point up to 24.7 units on the near side.
    r = KIT_LAUNCHERS.index("weapon_m79_napalm")
    at = np.asarray(batch.hook_state[1]["launch_point"])[r, 0] - [550.0, 50.0, CACHE_MIDDLE - BLAST_RISE]
    burns = int(TICKS - np.asarray(batch.state["fire_start"])[r].max()) * 100 // 440
    assert burns > 0
    least, most = (17.0 * burns * (1.0 - away / 245.0) for away in (np.linalg.norm(at), np.linalg.norm(at) - 26.0))
    assert least - 2.0 < lost[r] < most + 2.0
