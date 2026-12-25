"""What a bot carries when a new life begins. The parity guard compares the levels (see `test_parity_guard.py`).

Every bot of a world has used up its kit. Then its next life begins, with the next kit that the world deals. Levels 1
and 2 deal the same kits for the same seed, so all bots together carry the same again.

A bot whose kit has a frag that goes off at its first contact (the M26A2) throws it at its own feet. A bot whose kit has
an M79 fires it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np

from mapgen.sim import jaxbatch
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import FRAG, LAUNCHER, WAITING
from mapgen.sim.grenadeenv import ENTITIES
from mapgen.sim.jaxbatch import JaxBatch
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.jaxkits import JaxKits
from mapgen.sim.kit_table import NO_UNDER, rounds_of
from mapgen.sim.launcher_flight import KIT_LAUNCHERS
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Env
from mapgen.sim.thrown import thrown_names
from tests.sim import test_level1_drawn_kits as level1
from tests.sim import test_level2_drawn_kits as level2

SEED = 5
POINTS = 60


def _batch(level: str, before: Callable[[JaxBatch], None] | None = None) -> JaxBatch:
    """The world of `level` with two teams of three in two rounds, one tick old. `before` changes it before that."""
    # The last stage of level 2 plays the explosives. A kind that a level does not play has no count, so level 1 plays
    # the same kinds here.
    last = LEVEL2_STAGES[-1]
    if level == "level1":
        kinds = {"explosives": last.features.explosives, "flash": last.features.flash}
        stage = replace(level1.STAGE, features=replace(level1.STAGE.features, **kinds))
        env: Any = level1._env(seed=SEED, stage=stage, learners=3, opponents_count=3, kit_budget=POINTS)
    else:
        env = Level2Env(level2._sim(), replace(level2.CONFIG, stage=last, kit_budget=POINTS), SEED)
    batch: JaxBatch = env.batch
    if before is not None:
        before(batch)
    batch.step()
    return batch


def _gun_state(batch: JaxBatch) -> Any:
    return next(own for own in batch.hook_state if "gun_clip" in own)


def carried(batch: JaxBatch) -> np.ndarray[Any, Any]:
    """What all bots together carry: the rounds and the magazines of the gun in hand and of every gun, the explosives,
    the armour and the weight."""
    guns, core = _gun_state(batch), batch.state
    names = ("gun_clip", "gun_mags", "gun_list_clip", "gun_list_mags")
    held = [np.asarray(guns[n], np.float64).sum() for n in names]
    worn = [np.asarray(core[n], np.float64).sum() for n in ("kit_armour", "kit_weight")]
    return np.asarray([*held, np.asarray(core["explosive_count"]).sum(), *worn])


def next_life(batch: JaxBatch, *, noticed: bool = True) -> np.ndarray[Any, Any]:
    """`carried` after every bot has used up its kit and begun its next life. Without `noticed` the batch does not see
    that a new life began."""
    guns = _gun_state(batch)
    for name in ("gun_clip", "gun_mags", "gun_list_clip", "gun_list_mags"):
        guns[name] = np.zeros_like(np.asarray(guns[name]))
    for state in (batch.state, *batch.hook_state):
        for name in ("explosive_count", "count"):
            if name in state:
                state[name] = np.zeros_like(np.asarray(state[name]))
    batch.state["respawns"] = np.asarray(batch.state["respawns"]) + 1
    if not noticed:
        batch.state["lives"] = np.asarray(batch.state["lives"]) + 1
    batch.step()
    return carried(batch)


def new_life(level: str) -> np.ndarray[Any, Any]:
    return next_life(_batch(level))


def contact_frag(level: str, *, contact: bool = True) -> np.ndarray[Any, Any]:
    """The ticks from the press of a frag until it leaves the hand, and from then until it goes off less those of its
    flight to the first touch, when the thrower's kit has it go off at its first contact (`contact`) or a timed one."""

    def kits(batch: JaxBatch) -> None:
        hook = next(h for h in batch.hooks if isinstance(h, JaxKits))
        item = thrown_names().index("weapon_m26a2" if contact else "weapon_m67")
        listed = hook.table.items.copy()
        listed[:, FRAG] = item
        hook.refill(replace(hook.table, items=listed))

    jaxbatch.clear_loop_cache()
    batch = _batch(level, kits)
    index, hook = next((i, h) for i, h in enumerate(batch.hooks) if isinstance(h, JaxExplosives))
    own = batch.hook_state[index]
    # The first player's own command slot, filled as a request of this tick would fill it.
    slot = hook._static_slots
    # Level 2 throws only at the areas of its landing table: the first that a frag of either kind reaches.
    here = int(np.asarray(batch.state["area_index"])[0, 0])
    columns = np.asarray(hook._land_target)
    ways = [FRAG, list(ENTITIES).index("molotov")]
    valid = np.asarray(hook._land_valid)[0, here][columns][:, ways].all(axis=1)
    reach = np.asarray(hook._throw)[0, here][np.asarray(hook._throw_target)]
    target = int(np.flatnonzero(valid & reach[: len(valid)])[0])
    for name, value in (
        ("command_tick", batch.tick + 1),
        ("command_kind", FRAG),
        ("command_target", target),
        ("command_state", WAITING),
        ("count", 1),
    ):
        column = np.asarray(own[name]).copy()
        column[(0, 0, FRAG) if name == "count" else (0, slot)] = value
        own[name] = column
    batch.step()
    own = batch.hook_state[index]
    press = int(np.asarray(own["command_tick"])[0, slot])
    release, blast = (int(np.asarray(own[n])[0, slot]) for n in ("land_release", "blast_tick"))
    # The seconds that the level's own table gives the flight to the first touch: the levels stand on two maps.
    air = float(np.asarray(hook._land_air)[0, here, columns[target], ways[1]])
    return np.asarray([release - press, blast - release - round(air / TICK)], np.float64)


def launcher_round(level: str, *, name: str = "weapon_m79") -> np.ndarray[Any, Any]:
    """The rounds that a player whose kit has the launcher `name` holds before and after a shot, the speed of the round
    in the air, and the damage and the radius that its explosion has."""

    def kits(batch: JaxBatch) -> None:
        hook = next(h for h in batch.hooks if isinstance(h, JaxKits))
        explosives = hook.table.explosives.copy()
        explosives[:, LAUNCHER] = rounds_of(name)
        row = KIT_LAUNCHERS.index(name)
        launchers, under = np.full_like(hook.table.launchers, row), np.full_like(hook.table.under, NO_UNDER)
        hook.refill(replace(hook.table, explosives=explosives, launchers=launchers, under=under))

    jaxbatch.clear_loop_cache()
    batch = _batch(level, kits)
    batch.state["respawns"] = np.asarray(batch.state["respawns"]) + 1
    batch.step()
    index, hook = next((i, h) for i, h in enumerate(batch.hooks) if isinstance(h, JaxExplosives))
    own, slot = batch.hook_state[index], hook._static_slots
    held = int(np.asarray(own["count"])[0, 0, LAUNCHER])
    # At the area of the farthest player.
    places = np.asarray(batch.state["positions"])[0]
    target = np.asarray(batch.state["area_index"])[0, np.linalg.norm(places - places[0], axis=-1).argmax()]
    for column, value in (
        ("command_tick", batch.tick + 1),
        ("command_kind", LAUNCHER),
        ("command_target", target),
        ("command_state", WAITING),
    ):
        cells = np.asarray(own[column]).copy()
        cells[0, slot] = value
        own[column] = cells
    batch.step()
    own = batch.hook_state[index]
    of = int(hook._profile(LAUNCHER, np.asarray(own["land_item"])[0, slot]))
    values = (own["launch_speed"][0, slot], hook._damage[of], hook._radius[of])
    return np.asarray([held, np.asarray(own["count"])[0, 0, LAUNCHER], *map(float, values)], np.float64)


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "new_life_kit": (new_life, 0.001),
    # One tick: each level rounds the flight of its own map to whole ticks.
    "contact_frag": (contact_frag, 1.0),
    # The way differs between the two maps, and with it a little the speed at its end.
    "launcher_round": (launcher_round, 30.0),
}
NO_LEVEL_0: tuple[str, ...] = ("new_life_kit", "contact_frag", "launcher_round")
NO_LEVEL_2: dict[str, str] = {}
