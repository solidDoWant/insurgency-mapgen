"""The cases of the parity guard for a grenade that meets water or a player: a molotov that breaks in a puddle, one that
breaks on dry ground, a smoke grenade that hits an enemy or a teammate, and a frag that deafens the enemy it hurts.

Each `Scene` is one round of level 1's world and of level 2's, and all play together. The first bot throws once, the way
its level throws. Nobody walks or shoots. Level 0 plays no grenade that lands near a player."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import deafness, explosives
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import FIRE, FRAG, SMOKE, ExplosiveFeatures
from mapgen.sim.features import CurriculumStage, Features
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.level1env import Level0Plug, Level1Config, Level1Env, Level1Episode
from mapgen.sim.map import with_water
from mapgen.sim.regions import RegionSource
from mapgen.sim.settings import GameSettings, Level0Knobs
from tests.sim import parity_world as world
from tests.sim.parity_squads import FAR_AWAY, HERE, MATE, NOTHING, SPAWN, THROWER, Asked, _throws
from tests.sim.parity_world import SPACING, Point

# Long enough for the throw, the flight and the 15 seconds of the whole fire. Only the end counts, and nobody moves, so
# it does not matter that each bot draws whether its order waits a step less.
STEPS = 200
FOE: Final = 2
KIT: Final = (("frag", 1), ("smoke", 1), ("fire", 1))
SWITCHES: Final = ExplosiveFeatures(frag=True, smoke=True, fire=True, fuse_timing=True)
SERVER: Final = GameSettings(round_time=60.0, counterattack_disable=True)
# Nobody dies of a fire, so the enemy shows all that it takes.
TOUGH = 10000.0
PUDDLE: Point = (2 * SPACING, 3 * SPACING, 0.0)
GROUND: Point = (4 * SPACING, 2 * SPACING, 0.0)
# The puddle is 5 units deep and ends before the enemy beside it.
HALF, DEPTH, BESIDE = 40.0, 5.0, 60.0
# Where the enemy beside the fire on dry ground stands. Its area is level 2's objective, so in a counterattack level 2's
# defender is where it wants to go and does not walk.
POST: Point = (GROUND[0], GROUND[1] + BESIDE, 0.0)
# The frag hurts the enemy from here and does not touch it.
NEAR = 200.0


class Scene(NamedTuple):
    """One round: what the first bot throws, at which place, and where the bot `who` stands. The others are far away."""

    kind: int
    target: Point
    place: Point
    who: int = FOE


def _beside(place: Point, away: float = BESIDE) -> Point:
    return place[0] + away, place[1], place[2]


SCENES: Final[dict[str, Scene]] = {
    "in_water": Scene(FIRE, PUDDLE, _beside(PUDDLE)),
    "on_land": Scene(FIRE, GROUND, POST),
    "at_an_enemy": Scene(SMOKE, GROUND, GROUND),
    "at_a_teammate": Scene(SMOKE, GROUND, GROUND, who=MATE),
    "near_a_frag": Scene(FRAG, GROUND, _beside(GROUND, NEAR)),
}


@functools.cache
def _yard() -> RegionSource:
    """The open yard with the puddle."""
    dry, (x, y, z) = world.yard(sees=True), PUDDLE
    puddle = ((x - HALF, y - HALF, z - 20.0), (x + HALF, y + HALF, z + DEPTH))
    return RegionSource(with_water(dry.sim, [puddle]), dry.mesh)


@functools.cache
def _tables() -> Any:
    mesh = _yard().mesh
    assert isinstance(mesh, CollisionMesh)
    return explosives.build_tables(_yard().sim, mesh)


def _asked() -> Asked:
    """Rounds x learners: the first bot asks for its throw, its teammate for nothing."""
    kinds = [[scene.kind, NOTHING] for scene in SCENES.values()]
    areas = [[world.nearest_area(_yard(), scene.target), -1] for scene in SCENES.values()]
    return Asked(np.asarray(kinds, np.int32), np.asarray(areas, np.int32))


class Outcome(NamedTuple):
    """The health that the bot of a scene lost, how far from it along the ground the grenade came down, and the seconds
    of hearing it lost: how long it was deafened times the part of its range that was gone."""

    lost: float
    away: float
    unheard: float
    flew_off: float  # whether the grenade touched a player and flew on


def _play(env: Any, step: Callable[[], object]) -> dict[str, Outcome]:
    """What each scene comes to. The bots are held where they stand, and their guns are empty."""
    batch = env.batch
    guns = world._held_guns(env)
    guns |= {name: np.zeros_like(np.asarray(guns[name])) for name in ("gun_clip", "gun_mags")}
    scenes, rows = list(SCENES.values()), np.arange(len(SCENES))
    kinds = [scene.kind for scene in scenes]
    own = next(s for s, hook in zip(batch.hook_state, batch.hooks, strict=True) if isinstance(hook, JaxExplosives))
    # Only the first bot has a grenade, and only the one it throws.
    own["count"] = np.zeros_like(np.asarray(own["count"]))
    own["count"][rows, THROWER, kinds] = 1
    batch.state["health"] = np.full_like(np.asarray(batch.state["health"]), TOUGH)
    who = np.asarray([scene.who for scene in scenes], np.int64)
    places = np.asarray([[HERE, FAR_AWAY, FAR_AWAY, FAR_AWAY]] * len(scenes), np.float32)
    places[rows, who] = [scene.place for scene in scenes]
    areas = np.asarray(batch.area_at(jnp.asarray(places)))
    # Level 1's opponent is a passive one here: it has no orders and stands. Level 2's scripted defender crouches when
    # it holds a place and sees the thrower, and a fire takes more from the lower eye. In a counterattack that defender
    # does not hold, so it stands as well.
    burns = np.asarray([scene.kind == FIRE for scene in scenes], np.bool_)
    unheard = np.zeros(len(scenes))
    for _ in range(STEPS):
        batch.state["positions"], batch.state["area_index"] = places.copy(), areas.copy()
        batch.state["counterattack"] = burns.copy()
        step()
        unheard += (1.0 - deafness.hearing(np, batch.state, int(batch.tick))[rows, who]) * TICK
    own = next(s for s, hook in zip(batch.hook_state, batch.hooks, strict=True) if isinstance(hook, JaxExplosives))
    left = np.asarray(own["count"])[rows, THROWER, kinds]
    assert (left == 0).all(), "every scene throws its grenade"
    assert not np.asarray(batch.state["crouched"])[:, FOE][burns].any(), "the enemy beside a fire stands"
    lost = TOUGH - np.asarray(batch.state["health"])[rows, who]
    thrown = np.asarray(own["land_release"]) >= 0
    assert (thrown.sum(axis=1) == 1).all(), "each scene has one throw"
    slot = thrown.argmax(axis=1)
    lies = np.asarray(own["land_point"])[rows, slot]
    away = np.linalg.norm((lies - places[rows, who])[:, :2], axis=-1)
    flew_off = np.asarray(own["land_late"])[rows, slot] > 0
    return {name: Outcome(*map(float, row)) for name, *row in zip(SCENES, lost, away, unheard, flew_off, strict=True)}


@functools.cache
def _level1() -> dict[str, Outcome]:
    features = Features(respawns=True, counterattacks=False, objectives="none", explosives=SWITCHES)
    env = Level1Env(
        _yard().sim,
        Level1Config(
            stage=CurriculumStage("parity-effects", features),
            learners=2,
            opponents_count=2,
            rounds=len(SCENES),
            episode_seconds=60.0,
            kit=KIT,
        ),
        3,
        episode=Level1Episode((Level0Knobs(),) * 4, SERVER),
        explosive_tables=_tables(),
        level0=Level0Plug(_throws, carry=Asked(jnp.int32(-1), jnp.int32(-1))),
        hull_field=world.field_of(_yard()),
    )
    world.set_carry(env, _asked())
    return _play(env, env.step)


@functools.cache
def _level2() -> dict[str, Outcome]:
    from mapgen.sim.level2env import UTILITY_NONE, no_orders  # noqa: PLC0415

    features = Features(respawns=True, counterattacks=False, objectives="capture", stages=1, explosives=SWITCHES)
    env = world.level2_env(
        _yard(),
        SPAWN,
        POST,
        walks=False,
        stage=CurriculumStage("parity-effects", features),
        size=2,
        rounds=len(SCENES),
        kit=KIT,
        tables=_tables(),
        server=SERVER,
        time_limit=60.0,
    )
    asked = _asked()
    idle = jax.tree.map(lambda leaf: np.broadcast_to(np.asarray(leaf), (len(SCENES), 2)).copy(), no_orders(2))
    utility = np.where(asked.kind >= 0, asked.kind + 1, UTILITY_NONE).astype(np.int32)

    def step() -> None:
        env.set_orders(idle._replace(utility=utility, utility_area=asked.area))
        env.tick()

    return _play(env, step)


def _of(scene: str, level: str) -> Outcome:
    return (_level1() if level == "level1" else _level2())[scene]


def _lost(scene: str, level: str) -> float:
    return _of(scene, level).lost


def _fire_in_water(level: str) -> float:
    """The health that a molotov in a puddle takes from an enemy beside the puddle. The same throw onto dry ground must
    burn the enemy there, or the case shows nothing."""
    assert _lost("on_land", level) > 0.0
    return _lost("in_water", level)


def _fire_on_land(level: str) -> float:
    """The health that the whole fire of a molotov takes from an enemy that stands beside its middle."""
    return _lost("on_land", level)


def _direct_hit(level: str) -> float:
    """The health that a smoke grenade takes from the enemy that it hits."""
    lost = _lost("at_an_enemy", level)
    assert lost > 0.0, "the grenade hits the enemy"
    return lost


def _direct_hit_place(level: str) -> float:
    """Whether the smoke grenade comes down beside the enemy that it hits: the direction is drawn, the levels draw
    their own."""
    return float(_of("at_an_enemy", level).away < world.SPACING)


def _direct_hit_teammate(level: str) -> float:
    """The health that a smoke grenade takes from the teammate that it hits. It must fly off the teammate, or the case
    shows nothing."""
    assert _of("at_a_teammate", level).flew_off
    return _lost("at_a_teammate", level)


def _deafened(level: str) -> float:
    """The seconds of hearing that a frag takes from an enemy it hurts."""
    outcome = _of("near_a_frag", level)
    assert outcome.lost > 0.0, "the frag hurts the enemy"
    assert outcome.unheard > 0.0
    return outcome.unheard


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "fire_in_water": (_fire_in_water, 0.0),
    "fire_on_land": (_fire_on_land, 0.01),
    "direct_hit": (_direct_hit, 0.01),
    "direct_hit_place": (_direct_hit_place, 0.01),
    "direct_hit_teammate": (_direct_hit_teammate, 0.01),
    "deafened": (_deafened, 0.01),
}
# Its throws have a target and no player near it.
NO_LEVEL_0: tuple[str, ...] = (
    "fire_in_water",
    "fire_on_land",
    "direct_hit",
    "direct_hit_place",
    "direct_hit_teammate",
    "deafened",
)
NO_LEVEL_2: dict[str, str] = {}
