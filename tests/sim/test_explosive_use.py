"""Explosive commands on both simulator cores: throws, blasts, smoke, launchers and the explosive counts."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, thrown
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.concealment import cover_volumes, depth_through
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import EYE_HEIGHT, ExplosiveCommand, ExplosiveFeatures
from mapgen.sim.grenadeenv import BLAST_RISE, REST_HEIGHT
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.jaxresupply import JaxResupply
from mapgen.sim.map import SimMap, SimObjective
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.support import BACKENDS, checkpoint_rules, new_batch

NO_WALL = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
ALL_ON = ExplosiveFeatures(frag=True, smoke=True, launcher=True)
NO_SPREAD = {"stand": 0.0, "move": 0.0, "aimed": 0.0}
# The stock fuse of a frag (grenade_m67) and of a smoke grenade (grenade_m18), in ticks of 0.1 s.
FRAG_FUSE = 40
SMOKE_FUSE = 35
GOLDEN_FILE = Path(__file__).parents[1] / "fixtures" / "engine_golden.json"
_FILE: dict[str, Any] = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))
GOLDEN = {row["name"]: row for row in _FILE["values"]}
READS = {row["name"]: row["expected"] for row in _FILE["static_reads"]}

pytestmark = pytest.mark.parametrize("backend", BACKENDS)

# The frag that plays where no kit says which one is thrown.
USUAL_FRAG: Final = thrown.default_definitions()["frag"]


def _tables(sim: SimMap) -> explosives.ExplosiveTables:
    return explosives.build_tables(sim, NO_WALL)


def _hook(backend: str, *args: Any, **settings: Any) -> Any:
    features = settings.get("features")
    if features is not None and features.launcher:
        settings.setdefault("launcher_spread", NO_SPREAD)
        # No aim error of the shooter, so a round goes where it is aimed.
        settings.setdefault("aim_spread", 0.0)
    return JaxExplosives(*args, **settings)


def _own(backend: str, batch: Any, hook: Any) -> dict[str, Any]:
    """The hook's state of round 0."""
    state = batch.hook_state[batch.hooks.index(hook)]
    return {k: np.asarray(v)[0] for k, v in state.items()}


def _cache_map(sight: int = 10, x: float = 550.0, z: float = 0.0) -> SimMap:
    """The corridor with a cache in area 6 in the first stage, `x` units along it and its origin `z` above the floor."""
    sim = corridor_map(sight=sight)
    cache = SimObjective("cache", (x, 50.0, z), (6,))
    return replace(sim, stages=(replace(sim.stages[0], objective=cache), *sim.stages[1:]))


def _batch(
    backend: str,
    sim: SimMap,
    places: tuple[int, int],
    counts: list[dict[str, int]],
    commands: list[ExplosiveCommand],
    *,
    tables: explosives.ExplosiveTables | None = None,
    rules: bool = False,
    extra: tuple[Any, ...] = (),
    team: int = DEFEND,
    **settings: Any,
) -> tuple[Any, Any]:
    agents = [AgentSpec(ATTACK, ((places[0],),)), AgentSpec(team, ((places[1],),))]
    hook = _hook(backend, tables or _tables(sim), counts, commands, **settings)
    hooks = (hook, checkpoint_rules(backend, sim, ROUND_SERVER)) if rules else (hook,)
    batch = new_batch(
        backend, sim, agents, seed=1, rounds=1, time_limit=30.0, hooks=(*hooks, *extra), ends_on_arrival=False
    )
    return batch, hook


def _alive_after(batch: Any, ticks: int) -> list[list[bool]]:
    """Whether each agent of round 0 is alive after each tick."""
    seen = []
    for _ in range(ticks):
        batch.step()
        seen.append([bool(v) for v in np.asarray(batch.alive)[0]])
    return seen


def test_a_thrown_frag_kills_an_agent_in_its_blast_after_its_fuse(backend: str) -> None:
    command = ExplosiveCommand(0, 1, 0, "frag", 6)
    batch, hook = _batch(backend, corridor_map(), (1, 6), [{"frag": 1}, {}], [command], features=ALL_ON)
    alive = _alive_after(batch, FRAG_FUSE + 2)
    assert alive[FRAG_FUSE - 1] == [True, True], "nothing goes off before the fuse"
    assert alive[FRAG_FUSE] == [True, False], "the defender in the target area dies when it goes off"
    assert int(_own(backend, batch, hook)["blast_kills"]) == 1


def test_a_bundle_goes_off_a_second_later_than_a_frag_and_hurts_farther_than_a_frag_reaches(backend: str) -> None:
    # The bundle goes off 800 units from the defender: 240 damage that falls to 0 over 1200 units. The thrower stands
    # behind it, because a body on the line takes a quarter of the damage.
    fuse = round(READS["explosive.grenade_geballteladung"]["fuse_seconds"] / TICK)
    command = ExplosiveCommand(0, 1, 0, "bundle", 2)
    batch, hook = _batch(backend, corridor_map(), (1, 10), [{"bundle": 1}, {}], [command], features=ALL_ON)
    health = []
    for _ in range(fuse + 2):
        batch.step()
        health.append(float(np.asarray(batch.state["health"])[0, 1]))
    assert health[fuse - 1] == 100.0
    away = math.hypot(800.0, EYE_HEIGHT - REST_HEIGHT - BLAST_RISE)
    assert 100.0 - health[fuse] == pytest.approx(240.0 * (1.0 - away / 1200.0), abs=0.5)
    assert fuse == FRAG_FUSE + 10
    assert int(_own(backend, batch, hook)["count"][0].sum()) == 0


def test_an_agent_that_throws_all_it_has_in_its_spawn_zone_gets_back_no_more_than_the_game_gives(backend: str) -> None:
    # An order to throw a smoke each 2 s for 30 s, and two smokes in the kit. The defender is out of sight.
    commands = [ExplosiveCommand(0, tick, 0, "smoke", 4) for tick in range(1, 300, 20)]
    batch, hook = _batch(
        backend,
        corridor_map(sight=2),
        (1, 10),
        [{"smoke": 2}, {}],
        commands,
        features=ALL_ON,
        extra=(JaxResupply(),),
    )
    refills, held = [], []
    for tick in range(299):
        batch.step()
        if np.asarray(batch.state["resupplied"])[0, 0]:
            refills.append(tick)
        held.append(int(_own(backend, batch, hook)["count"][0].sum()))
    # The four quick ones of a new life each follow a throw. After them it is one each 15 s, however much it lacks.
    assert np.diff(refills).tolist() == [20, 20, 20, 150]
    empty = [tick for tick, count in enumerate(held) if count == 0]
    assert len([t for t in empty if refills[3] < t < refills[4]]) > 100
    # Two of its kit, four quick refills of one and a late one of two; 15 were ordered.
    assert int((_own(backend, batch, hook)["command_state"] >= 1).sum()) == 8


def test_a_blast_too_weak_at_the_agent_does_not_kill_it(backend: str) -> None:
    # The frag goes off 300 units from the defender, where its 160 damage falls to 96, and 600 from the thrower.
    command = ExplosiveCommand(0, 1, 0, "frag", 7)
    batch, _ = _batch(backend, corridor_map(), (1, 10), [{"frag": 1}, {}], [command], features=ALL_ON)
    assert _alive_after(batch, FRAG_FUSE + 2)[-1] == [True, True]


def test_a_used_explosive_reduces_the_count_and_an_agent_with_none_cannot_throw(backend: str) -> None:
    # The first frag goes off 400 units from both agents and kills neither; the second would kill the defender.
    commands = [ExplosiveCommand(0, 1, 0, "frag", 5), ExplosiveCommand(0, 2, 0, "frag", 9)]
    batch, hook = _batch(backend, corridor_map(), (1, 9), [{"frag": 1}, {}], commands, features=ALL_ON)
    alive = _alive_after(batch, FRAG_FUSE + 5)
    own = _own(backend, batch, hook)
    assert int(own["count"][0, 0]) == 0
    assert list(own["command_state"]) == [2, 0], "the first goes off, the second is never thrown"
    assert alive[-1] == [True, True]


def test_two_explosives_cost_two_from_the_count(backend: str) -> None:
    commands = [ExplosiveCommand(0, 1, 0, "frag", 5), ExplosiveCommand(0, 2, 0, "frag", 9)]
    batch, hook = _batch(backend, corridor_map(), (1, 9), [{"frag": 3}, {}], commands, features=ALL_ON)
    alive = _alive_after(batch, FRAG_FUSE + 5)
    assert int(_own(backend, batch, hook)["count"][0, 0]) == 1
    assert alive[-1] == [True, False]


def test_an_explosive_kind_that_is_switched_off_does_nothing(backend: str) -> None:
    features = ExplosiveFeatures(smoke=True, launcher=True)
    command = ExplosiveCommand(0, 1, 0, "frag", 6)
    batch, hook = _batch(backend, corridor_map(), (1, 6), [{"frag": 1}, {}], [command], features=features)
    alive = _alive_after(batch, FRAG_FUSE + 2)
    assert alive[-1] == [True, True]
    assert int(_own(backend, batch, hook)["count"][0, 0]) == 1


def test_a_throw_the_throw_table_refuses_is_not_made_and_costs_nothing(backend: str) -> None:
    sim = corridor_map()
    tables = _tables(sim)
    blocked = replace(tables, throw=np.zeros_like(tables.throw))
    command = ExplosiveCommand(0, 1, 0, "frag", 6)
    batch, hook = _batch(backend, sim, (1, 6), [{"frag": 1}, {}], [command], tables=blocked, features=ALL_ON)
    assert _alive_after(batch, FRAG_FUSE + 2)[-1] == [True, True]
    assert int(_own(backend, batch, hook)["count"][0, 0]) == 1


class _SightLog:
    """A host hook that keeps whether the attacker sees the defender on each tick."""

    def __init__(self) -> None:
        self.seen: list[bool] = []

    def __call__(self, batch: Any, sight: np.ndarray[Any, Any]) -> None:
        self.seen.append(bool(sight[0, 0, 1]))


def _solid_smoke(batch: Any) -> None:
    """Let every agent see as a stock bot, to whom a cloud is a solid ball: our bots see into it by depth."""
    batch._stock_viewers = jnp.ones(len(batch.agents), bool)


def _smoke_sight(backend: str, target: int, seconds: float) -> list[bool]:
    log = _SightLog()
    command = ExplosiveCommand(0, 1, 0, "smoke", target)
    batch, _ = _batch(
        backend,
        corridor_map(),
        (1, 10),
        [{"smoke": 1}, {}],
        [command],
        extra=(log,),
        features=ALL_ON,
        smoke_seconds=seconds,
    )
    _solid_smoke(batch)
    for _ in range(SMOKE_FUSE + int(seconds * 10) + 5):
        batch.step()
    return log.seen


def test_a_smoke_grenade_blocks_sight_through_its_cloud_for_its_duration_and_not_after(backend: str) -> None:
    seen = _smoke_sight(backend, 5, 2.0)
    # Ticks count from 1: the smoke goes off at tick 1 + fuse, and blocks sight from the next tick on.
    off = 1 + SMOKE_FUSE
    assert all(seen[:off]), "the two see each other until the smoke goes off"
    assert not any(seen[off : off + 20]), "the cloud between them blocks sight for 2 seconds"
    assert all(seen[off + 20 :]), "sight comes back when the cloud is gone"


def test_a_longer_smoke_blocks_sight_longer(backend: str) -> None:
    seen = _smoke_sight(backend, 5, 3.0)
    off = 1 + SMOKE_FUSE
    assert not any(seen[off : off + 30])
    assert seen[off + 30]


# In timed captures of a real client, no smoke is left 30 s after the throw.
SMOKE_GONE_SECONDS = 30.0


def _smoked_batch(backend: str, ticks: int) -> tuple[Any, list[bool]]:
    """Two agents with a smoke of the default life between them, `ticks` ticks after it is thrown, and the sight."""
    log = _SightLog()
    sim = corridor_map()
    hook = _hook(backend, _tables(sim), [{"smoke": 1}, {}], [ExplosiveCommand(0, 1, 0, "smoke", 5)], features=ALL_ON)
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    batch = new_batch(backend, sim, agents, seed=1, rounds=1, time_limit=60.0, hooks=(hook, log), ends_on_arrival=False)
    _solid_smoke(batch)
    for _ in range(ticks):
        batch.step()
    return batch, log.seen


def test_a_smoke_blocks_sight_at_15_seconds_and_no_longer_at_30(backend: str) -> None:
    off = 1 + SMOKE_FUSE
    gone = off + round(SMOKE_GONE_SECONDS / TICK)
    _, seen = _smoked_batch(backend, gone)
    # `seen` starts at tick 1.
    assert not seen[off + round(15.0 / TICK) - 1], "the full-size cloud is between them"
    assert seen[gone - 1], "the smoke is gone"


def test_concealment_ends_with_the_smoke(backend: str) -> None:
    off = 1 + SMOKE_FUSE
    batch, _ = _smoked_batch(backend, off + 1)
    state = batch.state
    eyes = np.asarray(state["positions"])[0] + np.array([0.0, 0.0, EYE_HEIGHT])

    def depth(seconds: float) -> float:
        cover = cover_volumes(
            np,
            (),
            smoke_center=np.asarray(state["smoke_center"])[0],
            smoke_until=np.asarray(state["smoke_until"])[0],
            smoke_radius=batch.smoke_radius,
            smoke_life=batch.smoke_life_ticks,
            tick=off + round(seconds / TICK),
        )
        return float(depth_through(np, eyes[:1], eyes[1:], **cover)[0, 0])

    # The eyes pass 69 units above the centre of a cloud of 270 units.
    full = 2 * (270.0**2 - EYE_HEIGHT**2) ** 0.5
    assert depth(15.0) == pytest.approx(full, rel=1e-4)
    assert depth(20.0) == pytest.approx(full, rel=1e-4), "full size until 20 s"
    assert 0.0 < depth(23.0) < 0.8 * full, "the cloud shrinks after 20 s"
    assert depth(SMOKE_GONE_SECONDS) == 0.0


def test_a_smoke_cloud_is_centred_where_the_grenade_goes_off(backend: str) -> None:
    batch, _ = _smoked_batch(backend, SMOKE_FUSE + 2)
    np.testing.assert_allclose(np.asarray(batch.state["smoke_center"])[0, 0], (450.0, 50.0, 0.0))


def _cache_taken(
    backend: str, sight: int, launcher_range: float, target: int = 6, shooters: tuple[int, ...] = (0,), *, hits: int = 2
) -> bool:
    # The grenade launcher's blast (600 units, 170 damage) kills neither agent, 500 and 400 units away. Agent 0
    # attacks and agent 1 defends; each shooter fires `hits` times, in the same ticks, in the order given. One hit takes
    # about 164 of the cache's 200 health.
    batch, _ = _batch(
        backend,
        _cache_map(sight),
        (1, 10),
        [{"launcher": hits}, {"launcher": hits}],
        [ExplosiveCommand(0, 2 + k, agent, "launcher", target) for k in range(hits) for agent in shooters],
        rules=True,
        features=ALL_ON,
        definitions={"frag": "grenade_m67", "smoke": "grenade_m18", "launcher": "grenade_m203_he"},
        launcher_range=launcher_range,
    )
    for _ in range(4 + hits):
        batch.step()
    done = np.asarray(batch.hook_state[1]["stage_done"])
    return bool(np.isfinite(done[0, 0]) and done[0, 0] >= 0)


def test_a_launcher_destroys_a_cache_in_sight_within_its_range(backend: str) -> None:
    assert _cache_taken(backend, 10, 600.0)


def test_one_grenade_launcher_hit_leaves_the_cache_standing(backend: str) -> None:
    assert not _cache_taken(backend, 10, 600.0, hits=1)


def test_a_launcher_does_not_destroy_a_cache_beyond_its_range(backend: str) -> None:
    assert not _cache_taken(backend, 10, 450.0)


def test_a_launcher_does_not_destroy_a_cache_out_of_sight(backend: str) -> None:
    assert not _cache_taken(backend, 3, 1000.0)


def test_a_hit_far_from_the_cache_takes_too_little_to_destroy_it(backend: str) -> None:
    assert not _cache_taken(backend, 10, 1000.0, target=2)


def _cache_loss(batch: Any) -> float:
    """The health the first cache loses in 25 s; a cache that is destroyed loses all 200."""
    left = 200.0
    for _ in range(250):
        batch.step()
        rules = batch.hook_state[1]
        if int(np.asarray(rules["stage"])[0]) > 0:
            return 200.0
        left = float(np.asarray(rules["cache_health"])[0])
    return 200.0 - left


def _health_after_a_frag(backend: str, x: float, places: tuple[int, int], cache_health: float) -> list[float]:
    """The health of both players after the attacker's frag in area 3 (x = 250) took health from a cache at `x`."""
    batch, _ = _batch(
        backend,
        _cache_map(x=x),
        places,
        [{"frag": 1}, {}],
        [ExplosiveCommand(0, 1, 0, "frag", 3)],
        rules=True,
        features=ExplosiveFeatures(frag=True),
    )
    batch.hook_state[1]["cache_health"] = np.full(1, cache_health, np.float32)
    for _ in range(FRAG_FUSE + 5):
        batch.step()
    return [float(v) for v in np.asarray(batch.state["health"])[0]]


@pytest.mark.parametrize(
    ("x", "places", "who", "away"),
    [
        # The defender stands 240 units from the cache, then out of its reach. The attacker lives, so the round goes on.
        (510.0, (10, 8), 1, 240.0),
        (490.0, (10, 8), 1, 260.0),
        # The one who destroyed it is hurt in full too.
        (510.0, (8, 10), 0, 240.0),
        (550.0, (10, 7), 1, 100.0),
    ],
)
def test_a_cache_that_is_destroyed_goes_off_with_1000_damage_over_256_units(
    backend: str, x: float, places: tuple[int, int], who: int, away: float
) -> None:
    stands = _health_after_a_frag(backend, x, places, 200.0)[who]
    gone = _health_after_a_frag(backend, x, places, 1.0)[who]
    assert stands > 0.0
    damage, radius = READS["cache.blast.damage"], READS["cache.blast.radius"]
    blast = damage * max(1.0 - math.hypot(away, EYE_HEIGHT - BLAST_RISE) / radius, 0.0)
    # The capture gives an attacker half of the health it misses, in whole points, before the blast.
    healed = 0 if who else math.floor((100.0 - stands) / 2.0)
    assert gone == pytest.approx(max(stands + healed - blast, 0.0), abs=0.01)
    assert (blast > 0.0) is (away < 250.0)


CACHE_TRIES = [
    ("fire", "weapon_anm14", "grenade_anm14", "fire", (50, 200)),
    ("fire", "weapon_molotov", "grenade_molotov", "fire", (50, 200)),
]
# Logged in the game in one tick: how far from the middle of the cache an explosive went off along the floor, and the
# health the cache lost (build-01MAF7NHMBREZ19J32R76N2BEY). The origin of that cache is 8 units above the floor. The
# m67 lost the same in the golden tries; the RPG-7 of those tries went off at another place, which was not logged.
CACHE_BANGS = [
    ("grenade_m67", 39.31, GOLDEN["cache.attacker.blast.weapon_m67.100.0.lost"]["expected"]),
    ("grenade_m67", 240.88, GOLDEN["cache.attacker.blast.weapon_m67.300.0.lost"]["expected"]),
    ("grenade_m67", 539.72, GOLDEN["cache.attacker.blast.weapon_m67.600.0.lost"]["expected"]),
    ("rocket_rpg7", 130.35, 199.504),
    ("rocket_rpg7", 289.08, 163.277),
    ("rocket_rpg7", 560.47, 100.972),
]


@pytest.mark.parametrize(("definition", "distance", "lost"), CACHE_BANGS)
def test_a_blast_is_measured_to_the_middle_of_the_cache(
    backend: str, definition: str, distance: float, lost: float
) -> None:
    batch, _ = _batch(
        backend,
        _cache_map(x=550.0 - distance, z=8.0),
        # The two players stand on the other side of the blast, so nobody is in its way.
        (10, 9),
        [{"frag": 1}, {}],
        [ExplosiveCommand(0, 1, 0, "frag", 6)],
        rules=True,
        features=ExplosiveFeatures(frag=True),
        definitions={"frag": definition},
    )
    assert _cache_loss(batch) == pytest.approx(lost, abs=0.5)


@pytest.mark.parametrize(("tried", "distance"), [(row[:4], d) for row in CACHE_TRIES for d in row[4]])
def test_a_cache_loses_the_health_a_fire_took_in_the_game(
    backend: str, tried: tuple[str, str, str, str], distance: int
) -> None:
    """The explosive goes off in the area of the cache, which stands `distance` units along the corridor from there."""
    kind, weapon, definition, cause = tried
    row = GOLDEN[f"cache.attacker.{cause}.{weapon}.{distance}.0.lost"]
    batch, _ = _batch(
        backend,
        _cache_map(x=550.0 - distance, z=8.0),
        # The two players stand on the other side of the blast, so nobody is in its way.
        (10, 9),
        [{kind: 1}, {}],
        [ExplosiveCommand(0, 1, 0, kind, 6)],
        rules=True,
        features=ExplosiveFeatures(frag=True, fire=True),
        definitions={kind: definition},
    )
    assert _cache_loss(batch) == pytest.approx(row["expected"], abs=max(row["tolerance"], 0.01 * row["expected"]))


def test_the_next_cache_starts_with_full_health(backend: str) -> None:
    batch, _ = _batch(
        backend,
        _cache_map(),
        (1, 10),
        [{"launcher": 2}, {}],
        [ExplosiveCommand(0, 2 + k, 0, "launcher", 6) for k in range(2)],
        rules=True,
        features=ALL_ON,
        definitions={"launcher": "grenade_m203_he"},
        launcher_range=1000.0,
    )
    seen = []
    for _ in range(8):
        batch.step()
        rules = batch.hook_state[1]
        seen.append((int(np.asarray(rules["stage"])[0]), float(np.asarray(rules["cache_health"])[0])))
    assert any(stage == 0 and 0.0 < health < 200.0 for stage, health in seen)
    assert seen[-1] == (1, 200.0)


def test_a_defender_s_launcher_hit_on_the_cache_does_not_destroy_it(backend: str) -> None:
    # The cache belongs to the defending side: only the attackers' explosives damage it.
    assert not _cache_taken(backend, 10, 1000.0, shooters=(1,))


def test_an_attacker_s_launcher_hit_destroys_the_cache_when_a_defender_also_hits_it_in_the_same_tick(
    backend: str,
) -> None:
    assert _cache_taken(backend, 10, 1000.0, shooters=(0, 1))


def test_explosives_switched_off_play_the_same_bytes_as_a_batch_without_them(backend: str) -> None:
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((10,),)), AgentSpec(DEFEND, ((1,),))]

    def played(explosive: tuple[Any, ...]) -> bytes:
        hooks = (*explosive, checkpoint_rules(backend, sim, ROUND_SERVER))
        batch = new_batch(backend, sim, agents, seed=4, rounds=2, time_limit=20.0, hooks=hooks)
        batch.run()
        return dumps(batch.document())

    commands = [ExplosiveCommand(0, 1, 0, "frag", 6), ExplosiveCommand(1, 3, 1, "smoke", 5)]
    off = _hook(backend, _tables(sim), [{"frag": 2, "smoke": 1}] * 2, commands)
    assert played((off,)) == played(())


def _frag_damage(damage: float) -> dict[str, dict[str, explosives.Fact]]:
    """The stock facts with a frag that takes `damage` from a player standing on it: the distance goes to its eye."""
    facts = explosives.explosive_facts()
    frag = facts[USUAL_FRAG]
    return {
        **facts,
        USUAL_FRAG: {
            **frag,
            "damage": replace(
                frag["damage"], value=damage / (1.0 - (EYE_HEIGHT - REST_HEIGHT - BLAST_RISE) / frag["radius"].value)
            ),
        },
    }


def _health_after(backend: str, damage: float, frags: int, ticks: int) -> tuple[float, bool]:
    """The defender's health and life in round 0 after frags of `damage`, one a tick, go off on it."""
    commands = [ExplosiveCommand(0, 1 + i, 0, "frag", 6) for i in range(frags)]
    batch, _ = _batch(
        backend, corridor_map(), (1, 6), [{"frag": frags}, {}], commands, features=ALL_ON, facts=_frag_damage(damage)
    )
    for _ in range(ticks):
        batch.step()
    return float(np.asarray(batch.health)[0, 1]), bool(np.asarray(batch.alive)[0, 1])


def test_a_blast_of_40_at_the_agent_leaves_it_alive_with_60_health(backend: str) -> None:
    assert _health_after(backend, 40.0, 1, FRAG_FUSE + 2) == (pytest.approx(60.0, abs=1e-3), True)


def test_blasts_add_up_and_an_agent_dies_when_its_health_reaches_0(backend: str) -> None:
    # Two blasts of just over 50 take the defender's health to exactly 0; two of 49.5 leave it 1.
    assert _health_after(backend, 50.01, 2, FRAG_FUSE + 3) == (0.0, False)
    assert _health_after(backend, 49.5, 2, FRAG_FUSE + 3) == (pytest.approx(1.0, abs=1e-3), True)


def test_a_respawn_sets_the_health_back_to_full(backend: str) -> None:
    commands = [ExplosiveCommand(0, 1, 0, "frag", 6)]
    sim = corridor_map()
    batch, _ = _batch(backend, sim, (1, 6), [{"frag": 1}, {}], commands, features=ALL_ON, facts=_frag_damage(40.0))
    for _ in range(FRAG_FUSE + 2):
        batch.step()
    assert float(np.asarray(batch.health)[0, 1]) == pytest.approx(60.0, abs=1e-3)
    assert float(np.asarray(batch.health)[0, 0]) < 100.0, "the thrower is in the blast too"
    batch.place(np.array([[True, True]]), np.array([[1, 6]]))
    assert [float(v) for v in np.asarray(batch.health)[0]] == [100.0, 100.0]


def test_a_dead_agent_has_no_health(backend: str) -> None:
    command = ExplosiveCommand(0, 1, 0, "frag", 6)
    batch, _ = _batch(backend, corridor_map(), (1, 6), [{"frag": 1}, {}], [command], features=ALL_ON)
    assert _alive_after(batch, FRAG_FUSE + 2)[-1] == [True, False]
    assert float(np.asarray(batch.health)[0, 1]) == 0.0
