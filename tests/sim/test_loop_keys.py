"""Batches share a compiled loop when their keys are equal, so all that the loop closes over has to be an input of it or
part of its key."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, jaxbatch, level0hook, level1trainer
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.explosive_use import ExplosiveFeatures
from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules, JaxEngagement
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.jaxprotection import JaxSpawnProtection
from mapgen.sim.jaxresupply import JaxResupply
from mapgen.sim.jaxsightmemory import JaxSightMemory
from mapgen.sim.kits import kit_guns
from mapgen.sim.level1cache import cache_round
from mapgen.sim.level1env import LEARNER_TEAM, CacheHealth, Level1Env
from mapgen.sim.level1exam import Task
from mapgen.sim.level1trainer import Level1TrainError, Rewards
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_kit_reports import _env as level2_env
from tests.sim.test_kit_table import NOTHING, RIFLE, SHOTGUN
from tests.sim.test_kit_table import _batch as kit_batch
from tests.sim.test_kit_table import _table as kit_table
from tests.sim.test_level1_cache_rounds import _cache_config, _tasks
from tests.sim.test_level1_combat import MANY
from tests.sim.test_level1_combat import _env as level1_env
from tests.sim.test_level1env import _region_map, _region_world, _tables


def _armed(weapon: str) -> JaxBatch:
    """An attacker with `weapon` that shoots at a defender. The gun state is an m4a1's for every weapon, and it has no
    cone, so two weapons differ only in what their rounds do."""
    guns = [replace(g, spread=0.0) for g in kit_guns(["weapon_m4a1"] * 2)]
    engage = JaxEngagement(["rifle"] * 2, reactions=[0.1, 99.0], guns=guns, bullet_weapons=[weapon] * 2)
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((3,),))]
    batch = JaxBatch(corridor_map(), agents, seed=3, rounds=4, time_limit=60.0, hooks=(engage,), ends_on_arrival=False)
    # The defender outlives every hit.
    batch.state["health"][:, 1] = FULL
    # The gun is racked, so it fires within the ticks that `_damage` plays.
    batch.hook_state[0]["gun_wait"][:], batch.hook_state[0]["gun_racked"][:] = 0.0, True
    return batch


FULL = 1e5


def _damage(weapon: str) -> list[float]:
    batch = _armed(weapon)
    for _ in range(40):  # the first draw and the rack take most of the first 2 seconds
        batch.step()
    return (FULL - np.asarray(batch.state["health"])[:, 1]).tolist()


def test_two_batches_with_different_guns_play_in_one_process_as_each_does_alone() -> None:
    alone = {}
    for weapon in ("weapon_m4a1", "weapon_mp5"):
        jaxbatch.clear_loop_cache()  # as in a new process
        alone[weapon] = _damage(weapon)
    assert alone["weapon_m4a1"] != alone["weapon_mp5"]
    for order in (("weapon_m4a1", "weapon_mp5"), ("weapon_mp5", "weapon_m4a1")):
        jaxbatch.clear_loop_cache()
        assert {weapon: _damage(weapon) for weapon in order} == alone, order


def test_a_shotgun_and_a_rifle_have_loops_of_their_own() -> None:
    """The pellets and the rounds of one tick set the size of the hit test, so they are in the key."""

    def key(weapon: str) -> Any:
        guns = kit_guns([weapon] * 2)
        return JaxEngagement(["rifle"] * 2, guns=guns, bullet_weapons=[weapon] * 2).trace_key()

    assert len({key(w) for w in ("weapon_m4a1", "weapon_m590", "weapon_m40a1")}) == 3


def test_a_batch_with_teammates_has_a_loop_of_its_own() -> None:
    """Without teammates the loop has no test for one in the line of fire."""

    def key(teams: tuple[int, int]) -> Any:
        engage = JaxEngagement(["rifle"] * 2, guns=kit_guns(["weapon_m4a1"] * 2), bullet_weapons=["weapon_m4a1"] * 2)
        agents = [AgentSpec(team, ((area,),)) for team, area in zip(teams, (1, 3), strict=True)]
        JaxBatch(corridor_map(), agents, seed=3, rounds=1, time_limit=60.0, hooks=(engage,), ends_on_arrival=False)
        return engage.trace_key()

    assert key((ATTACK, DEFEND)) != key((ATTACK, ATTACK))


def test_the_aim_of_a_launcher_is_an_input_of_the_loop() -> None:
    """Its values come from the server's settings, and batches with other ones share the loop."""
    assert jaxbatch._is_input(level0hook._aim_of_launcher("weapon_m4a1"))


# -- all that a loop closes over -------------------------------------------


@contextmanager
def _watched(owners: tuple[object, ...], reads: set[tuple[str, str]]) -> Generator[None]:
    """Note in `reads` the class and the name of every attribute that is read of `owners`."""
    before = [type(o) for o in owners]

    def watched(cls: type) -> type:
        def look(self: Any, name: str) -> Any:
            if name in vars_of(self):
                reads.add((cls.__name__, name))
            return object.__getattribute__(self, name)

        return type(cls.__name__, (cls,), {"__getattribute__": look, "__module__": cls.__module__})

    def vars_of(owner: Any) -> dict[str, Any]:
        held: dict[str, Any] = object.__getattribute__(owner, "__dict__")
        return held

    try:
        for owner, cls in zip(owners, before, strict=True):
            object.__setattr__(owner, "__class__", watched(cls))
        yield
    finally:
        for owner, cls in zip(owners, before, strict=True):
            object.__setattr__(owner, "__class__", cls)


def _closed_over(batch: JaxBatch, *rows: Any) -> set[str]:
    """The attributes that the trace of the loop reads as constants and the key does not. `rows` are the rounds to
    record, if any."""
    owners = batch._owners()
    in_loop: set[tuple[str, str]] = set()
    hidden: set[str] = set()
    in_key: set[tuple[str, str]] = set()
    args = batch._loop_args()
    loop = batch._compile_loop(jaxbatch._core_probe, chunked=False)
    with _watched(owners, in_loop):
        loop.trace(*args, *rows)
    with _watched(owners, in_key):
        assert batch._loop_key(None, False, ()) is not None
    inputs = {(type(o).__name__, name) for o in owners for name in jaxbatch._device_inputs(o)}
    for owner in owners:
        for name, value in vars(owner).items():
            if (type(owner).__name__, name) in in_loop and all(value is not o for o in owners) and _hides_arrays(value):
                hidden.add(f"{type(owner).__name__}.{name}: its arrays")
    return {f"{cls}.{name}" for cls, name in in_loop - in_key - inputs} | hidden


def _hides_arrays(value: object) -> bool:
    """Whether `value` is an object of the simulator that holds device arrays where the loop finds no input."""
    if jaxbatch._is_input(value) or not type(value).__module__.startswith("mapgen."):
        return False
    return any(isinstance(leaf, jax.Array) for held in _held_by(value) for leaf in jax.tree.leaves(held))


def _held_by(value: object) -> list[object]:
    return list(vars(value).values()) if hasattr(value, "__dict__") else []


def _all_hooks() -> JaxBatch:
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((6,),)), AgentSpec(DEFEND, ((9,),))]
    tables = explosives.build_tables(sim, CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
    weapons = ["weapon_m4a1", "weapon_m590", "weapon_m4a1"]
    hooks = (
        JaxExplosives(tables, [{"frag": 1, "smoke": 1}] * 3, features=ExplosiveFeatures(frag=True, smoke=True)),
        JaxEngagement(["rifle"] * 3, guns=kit_guns(weapons), bullet_weapons=weapons, suppression=True, drops=True),
        JaxSightMemory(),
        JaxResupply(),
        JaxSpawnProtection(ROUND_SERVER),
        JaxCheckpointRules(sim, ROUND_SERVER),
    )
    return JaxBatch(sim, agents, seed=3, rounds=2, time_limit=60.0, hooks=hooks, ends_on_arrival=False)


def _level1() -> JaxBatch:
    env: Level1Env = level1_env(MANY)
    batch: JaxBatch = env.batch
    return batch


def _cache_env(tasks: tuple[Task, Task], seed: int = 5) -> Level1Env:
    config = replace(_cache_config(kit=(("frag", 1),)), combat=True, opponents="goals")
    return Level1Env(*cache_round(_region_map(), config, tasks), seed, explosive_tables=_tables())


def _level1_cache() -> JaxBatch:
    batch: JaxBatch = _cache_env(_tasks()).batch
    assert any(isinstance(h, CacheHealth) for h in batch.hooks)
    return batch


def _level2() -> JaxBatch:
    batch: JaxBatch = level2_env().batch
    return batch


def _kits() -> JaxBatch:
    return kit_batch(kit_table([[NOTHING, NOTHING], [RIFLE, SHOTGUN]]))


# Inputs that are None in some batches. The names of the inputs are in the key, so a batch without one has another key
# (`test_an_input_that_some_batches_lack_changes_the_key`).
INPUT_OR_NONE = frozenset(
    {
        "JaxBatch._area_grid",
        "JaxBatch._blast_grid",
        "JaxBatch._breaking",
        "JaxBatch._hull_grid",
        "JaxBatch._sight_grid",
        "JaxBatch._solid_grid",
        "JaxBatch._veils",
        "JaxBatch._wall_grid",
        "JaxBatch._wall_materials",
        "JaxCheckpointRules._fallen",
        "Level0Hook._jumps",
        "Level0Hook._ladders",
        "Level0Hook._stock_mates",
        "Level0Hook._walls",
    }
)
# What a loop may close over without a word in the key, each with the reason.
ALLOWED: dict[str, str] = {
    **dict.fromkeys(INPUT_OR_NONE, "an input or None, and the names of the inputs are in the key"),
    "BulletHits.pair_shooter": "follows from the pellet slots",
    "BulletHits.pair_pellet": "follows from the pellet slots",
    "BulletHits.first_pair": "follows from the pellet slots",
    "JaxBatch.smoke_life_ticks": "the explosives set it from a value of their key",
    "JaxBatch.smoke_radius": "the explosives set it from a value of their key",
    "JaxEngagement.count_rounds": "the counts are entries of the state, whose names are in the key",
    "JaxExplosives.kinds": "follows from the features, which are in the key",
    "JaxPolicies._lights": "the lights are entries of the state, whose names are in the key",
    "JaxPolicies._tree": "the state of the policy functions, which are in the key",
    "JaxPolicies.teams": "the teams of the policy functions, which are in the key",
    "Level0Hook._fresh_script": "an input; with no order delay it holds nothing",
    "Level0Hook._learners": "the width of `sighted` in the state, which is in the key",
}


BUILDS = (_all_hooks, _kits, _level1, _level1_cache, _level2)


@pytest.mark.parametrize("build", BUILDS)
def test_all_that_a_loop_closes_over_is_an_input_or_in_its_key(build: Callable[[], JaxBatch]) -> None:
    unknown = _closed_over(build()) - ALLOWED.keys()
    # A loop that records rounds writes more, and shares the key of a record's other loops.
    unknown |= _closed_over(build(), np.asarray([0])) - ALLOWED.keys()
    # As one text, because pytest cuts a long list.
    assert not unknown, ", ".join(sorted(unknown))


def test_an_input_that_some_batches_lack_changes_the_key() -> None:
    checked = set()
    for build in BUILDS:
        batch = build()
        key = batch._loop_key(None, False, batch._loop_args())
        for owner in batch._owners():
            for attribute, value in list(vars(owner).items()):
                name = f"{type(owner).__name__}.{attribute}"
                if name not in INPUT_OR_NONE:
                    continue
                object.__setattr__(owner, attribute, jnp.zeros(3) if value is None else None)
                assert batch._loop_key(None, False, batch._loop_args()) != key, name
                object.__setattr__(owner, attribute, value)
                assert batch._loop_key(None, False, batch._loop_args()) == key, name
                checked.add(name)
    assert checked == INPUT_OR_NONE


# -- the rounds that level 1 trains on ---------------------------------------


def _supply_env() -> Level1Env:
    config = replace(_cache_config(kit=(("frag", 1),)), combat=True, opponents="goals")
    sim = _region_map()
    area = sim.areas[0].id
    tasks = (Task("move", area, 0.5, supply=True), Task("hold", area, 0.5, supply=True))
    return Level1Env(*cache_round(sim, config, tasks), 5, explosive_tables=_tables())


def test_every_hook_of_a_level_1_round_names_its_trace() -> None:
    """One hook without a key, and every play compiles its own loop (about 200 s on the GPU)."""
    tasks = _tasks()
    for env in (level1_env(MANY), _cache_env(tasks), _cache_env(tasks[::-1]), _supply_env()):
        assert jaxbatch.unkeyed_hooks(env.batch) == []


def test_two_rounds_with_a_cache_share_a_loop_whoever_attacks() -> None:
    tasks = _tasks()
    batches = [_cache_env(*args).batch for args in ((tasks, 5), (tasks, 6), (tasks[::-1], 7))]
    assert {int(b.sim_map.attacking_team == LEARNER_TEAM) for b in batches} == {0, 1}
    keys = [b._loop_key(None, False, b._loop_args()) for b in batches]
    assert keys[0] is not None
    assert keys[0] == keys[1] == keys[2]


def test_training_refuses_a_hook_that_does_not_name_its_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(CacheHealth, "trace_key")
    tasks = _tasks()
    config = replace(_cache_config(kit=(("frag", 1),)), combat=True)
    nobody: Any = None
    with pytest.raises(Level1TrainError, match="CacheHealth"):
        level1trainer.play_recorded(_region_world(), config, nobody, nobody, tasks, nobody, 5, _tables(), Rewards())
