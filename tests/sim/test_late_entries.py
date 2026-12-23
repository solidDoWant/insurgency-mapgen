"""The ticks of a batch are compiled loops, whose state has the same entries before and after a tick. So each entry that
a tick writes has to be there from the start, with the value that says "nothing yet"."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import pytest

from mapgen.sim import level0env
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.features import CurriculumStage
from mapgen.sim.jaxbatch import JaxBatch, device_tree
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.level1env import OPPONENT_TEAM, Level1Config, Level1Env
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env
from mapgen.sim.settings import Concealment, Glare, PositionNoise
from tests.sim.test_level1env import _region_map, _region_world, _tables
from tests.sim.test_level2_cache import _sim as level2_map
from tests.sim.test_level2_cache import _tables as level2_tables
from tests.sim.test_level2_frames import CONFIG as LEVEL2_FULL
from tests.sim.test_level2_frames import _walled

NOISE = PositionNoise(concealment=Concealment(), glare=Glare(lit=(5,)))


def _forms(state: Any) -> dict[str, Any]:
    return {name: (jnp.shape(v), jnp.result_type(v)) for name, v in state.items()}


def _late(batch: JaxBatch) -> list[str]:
    """What the first tick adds to the core state (-1) and to the state of each hook, drops from it, or changes in
    shape or type. Nothing is compiled: the tick is only traced."""

    def tick(core: Any, owns: list[Any], key: Any) -> Any:
        core, sight, *_ = batch._sense(core, jnp.int32(1))
        after = []
        for i, own in enumerate(owns):
            core, new = batch._hook_fn(i)(core, own, sight, key, jnp.int32(1))
            after.append(new)
        return [batch._finish(core, jnp.int32(1)), *after]

    before = [device_tree(state) for state in (batch.state, *batch.hook_state)]
    after = jax.eval_shape(jax.vmap(tick), before[0], before[1:], jnp.asarray(batch.keys))
    found = []
    for i, states in enumerate(zip(before, after, strict=True), -1):
        old, new = map(_forms, states)
        found += [f"{i}.{n}: {old.get(n)} -> {new.get(n)}" for n in sorted({*old, *new}) if old.get(n) != new.get(n)]
    return found


def _stage(stage: CurriculumStage, *, throws: bool = True, **features: Any) -> CurriculumStage:
    """`stage` with these features, and with every throw it can have or with none."""
    kinds = dict.fromkeys(("frag", "smoke", "fire"), throws)
    return replace(
        stage, features=replace(stage.features, explosives=replace(stage.features.explosives, **kinds), **features)
    )


RESPAWN = next(s.stage for s in LEVEL1 if s.stage.features.respawns)
# Every switch of level 1 that one configuration can have on, and what turns each of them off.
LEVEL1_FULL: dict[str, Any] = {
    "stage": _stage(RESPAWN, flash=True, drops=True, armour=True),
    "opponents": "goals",
    "position_noise": NOISE,
    "jumping": True,
    "area_rows": 6,
    "heads": True,
    "level0_state": True,
    "team_counts": True,
    "team_critic": True,
    "respawn_lives": True,
    "live_grenades": True,
    "voice_lines": True,
    "footsteps": True,
    "fire_rows": True,
    "kit_stats": True,
    "armour_classes": True,
    "secondary_gun": True,
    "sights": True,
}
LEVEL1_OFF: dict[str, dict[str, Any]] = {
    "none": {},
    "respawns": {"stage": _stage(LEVEL1[1].stage, flash=True), "respawn_lives": False},
    "throws": {"stage": _stage(RESPAWN, throws=False, flash=False), "live_grenades": False, "voice_lines": False},
    "flash": {"stage": _stage(RESPAWN, flash=False, drops=True, armour=True)},
    "drops": {"stage": _stage(RESPAWN, flash=True, drops=False, armour=True)},
    "armour": {"stage": _stage(RESPAWN, flash=True, drops=True, armour=False), "armour_classes": False},
    "goals of the opponents": {"opponents": "shooting"},
    "position noise": {"position_noise": None},
    "jumping": {"jumping": False},
    "heads": {"heads": False, "level0_state": False},
    "live grenades": {"live_grenades": False, "voice_lines": False},
    "footsteps": {"footsteps": False},
    "second gun": {"secondary_gun": False},
    "sights": {"sights": False},
    "contract": {"contract": False},
    "low light": {"low_light": None},
}
# From a plain configuration: each switch that brings entries of its own, alone.
LEVEL1_ON: dict[str, dict[str, Any]] = {
    "none": {},
    "position noise": {"position_noise": NOISE},
    "jumping": {"jumping": True},
    "footsteps": {"footsteps": True},
    "second gun": {"secondary_gun": True},
    "sights": {"sights": True},
    "drawn kits": {"drawn_kits": True},
    "stock bots": {"drawn_kits": True, "stock_team": OPPONENT_TEAM},
    "low light": {"low_light": Level1Config().low_light},
    "respawns and throws": {"stage": _stage(RESPAWN, flash=True, drops=True, armour=True), "contract": True},
}


def _level1(walls: bool = False, **switches: Any) -> JaxBatch:
    config = Level1Config(learners=2, opponents_count=2, rounds=2, episode_seconds=20.0, **switches)
    batch: JaxBatch = Level1Env(
        _region_world() if walls else _region_map(), config, 3, explosive_tables=_tables()
    ).batch
    return batch


@pytest.mark.parametrize("off", LEVEL1_OFF)
def test_no_entry_of_level_1_comes_late_with_all_switches_but_one(off: str) -> None:
    assert _late(_level1(**{**LEVEL1_FULL, **LEVEL1_OFF[off]})) == []


@pytest.mark.parametrize("on", LEVEL1_ON)
def test_no_entry_of_level_1_comes_late_with_one_switch(on: str) -> None:
    plain: dict[str, Any] = {"stage": LEVEL1[1].stage, "contract": False, "low_light": None}
    assert _late(_level1(**{**plain, **LEVEL1_ON[on]})) == []


def test_no_entry_of_level_1_comes_late_on_a_map_with_walls() -> None:
    assert _late(_level1(walls=True, **LEVEL1_FULL)) == []


LEVEL2_OFF: dict[str, dict[str, Any]] = {
    "none": {},
    "stock bots": {"stock_defenders": False},
    "commanded": {"stock_defenders": False, "opponent_commanded": True},
    "throws": {"stage": LEVEL2_STAGES[0]},
    "drawn kits": {"drawn_kits": False},
    "armour of a class": {"drawn_kits": False, "armour_classes": True},
    "sights": {"sights": False},
    "recent fire": {"recent_fire": False},
    "jumping": {"jumping": False},
    "low light": {"low_light": None},
}


@pytest.mark.parametrize(("off", "walls"), [*((off, True) for off in LEVEL2_OFF), ("none", False)])
def test_no_entry_of_level_2_comes_late(off: str, walls: bool) -> None:
    full: Level2Config = replace(LEVEL2_FULL, stock_defenders=True, opponent_commanded=False, jumping=True)
    env = Level2Env(
        _walled() if walls else level2_map(),
        replace(full, **LEVEL2_OFF[off]),
        4,
        explosive_tables=level2_tables(),
    )
    assert _late(env.batch) == []


@pytest.mark.parametrize(
    "switches",
    [{}, {"guns": "full", "falling": True, "target_fires": True}],
    ids=["plain", "guns"],
)
def test_no_entry_of_level_0_comes_late(switches: dict[str, Any]) -> None:
    config = level0env.Level0Config(batch=2, map_seeds=2, **switches)
    before = jax.eval_shape(lambda key: level0env.reset(key, config)[0], jax.random.key(0))
    after = jax.eval_shape(lambda state: level0env.step(state, idle_intents(2)).state, before)
    forms = [
        {jax.tree_util.keystr(path): (x.shape, x.dtype) for path, x in jax.tree_util.tree_leaves_with_path(state)}
        for state in (before, after)
    ]
    assert forms[0] == forms[1]


def test_an_entry_that_only_the_first_tick_makes_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    batch = _level1(stage=LEVEL1[1].stage)
    hook: Any = type(batch.hooks[-1])
    tick = hook.tick

    def late(self: Any, batch: Any, core: Any, own: Any, **kw: Any) -> Any:
        core, own = tick(self, batch, core, own, **kw)
        return {**core, "late": core["alive"]}, own

    monkeypatch.setattr(hook, "tick", late)
    assert [name.split(":")[0] for name in _late(batch)] == ["-1.late"]
