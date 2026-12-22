"""Level 1 reaches the launcher through its throw head: the shot flies from the bot and costs its round."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mapgen.sim.explosive_use import KINDS, ExplosiveFeatures
from mapgen.sim.level1env import DEFAULT_KIT, Level1Env
from mapgen.sim.level1heads import head_masks
from tests.sim.test_level1env import _config, _region_map, _tables
from tests.sim.test_level1policy import _two_away
from tests.sim.test_level1utility import _blast_tick, _thrower

pytestmark = pytest.mark.xdist_group("level1trainer")

LAUNCHER = KINDS.index("launcher")


def _env(launcher: bool, orders: bool = True) -> Level1Env:
    kit = (*DEFAULT_KIT, ("launcher", 1)) if launcher else DEFAULT_KIT
    config = _config(0, contract=True, heads=True, area_rows=6, kit=kit, launcher_orders=orders)
    features = replace(config.stage.features, explosives=ExplosiveFeatures(frag=True, smoke=True, launcher=launcher))
    stage = replace(config.stage, features=features)
    env = Level1Env(_region_map(), replace(config, stage=stage, episode_seconds=6.0), 3, explosive_tables=_tables())
    env.play(None, seconds=0.5)
    return env


def test_a_launcher_choice_of_the_throw_head_fires_the_round_and_it_goes_off() -> None:
    env = _env(launcher=True)
    obs = env.observation()
    assert (np.asarray(obs.explosives_held)[..., LAUNCHER] == 1).all()
    assert np.asarray(head_masks(obs)["throw"])[..., 1:].any()
    start = int(np.asarray(obs.area)[0, 0])
    target = _two_away(env, start)
    env.play(_thrower(env, LAUNCHER, target), seconds=5.0)
    assert (np.asarray(env.observation().explosives_held)[..., LAUNCHER] == 0).all()
    assert _blast_tick(env) > 0


def test_the_throw_head_offers_no_launcher_shot_with_the_launcher_switch_off() -> None:
    env = _env(launcher=False)
    obs = env.observation()
    assert (np.asarray(obs.explosives_held)[..., LAUNCHER] == 0).all()
    mask = np.asarray(head_masks(obs)["throw"])[..., 1:]
    per_kind = mask.reshape(*mask.shape[:-1], 4, -1)
    assert not per_kind[..., 3, :].any()


def test_a_bot_that_may_not_order_the_shot_still_knows_that_it_holds_a_launcher() -> None:
    obs = _env(launcher=True, orders=False).observation()
    assert (np.asarray(obs.explosives_held)[..., LAUNCHER] == 1).all()
    mask = np.asarray(head_masks(obs)["throw"])[..., 1:]
    assert not mask.reshape(*mask.shape[:-1], 4, -1)[..., 3, :].any()
