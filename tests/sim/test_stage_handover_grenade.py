"""The hand-over to the grenade stage, with the switches of the gate run's config and tiny sizes.

The stage is no PPO stage (`tests.sim.handover_sequence`): it keeps the level-0 network of the stage before it as it is,
trains a head of its own for the throw, and has no critic. So it loads the checkpoint of the positional stage, takes one
step, runs its exam and saves a checkpoint that it can go on from."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import curriculum_run, trainer
from mapgen.sim.grenadestage import GrenadeEnvironment
from mapgen.sim.positionalstage import PositionalEnvironment
from tests.sim.handover_sequence import gate_config
from tests.sim.level0_shared import quick_compiles
from tests.sim.test_grenadeexam import FLOOR, WALL, _config


def _same(one: Any, two: Any) -> bool:
    a, b = jax.tree.leaves(one), jax.tree.leaves(two)
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def _check_hand_over(folder: Path) -> None:
    config = gate_config().model_copy(update={"rollout_episodes": 8, "exam_episodes": 8})
    envs = curriculum_run.environments(config, folder)
    before_it, env = envs["level0-4-positional-primitives"], envs["level0-5-grenades"]
    assert isinstance(env, GrenadeEnvironment)
    assert isinstance(before_it, PositionalEnvironment)
    env.train_config = replace(_config(FLOOR, WALL), batch=config.rollout_episodes)
    given = before_it.save(before_it.start(None))
    # The network that the stage before computes with, read by that stage itself.
    carried = before_it.trainer.params_from_bytes(trainer.level0_checkpoint(given))
    state = env.start(given)
    assert _same(state.params["level0"], carried), "the load changes the network"
    stepped = env.step(state, 0)
    assert _same(stepped.params["level0"], carried), "a step of the throw moves the network"
    assert not _same(stepped.params["throw"], state.params["throw"]), "a step leaves the throw head as it was"
    exam = env.exam(stepped)
    assert set(exam) >= {"training", "holdout"}
    saved = env.save(stepped)
    assert _same(env.start(saved).params, stepped.params), "the stage cannot go on from its own checkpoint"
    # What the next level reads: the level-0 network of this stage's checkpoint.
    assert _same(before_it.trainer.params_from_bytes(trainer.level0_checkpoint(saved)), carried)


def test_the_grenade_stage_takes_over_the_network_and_saves_one_to_go_on_from(tmp_path: Path) -> None:
    with quick_compiles():
        _check_hand_over(tmp_path)


def test_a_load_that_changes_the_network_is_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    start = GrenadeEnvironment.start

    def changed(self: GrenadeEnvironment, checkpoint: bytes | None) -> Any:
        state = start(self, checkpoint)
        level0 = jax.tree.map(lambda x: x * 1.01, state.params["level0"])
        return type(state)(state.params | {"level0": level0}, state.opt_state, state.step)

    monkeypatch.setattr(GrenadeEnvironment, "start", changed)
    with quick_compiles(), pytest.raises(AssertionError, match="the load changes the network"):
        _check_hand_over(tmp_path)
