"""The aim stage of a level-0 curriculum run with a launcher mix: it draws and plays launcher episodes."""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np

from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.curriculum import LEVEL0_AIM
from mapgen.sim.curriculum_run import environments
from mapgen.sim.trainer import TrainConfig

ROWS = ("weapon_m203_he+underbarrel_m203_he", "weapon_rpg7")


def test_the_aim_stage_of_a_curriculum_run_trains_on_launcher_episodes(tmp_path: Path) -> None:
    config = TrainConfig(
        curriculum="level0",
        fixed_weapon=True,
        hidden=16,
        rollout_episodes=16,
        episode_seconds=1.0,
        launcher_mix=ROWS,
        launcher_share=0.5,
    )
    # The stage environment the curriculum run builds from the config, as a gate run builds it.
    stage = environments(config, tmp_path / "run")[LEVEL0_AIM.name]
    assert isinstance(stage, AimEnvironment)
    state = stage.start(None)
    for step in range(2):
        state = stage.step(state, step)
    layout = stage.fingerprint(state)["layout"]
    assert layout["observation"]["launcher"] is True
    assert layout["action_heads"]["switch"] > 0
    # The episodes it trains on: rifle and launcher episodes, with both launcher rows drawn.
    drawn, obs = stage.draw_episodes(jax.random.key(3), stage.episode_config())
    kind = np.asarray(drawn.launcher_kind)
    assert (kind == 0).any()
    assert set(kind[kind > 0].tolist()) == {1, 2}
    assert np.asarray(obs.launcher_out)[kind > 0].all()
    assert not np.asarray(obs.launcher_out)[kind == 0].any()
