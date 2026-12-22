"""The shipped level-0 configuration trains with the launcher mix and the bot's own armour together: one real training
step of each stage that plays launchers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import curriculum_run
from mapgen.sim.curriculum import LEVEL0_AIM, LEVEL0_MOVE_AND_SHOOT
from tests.sim.handover_sequence import gate_config
from tests.sim.level0_shared import quick_compiles


@pytest.mark.parametrize("stage", [LEVEL0_AIM.name, LEVEL0_MOVE_AND_SHOOT.name])
def test_the_shipped_configuration_trains_a_step_with_launchers_and_own_armour(stage: str, tmp_path: Path) -> None:
    # `trainer/config.yaml` itself, with small sizes: every switch is the file's.
    config = gate_config()
    assert config.launcher_mix
    assert config.launcher_share > 0.0
    assert config.own_armour
    env: Any = curriculum_run.environments(config, tmp_path)[stage]
    with quick_compiles():
        drawn, obs = env.draw_episodes(jax.random.key(3), env.episode_config())
        # The batch holds guns and each launcher of the mix, and bots of more than one armour class.
        assert set(np.asarray(drawn.launcher_kind).tolist()) == set(range(1 + len(config.launcher_mix)))
        assert len(set(np.asarray(drawn.own_armour_class).tolist())) > 1
        # The network reads both.
        assert obs.launcher_out is not None
        assert obs.own_armour is not None
        before = env.start(None)
        after = env.step(before, 0)
    assert after.step == before.step + 1
    pairs = list(zip(jax.tree.leaves(before.params), jax.tree.leaves(after.params), strict=True))
    assert any(not np.array_equal(old, new) for old, new in pairs)
    assert all(np.isfinite(np.asarray(new)).all() for _, new in pairs)
    assert not [name for name, value in env.logged.items() if not np.isfinite(np.asarray(value)).all()]
