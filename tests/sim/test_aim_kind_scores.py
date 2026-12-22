"""The aim exam scores "above" and "below" on the episodes whose target really is higher or lower."""

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam, level0env

STEPS = 10
# One target on the bot's level, one above it and two below: a batch from maps of which some have no other floor.
HEIGHTS = np.array([0.0, 100.0, -100.0, -100.0])


def _mixed_rollout() -> level0env.Rollout:
    """The bot hits the level target at each step, the higher one at each second step and never a lower one."""
    shape = (STEPS, len(HEIGHTS))
    on, zero = jnp.ones(shape, jnp.bool_), jnp.zeros(shape)
    hit = jnp.stack([on[:, 0], jnp.arange(STEPS) % 2 == 1, ~on[:, 0], ~on[:, 0]], axis=1)
    nothing: Any = dict.fromkeys(level0env.StepInfo._fields)
    info = level0env.StepInfo(
        **{**nothing, "counted": on, "in_sight": on, "hit": hit, "reached": on, "path_error": zero}
    )
    bot = jnp.zeros((*shape, 3))
    unseen: Any = dict.fromkeys(level0env.Observation._fields)
    seen = level0env.Observation(**unseen)._replace(
        position=bot, target_position=bot.at[..., 2].set(jnp.asarray(HEIGHTS)).at[..., 0].set(500.0)
    )
    actions: Any = None
    return level0env.Rollout(seen, actions, zero, info)


@pytest.mark.parametrize(("kind", "episodes", "rate"), [("static", 4, 0.375), ("above", 1, 0.5), ("below", 2, 0.0)])
def test_a_kind_is_scored_on_its_own_episodes(
    kind: str, episodes: int, rate: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    none = np.zeros(1)
    setups = level0env.Setups(none, none, none, none, none)
    monkeypatch.setattr(aimexam, "rollout", lambda *_: _mixed_rollout())
    monkeypatch.setattr(aimexam, "reset_counted", lambda *_: (None, None, setups))
    config = level0env.Level0Config(batch=len(HEIGHTS))
    scores = aimexam.kind_scores(level0env.scripted_policy, config, 0, kind)
    assert (scores["episodes"], scores["hit_rate"], scores["hit_rate_in_sight"]) == (episodes, rate, rate)
