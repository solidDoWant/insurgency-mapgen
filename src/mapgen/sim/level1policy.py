"""The scripted level-1 skills as a level-1 policy, with the interface of a learned one.

A level-1 policy is a function `Observation -> Action` (`mapgen.sim.level1env`): the goals of the learners now.
`ScriptedLevel1Policy` gives every learner the same standing goal, a move to one area, and the scripted skills
(`mapgen.sim.jaxskills`: the route walk, the engagement, the reaction time) play it. It adds no tactic: the goal
is the area nearest the middle of the region unless one is given. With the heads switch on, it also sends orders
that are not active (the skills keep their intents), so the play is the same with the switch on or off. With the
urgency switch on, every order carries the urgency 0.5 (level 0's scripted controllers ignore it, so the play
is unchanged).
It is the warm-start source and the benchmark opponent of a learned policy, and either can be passed to
`Level1Env.play` or `Level1Env.step` in place of the other.
"""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
import numpy as np

from mapgen.sim.jaxskills import MOVE_TO
from mapgen.sim.level1env import ROUTE_WIDTH, SCRIPTED_URGENCY, Action, Level1Env, Level1EnvError, Observation
from mapgen.sim.level1heads import orders_from_choices, scripted_choices

Level1Policy = Callable[[Observation], Action]


def middle_area(env: Level1Env) -> int:
    """The id of the area whose center is nearest the mean of the area centers (the lowest id on a tie)."""
    areas = sorted(env.sim_map.areas, key=lambda a: a.id)
    centers = np.asarray([a.center for a in areas], np.float64)
    nearest = int(np.argmin(np.linalg.norm(centers - centers.mean(axis=0), axis=1)))
    return int(areas[nearest].id)


class ScriptedLevel1Policy:
    """Every learner moves to `target` (default: `middle_area`); the scripted skills do the rest."""

    def __init__(self, env: Level1Env, target: int | None = None) -> None:
        ids = {int(a.id) for a in env.sim_map.areas}
        self.urgency = env.config.urgency
        self.heads = env.config.heads
        self.target = middle_area(env) if target is None else target
        if self.target not in ids:
            raise Level1EnvError(f"area {self.target} is not in the region")

    def __call__(self, obs: Observation) -> Action:
        rounds, learners = np.asarray(obs.alive).shape
        orders = None
        if self.heads:
            ids = np.asarray(obs.area_ids)
            row = jnp.asarray(((ids == self.target) & np.asarray(obs.area_mask)).argmax(axis=-1), jnp.int32)
            # Not active: the scripted skills keep playing, so the benchmark is the same with the heads on or off.
            orders = orders_from_choices(obs, scripted_choices(obs), row)
            orders = orders._replace(active=jnp.zeros((rounds, learners), jnp.bool_))
        return Action(
            jnp.full((rounds, learners), MOVE_TO, jnp.int32),
            jnp.full((rounds, learners), self.target, jnp.int32),
            jnp.zeros((rounds, learners, 3), jnp.float32),
            jnp.full((rounds, learners, ROUTE_WIDTH), -1, jnp.int32),
            jnp.full((rounds, learners), SCRIPTED_URGENCY, jnp.float32) if self.urgency else None,
            orders,
        )


__all__ = ["Level1Policy", "ScriptedLevel1Policy", "middle_area"]
