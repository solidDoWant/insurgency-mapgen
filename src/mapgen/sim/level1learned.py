"""The learned level-1 policy: `AreaNet` run greedily on a level-1 observation.

`flat_input` turns the learner-wide part of `Observation` into the `flat` input of the network: every number is
scaled to about -1..1 and nothing names an area. `LearnedLevel1Policy` picks the highest-scoring row of each
learner's area set and sends the learner to that row's area, found through `Observation.area_ids`. A learner with
no row (dead, or not in the region) gets no goal. The policy trains elsewhere; this reads given weights.
"""

from __future__ import annotations

from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim.explosive_use import KINDS as EXPLOSIVE_KINDS
from mapgen.sim.jaxskills import MOVE_TO, NO_GOAL
from mapgen.sim.level1areanet import AreaNet
from mapgen.sim.level1env import KNOB_NAMES, KNOB_RANGES, ROUTE_WIDTH, URGENCIES, Action, Observation
from mapgen.sim.level1heads import choose, orders_from_choices, urgency_values

UNITS: Final = 4096.0  # game units that scale a position or a distance to about 1
KINDS: Final = 8  # width of the one-hot of a goal kind
UNCERTAINTY_UNITS: Final = 400.0  # game units that scale a position error to about 1
FIRE_AGE_SCALE: Final = 10.0  # seconds that scale the age of a fire to about 1
COUNT_SCALE: Final = 8.0  # players that scale a team's alive count to about 1
HIT_VALUES: Final = 5  # none, front, left, right, behind
GRENADE_KINDS: Final = len(EXPLOSIVE_KINDS)  # width of the one-hot of a seen grenade's kind


def _kind(kind: Any) -> Any:
    return jax.nn.one_hot(kind, KINDS, dtype=jnp.float32)


def flat_input(obs: Observation) -> Any:
    """R x L x D: the self, teammate, enemy, health, sound, hit and objective parts of `obs`, side by side."""
    f = jnp.float32
    rounds, learners = obs.alive.shape

    def own(x: Any) -> Any:
        return jnp.asarray(x, f).reshape(rounds, learners, -1)

    def per_round(x: Any) -> Any:
        return jnp.broadcast_to(jnp.asarray(x, f).reshape(rounds, 1, 1), (rounds, learners, 1))

    low = jnp.asarray([KNOB_RANGES[n][0] for n in KNOB_NAMES], f)
    high = jnp.asarray([KNOB_RANGES[n][1] for n in KNOB_NAMES], f)
    knobs = (jnp.asarray(obs.knobs, f) - low) / jnp.maximum(high - low, 1e-6)
    settings = jnp.asarray(obs.settings, f)
    settings = jnp.sign(settings) * jnp.log1p(jnp.abs(settings))
    mate = jnp.asarray(obs.ally_mask, f)
    parts = [
        per_round(obs.time_left / 300.0),
        per_round(obs.objective_status),
        per_round(obs.capture_progress),
        own(obs.alive),
        own(jnp.asarray(obs.position, f) / UNITS),
        own(obs.sees_enemy),
        _kind(obs.goal_kind),
        own(jnp.asarray(obs.ammo, f) / 30.0),
        own(jnp.asarray(obs.magazines, f) / 10.0),
        jnp.broadcast_to(knobs[None], (rounds, learners, knobs.shape[-1])),
        jnp.broadcast_to(settings[None, None], (rounds, learners, settings.shape[-1])),
        own(jnp.asarray(obs.ally_position, f) / UNITS * mate[..., None]),
        own(obs.ally_alive),
        own(obs.ally_sees_enemy),
        own(mate),
        own(jnp.asarray(obs.enemy_position, f) / UNITS),
        own(jnp.minimum(jnp.asarray(obs.enemy_seen_ago, f), 30.0) / 30.0),
        own(obs.enemy_known),
        own(obs.enemy_in_sight),
        own(jnp.asarray(obs.health, f) / 100.0),
        own(jnp.minimum(jnp.asarray(obs.health_age, f), 30.0) / 30.0),
        own(jnp.minimum(jnp.asarray(obs.heard_ago, f), 5.0) / 5.0),
        own(jnp.asarray(obs.heard_bearing, f) / 180.0),
        own(jnp.asarray(obs.heard_distance, f) / UNITS),
        own(obs.heard_known),
        jax.nn.one_hot(jnp.asarray(obs.hit_direction) + 1, HIT_VALUES, dtype=f),
        own(jnp.minimum(jnp.asarray(obs.hit_ago, f), 30.0) / 30.0),
    ]
    if obs.enemy_uncertainty is not None:
        # Only with the position-noise switch on, so the input keeps its width with it off.
        parts.append(own(jnp.minimum(jnp.asarray(obs.enemy_uncertainty, f), UNCERTAINTY_UNITS) / UNCERTAINTY_UNITS))
    if obs.grenade_known is not None:
        # Only with the live-grenade switch on, so the input keeps its width with it off.
        known = jnp.asarray(obs.grenade_known, f)
        parts += [
            own(jnp.asarray(obs.grenade_position, f) / UNITS),
            own(jnp.minimum(jnp.asarray(obs.grenade_landed_ago, f), 10.0) / 10.0),
            own(known),
            own(jax.nn.one_hot(jnp.asarray(obs.grenade_kind), GRENADE_KINDS, dtype=f)),
            own(jnp.minimum(jnp.asarray(obs.grenade_heard_ago, f), 5.0) / 5.0),
            own(jnp.asarray(obs.grenade_heard_bearing, f) / 180.0),
            own(jnp.asarray(obs.grenade_heard_distance, f) / UNITS),
            own(obs.grenade_heard_known),
            own(obs.ally_saw_grenade),
        ]
    if obs.own_alive_count is not None:
        # Only with the team-count switch on, so the input keeps its width with it off.
        parts.append(own(jnp.asarray(obs.own_alive_count, f) / COUNT_SCALE))
        parts.append(own(jnp.asarray(obs.enemy_alive_count, f) / COUNT_SCALE))
    if obs.flame_seen_known is not None:
        # Only with the fire-rows switch on, so the input keeps its width with it off.
        parts.append(own(jnp.asarray(obs.flame_seen_position, f) / UNITS))
        parts.append(own(jnp.minimum(jnp.asarray(obs.flame_seen_ago, f), FIRE_AGE_SCALE) / FIRE_AGE_SCALE))
        parts.append(own(obs.flame_seen_known))
        parts.append(own(jnp.asarray(obs.flame_heard_bearing, f) / 180.0))
        parts.append(own(jnp.asarray(obs.flame_heard_distance, f) / UNITS))
        parts.append(own(obs.flame_heard_known))
    if obs.own_kit is not None:
        # Only with the kit-stats switch on, so the input keeps its width with it off. The blocks are already
        # scaled to about -1 to 1.
        parts.append(own(obs.own_kit))
        parts.append(own(obs.enemy_kit))
    return jnp.concatenate(parts, axis=-1)


class LearnedLevel1Policy:
    """`Observation` to `Action`: each learner moves to the area of its best-scoring row."""

    def __init__(self, params: Any, net: AreaNet | None = None) -> None:
        self.params = params
        self.net = net or AreaNet()

    def init(self, obs: Observation, key: Any) -> Any:
        """Fresh weights of the right shape for observations like `obs`."""
        return self.net.init(key, obs.area_features, obs.area_mask, flat_input(obs))

    def __call__(self, obs: Observation) -> Action:
        action: Action = _act(self.net, self.params, obs)
        return action


def _act_eagerly(net: AreaNet, params: Any, obs: Observation) -> Action:
    scores, _, *extra = net.apply(params, obs.area_features, obs.area_mask, flat_input(obs))
    if net.action_heads:
        return action_with_heads(obs, jnp.argmax(scores, axis=-1), extra[0])
    urgency = jnp.asarray(URGENCIES, jnp.float32)[jnp.argmax(extra[0], axis=-1)] if extra else None
    return action_for_rows(obs, jnp.argmax(scores, axis=-1), urgency)


# One compiled step per net and observation shape, shared by every policy object, so a game loop pays the
# per-op dispatch of the network once instead of at every decision step.
_act = jax.jit(_act_eagerly, static_argnums=0)


def action_with_heads(obs: Observation, row: Any, logits: dict[str, Any], key: Any = None) -> Action:
    """The order of the move head's `row` with the other heads' best (or, with `key`, sampled) choices."""
    choices = choose(obs, logits, key)
    action = action_for_rows(obs, row, urgency_values(choices.urgency) if "urgency" in logits else None)
    return action._replace(orders=orders_from_choices(obs, choices, row))


def action_for_rows(obs: Observation, row: Any, urgency: Any = None) -> Action:
    """The order that sends each learner to the area of its chosen `row` (R x L): a learner with no real row there,
    or a dead one, gets no goal."""
    area = jnp.take_along_axis(jnp.asarray(obs.area_ids), row[..., None], axis=-1)[..., 0]
    chosen = jnp.asarray(obs.alive) & jnp.take_along_axis(jnp.asarray(obs.area_mask), row[..., None], axis=-1)[..., 0]
    shape = area.shape
    return Action(
        jnp.where(chosen, MOVE_TO, NO_GOAL).astype(jnp.int32),
        jnp.where(chosen, area, -1).astype(jnp.int32),
        jnp.zeros((*shape, 3), jnp.float32),
        jnp.full((*shape, ROUTE_WIDTH), -1, jnp.int32),
        urgency,
    )


__all__ = ["LearnedLevel1Policy", "action_for_rows", "action_with_heads", "flat_input"]
