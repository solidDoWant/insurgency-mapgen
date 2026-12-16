"""The learned level-1 policy: `AreaNet` run greedily on a level-1 observation.

`flat_input` turns the learner-wide part of `Observation` into the `flat` input of the network: every number is
scaled to about -1..1 and nothing names an area. With `Level1Config.contract` on, `network_input` adds the goal and
utility rows of the bot's order (`order_input`); every reader of the network takes `network_input`. `flat_input` is
left as it is, because the fingerprint hashes its source and a switch-off checkpoint must keep its layout.
`LearnedLevel1Policy` picks the highest-scoring row of each learner's area set and sends the learner to that row's
area, found through `Observation.area_ids`. A learner with no row (dead, or not in the region) gets no goal. The
policy trains elsewhere; this reads given weights.
"""

from __future__ import annotations

import functools
from collections.abc import Hashable, Sequence
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level1contract, level1order
from mapgen.sim.explosive_use import KINDS as EXPLOSIVE_KINDS
from mapgen.sim.fire import MAX_FLAMES
from mapgen.sim.jaxskills import MOVE_TO, NO_GOAL
from mapgen.sim.level1areanet import AreaNet, critic_width_of
from mapgen.sim.level1env import KNOB_NAMES, KNOB_RANGES, ROUTE_WIDTH, URGENCIES, Action, Observation
from mapgen.sim.level1heads import choose, orders_from_choices, urgency_values
from mapgen.sim.level1hints import HINT_PERIOD

UNITS: Final = 4096.0  # game units that scale a position or a distance to about 1
# The flame count of the learner's own state is scaled by the flame places of the stock fires.
FLAME_SCALE: Final = MAX_FLAMES
KINDS: Final = 8  # width of the one-hot of a goal kind
UNCERTAINTY_UNITS: Final = 400.0  # game units that scale a position error to about 1
FIRE_AGE_SCALE: Final = 10.0  # seconds that scale the age of a fire to about 1
HINT_COUNT_SCALE: Final = 100.0  # lives and players that scale the server's "enemies alive" hint to about 1
REINFORCE_SCALE: Final = 140.0  # the longest announced countdown, in seconds
HINT_AGE_CAP: Final = 120.0  # seconds after which an announcement ages no more in the input
COUNT_SCALE: Final = 8.0  # players that scale a team's alive count to about 1
HIT_VALUES: Final = 5  # none, front, left, right, behind
STATE_SECONDS: Final = 4.0  # seconds that scale a timer of the bot's level-0 state (the longest hold) to about 1
PRIMITIVE_KINDS: Final = 4  # none, pie corner, peek, strafe and shoot
PRIMITIVE_STATES: Final = 3  # none, under way, done
PICKUP_STATUSES: Final = 4  # none, under way, done, not found
CONFLICT_FLAGS: Final = 3  # kept, changed, dropped
GRENADE_KINDS: Final = len(EXPLOSIVE_KINDS)  # width of the one-hot of a seen grenade's kind
ORDER_AGE_CAP: Final = 120.0  # seconds after which an order ages no more in the input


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
    if obs.enemy_hint_age is not None:
        # Only with the lives switch (and the team counts) on, so the input keeps its width with it off. The pool
        # makes the hint larger than a team, so it is scaled by `HINT_COUNT_SCALE`.
        parts[-1] = own(jnp.asarray(obs.enemy_alive_count, f) / HINT_COUNT_SCALE)
        parts.append(own(jnp.minimum(jnp.asarray(obs.enemy_hint_age, f), HINT_PERIOD) / HINT_PERIOD))
        parts.append(own(jnp.asarray(obs.enemy_deaths_since_hint, f) / COUNT_SCALE))
        parts.append(own(jnp.asarray(obs.reinforce_hint, f) / REINFORCE_SCALE))
        parts.append(own(jnp.minimum(jnp.asarray(obs.reinforce_hint_age, f), HINT_AGE_CAP) / HINT_AGE_CAP))
        parts.append(own(jnp.minimum(jnp.asarray(obs.reinforce_arrived_ago, f), HINT_AGE_CAP) / HINT_AGE_CAP))
    if obs.flame_seen_known is not None:
        # Only with the fire-rows switch on, so the input keeps its width with it off.
        parts.append(own(jnp.asarray(obs.flame_seen_position, f) / UNITS))
        parts.append(own(jnp.minimum(jnp.asarray(obs.flame_seen_ago, f), FIRE_AGE_SCALE) / FIRE_AGE_SCALE))
        parts.append(own(obs.flame_seen_known))
        parts.append(own(jnp.asarray(obs.flame_heard_bearing, f) / 180.0))
        parts.append(own(jnp.asarray(obs.flame_heard_distance, f) / UNITS))
        parts.append(own(obs.flame_heard_known))
        parts.append(own(jnp.asarray(obs.own_flames, f) / FLAME_SCALE))
    if obs.own_kit is not None:
        # Only with the kit-stats switch on, so the input keeps its width with it off. The blocks are already
        # scaled to about -1 to 1.
        parts.append(own(obs.own_kit))
        parts.append(own(obs.enemy_kit))
    if obs.allowed_items is not None:
        # Only with the contract switch on, so the input keeps its width with it off. All 0 until they are filled.
        parts += [own(getattr(obs, name)) for name in level1contract.FIELDS]
    if obs.own_speed is not None:
        # Only with the level-0 state switch on, so the input keeps its width with it off.
        parts += [
            own(obs.own_speed),
            own(obs.own_crouch),
            own(obs.stance_changing),
            own(obs.weapon_lowered),
            own(jnp.minimum(jnp.asarray(obs.raise_in, f), STATE_SECONDS) / STATE_SECONDS),
            own(obs.reloading),
            own(jnp.minimum(jnp.asarray(obs.reload_left, f), STATE_SECONDS) / STATE_SECONDS),
            jax.nn.one_hot(jnp.asarray(obs.primitive_kind), PRIMITIVE_KINDS, dtype=f),
            jax.nn.one_hot(jnp.asarray(obs.primitive_state), PRIMITIVE_STATES, dtype=f),
            own(jnp.minimum(jnp.asarray(obs.hold_left, f), STATE_SECONDS) / STATE_SECONDS),
            own(obs.throwing),
            jax.nn.one_hot(jnp.asarray(obs.pickup_status), PICKUP_STATUSES, dtype=f),
            jax.nn.one_hot(jnp.asarray(obs.conflict_flag), CONFLICT_FLAGS, dtype=f),
            own(obs.conflict_rows),
            own(obs.round_in_play),
            own(obs.in_weapon_lower_zone),
        ]
    return jnp.concatenate(parts, axis=-1)


def order_input(obs: Observation) -> Any:
    """R x L x D: the goal and utility rows of the bot's order (`mapgen.sim.level1order`), scaled to about -1..1, or
    None when the observation holds none (the contract switch off). The goal kind is the one-hot over the four goals of
    the order, not the skill kinds of `flat_input`. Every column is there with or without an order, so the width is
    fixed."""
    if obs.order_kind is None:
        return None
    f = jnp.float32
    rounds, learners = obs.alive.shape

    def own(x: Any) -> Any:
        return jnp.asarray(x, f).reshape(rounds, learners, -1)

    def position(x: Any) -> Any:
        return own(jnp.asarray(x, f) / UNITS)

    def age(x: Any) -> Any:
        return own(jnp.minimum(jnp.asarray(x, f), ORDER_AGE_CAP) / ORDER_AGE_CAP)

    # One scale per field of the order layout, in its order: a field added to the layout without a scale here
    # stops the input instead of going unread.
    scale = {
        "order_kind": own,
        "order_center": position,
        "order_urgency": own,
        "order_waypoints": position,
        "watch_point": position,
        "has_watch": own,
        "order_age": age,
        "utility_kind": own,
        "utility_center": position,
        "utility_age": age,
    }
    if tuple(scale) != level1order.FIELDS:
        raise ValueError(f"order_input scales {tuple(scale)} do not match the order fields {level1order.FIELDS}")
    return jnp.concatenate([scale[name](getattr(obs, name)) for name in level1order.FIELDS], axis=-1)


def network_input(obs: Observation) -> Any:
    """R x L x D: the flat input the network reads, `flat_input` followed by `order_input` when the observation
    holds the order. With the contract switch off it is `flat_input`, byte for byte."""
    flat = flat_input(obs)
    order = order_input(obs)
    return flat if order is None else jnp.concatenate([flat, order], axis=-1)


def critic_input(obs: Observation) -> Any:
    """R x L x D: the true team state (`Observation.team_truth`) scaled to about -1..1, the same for each learner of a
    round. The value head reads it in training; no policy head does. None when the observation holds none."""
    truth = obs.team_truth
    if truth is None:
        return None
    f = jnp.float32
    rounds, learners = obs.alive.shape
    row = jnp.concatenate(
        [
            jnp.asarray(truth.alive, f),
            jnp.asarray(truth.health, f) / 100.0,
            (jnp.asarray(truth.position, f) / UNITS).reshape(rounds, -1),
        ],
        axis=-1,
    )
    return jnp.broadcast_to(row[:, None, :], (rounds, learners, row.shape[-1]))


class LearnedLevel1Policy:
    """`Observation` to `Action`: each learner moves to the area of its best-scoring row."""

    def __init__(self, params: Any, net: AreaNet | None = None) -> None:
        self.params = params
        self.net = net or AreaNet(critic_width=critic_width_of(params))

    def init(self, obs: Observation, key: Any) -> Any:
        """Fresh weights of the right shape for observations like `obs`."""
        return self.net.init(key, obs.area_features, obs.area_mask, network_input(obs))

    def __call__(self, obs: Observation) -> Action:
        action: Action = _act(self.net, self.params, obs)
        return action

    def batch_key(self) -> Hashable:
        """Policies with the same key are the same network on the same parameters, so `act_many` can decide for
        all of their observations in one call."""
        return (self.net, id(self.params))

    def act_many(self, observations: Sequence[Observation]) -> list[Action]:
        """`__call__` for each of `observations` (of games on one region), in one call over their stack. The stack
        is padded to a power of two with copies of the last observation, so the compiled call is shared by every
        count of games. Observations whose arrays differ in shape cannot be stacked and are decided one by one."""
        flat = [jax.tree.flatten(o) for o in observations]
        shapes = {(tree, tuple(np.shape(x) for x in leaves)) for leaves, tree in flat}
        if len(observations) == 1 or len(shapes) != 1:
            return [self(o) for o in observations]
        padded = list(observations) + [observations[-1]] * (_next_power_of_two(len(observations)) - len(observations))
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *padded)
        out = _act_stacked(self.net, self.params, stacked)
        return [jax.tree.map(lambda x, i=i: x[i], out) for i in range(len(observations))]


def _act_eagerly(net: AreaNet, params: Any, obs: Observation) -> Action:
    scores, _, *extra = net.apply(params, obs.area_features, obs.area_mask, network_input(obs))  # no critic input
    if net.action_heads:
        return action_with_heads(obs, jnp.argmax(scores, axis=-1), extra[0])
    urgency = jnp.asarray(URGENCIES, jnp.float32)[jnp.argmax(extra[0], axis=-1)] if extra else None
    return action_for_rows(obs, jnp.argmax(scores, axis=-1), urgency)


# One compiled step per net and observation shape, shared by every policy object, so a game loop pays the
# per-op dispatch of the network once instead of at every decision step.
_act = jax.jit(_act_eagerly, static_argnums=0)


@functools.partial(jax.jit, static_argnums=0)
def _act_stacked(net: AreaNet, params: Any, obs: Observation) -> Action:
    """`_act_eagerly` for each game of a stack of observations (the leading axis)."""
    action: Action = jax.vmap(lambda o: _act_eagerly(net, params, o))(obs)
    return action


def _next_power_of_two(n: int) -> int:
    return 1 << max(n - 1, 0).bit_length()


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


__all__ = [
    "LearnedLevel1Policy",
    "action_for_rows",
    "action_with_heads",
    "critic_input",
    "flat_input",
    "network_input",
    "order_input",
]
