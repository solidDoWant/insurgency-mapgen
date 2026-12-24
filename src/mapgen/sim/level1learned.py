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

from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim import level1contract, level1guns, level1items, level1order
from mapgen.sim.enemyevents import SHOT_COUNT_CAP
from mapgen.sim.fire import MAX_FLAMES
from mapgen.sim.jaxskills import MOVE_TO, NO_GOAL
from mapgen.sim.level1areanet import AreaNet, critic_width_of, reads_guns
from mapgen.sim.level1env import KNOB_NAMES, KNOB_RANGES, ROUTE_WIDTH, URGENCIES, Action, Observation
from mapgen.sim.level1heads import ORDERED_PRIMITIVES, choose, orders_from_choices, urgency_values
from mapgen.sim.level1hints import HINT_PERIOD
from mapgen.sim.movement import RUN_SPEED

UNITS: Final = 4096.0  # game units that scale a position or a distance to about 1
# The flame count of the learner's own state is scaled by the flame places of the stock fires.
FLAME_SCALE: Final = MAX_FLAMES
KINDS: Final = 8  # width of the one-hot of a goal kind
UNCERTAINTY_UNITS: Final = 400.0  # game units that scale a position error to about 1
FIRE_AGE_SCALE: Final = 10.0  # seconds that scale the age of a fire to about 1
CUT_SCALE: Final = 30.0  # seconds: about the length of a training round
CUT_HORIZON: Final = 10.0  # seconds: how far the discount of the training looks ahead
HINT_COUNT_SCALE: Final = 100.0  # lives and players that scale the server's "enemies alive" hint to about 1
REINFORCE_SCALE: Final = 140.0  # the longest announced countdown, in seconds
HINT_AGE_CAP: Final = 120.0  # seconds after which an announcement ages no more in the input
COUNT_SCALE: Final = 8.0  # players that scale a team's alive count to about 1
HIT_SECONDS: Final = 1.0  # seconds that scale the age of a hit mark to about 1
SPARE_LOAD_SCALE: Final = 10.0  # full loads of spares that scale to 1
STATE_SECONDS: Final = 4.0  # seconds that scale a timer of the bot's level-0 state (the longest hold) to about 1
PRIMITIVE_KINDS: Final = 1 + len(ORDERED_PRIMITIVES)  # none, pie corner, peek
PRIMITIVE_STATES: Final = 3  # none, under way, done
PICKUP_STATUSES: Final = 4  # none, under way, done, not found
CONFLICT_FLAGS: Final = 3  # kept, changed, dropped
ORDER_AGE_CAP: Final = 120.0  # seconds after which an order ages no more in the input
REPORT_AGE_CAP: Final = 120.0  # seconds after which a teammate's kit report ages no more in the input
ITEM_AGE_CAP: Final = 120.0  # seconds after which the last sight of an item ages no more in the input
RESUPPLY_SCALE: Final = 120.0  # seconds that scale the time to the next resupply to about 1
BUDGET_SCALE: Final = 20.0  # supply points that scale the budget left to about 1
CARRIED_SCALE: Final = 4.0  # explosives of one kind that scale a carried or dropped count to about 1


def _kind(kind: Any) -> Any:
    return jax.nn.one_hot(kind, KINDS, dtype=jnp.float32)


# The fields of an observation with one row per teammate, on their third axis.
MATE_ROWS: Final = (
    "ally_position",
    "ally_in_sight",
    "ally_place_known",
    "ally_place_ago",
    "ally_place_error",
    "ally_alive",
    "ally_sees_enemy",
    "ally_mask",
    "ally_saw_grenade",
    "ally_velocity",
    "ally_known",
    "ally_report_age",
    "ally_next_waypoint",
)
# Those with one row per enemy, the newest sighting first.
ENEMY_ROWS: Final = (
    "enemy_position",
    "enemy_seen_ago",
    "enemy_known",
    "enemy_in_sight",
    "enemy_uncertainty",
    "enemy_event_ago",
    "enemy_event_known",
    "enemy_shot_count",
    "enemy_gun",
    "enemy_armour",
)


def _over_rows(rows: Any, value: Any) -> Any:
    """`rows` (R x L x K) with as many axes as `value` has."""
    return rows.reshape(*rows.shape, *(1,) * (value.ndim - 3))


def with_player_slots(obs: Observation) -> Observation:
    """`obs` with K rows of teammates and K of enemies, K the width of `Observation.player_slots` (none: as it is).

    The enemies are the K seen last. The teammates are the K nearest by the place the bot knows of them: first the
    living ones, those with a known place before the others, and never the bot itself. Rows that no player fills are
    all 0, as the row of a player nothing is known of."""
    if obs.player_slots is None:
        return obs
    slots = obs.player_slots.shape[-1]

    def widened(value: Any) -> Any:
        missing = max(slots - value.shape[2], 0)
        return jnp.pad(value, [(0, 0), (0, 0), (0, missing)] + [(0, 0)] * (value.ndim - 3))

    distance = jnp.linalg.norm(jnp.asarray(obs.ally_position, jnp.float32), axis=-1)
    order = jnp.lexsort((distance, ~jnp.asarray(obs.ally_place_known), ~jnp.asarray(obs.ally_alive), ~obs.ally_mask))
    order = order[..., :slots]
    real = jnp.take_along_axis(jnp.asarray(obs.ally_mask), order, axis=2)

    def mates(value: Any) -> Any:
        picked = jnp.take_along_axis(value, _over_rows(order, value), axis=2)
        return widened(jnp.where(_over_rows(real, value), picked, jnp.zeros_like(picked)))

    changed = {n: mates(jnp.asarray(getattr(obs, n))) for n in MATE_ROWS if getattr(obs, n) is not None}
    for name in ENEMY_ROWS:
        if getattr(obs, name) is not None:
            changed[name] = widened(jnp.asarray(getattr(obs, name))[:, :, :slots])
    return obs._replace(**changed)


def flat_input(obs: Observation) -> Any:  # noqa: PLR0912, PLR0915
    """R x L x D: the self, teammate, enemy, health, sound, hit and objective parts of `obs`, side by side."""
    obs = with_player_slots(obs)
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
    mate = jnp.asarray(obs.ally_mask, f)
    parts = [
        per_round(obs.time_left / 300.0),
        per_round(obs.objective_status),
        per_round(obs.capture_progress),
        own(obs.alive),
        own(obs.own_protected),
        own(jnp.asarray(obs.position, f) / UNITS),
        own(obs.sees_enemy),
        _kind(obs.goal_kind),
        own(jnp.asarray(obs.ammo, f) / 30.0),
        own(jnp.asarray(obs.magazines, f) / SPARE_LOAD_SCALE),
        jnp.broadcast_to(knobs[None], (rounds, learners, knobs.shape[-1])),
        jnp.broadcast_to(settings[None, None], (rounds, learners, settings.shape[-1])),
        own(jnp.asarray(obs.ally_position, f) / UNITS * mate[..., None]),
        own(obs.ally_in_sight),
        own(obs.ally_place_known),
        own(jnp.minimum(jnp.asarray(obs.ally_place_ago, f), 30.0) / 30.0),
        own(jnp.asarray(obs.ally_place_error, f) / UNCERTAINTY_UNITS),
        own(obs.ally_alive),
        own(obs.ally_sees_enemy),
        own(mate),
        own(jnp.asarray(obs.enemy_position, f) / UNITS),
        own(jnp.minimum(jnp.asarray(obs.enemy_seen_ago, f), 30.0) / 30.0),
        own(obs.enemy_known),
        own(obs.enemy_in_sight),
        # What the bot noticed of each enemy (`enemyevents`): its hits on it, its shots, a reload, its death.
        own(jnp.minimum(jnp.asarray(obs.enemy_event_ago, f), 30.0) / 30.0),
        own(obs.enemy_event_known),
        own(jnp.asarray(obs.enemy_shot_count, f) / SHOT_COUNT_CAP),
        own(jnp.asarray(obs.health, f) / 100.0),
        own(jnp.minimum(jnp.asarray(obs.health_age, f), 30.0) / 30.0),
        own(jnp.minimum(jnp.asarray(obs.heard_ago, f), 5.0) / 5.0),
        own(jnp.asarray(obs.heard_bearing, f) / 180.0),
        own(jnp.asarray(obs.heard_distance, f) / UNITS),
        own(obs.heard_known),
        own(jnp.minimum(jnp.asarray(obs.seen_fire_ago, f), 5.0) / 5.0),
        own(jnp.asarray(obs.seen_fire_position, f) / UNITS),
        own(obs.seen_fire_kind),
        own(obs.seen_fire_known),
        own(obs.hit_direction),
        own(jnp.asarray(obs.hit_ago, f) / HIT_SECONDS),
    ]
    if obs.own_suppression is not None:
        # Only where a hook plays suppression, so the input keeps its width without it.
        parts.append(own(jnp.asarray(obs.own_suppression, f) / 100.0))
    if obs.explosives_held is not None:
        # Only with the heads on, so the input keeps its width with them off.
        parts.append(own(jnp.asarray(obs.explosives_held, f) / CARRIED_SCALE))
    if obs.cache_position is not None:
        # Only with the heads on, so the input keeps its width with them off: the place and the distance of the cache.
        stands = jnp.asarray(obs.cache_stands, f)[:, None]
        away = jnp.asarray(obs.cache_position, f) / UNITS * stands[..., None]
        parts += [per_round(obs.cache_stands), own(away), own(jnp.linalg.norm(away, axis=-1)), own(obs.cache_reach)]
    if obs.enemy_uncertainty is not None:
        # Only with the position-noise switch on, so the input keeps its width with it off.
        parts.append(own(jnp.minimum(jnp.asarray(obs.enemy_uncertainty, f), UNCERTAINTY_UNITS) / UNCERTAINTY_UNITS))
    if obs.grenade_known is not None:
        # Only with the live-grenade switch on, so the input keeps its width with it off.
        known = jnp.asarray(obs.grenade_known, f)
        parts += [
            own(jnp.asarray(obs.grenade_position, f) / UNITS),
            own(jnp.minimum(jnp.asarray(obs.grenade_first_ago, f), 60.0) / 60.0),
            # The first seconds apart: they are the ones a fuse runs in.
            own(jnp.minimum(jnp.asarray(obs.grenade_first_ago, f), 5.0) / 5.0),
            own(jnp.minimum(jnp.asarray(obs.grenade_seen_ago, f), 10.0) / 10.0),
            own(obs.grenade_in_view),
            own(known),
            # Its values, not its name: two things that differ read differently.
            own(obs.grenade_values),
            own(jnp.minimum(jnp.asarray(obs.grenade_heard_ago, f), 5.0) / 5.0),
            own(jnp.asarray(obs.grenade_heard_bearing, f) / 180.0),
            own(jnp.asarray(obs.grenade_heard_distance, f) / UNITS),
            own(obs.grenade_heard_known),
            own(obs.ally_saw_grenade),
            own(obs.own_deaf),
        ]
    if obs.step_heard_known is not None:
        # Only with the footsteps switch on, so the input keeps its width with it off.
        parts += [
            own(jnp.minimum(jnp.asarray(obs.step_heard_ago, f), 5.0) / 5.0),
            own(jnp.asarray(obs.step_heard_bearing, f) / 180.0),
            own(jnp.asarray(obs.step_heard_distance, f) / UNITS),
            own(obs.step_heard_known),
            own(obs.step_heard_sound),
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
        parts.append(own(obs.own_air_used))
        parts.append(own(obs.own_restricted))
    if obs.enemy_gun is not None:
        # Only with the kit-stats switch on, so the input keeps its width with it off. The stats are already scaled to
        # about -1 to 1. The rows of the bot's own guns come at the end of the input (`network_input`).
        parts.append(own(obs.enemy_gun))
    if obs.own_armour is not None:
        # Only with the armour switch on, so the input keeps its width with it off.
        parts.append(own(obs.own_armour))
        parts.append(own(obs.enemy_armour))
    if obs.allowed_items is not None:
        # Only with the contract switch on, so the input keeps its width with it off. One scale for each field of the
        # two layouts, in their order: a field added to a layout without a scale here stops the input.
        def distance(x: Any) -> Any:
            return own(jnp.asarray(x, f) / UNITS)

        def capped(cap: float) -> Any:
            return lambda x: own(jnp.minimum(jnp.asarray(x, f), cap) / cap)

        scale = {
            "ally_velocity": lambda x: own(jnp.asarray(x, f) / RUN_SPEED),
            "ally_known": own,
            "ally_report_age": capped(REPORT_AGE_CAP),
            "ally_next_waypoint": distance,
            "resupply_in": capped(RESUPPLY_SCALE),
            "supply_budget": lambda x: own(jnp.asarray(x, f) / BUDGET_SCALE),
            "kit_change_pending": own,
            "allowed_items": own,
            "item_known": own,
            "item_position": lambda x: distance(jnp.asarray(x, f) * level1items.POSITION_SCALE),
            "item_seen_ago": capped(ITEM_AGE_CAP),
            "item_in_sight": own,
            "item_kind": own,
            "item_class": own,
            "item_fill": own,
            "item_grenade_kind": own,
            "item_count": lambda x: own(jnp.asarray(x, f) / CARRIED_SCALE),
            "item_not_found": own,
        }
        fields = (*level1contract.FIELDS, *level1items.FIELDS)
        if tuple(scale) != fields:
            raise ValueError(f"flat_input scales {tuple(scale)} do not match the contract fields {fields}")
        parts += [scale[name](getattr(obs, name)) for name in fields]
    if obs.gun_modes is not None:
        parts += [own(obs.gun_modes), own(obs.has_bipod), own(obs.own_bipod_down), own(obs.own_lights)]
        parts += [own(obs.has_sights), own(obs.own_sights), own(obs.own_fire_mode)]
    if obs.own_charge is not None:
        # Only with charges on. The reaches are masks of the throw head and no input.
        parts += [own(obs.own_charge), own(jnp.asarray(obs.own_charge_position, f) / UNITS)]
        parts += [own(obs.own_plant), own(jnp.asarray(obs.own_plant_position, f) / UNITS)]
    if obs.own_speed is not None:
        # Only with the level-0 state switch on, so the input keeps its width with it off.
        parts += [
            own(obs.own_speed),
            own(obs.own_crouch),
            own(obs.own_prone),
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
    holds the order, then the rows of the bot's guns (`mapgen.sim.level1guns.tail`) when it holds them: a network with
    `AreaNet.guns` cuts them off again and reads each row with the same weights."""
    parts = [flat_input(obs), order_input(obs)]
    if obs.gun_rows is not None:
        parts.append(level1guns.tail(obs.gun_rows, obs.gun_mask))
    parts = [p for p in parts if p is not None]
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=-1)


def critic_input(obs: Observation) -> Any:
    """R x L x D: the true team state (`Observation.team_truth`, when it is there) scaled to about -1..1, and the end of
    the training round: the seconds left, and last how much a reward paid at the end counts now. The same for each
    learner of a round. The value head reads it in training; no policy head does. None when the observation does not
    say when the round ends."""
    if obs.round_left is None:
        return None
    f = jnp.float32
    rounds, learners = obs.alive.shape
    left = jnp.asarray(obs.round_left, f)[:, None]
    parts = [left / CUT_SCALE, jnp.exp(-left / CUT_HORIZON)]
    if (truth := obs.team_truth) is not None:
        parts = [
            jnp.asarray(truth.alive, f),
            jnp.asarray(truth.health, f) / 100.0,
            (jnp.asarray(truth.position, f) / UNITS).reshape(rounds, -1),
            *parts,
        ]
    row = jnp.concatenate(parts, axis=-1)
    return jnp.broadcast_to(row[:, None, :], (rounds, learners, row.shape[-1]))


class LearnedLevel1Policy:
    """`Observation` to `Action`: each learner moves to the area of its best-scoring row."""

    def __init__(self, params: Any, net: AreaNet | None = None) -> None:
        self.params = params
        self.net = net or AreaNet(critic_width=critic_width_of(params), guns=reads_guns(params))

    def init(self, obs: Observation, key: Any) -> Any:
        """Fresh weights of the right shape for observations like `obs`."""
        return self.net.init(key, obs.area_features, obs.area_mask, network_input(obs))

    def __call__(self, obs: Observation) -> Action:
        action: Action = _act(self.net, self.params, obs)
        return action

    def compiled(self, bots: int) -> tuple[_Greedy, Any, Any]:
        """The policy inside a play in one call (`mapgen.sim.level1loop`)."""
        return _Greedy(self.net), self.params, ()


@dataclass(frozen=True)
class _Greedy:
    net: AreaNet

    def __call__(self, inputs: Any, state: Any, obs: Observation, call: Any) -> tuple[Action, Any, Any]:
        # The network's input is not fused with what made the observation, so it is the same in every program.
        return _act_eagerly(self.net, inputs, jax.lax.optimization_barrier(obs)), state, ()


def _act_eagerly(net: AreaNet, params: Any, obs: Observation) -> Action:
    scores, _, *extra = net.apply(params, obs.area_features, obs.area_mask, network_input(obs))  # no critic input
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


__all__ = [
    "LearnedLevel1Policy",
    "action_for_rows",
    "action_with_heads",
    "critic_input",
    "flat_input",
    "network_input",
    "order_input",
    "with_player_slots",
]
