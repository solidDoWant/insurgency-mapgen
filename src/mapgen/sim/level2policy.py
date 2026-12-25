"""The learned team commander: a small attention network that gives the attackers' orders, and its training maths.

The network reads one token per attacker (alive, sees an enemy, position, skill) and one context vector (the
clock, the objective, the commander knobs and the server settings), and one token per known enemy: where a bot
reported it, how far that is from the reporter and how long ago. One attention layer over the live attackers and the
known enemies lets each attacker's token see the team and the enemy.
Each token then has one categorical head for every part of an order
(`mapgen.sim.level2env.Orders`): group, goal area, route, goal kind, urgency, start delay, sync, watch, utility and
utility area.
The goal area is one of the choices of `jaxscripted.Choices`: the areas of the active objective, the hold positions
around it, the place for a new kit, the place away from a charge at the cache, and the area the bot stands in (a list
of places, not plans). The head is a pointer: each choice is scored from its own features, the same for every kind,
so it works on any map. The utility area and the watched area are slots in the objective's own areas; the utility area
can also be the one nearest the cache of the objective (`cacheattack.cache_aim`). A choice or slot that has no area,
and a route the stage lacks, are masked. The value head gives one value per attacker. Nothing in the vocabulary names a
tactic.

The level contract's heads are the goal kind (none, move, take, hold, leave), the urgency (0, 0.5 or 1) and the
watch (none, one of the groups, or one of the area slots). The watch has no default: "none" is a class like the
others.

`encode_orders` writes orders in this vocabulary (the tests and the contract orders read it);
`decode_orders` turns sampled heads back into `Orders`. The loss functions are plain JAX: the clipped PPO
objective, with generalised advantage estimation over decisions.
"""

from __future__ import annotations

from typing import Any, Final, NamedTuple, cast

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.jaxscripted import CHOICE_FEATURES, CHOICE_SCALE, PLACES, AttackTables, choice_features
from mapgen.sim.joined import rows_of
from mapgen.sim.kitreport import KIT_REPORT_WIDTH, REPORTED_KINDS
from mapgen.sim.level2env import (
    KNOB_NAMES,
    KNOB_RANGES,
    SETTING_NAMES,
    UTILITY_NONE,
    CommanderObs,
    Orders,
)
from mapgen.sim.ordercontract import GOAL_KINDS, GOAL_NONE, URGENCIES
from mapgen.sim.rl_norm import PopArtState, popart_denormalize, symlog, twohot_decode, twohot_encode
from mapgen.sim.rl_ppo import cast_bf16
from mapgen.sim.rl_rnn import GRUCellBlock, init_gru_carry
from mapgen.sim.sightings import KNOWN_ENEMY_MAX_AGE, KNOWN_ENEMY_SLOTS
from mapgen.sim.soundreport import SOUND_KINDS, SOUND_SLOTS
from mapgen.sim.weapon_stats import KIT_WIDTH

GROUPS: Final = 4
SLOTS: Final = 8  # utility and watch areas: the objective's own areas, so 0 is "none" and 1..SLOTS are the areas
# The class of the utility-area head after the slots: where a throw lands nearest the cache (`cacheattack.cache_aim`).
CACHE_AIM_SLOT: Final = SLOTS + 1
ROUTES: Final = 8
DELAY_STEP: Final = 1.0  # seconds per start-delay class
DELAYS: Final = 8
# The classes of the area head: 0 is "none", 1..PLACES the places of the stage (`Choices.places`), then the three that
# are no fixed place of the stage: a new kit, away from the charge, and the area the bot reported itself in.
RESUPPLY_SLOT: Final = PLACES + 1
SHELTER_SLOT: Final = PLACES + 2
HERE_SLOT: Final = PLACES + 3
AREA_CHOICES: Final = PLACES + 4
# None, or a kind the commander can order. An order of a kind that the stage has off or the bot does not carry is
# masked off when it is given (`Level2Env.set_orders`).
UTILITIES: Final = 1 + len(REPORTED_KINDS)
SYNCS: Final = GROUPS + 1
# The heads in their column order, with the size of each: the one source of the action layout. Encode, decode, the
# network and the metrics all take a head's column by its name from these.
# The watch head: 0 is none, 1..GROUPS a group, then one class per area slot.
WATCHES: Final = 1 + GROUPS + SLOTS
# The heads in their column order, with the size of each: the one source of the action layout. Encode, decode, the
# network and the metrics all take a head's column by its name from these.
HEADS: Final = (
    ("group", GROUPS),
    ("area", AREA_CHOICES),
    ("route", ROUTES + 1),
    ("goal_kind", GOAL_KINDS),
    ("urgency", len(URGENCIES)),
    ("delay", DELAYS),
    ("sync", SYNCS),
    ("watch", WATCHES),
    ("utility", UTILITIES),
    ("utility_area", SLOTS + 2),
)
HEAD_NAMES: Final = tuple(name for name, _ in HEADS)
HEAD_SIZES: Final = tuple(size for _, size in HEADS)


def head_columns() -> dict[str, int]:
    """The column of each head in the actions, by name."""
    return {name: k for k, name in enumerate(HEAD_NAMES)}


TOKEN: Final = 11
# The widths of the one-hot status inputs (`ordercontract.GOAL_STATUS_*` and `UTILITY_STATUS_*`).
GOAL_STATUSES: Final = 4
UTILITY_STATUSES: Final = 4
# The columns of a known-enemy token: whether the slot holds one, its place (3), its place from the reporting bot's last
# reported place (3), and its age.
ENEMY_TOKEN: Final = 8
# The columns of a sound token: whether the slot holds one, the place of its area (3), and its amount of each kind.
SOUND_TOKEN: Final = 4 + len(SOUND_KINDS)
# The amount of a sound that one unit of its input stands for: a burst that several bots hear.
SOUND_SCALE: Final = 10.0


def token_width(*, kit_stats: bool) -> int:
    """The width of a token: the base fields, the kit block with `kit_stats`, the two one-hot statuses, the kit
    report and the kinds the bot threw since."""
    return (
        TOKEN
        + (KIT_WIDTH if kit_stats else 0)
        + GOAL_STATUSES
        + UTILITY_STATUSES
        + KIT_REPORT_WIDTH
        + len(REPORTED_KINDS)
    )


CONTEXT: Final = 12 + len(KNOB_NAMES) + len(SETTING_NAMES)
# The units that one unit of a place input stands for.
PLACE_SCALE: Final = 4096.0
# The health of a weapon cache that one unit of its input stands for.
CACHE_HEALTH_SCALE: Final = 1000.0
_NEG: Final = -1e9


class Masks(NamedTuple):
    """Which classes exist, and the features of the choices of the area head: the utility and watch slots
    (R x SLOTS + 1), the routes (R x ROUTES + 1), the choices of the stage (R x PLACES + 2: the places, the new kit,
    away from the charge) with their features (... x CHOICE_FEATURES), and for each bot whether it knows the area it
    stands in (R x P) with that choice's features. `cache_aim` (R): whether the objective has a place to throw at its
    cache."""

    area: Any
    route: Any
    place: Any
    place_features: Any
    here: Any
    here_features: Any
    cache_aim: Any

    def area_head(self) -> Any:
        """The classes of the area head: R x P x AREA_CHOICES."""
        rounds, players = self.here.shape
        fixed = jnp.concatenate([jnp.ones((rounds, 1), bool), self.place], axis=1)
        fixed = jnp.broadcast_to(fixed[:, None, :], (rounds, players, fixed.shape[1]))
        return jnp.concatenate([fixed, self.here[..., None]], axis=-1)


class Inputs(NamedTuple):
    """The network inputs of an observation: the bots' tokens (R x P x `token_width`), the context (R x CONTEXT), the
    known enemies (R x `KNOWN_ENEMY_SLOTS` x `ENEMY_TOKEN`) and the loudest areas (R x `SOUND_SLOTS` x
    `SOUND_TOKEN`)."""

    tokens: Any
    context: Any
    enemies: Any
    sounds: Any


class Net(nn.Module):
    """The commander network. A slot of the enemies or the sounds that
    holds nothing (its first column is 0) is masked off."""

    width: int = 64
    heads: int = 4
    # Compact GRU hidden size after the attention block (0: feedforward only).
    gru_hidden: int = 0
    # Compress continuous observations with `rl_norm.symlog` before encoding.
    symlog_obs: bool = False
    # Number of two-hot symlog bins for the value head (0: scalar value prediction).
    value_bins: int = 0
    twohot_low: float = -20.0
    twohot_high: float = 20.0

    def init_carry(self, rounds: int, players: int, dtype: Any = jnp.float32) -> jax.Array:
        """Allocate a zero-initialized per-bot GRU hidden state of shape `(rounds, players, gru_hidden)`."""
        size = max(self.gru_hidden, 0)
        return init_gru_carry(rounds * players, size, dtype=dtype).reshape((rounds, players, size))

    @nn.compact
    def __call__(
        self,
        inputs: Inputs,
        alive: Any,
        masks: Masks,
        carry: Any = None,
        prev_done: Any = None,
        *,
        return_carry: bool = False,
    ) -> tuple[Any, ...]:
        tokens, context, enemies, sounds = inputs
        if self.symlog_obs:
            tokens = symlog(tokens).astype(tokens.dtype)
            context = symlog(context).astype(context.dtype)
            enemies = symlog(enemies).astype(enemies.dtype)
            sounds = symlog(sounds).astype(sounds.dtype)
        ctx = nn.relu(nn.Dense(self.width)(context))[:, None, :]
        x = nn.relu(nn.Dense(self.width)(tokens)) + ctx
        foes = nn.relu(nn.Dense(self.width, name="enemies")(enemies))
        heard = nn.relu(nn.Dense(self.width, name="sounds")(sounds))
        rounds, players = alive.shape
        keep = alive[:, None, None, :] | jnp.eye(players, dtype=bool)[None, None]
        filled = jnp.concatenate([enemies[..., 0], sounds[..., 0]], axis=1) > 0.0
        known = jnp.broadcast_to(filled[:, None, None, :], (rounds, 1, players, filled.shape[1]))
        keep = jnp.concatenate([jnp.broadcast_to(keep, (rounds, 1, players, players)), known], axis=-1)
        attended = nn.MultiHeadDotProductAttention(num_heads=self.heads)(
            x, jnp.concatenate([x, foes, heard], axis=1), mask=keep
        )
        x = nn.LayerNorm()(x + attended)
        x = nn.LayerNorm()(x + nn.relu(nn.Dense(self.width)(x)))
        new_carry: Any = None
        if self.gru_hidden > 0:
            flat_n = rounds * players
            c_in = (
                init_gru_carry(flat_n, self.gru_hidden, dtype=x.dtype)
                if carry is None
                else jnp.asarray(carry, dtype=x.dtype).reshape((flat_n, self.gru_hidden))
            )
            d_in = (
                jnp.zeros((flat_n,), dtype=jnp.bool_)
                if prev_done is None
                else jnp.asarray(prev_done, dtype=jnp.bool_).reshape((flat_n,))
            )
            c_out, x_out = GRUCellBlock(hidden_size=self.gru_hidden, name="gru")(
                c_in, x.reshape((flat_n, x.shape[-1])), d_in
            )
            new_carry = c_out.reshape((rounds, players, self.gru_hidden))
            x = x_out.reshape((rounds, players, self.gru_hidden))
        logits = []
        for name, size in HEADS:
            if name == "area":
                out = jnp.where(masks.area_head(), self._area_logits(x, masks), _NEG)
                logits.append(out)
                continue
            out = nn.Dense(size, name=f"head_{name}")(x)
            if name == "utility_area":
                there = jnp.concatenate([masks.area, masks.cache_aim[:, None]], axis=1)
                out = jnp.where(there[:, None, :], out, _NEG)
            elif name == "route":
                out = jnp.where(masks.route[:, None, :], out, _NEG)
            elif name == "watch":
                out = jnp.where(watch_mask(masks)[:, None, :], out, _NEG)
            logits.append(out)
        if self.value_bins > 0:
            value = nn.Dense(self.value_bins, name="value")(x)
        else:
            value = nn.Dense(1, name="value")(x)[..., 0]
        if return_carry and self.gru_hidden > 0:
            return tuple(logits), value, new_carry
        return tuple(logits), value

    @nn.compact
    def _area_logits(self, x: Any, masks: Masks) -> Any:
        """R x P x AREA_CHOICES: each choice scored from its features against the bot's token. "None", a new kit, away
        from the charge and "here" also have a score of their own, as they mean more than their place."""
        query = nn.Dense(self.width, name="place_query")(x) / self.width**0.5
        keys, bias = nn.Dense(self.width, name="place_keys"), nn.Dense(1, name="place_bias")
        places = nn.relu(keys(masks.place_features))
        here = nn.relu(keys(masks.here_features))
        scores = jnp.einsum("rpw,rkw->rpk", query, places) + bias(places)[:, None, :, 0]
        standing = (query * here).sum(axis=-1) + bias(here)[..., 0]
        own = nn.Dense(4, name="head_area")(x)
        return jnp.concatenate(
            [
                own[..., :1],
                scores[..., :PLACES],
                scores[..., PLACES:] + own[..., 1:3],
                (standing + own[..., 3])[..., None],
            ],
            axis=-1,
        )


_KNOB_SCALES: Final = np.array([max(abs(KNOB_RANGES[n][1]), 1.0) for n in KNOB_NAMES], np.float32)


def _enemy_tokens(obs: CommanderObs) -> Any:
    """The known enemies as `Inputs.enemies`: places on the scale of the bots' own, ages as a share of the oldest a
    token gets. All zeros for an observation without the tokens."""
    if obs.known_enemy is None:
        return jnp.zeros((obs.alive.shape[0], KNOWN_ENEMY_SLOTS, ENEMY_TOKEN), jnp.float32)
    reporter = jnp.take_along_axis(obs.position, obs.known_enemy_reporter[..., None], axis=1)
    age = jnp.clip(obs.known_enemy_age / KNOWN_ENEMY_MAX_AGE, 0.0, 1.0)
    row = jnp.concatenate(
        [
            jnp.ones_like(age)[..., None],
            obs.known_enemy_position / PLACE_SCALE,
            (obs.known_enemy_position - reporter) / PLACE_SCALE,
            age[..., None],
        ],
        axis=-1,
    )
    return jnp.where(obs.known_enemy[..., None], row, 0.0).astype(jnp.float32)


def _sound_tokens(obs: CommanderObs) -> Any:
    """The loudest areas as `Inputs.sounds`. All zeros for an observation without them."""
    if obs.sound_amount is None:
        return jnp.zeros((obs.alive.shape[0], SOUND_SLOTS, SOUND_TOKEN), jnp.float32)
    heard = (obs.sound_amount > 0.0).any(axis=-1, keepdims=True)
    row = jnp.concatenate(
        [jnp.ones_like(heard, jnp.float32), obs.sound_place / PLACE_SCALE, obs.sound_amount / SOUND_SCALE], axis=-1
    )
    return jnp.where(heard, row, 0.0).astype(jnp.float32)


# The fields of `CommanderObs` that the network does not read: the random keys.
HOST_FIELDS: Final = ("key", "round_key")


def _to_cache(obs: CommanderObs) -> Any:
    """R x P x 4: the way from each bot to the objective's cache and its length, on the scale of the places; zeros
    without a cache and before a bot's first report."""
    if obs.cache_place is None:
        return jnp.zeros((*obs.alive.shape, 4), jnp.float32)
    way = (obs.cache_place[:, None] - obs.position) / PLACE_SCALE
    row = jnp.concatenate([way, jnp.linalg.norm(way, axis=-1, keepdims=True)], axis=-1)
    return jnp.where((obs.takes_cache[:, None] & (obs.area >= 0))[..., None], row, 0.0).astype(jnp.float32)


def _cache_context(obs: CommanderObs) -> Any:
    """R x 5: the cache's place, the health that the setting gives a new one, and the share of it that the team saw or
    did. Without a cache the observation holds zeros in all of them."""
    if obs.cache_place is None:
        return jnp.zeros((obs.alive.shape[0], 5), jnp.float32)
    share = obs.cache_seen / jnp.where(obs.cache_health > 0.0, obs.cache_health, 1.0)
    rest = jnp.stack([obs.cache_health / CACHE_HEALTH_SCALE, share], axis=-1)
    row = jnp.concatenate([obs.cache_place / PLACE_SCALE, rest], axis=-1)
    return row.astype(jnp.float32)


def features(obs: CommanderObs, limit: float) -> Inputs:
    """The network inputs of an observation. It reads every field but `HOST_FIELDS`."""
    parts = [
        obs.alive[..., None].astype(jnp.float32),
        obs.sees_enemy[..., None].astype(jnp.float32),
        obs.position / PLACE_SCALE,
        obs.skill[..., None],
        (obs.area[..., None] >= 0).astype(jnp.float32),
        _to_cache(obs),
    ]
    # The kit block of each bot (the played columns only), after the other token fields.
    if obs.kit is not None:
        parts.append(obs.kit.astype(jnp.float32))
    # What each bot last reported of its goal and its utility order, one-hot, with the contract.
    if obs.goal_status is not None and obs.utility_status is not None:
        parts.append(jax.nn.one_hot(obs.goal_status, GOAL_STATUSES, dtype=jnp.float32))
        parts.append(jax.nn.one_hot(obs.utility_status, UTILITY_STATUSES, dtype=jnp.float32))
    if obs.kit_report is not None:
        parts.append(obs.kit_report.astype(jnp.float32))
    if obs.thrown is not None:
        parts.append(((obs.thrown[..., None] >> jnp.arange(len(REPORTED_KINDS))) & 1).astype(jnp.float32))
    tokens = jnp.concatenate(parts, axis=-1)
    context = jnp.concatenate(
        [
            (obs.time / max(limit, 1.0))[:, None],
            obs.stage[:, None].astype(jnp.float32) / 8.0,
            (obs.stage_time / 300.0)[:, None],
            obs.objective_progress[:, None],
            obs.counterattack[:, None].astype(jnp.float32),
            obs.side[:, None].astype(jnp.float32),
            obs.takes_cache[:, None].astype(jnp.float32),
            _cache_context(obs),
            obs.knobs / _KNOB_SCALES,
            obs.settings,  # shares of the fixed scales of `mapgen.sim.settings.SETTING_TABLE`
        ],
        axis=-1,
    )
    return Inputs(tokens, context, _enemy_tokens(obs), _sound_tokens(obs))


def _shelter_area(tables: AttackTables, stage: Any) -> Any:
    """R: where an attacker goes from the charge it laid at each round's cache; -1 for nowhere."""
    if tables.shelter is None:
        return jnp.full(jnp.shape(stage), -1, jnp.int32)
    return tables.shelter[stage]


def _resupply_area(tables: AttackTables, stage: Any, side: Any) -> Any:
    """R: where the commanded side (`CommanderObs.side`) resupplies in each round's stage; -1 for nowhere."""
    if tables.resupply is None:
        return jnp.full(jnp.shape(stage), -1, jnp.int32)
    return tables.resupply[stage, jnp.asarray(side, jnp.int32)]


def _cache_aim_area(tables: AttackTables, stage: Any) -> Any:
    """R: where the attackers throw by hand at each round's cache; -1 for nowhere."""
    if tables.cache_aim is None:
        return jnp.full(jnp.shape(stage), -1, jnp.int32)
    return tables.cache_aim[stage]


def open_masks(rounds: int, players: int) -> Masks:
    """Masks that allow every class, with features of zeros: what the network's parameters are made with, as their
    shapes depend on no map."""
    return Masks(
        jnp.ones((rounds, SLOTS + 1), bool),
        jnp.ones((rounds, ROUTES + 1), bool),
        jnp.ones((rounds, PLACES + 2), bool),
        jnp.zeros((rounds, PLACES + 2, CHOICE_FEATURES)),
        jnp.ones((rounds, players), bool),
        jnp.zeros((rounds, players, CHOICE_FEATURES)),
        jnp.ones(rounds, bool),
    )


def _side_of(obs: CommanderObs) -> Any:
    return jnp.broadcast_to(jnp.asarray(obs.side, jnp.int32), jnp.shape(obs.stage))


def masks_of(tables: AttackTables, obs: CommanderObs) -> Masks:
    """The classes that exist at each round's objective for the commander that sees `obs`, and the features of the
    choices of the area head. `tables` must have their `choices`."""
    choices = tables.choices
    assert choices is not None, "the tables were built without the choices of a learned commander"
    stage, side = obs.stage, _side_of(obs)
    count = tables.zone_counts[stage]
    slots = jnp.arange(SLOTS + 1)[None, :]
    area = (slots == 0) | (slots - 1 < count[:, None])
    lengths = rows_of(tables.lengths, stage, 0)
    padded = (
        jnp.zeros((lengths.shape[0], ROUTES), bool)
        .at[:, : min(ROUTES, lengths.shape[1])]
        .set((lengths > 0)[:, :ROUTES])
    )
    route = jnp.concatenate([jnp.ones((lengths.shape[0], 1), bool), padded], axis=1)
    back = _resupply_area(tables, stage, side)
    shelter = _shelter_area(tables, stage)
    place = jnp.concatenate([choices.places[stage] >= 0, (back >= 0)[:, None], (shelter >= 0)[:, None]], axis=1)
    features_ = jnp.concatenate(
        [choices.features[stage], choices.back[stage, side][:, None], choices.shelter[stage][:, None]], axis=1
    )
    zone = rows_of(tables.zone, stage, -1)[:, None, :]
    # An unknown area (-1) is not the padding of the objective's areas.
    inside = ((zone == obs.area[..., None]) & (zone >= 0)).any(axis=-1)
    here = choice_features(obs.position, choices.objective[stage][:, None, :], ~inside)
    return Masks(area, route, place, features_, obs.area >= 0, here, _cache_aim_area(tables, stage) >= 0)


def watch_mask(masks: Masks) -> Any:
    """Which watch classes exist (R x WATCHES): none and every group always, an area slot when it has an area.
    A watch on a group that ends up with no ordered bot watches nothing (`level2env.watch_points`)."""
    rounds = masks.area.shape[0]
    return jnp.concatenate([jnp.ones((rounds, 1 + GROUPS), bool), masks.area[:, 1:]], axis=1)


def _slot_of(tables: AttackTables, stage: Any, area: Any) -> Any:
    """The slot of `area` (a nav area id) among the objective's areas; 0 for none or an area not in the list."""
    zone = rows_of(tables.zone, stage, -1)[:, None, :SLOTS]
    hit = (zone == area[..., None]) & (area[..., None] >= 0)
    return jnp.where(hit.any(-1), jnp.argmax(hit, axis=-1) + 1, 0)


def _area_class(area: Any, tables: AttackTables, obs: CommanderObs) -> Any:
    """The class of the area head of each goal `area` (R x P nav area ids); 0 for none or an area that no choice
    names. An area that several choices name has the first of: a place of the stage, a new kit, away from the charge,
    here."""
    assert tables.choices is not None
    stage = obs.stage
    places = tables.choices.places[stage][:, None, :]
    hit = places == area[..., None]
    back = _resupply_area(tables, stage, _side_of(obs))[:, None]
    found = jnp.select(
        [hit.any(-1), area == back, area == _shelter_area(tables, stage)[:, None], area == obs.area],
        [jnp.argmax(hit, axis=-1) + 1, RESUPPLY_SLOT, SHELTER_SLOT, HERE_SLOT],
        0,
    )
    return jnp.where(area >= 0, found, 0)


def encode_orders(orders: Orders, tables: AttackTables, obs: CommanderObs) -> Any:
    """The orders of the commander that sees `obs` as class indices (R x P x heads, in the order of `HEADS`);
    anything outside the vocabulary maps to its nearest class."""
    stage = obs.stage
    cols = {
        "group": jnp.clip(orders.group, 0, GROUPS - 1),
        "area": _area_class(orders.area, tables, obs),
        "route": jnp.clip(orders.route + 1, 0, ROUTES),
        "delay": jnp.clip(jnp.round(orders.start_delay / DELAY_STEP), 0, DELAYS - 1),
        "sync": jnp.clip(orders.sync_with + 1, 0, SYNCS - 1),
        "utility": jnp.clip(orders.utility, UTILITY_NONE, UTILITIES - 1),
        "utility_area": _slot_of(tables, stage, orders.utility_area),
    }
    aim = _cache_aim_area(tables, stage)[:, None]
    at_cache = (cols["utility_area"] == 0) & (orders.utility_area == aim) & (aim >= 0)
    cols["utility_area"] = jnp.where(at_cache, CACHE_AIM_SLOT, cols["utility_area"])
    levels = jnp.asarray(URGENCIES, jnp.float32)
    watch_slot = _slot_of(tables, stage, orders.watch_area)
    cols["goal_kind"] = jnp.clip(orders.goal_kind, 0, GOAL_KINDS - 1)
    cols["urgency"] = jnp.argmin(jnp.abs(orders.urgency[..., None] - levels), axis=-1)
    cols["watch"] = jnp.where(
        orders.watch_group >= 0,
        1 + jnp.clip(orders.watch_group, 0, GROUPS - 1),
        jnp.where(watch_slot > 0, GROUPS + watch_slot, 0),
    )
    return jnp.stack([cols[name].astype(jnp.int32) for name in HEAD_NAMES], axis=-1)


def decode_orders(actions: Any, tables: AttackTables, obs: CommanderObs) -> Orders:
    """The orders of class indices, for the commander that sees `obs`."""
    assert tables.choices is not None
    stage = obs.stage
    back = _resupply_area(tables, stage, _side_of(obs))[:, None]
    shelter = _shelter_area(tables, stage)[:, None]
    places = tables.choices.places[stage][:, None, :]
    zone = rows_of(tables.zone, stage, -1)[:, None, :]

    def pick(table: Any, slot: Any) -> Any:
        # A slot past the end of the row names no area: a row of maps joined is as long as the longest of any map.
        width = table.shape[-1]
        picked = jnp.take_along_axis(
            jnp.broadcast_to(table, (*slot.shape, width)), jnp.clip(slot - 1, 0, width - 1)[..., None], axis=-1
        )[..., 0]
        return jnp.where((slot > 0) & (slot <= width), picked, -1).astype(jnp.int32)

    def area_of(slot: Any) -> Any:
        return pick(zone, slot)

    def goal_of(choice: Any) -> Any:
        return jnp.select(
            [choice == RESUPPLY_SLOT, choice == SHELTER_SLOT, choice == HERE_SLOT],
            [back, shelter, obs.area],
            pick(places, jnp.where(choice <= PLACES, choice, 0)),
        ).astype(jnp.int32)

    column = head_columns()

    def head(name: str) -> Any:
        return actions[..., column[name]]

    shared = (
        head("group").astype(jnp.int32),
        goal_of(head("area")),
        (head("route") - 1).astype(jnp.int32),
    )
    named = head("utility_area")
    aim = _cache_aim_area(tables, stage)[:, None]
    throw_area = jnp.where(named == CACHE_AIM_SLOT, aim, area_of(jnp.minimum(named, SLOTS))).astype(jnp.int32)
    tail = (
        (head("delay") * DELAY_STEP).astype(jnp.float32),
        (head("sync") - 1).astype(jnp.int32),
        head("utility").astype(jnp.int32),
        throw_area,
    )
    kind, watch = head("goal_kind"), head("watch")
    return Orders(
        *shared,
        *tail,
        goal_kind=jnp.where(kind < GOAL_KINDS, kind, GOAL_NONE).astype(jnp.int32),
        urgency=jnp.asarray(URGENCIES, jnp.float32)[jnp.clip(head("urgency"), 0, len(URGENCIES) - 1)],
        watch_group=jnp.where((watch >= 1) & (watch <= GROUPS), watch - 1, -1).astype(jnp.int32),
        watch_area=area_of(jnp.where(watch > GROUPS, watch - GROUPS, 0)),
    )


def head_share_counts(actions: Any, alive: Any = None) -> dict[str, Any]:
    """`head_shares` as scalars on the device."""
    column = head_columns()
    counted = jnp.ones(actions.shape[:-1], bool) if alive is None else jnp.asarray(alive, bool)
    present = (jax.nn.one_hot(actions[..., column["group"]], GROUPS) > 0) & counted[..., None]
    mine = counted.any(axis=-1)
    groups = jnp.where(mine, present.any(axis=-2).sum(axis=-1), 0)
    living = jnp.maximum(counted.sum(), 1)
    return {
        "groups_mean": groups.sum() / jnp.maximum(mine.sum(), 1),
        "sync_share": (counted & (actions[..., column["sync"]] > 0)).sum() / living,
        "utility_share": (counted & (actions[..., column["utility"]] > 0)).sum() / living,
    }


def head_shares(actions: Any, alive: Any = None) -> dict[str, float]:
    """The training log's order metrics of a batch of actions (N x P x heads): the mean number of distinct groups per
    row, and the share of orders with a sync and with a utility. The columns are taken by head name. With `alive`
    (N x P), only the orders of living bots count."""
    found = jax.device_get(head_share_counts(jnp.asarray(actions), alive))
    return {name: round(float(value), 6) for name, value in found.items()}


def log_prob(logits: tuple[Any, ...], actions: Any) -> Any:
    """The log-probability of the actions, summed over the heads: R x P."""
    total: Any = 0.0
    for k, head in enumerate(logits):
        total = total + jnp.take_along_axis(jax.nn.log_softmax(head), actions[..., k : k + 1], axis=-1)[..., 0]
    return total


def entropy(logits: tuple[Any, ...]) -> Any:
    """The entropy summed over the heads: R x P."""
    total: Any = 0.0
    for head in logits:
        p = jax.nn.softmax(head)
        total = total - (p * jnp.where(p > 0, jax.nn.log_softmax(head), 0.0)).sum(-1)
    return total


def sample(key: Any, logits: tuple[Any, ...]) -> Any:
    """One class per head and attacker: R x P x heads."""
    keys = jax.random.split(key, len(logits))
    return jnp.stack([jax.random.categorical(k, h) for k, h in zip(keys, logits, strict=True)], axis=-1)


def greedy(logits: tuple[Any, ...]) -> Any:
    return jnp.stack([jnp.argmax(h, axis=-1) for h in logits], axis=-1)


def reads_gru(params: Any) -> int:
    """The hidden width of the compact GRU cell in `params`, or 0 when absent."""
    layers = params.get("params", params)
    gru = layers.get("gru")
    if not isinstance(gru, dict):
        return 0
    cell = gru.get("GRUCell_0")
    if isinstance(cell, dict) and "hn" in cell and isinstance(cell["hn"], dict) and "kernel" in cell["hn"]:
        return int(cell["hn"]["kernel"].shape[1])
    return 0


def decode_value(
    value: Any,
    *,
    popart_state: PopArtState | None = None,
    value_bins: int = 0,
    low: float = -20.0,
    high: float = 20.0,
) -> jax.Array:
    """Decode raw critic output via two-hot symlog expectation or PopArt denormalization."""
    if value_bins > 0:
        return twohot_decode(value, low=low, high=high, from_logits=True, use_symlog=True)
    if popart_state is not None:
        return popart_denormalize(value, popart_state)
    return jnp.asarray(value, dtype=jnp.float32)


def bc_loss(
    net: Net,
    params: Any,
    batch: dict[str, Any],
    *,
    use_bf16: bool = False,
    carry: Any = None,
    prev_done: Any = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Behavior-cloning cross-entropy loss across all commander heads, masked by `alive`."""
    inputs = Inputs(batch["tokens"], batch["context"], batch["enemies"], batch["sounds"])
    masks = Masks(*(batch[f"mask_{name}"] for name in Masks._fields))
    if use_bf16:
        logits, _ = net.apply(cast_bf16(params), cast_bf16(inputs), batch["alive"], cast_bf16(masks), carry, prev_done)
    else:
        logits, _ = net.apply(params, inputs, batch["alive"], masks, carry, prev_done)
    lp = log_prob(tuple(h.astype(jnp.float32) for h in logits), batch["actions"])
    w = batch["alive"].astype(jnp.float32)
    norm = jnp.maximum(w.sum(), 1.0)
    loss = -(lp * w).sum() / norm
    return loss, {"bc_loss": loss, "bc_nll": loss}


def ppo_loss(
    net: Net,
    params: Any,
    batch: dict[str, Any],
    *,
    clip: float,
    value_coef: float,
    entropy_coef: float,
    value_clip: float | None = None,
    use_bf16: bool = False,
    use_k3_kl: bool = False,
    use_symlog_value: bool = False,
    twohot_low: float = -20.0,
    twohot_high: float = 20.0,
) -> tuple[Any, dict[str, Any]]:
    """The clipped PPO objective over a flat batch of decisions (N rounds-steps x P attackers). With `value_clip`,
    the value prediction may move at most that far from the rollout's value (`batch["value"]`) before the loss
    stops rewarding it."""
    inputs = Inputs(batch["tokens"], batch["context"], batch["enemies"], batch["sounds"])
    masks = Masks(*(batch[f"mask_{name}"] for name in Masks._fields))
    if use_bf16:
        logits_r, value_r = cast(
            tuple[Any, jax.Array],
            net.apply(cast_bf16(params), cast_bf16(inputs), batch["alive"], cast_bf16(masks)),
        )
    else:
        logits_r, value_r = cast(
            tuple[Any, jax.Array],
            net.apply(params, inputs, batch["alive"], masks),
        )
    logits = tuple(h.astype(jnp.float32) for h in logits_r)
    value = value_r.astype(jnp.float32)
    new = log_prob(logits, batch["actions"])
    old_lp = batch["logp"].astype(jnp.float32)
    log_ratio = new - old_lp
    ratio = jnp.exp(jnp.clip(log_ratio, -20.0, 20.0))
    adv = batch["advantage"].astype(jnp.float32)
    w = batch["alive"].astype(jnp.float32)
    norm = jnp.maximum(w.sum(), 1.0)
    surrogate = jnp.minimum(ratio * adv, jnp.clip(ratio, 1.0 - clip, 1.0 + clip) * adv)
    policy = -(surrogate * w).sum() / norm
    target = batch["target"].astype(jnp.float32)
    if use_symlog_value and net.value_bins > 0:
        t_probs = twohot_encode(target, num_bins=net.value_bins, low=twohot_low, high=twohot_high, use_symlog=True)
        v_term = -jnp.sum(t_probs * jax.nn.log_softmax(value, axis=-1), axis=-1)
    else:
        v_term = (value - target) ** 2
        if value_clip is not None:
            old_v = batch["value"].astype(jnp.float32)
            clipped = old_v + jnp.clip(value - old_v, -value_clip, value_clip)
            v_term = jnp.maximum(v_term, (clipped - target) ** 2)
    critic = (v_term * w).sum() / norm
    clip_fraction = ((jnp.abs(ratio - 1.0) > clip).astype(jnp.float32) * w).sum() / norm
    ent = (entropy(logits) * w).sum() / norm
    kl_term = ((ratio - 1.0) - log_ratio) if use_k3_kl else (old_lp - new)
    kl = (kl_term * w).sum() / norm
    kl_k3 = (((ratio - 1.0) - log_ratio) * w).sum() / norm
    total = policy + value_coef * critic - entropy_coef * ent
    return total, {
        "policy": policy,
        "value_loss": critic,
        "entropy": ent,
        "approx_kl": kl,
        "approx_kl_k3": kl_k3,
        "clip_fraction": clip_fraction,
    }


__all__ = [
    "AREA_CHOICES",
    "CACHE_AIM_SLOT",
    "CHOICE_FEATURES",
    "CHOICE_SCALE",
    "CONTEXT",
    "ENEMY_TOKEN",
    "HEADS",
    "HEAD_NAMES",
    "HEAD_SIZES",
    "HERE_SLOT",
    "HOST_FIELDS",
    "PLACES",
    "RESUPPLY_SLOT",
    "SHELTER_SLOT",
    "TOKEN",
    "WATCHES",
    "Inputs",
    "Masks",
    "Net",
    "bc_loss",
    "decode_orders",
    "decode_value",
    "encode_orders",
    "entropy",
    "features",
    "greedy",
    "head_columns",
    "head_shares",
    "log_prob",
    "masks_of",
    "open_masks",
    "ppo_loss",
    "reads_gru",
    "sample",
    "token_width",
    "watch_mask",
]
