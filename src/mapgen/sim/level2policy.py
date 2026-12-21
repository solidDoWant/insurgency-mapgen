"""The learned team commander: a small attention network that gives the attackers' orders, and its training maths.

The network reads one token per attacker (alive, sees an enemy, position, skill) and one context vector (the
clock, the objective, the commander knobs and the server settings). One self-attention layer over the live
attackers lets each token see the team. Each token then has one categorical head for every part of an order
(`mapgen.sim.level2env.Orders`): group, goal area, route, posture, start delay, sync, utility and utility area.
The goal and utility areas are slots in the active objective's own areas, the list of candidate areas of the
design (a list of places, not plans); a slot that has no area, and a route the stage lacks, are masked. The
value head gives one value per attacker. Nothing in the vocabulary names a tactic.

With the level contract (`Net.contract`, from `Level2Config.contract`) the posture head is replaced by three
heads: the goal kind (none, move, take, hold, leave), the urgency (0, 0.5 or 1) and the watch (none, one of the
groups, or one of the area slots). The watch has no default: "none" is a class like the others.

`encode_orders` writes orders in this vocabulary (the tests and the contract orders read it);
`decode_orders` turns sampled heads back into `Orders`. The loss functions are plain JAX: the clipped PPO
objective, with generalised advantage estimation over decisions.
"""

from __future__ import annotations

from typing import Any, Final, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.explosive_use import KINDS
from mapgen.sim.jaxscripted import AttackTables
from mapgen.sim.level2env import (
    KNOB_NAMES,
    KNOB_RANGES,
    POSTURE_NONE,
    SETTING_NAMES,
    UTILITY_NONE,
    CommanderObs,
    Orders,
)
from mapgen.sim.ordercontract import GOAL_KINDS, GOAL_NONE, URGENCIES
from mapgen.sim.settings import SETTING_RANGES
from mapgen.sim.weapon_stats import KIT_WIDTH

GROUPS: Final = 4
SLOTS: Final = 8  # candidate areas: the objective's own areas, so 0 is "none" and 1..SLOTS are the areas
ROUTES: Final = 8
POSTURES: Final = 5
DELAY_STEP: Final = 1.0  # seconds per start-delay class
DELAYS: Final = 8
# None, or one of the kinds the commander can order: the first three of `KINDS` (frag, smoke, launcher). The
# commander orders no flashbang, so the head keeps its size.
UTILITIES: Final = 1 + KINDS.index("launcher") + 1
SYNCS: Final = GROUPS + 1
# The heads in their column order, with the size of each: the one source of the action layout. Encode, decode, the
# network and the metrics all take a head's column by its name from these.
HEADS: Final = (
    ("group", GROUPS),
    ("area", SLOTS + 1),
    ("route", ROUTES + 1),
    ("posture", POSTURES),
    ("delay", DELAYS),
    ("sync", SYNCS),
    ("utility", UTILITIES),
    ("utility_area", SLOTS + 1),
)
# The watch head: 0 is none, 1..GROUPS a group, then one class per area slot.
WATCHES: Final = 1 + GROUPS + SLOTS
# With the contract, the goal kind, urgency and watch heads replace the posture head.
CONTRACT_HEADS: Final = (
    ("group", GROUPS),
    ("area", SLOTS + 1),
    ("route", ROUTES + 1),
    ("goal_kind", GOAL_KINDS),
    ("urgency", len(URGENCIES)),
    ("delay", DELAYS),
    ("sync", SYNCS),
    ("watch", WATCHES),
    ("utility", UTILITIES),
    ("utility_area", SLOTS + 1),
)
HEAD_NAMES: Final = tuple(name for name, _ in HEADS)
HEAD_SIZES: Final = tuple(size for _, size in HEADS)
CONTRACT_HEAD_NAMES: Final = tuple(name for name, _ in CONTRACT_HEADS)
CONTRACT_HEAD_SIZES: Final = tuple(size for _, size in CONTRACT_HEADS)


def head_layout(contract: bool) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """The names and sizes of the heads: with the contract's heads, or with the posture head."""
    return (CONTRACT_HEAD_NAMES, CONTRACT_HEAD_SIZES) if contract else (HEAD_NAMES, HEAD_SIZES)


def head_columns(contract: bool) -> dict[str, int]:
    """The column of each head in the actions, by name."""
    return {name: k for k, name in enumerate(head_layout(contract)[0])}


TOKEN: Final = 7
# The widths of the one-hot status inputs (`ordercontract.GOAL_STATUS_*` and `UTILITY_STATUS_*`).
GOAL_STATUSES: Final = 4
UTILITY_STATUSES: Final = 4


def token_width(*, kit_stats: bool, contract: bool) -> int:
    """The width of a token: the base fields, the kit block with `kit_stats`, and the two one-hot statuses with the
    contract."""
    return TOKEN + (KIT_WIDTH if kit_stats else 0) + (GOAL_STATUSES + UTILITY_STATUSES if contract else 0)


CONTEXT: Final = 6 + len(KNOB_NAMES) + len(SETTING_NAMES)
_NEG: Final = -1e9


class Masks(NamedTuple):
    """Which classes exist: area slots (R x SLOTS + 1) and routes (R x ROUTES + 1)."""

    area: Any
    route: Any


class Net(nn.Module):
    """The commander network."""

    width: int = 64
    heads: int = 4
    contract: bool = False

    @nn.compact
    def __call__(self, tokens: Any, context: Any, alive: Any, masks: Masks) -> tuple[tuple[Any, ...], Any]:
        ctx = nn.relu(nn.Dense(self.width)(context))[:, None, :]
        x = nn.relu(nn.Dense(self.width)(tokens)) + ctx
        keep = alive[:, None, None, :] | jnp.eye(alive.shape[1], dtype=bool)[None, None]
        attended = nn.MultiHeadDotProductAttention(num_heads=self.heads)(x, x, mask=keep)
        x = nn.LayerNorm()(x + attended)
        x = nn.LayerNorm()(x + nn.relu(nn.Dense(self.width)(x)))
        logits = []
        names, sizes = head_layout(self.contract)
        for name, size in zip(names, sizes, strict=True):
            out = nn.Dense(size, name=f"head_{name}")(x)
            if name in ("area", "utility_area"):
                out = jnp.where(masks.area[:, None, :], out, _NEG)
            elif name == "route":
                out = jnp.where(masks.route[:, None, :], out, _NEG)
            elif name == "watch":
                out = jnp.where(watch_mask(masks)[:, None, :], out, _NEG)
            logits.append(out)
        value = nn.Dense(1, name="value")(x)[..., 0]
        return tuple(logits), value


def _settings_scale(name: str) -> float:
    r = SETTING_RANGES.get(name)
    return 1.0 if r is None else float(max(abs(r.high), 1.0))


_SETTING_SCALES: Final = np.array([_settings_scale(n) for n in SETTING_NAMES], np.float32)
_KNOB_SCALES: Final = np.array([max(abs(KNOB_RANGES[n][1]), 1.0) for n in KNOB_NAMES], np.float32)


def features(obs: CommanderObs, limit: float) -> tuple[Any, Any]:
    """The network inputs of an observation: tokens (R x P x TOKEN) and the context (R x CONTEXT)."""
    parts = [
        obs.alive[..., None].astype(jnp.float32),
        obs.sees_enemy[..., None].astype(jnp.float32),
        obs.position / 4096.0,
        obs.skill[..., None],
        (obs.area[..., None] >= 0).astype(jnp.float32),
    ]
    # The kit block of each bot (the played columns only), after the other token fields.
    if obs.kit is not None:
        parts.append(obs.kit.astype(jnp.float32))
    # What each bot last reported of its goal and its utility order, one-hot, with the contract.
    if obs.goal_status is not None and obs.utility_status is not None:
        parts.append(jax.nn.one_hot(obs.goal_status, GOAL_STATUSES, dtype=jnp.float32))
        parts.append(jax.nn.one_hot(obs.utility_status, UTILITY_STATUSES, dtype=jnp.float32))
    tokens = jnp.concatenate(parts, axis=-1)
    context = jnp.concatenate(
        [
            (obs.time / max(limit, 1.0))[:, None],
            obs.stage[:, None].astype(jnp.float32) / 8.0,
            (obs.stage_time / 300.0)[:, None],
            obs.objective_progress[:, None],
            obs.counterattack[:, None].astype(jnp.float32),
            obs.side[:, None].astype(jnp.float32),
            obs.knobs / _KNOB_SCALES,
            obs.settings / _SETTING_SCALES,
        ],
        axis=-1,
    )
    return tokens, context


def masks_of(tables: AttackTables, stage: Any) -> Masks:
    """The area slots and routes that exist at each round's objective."""
    count = tables.zone_counts[stage]
    slots = jnp.arange(SLOTS + 1)[None, :]
    area = (slots == 0) | (slots - 1 < count[:, None])
    lengths = tables.lengths[stage]
    padded = (
        jnp.zeros((lengths.shape[0], ROUTES), bool)
        .at[:, : min(ROUTES, lengths.shape[1])]
        .set((lengths > 0)[:, :ROUTES])
    )
    route = jnp.concatenate([jnp.ones((lengths.shape[0], 1), bool), padded], axis=1)
    return Masks(area, route)


def watch_mask(masks: Masks) -> Any:
    """Which watch classes exist (R x WATCHES): none and every group always, an area slot when it has an area.
    A watch on a group that ends up with no ordered bot watches nothing (`level2env.watch_points`)."""
    rounds = masks.area.shape[0]
    return jnp.concatenate([jnp.ones((rounds, 1 + GROUPS), bool), masks.area[:, 1:]], axis=1)


def _slot_of(tables: AttackTables, stage: Any, area: Any) -> Any:
    """The slot of `area` (a nav area id) among the objective's areas; 0 for none or an area not in the list."""
    zone = tables.zone[stage][:, None, :SLOTS]
    hit = (zone == area[..., None]) & (area[..., None] >= 0)
    return jnp.where(hit.any(-1), jnp.argmax(hit, axis=-1) + 1, 0)


def encode_orders(orders: Orders, tables: AttackTables, stage: Any) -> Any:
    """Orders as class indices (R x P x heads, in the order of `head_layout`); anything outside the vocabulary maps
    to its nearest class. Orders with the contract's fields are written in the contract's heads."""
    contract = orders.goal_kind is not None
    cols = {
        "group": jnp.clip(orders.group, 0, GROUPS - 1),
        "area": _slot_of(tables, stage, orders.area),
        "route": jnp.clip(orders.route + 1, 0, ROUTES),
        "delay": jnp.clip(jnp.round(orders.start_delay / DELAY_STEP), 0, DELAYS - 1),
        "sync": jnp.clip(orders.sync_with + 1, 0, SYNCS - 1),
        "utility": jnp.clip(orders.utility, UTILITY_NONE, UTILITIES - 1),
        "utility_area": _slot_of(tables, stage, orders.utility_area),
    }
    if contract:
        levels = jnp.asarray(URGENCIES, jnp.float32)
        watch_slot = _slot_of(tables, stage, orders.watch_area)
        cols["goal_kind"] = jnp.clip(orders.goal_kind, 0, GOAL_KINDS - 1)
        cols["urgency"] = jnp.argmin(jnp.abs(orders.urgency[..., None] - levels), axis=-1)
        cols["watch"] = jnp.where(
            orders.watch_group >= 0,
            1 + jnp.clip(orders.watch_group, 0, GROUPS - 1),
            jnp.where(watch_slot > 0, GROUPS + watch_slot, 0),
        )
    else:
        cols["posture"] = jnp.clip(orders.posture, 0, POSTURES - 1)
    names, _ = head_layout(contract)
    return jnp.stack([cols[name].astype(jnp.int32) for name in names], axis=-1)


def decode_orders(actions: Any, tables: AttackTables, stage: Any, *, contract: bool = False) -> Orders:
    """The orders of class indices; with `contract`, of the contract's heads."""
    zone = tables.zone[stage][:, None, :]

    def area_of(slot: Any) -> Any:
        picked = jnp.take_along_axis(
            jnp.broadcast_to(zone, (*slot.shape, zone.shape[-1])), jnp.clip(slot - 1, 0, None)[..., None], axis=-1
        )[..., 0]
        return jnp.where(slot > 0, picked, -1).astype(jnp.int32)

    column = head_columns(contract)

    def head(name: str) -> Any:
        return actions[..., column[name]]

    shared = (
        head("group").astype(jnp.int32),
        area_of(head("area")),
        (head("route") - 1).astype(jnp.int32),
    )
    tail = (
        (head("delay") * DELAY_STEP).astype(jnp.float32),
        (head("sync") - 1).astype(jnp.int32),
        head("utility").astype(jnp.int32),
        area_of(head("utility_area")),
    )
    if not contract:
        return Orders(*shared, head("posture").astype(jnp.int32), *tail)
    kind, watch = head("goal_kind"), head("watch")
    return Orders(
        *shared,
        jnp.full(actions.shape[:-1], POSTURE_NONE, jnp.int32),
        *tail,
        goal_kind=jnp.where(kind < GOAL_KINDS, kind, GOAL_NONE).astype(jnp.int32),
        urgency=jnp.asarray(URGENCIES, jnp.float32)[jnp.clip(head("urgency"), 0, len(URGENCIES) - 1)],
        watch_group=jnp.where((watch >= 1) & (watch <= GROUPS), watch - 1, -1).astype(jnp.int32),
        watch_area=area_of(jnp.where(watch > GROUPS, watch - GROUPS, 0)),
    )


def head_shares(actions: Any, contract: bool) -> dict[str, float]:
    """The training log's order metrics of a batch of actions (N x P x heads): the mean number of distinct groups per
    row, and the share of orders with a sync and with a utility. The columns are taken by head name."""
    a = np.asarray(actions)
    column = head_columns(contract)
    groups = [len(set(row)) for row in a[..., column["group"]].reshape(-1, a.shape[-2]).tolist()]
    return {
        "groups_mean": round(float(np.mean(groups)), 6),
        "sync_share": round(float(np.mean(a[..., column["sync"]] > 0)), 6),
        "utility_share": round(float(np.mean(a[..., column["utility"]] > 0)), 6),
    }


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


def advantages(
    rewards: np.ndarray[Any, Any],
    values: np.ndarray[Any, Any],
    last: np.ndarray[Any, Any],
    discount: np.ndarray[Any, Any],
    lam: float,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Generalised advantage estimation over decisions. `rewards` and `values` are T x R x P, `last` is the value
    after the final decision (R x P, 0 where the round ended) and `discount` is the per-decision discount T x R."""
    steps = rewards.shape[0]
    adv = np.zeros_like(rewards)
    carry = np.zeros_like(last)
    after = last
    for t in range(steps - 1, -1, -1):
        g = discount[t][:, None]
        delta = rewards[t] + g * after - values[t]
        carry = delta + g * lam * carry
        adv[t] = carry
        after = values[t]
    return adv, adv + values


def ppo_loss(
    net: Net,
    params: Any,
    batch: dict[str, Any],
    *,
    clip: float,
    value_coef: float,
    entropy_coef: float,
    value_clip: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    """The clipped PPO objective over a flat batch of decisions (N rounds-steps x P attackers). With `value_clip`,
    the value prediction may move at most that far from the rollout's value (`batch["value"]`) before the loss
    stops rewarding it."""
    logits, value = net.apply(
        params, batch["tokens"], batch["context"], batch["alive"], Masks(batch["mask_area"], batch["mask_route"])
    )
    new = log_prob(logits, batch["actions"])
    ratio = jnp.exp(new - batch["logp"])
    adv = batch["advantage"]
    w = batch["alive"].astype(jnp.float32)
    norm = jnp.maximum(w.sum(), 1.0)
    surrogate = jnp.minimum(ratio * adv, jnp.clip(ratio, 1.0 - clip, 1.0 + clip) * adv)
    policy = -(surrogate * w).sum() / norm
    squared = (value - batch["target"]) ** 2
    if value_clip is not None:
        clipped = batch["value"] + jnp.clip(value - batch["value"], -value_clip, value_clip)
        squared = jnp.maximum(squared, (clipped - batch["target"]) ** 2)
    critic = (squared * w).sum() / norm
    clip_fraction = ((jnp.abs(ratio - 1.0) > clip).astype(jnp.float32) * w).sum() / norm
    ent = (entropy(logits) * w).sum() / norm
    kl = ((batch["logp"] - new) * w).sum() / norm
    total = policy + value_coef * critic - entropy_coef * ent
    return total, {
        "policy": policy,
        "value_loss": critic,
        "entropy": ent,
        "approx_kl": kl,
        "clip_fraction": clip_fraction,
    }


__all__ = [
    "CONTEXT",
    "CONTRACT_HEADS",
    "CONTRACT_HEAD_NAMES",
    "CONTRACT_HEAD_SIZES",
    "HEADS",
    "HEAD_NAMES",
    "HEAD_SIZES",
    "TOKEN",
    "WATCHES",
    "Masks",
    "Net",
    "advantages",
    "decode_orders",
    "encode_orders",
    "entropy",
    "features",
    "greedy",
    "head_columns",
    "head_layout",
    "head_shares",
    "log_prob",
    "masks_of",
    "ppo_loss",
    "sample",
    "token_width",
    "watch_mask",
]
