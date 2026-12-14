"""The learned team commander: a small attention network that gives the attackers' orders, and its training maths.

The network reads one token per attacker (alive, sees an enemy, position, skill) and one context vector (the
clock, the objective, the commander knobs and the server settings). One self-attention layer over the live
attackers lets each token see the team. Each token then has one categorical head for every part of an order
(`mapgen.sim.level2env.Orders`): group, goal area, route, posture, start delay, sync, utility and utility area.
The goal and utility areas are slots in the active objective's own areas, the list of candidate areas of the
design (a list of places, not plans); a slot that has no area, and a route the stage lacks, are masked. The
value head gives one value per attacker. Nothing in the vocabulary names a tactic.

`encode_orders` writes orders in this vocabulary (the warm start copies the scripted commander through it);
`decode_orders` turns sampled heads back into `Orders`. The loss functions are plain JAX: the behaviour-cloning
cross-entropy and the clipped PPO objective, with generalised advantage estimation over decisions.
"""

from __future__ import annotations

from typing import Any, Final, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import weapon_stats
from mapgen.sim.explosive_use import KINDS
from mapgen.sim.jaxscripted import AttackTables
from mapgen.sim.level2env import (
    KNOB_NAMES,
    KNOB_RANGES,
    SETTING_NAMES,
    UTILITY_NONE,
    CommanderObs,
    Orders,
)
from mapgen.sim.settings import SETTING_RANGES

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
HEAD_SIZES: Final = (GROUPS, SLOTS + 1, ROUTES + 1, POSTURES, DELAYS, SYNCS, UTILITIES, SLOTS + 1)
HEAD_NAMES: Final = ("group", "area", "route", "posture", "delay", "sync", "utility", "utility_area")
TOKEN: Final = 7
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

    @nn.compact
    def __call__(self, tokens: Any, context: Any, alive: Any, masks: Masks) -> tuple[tuple[Any, ...], Any]:
        ctx = nn.relu(nn.Dense(self.width)(context))[:, None, :]
        x = nn.relu(nn.Dense(self.width)(tokens)) + ctx
        keep = alive[:, None, None, :] | jnp.eye(alive.shape[1], dtype=bool)[None, None]
        attended = nn.MultiHeadDotProductAttention(num_heads=self.heads)(x, x, mask=keep)
        x = nn.LayerNorm()(x + attended)
        x = nn.LayerNorm()(x + nn.relu(nn.Dense(self.width)(x)))
        logits = []
        for name, size in zip(HEAD_NAMES, HEAD_SIZES, strict=True):
            out = nn.Dense(size, name=f"head_{name}")(x)
            if name in ("area", "utility_area"):
                out = jnp.where(masks.area[:, None, :], out, _NEG)
            elif name == "route":
                out = jnp.where(masks.route[:, None, :], out, _NEG)
            logits.append(out)
        value = nn.Dense(1, name="value")(x)[..., 0]
        return tuple(logits), value


def _settings_scale(name: str) -> float:
    r = SETTING_RANGES.get(name)
    return 1.0 if r is None else float(max(abs(r.high), 1.0))


_SETTING_SCALES: Final = np.array([_settings_scale(n) for n in SETTING_NAMES], np.float32)
_KNOB_SCALES: Final = np.array([max(abs(KNOB_RANGES[n][1]), 1.0) for n in KNOB_NAMES], np.float32)


def token_width(kit_stats: bool = False) -> int:
    """The width of a bot token: `TOKEN`, plus the kit block with `Level2Config.kit_stats`."""
    return TOKEN + (weapon_stats.KIT_WIDTH if kit_stats else 0)


def features(obs: CommanderObs, limit: float) -> tuple[Any, Any]:
    """The network inputs of an observation: tokens (R x P x TOKEN) and the context (R x CONTEXT)."""
    tokens = jnp.concatenate(
        [
            obs.alive[..., None].astype(jnp.float32),
            obs.sees_enemy[..., None].astype(jnp.float32),
            obs.position / 4096.0,
            obs.skill[..., None],
            (obs.area[..., None] >= 0).astype(jnp.float32),
            # Only with the kit-stats switch on, so the token keeps its width with it off.
            *([] if obs.kit is None else [jnp.asarray(obs.kit, jnp.float32)]),
        ],
        axis=-1,
    )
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


def _slot_of(tables: AttackTables, stage: Any, area: Any) -> Any:
    """The slot of `area` (a nav area id) among the objective's areas; 0 for none or an area not in the list."""
    zone = tables.zone[stage][:, None, :SLOTS]
    hit = (zone == area[..., None]) & (area[..., None] >= 0)
    return jnp.where(hit.any(-1), jnp.argmax(hit, axis=-1) + 1, 0)


def encode_orders(orders: Orders, tables: AttackTables, stage: Any) -> Any:
    """Orders as class indices (R x P x len(HEAD_SIZES)); anything outside the vocabulary maps to its nearest class."""
    area = _slot_of(tables, stage, orders.area)
    util_area = _slot_of(tables, stage, orders.utility_area)
    delay = jnp.clip(jnp.round(orders.start_delay / DELAY_STEP), 0, DELAYS - 1)
    cols = [
        jnp.clip(orders.group, 0, GROUPS - 1),
        area,
        jnp.clip(orders.route + 1, 0, ROUTES),
        jnp.clip(orders.posture, 0, POSTURES - 1),
        delay,
        jnp.clip(orders.sync_with + 1, 0, SYNCS - 1),
        jnp.clip(orders.utility, UTILITY_NONE, UTILITIES - 1),
        util_area,
    ]
    return jnp.stack([c.astype(jnp.int32) for c in cols], axis=-1)


def decode_orders(actions: Any, tables: AttackTables, stage: Any) -> Orders:
    """The orders of class indices."""
    zone = tables.zone[stage][:, None, :]

    def area_of(slot: Any) -> Any:
        picked = jnp.take_along_axis(
            jnp.broadcast_to(zone, (*slot.shape, zone.shape[-1])), jnp.clip(slot - 1, 0, None)[..., None], axis=-1
        )[..., 0]
        return jnp.where(slot > 0, picked, -1).astype(jnp.int32)

    a = actions
    return Orders(
        a[..., 0].astype(jnp.int32),
        area_of(a[..., 1]),
        (a[..., 2] - 1).astype(jnp.int32),
        a[..., 3].astype(jnp.int32),
        (a[..., 4] * DELAY_STEP).astype(jnp.float32),
        (a[..., 5] - 1).astype(jnp.int32),
        a[..., 6].astype(jnp.int32),
        area_of(a[..., 7]),
    )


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


def clone_loss(logits: tuple[Any, ...], target: Any, weight: Any) -> Any:
    """Mean cross-entropy of the scripted classes over the heads, weighted per round and attacker."""
    total = -log_prob(logits, target)
    return (total * weight).sum() / jnp.maximum(weight.sum(), 1.0)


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
    "HEAD_NAMES",
    "HEAD_SIZES",
    "TOKEN",
    "Masks",
    "Net",
    "advantages",
    "clone_loss",
    "decode_orders",
    "encode_orders",
    "entropy",
    "features",
    "greedy",
    "log_prob",
    "masks_of",
    "ppo_loss",
    "sample",
    "token_width",
]
