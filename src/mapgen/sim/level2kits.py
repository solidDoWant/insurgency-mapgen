"""The kit head of the level-2 commander: it picks the class and the kit of each of its bots.

The head is a network of its own, beside the commander's (`mapgen.sim.level2policy.Net`). Its weights are the entry
``kit_head`` of the commander's parameters in every stage, so each level-2 checkpoint has one layout. Only the last
stage (`mapgen.sim.level2env.KIT_STAGE`) asks it and trains it.

It is asked for a bot before the bot's next life: at the first spawn, at each death, and when the bot is sent to the
place where its side resupplies. The bot wears the kit at its next spawn or resupply, whichever comes first.

What it reads (`seen`): the commander's own inputs, as the bot's token, the mean of its living teammates' tokens (their
kits are in there), the mean of the known enemies and the context; and the supply points of the round. The items are
their stats, their cost and the slot row they fill, never a name (`mapgen.sim.kit_items`).

What it chooses: first a class with a free squad slot, for one bot after the other, so that two bots never take the last
slot. Then one item at a time, or "done". Each choice sees the cart so far and the points left. Illegal choices are
masked.

Its training has its own log-probability, value and advantage. One decision is one life: its return is the reward from
the choice to the bot's next choice, and then the value of that one (`returns`). The reward is the commander's, outcomes
only. No term counts a class, an item or a kit.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Final, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import kit_items
from mapgen.sim.explosive_use import ALL_KINDS
from mapgen.sim.kit_items import DONE, MAX_CHOICES, POINTS, Cart, Items, Shop
from mapgen.sim.level2env import KitRequest
from mapgen.sim.level2policy import CONTEXT, ENEMY_TOKEN, Inputs, features, token_width

KIT_HEAD: Final = "kit_head"
_NEG: Final = -1e9
_COUNT: Final = 4.0


def seen_width(*, kit_stats: bool) -> int:
    return 2 * token_width(kit_stats=kit_stats) + ENEMY_TOKEN + CONTEXT


def seen(inputs: Inputs, alive: Any) -> Any:
    """R x P x `seen_width`: what the head reads of the commander's inputs for each bot."""
    tokens, context, enemies = inputs.tokens, inputs.context, inputs.enemies
    rounds, players = alive.shape
    # The bot's own token is no teammate.
    mates = (alive[:, None, :] & ~jnp.eye(players, dtype=bool)[None]).astype(jnp.float32)
    team = mates @ tokens / jnp.maximum(mates.sum(-1, keepdims=True), 1.0)
    known = (enemies[..., 0] > 0).astype(jnp.float32)
    foes = (enemies * known[..., None]).sum(1) / jnp.maximum(known.sum(1, keepdims=True), 1.0)

    def each(x: Any) -> Any:
        return jnp.broadcast_to(x[:, None], (rounds, players, x.shape[-1]))

    return jnp.concatenate([tokens, team, each(foes), each(context)], axis=-1)


class Shelf(NamedTuple):
    """The items as the network sees them: the same for every bot and every choice."""

    items: Any  # N x width
    upgrades: Any  # G x U x width
    classes: Any  # C x width, the mean of what the class may buy
    slots: Any  # C x S x width, the mean of what fills the slot


class KitNet(nn.Module):
    """The network of the kit head. `Items` gives the shop, so its size is no part of the weights."""

    width: int = 64

    def setup(self) -> None:
        self.item_in, self.item_out = nn.Dense(self.width), nn.Dense(self.width)
        self.see, self.think, self.value = nn.Dense(self.width), nn.Dense(self.width), nn.Dense(1)
        self.class_query = nn.Dense(self.width)
        self.cart_in, self.points_in, self.slot_in = nn.Dense(self.width), nn.Dense(self.width), nn.Dense(self.width)
        self.query, self.slot_query = nn.Dense(self.width), nn.Dense(self.width)
        self.change_query, self.item_bias = nn.Dense(self.width), nn.Dense(1)

    def shelf(self, items: Items) -> Shelf:
        fixed = self.item_out(nn.relu(self.item_in(items.features)))
        upgrades = self.item_out(nn.relu(self.item_in(items.upgrade_features)))
        legal = items.legal.astype(jnp.float32)
        classes = legal @ fixed / jnp.maximum(legal.sum(1, keepdims=True), 1.0)
        fills = legal[:, None] * items.from_place[..., 0].T[None]  # C x S x N
        slots = fills @ fixed / jnp.maximum(fills.sum(-1, keepdims=True), 1.0)
        return Shelf(fixed, upgrades, classes, slots)

    def look(self, x: Any, budget: Any) -> tuple[Any, Any]:
        """What the head makes of the situation of each bot, and the value of its next life. Any leading axes."""
        points = (budget / POINTS).astype(jnp.float32)[..., None]
        h = nn.relu(self.think(nn.relu(self.see(jnp.concatenate([x, points], axis=-1)))))
        return h, self.value(h)[..., 0]

    def class_logits(self, shelf: Shelf, h: Any, free: Any) -> Any:
        """The classes, with those that have no free squad slot masked."""
        logits = self.class_query(h) @ shelf.classes.T / jnp.sqrt(self.width)
        return jnp.where(free, logits, _NEG)

    def choice_logits(self, items: Items, shelf: Shelf, h: Any, cart: Cart) -> Any:
        """The choices of one cart, with the illegal ones masked."""
        places, held = kit_items.capacity(items, cart), kit_items.filled(items, cart)
        guns = jnp.maximum(cart.guns, 0)
        on_place = shelf.upgrades[guns]  # MAX_GUNS x U x width
        bought = cart.counts @ shelf.items + (cart.upgrades[..., None] * on_place).sum((0, 1))
        left = kit_items.points_left(items, cart).astype(jnp.float32) / POINTS
        # A slot is how many places it has, how many are filled, and what goes there. It has no name.
        slots = shelf.slots[cart.klass] + self.slot_in(jnp.stack([places, held], axis=-1).astype(jnp.float32) / _COUNT)
        z = nn.relu(
            h
            + self.cart_in(bought)
            + self.points_in(jnp.stack([left, cart.filling.astype(jnp.float32)]))
            + slots.mean(0)
        )
        scale = jnp.sqrt(jnp.asarray(self.width, jnp.float32))
        query = self.query(z) / scale
        of_slot, of_change = slots @ self.slot_query(z) / scale, slots @ self.change_query(z) / scale
        weapon = items.from_place[..., 0].astype(jnp.float32)
        fixed = shelf.items @ query + weapon @ of_slot + items.change.astype(jnp.float32) @ of_change
        fixed = fixed + self.item_bias(shelf.items)[..., 0]
        ups = on_place @ query + self.item_bias(on_place)[..., 0]
        return jnp.where(kit_items.mask(items, cart), jnp.concatenate([fixed, ups.reshape(-1)]), _NEG)

    def __call__(self, items: Items, x: Any, budget: Any) -> Any:
        """Every layer once, to make the weights."""
        shelf = self.shelf(items)
        h, value = self.look(x, budget)
        cart = kit_items.start(items, 0, budget)
        free = jnp.ones(items.seats.shape[0], bool)
        return self.class_logits(shelf, h, free), self.choice_logits(items, shelf, h, cart), value


def initial(net: KitNet, items: Items, key: Any, *, kit_stats: bool) -> Any:
    """The weights of an untrained head, as the entry `KIT_HEAD` holds them."""
    x = jnp.zeros(seen_width(kit_stats=kit_stats), jnp.float32)
    return net.init(key, items, x, jnp.asarray(0, jnp.int32))["params"]


def weights(params: Any) -> Any:
    """The head's variables in the commander's parameters."""
    return {"params": params["params"][KIT_HEAD]}


class Chosen(NamedTuple):
    """The decisions of one call: R x P, and the axis of each array."""

    klass: Any
    choices: Any  # x MAX_CHOICES; `DONE` after the end
    logp: Any
    value: Any
    free: Any  # x C, the classes that each bot could take


def _pick(key: Any, logits: Any, explore: bool) -> Any:
    return jax.random.categorical(key, logits) if explore else jnp.argmax(logits, axis=-1)


def _logp(logits: Any, choice: Any) -> Any:
    return jnp.take_along_axis(jax.nn.log_softmax(logits), choice[..., None], axis=-1)[..., 0]


@partial(jax.jit, static_argnames=("net", "explore"))
def choose(  # noqa: PLR0917
    net: KitNet, params: Any, items: Items, x: Any, budget: Any, ask: Any, free: Any, key: Any, explore: bool
) -> Chosen:
    """The class and the kit of every bot of a side. `x` is `seen`, `budget` (R x P) the supply points, `ask` (R x P)
    who gets a new kit and `free` (R x C) the free squad slots of each class. A bot that is not asked takes no slot, and
    its row means nothing."""
    shelf = net.apply(params, items, method="shelf")
    h, value = net.apply(params, x, budget, method="look")
    class_key, kit_key = jax.random.split(key)
    rounds, players = ask.shape

    def seat(left: Any, bot: Any) -> tuple[Any, Any]:
        at, k = bot
        has = left > 0
        logits = net.apply(params, shelf, h[:, at], has, method="class_logits")
        klass = _pick(k, logits, explore)
        taken = jax.nn.one_hot(klass, left.shape[-1], dtype=left.dtype) * ask[:, at, None]
        return left - taken, (klass, has, _logp(logits, klass))

    _, (klass, has, class_logp) = jax.lax.scan(
        seat, jnp.asarray(free, jnp.int32), (jnp.arange(players), jax.random.split(class_key, players))
    )
    klass, has, class_logp = klass.T, has.transpose(1, 0, 2), class_logp.T

    def kit(h_: Any, klass_: Any, budget_: Any, key_: Any) -> tuple[Any, Any]:
        def step(cart: Cart, k: Any) -> tuple[Cart, tuple[Any, Any]]:
            logits = net.apply(params, items, shelf, h_, cart, method="choice_logits")
            # Nothing is legal in a finished cart: "done" fills the rest of the row, with a log-probability of 0.
            choice = jnp.where(cart.finished, DONE, _pick(k, logits, explore))
            logp = jnp.where(cart.finished, 0.0, _logp(logits, choice))
            return kit_items.take(items, cart, choice), (choice, logp)

        keys = jax.random.split(key_, MAX_CHOICES)
        _, (choices, logp) = jax.lax.scan(step, kit_items.start(items, klass_, budget_), keys)
        return choices, logp.sum()

    keys = jax.random.split(kit_key, (rounds, players))
    choices, kit_logp = jax.vmap(jax.vmap(kit))(h, klass, budget, keys)
    return Chosen(klass.astype(jnp.int32), choices.astype(jnp.int32), class_logp + kit_logp, value, has)


@partial(jax.jit, static_argnames=("net",))
def values(net: KitNet, params: Any, x: Any, budget: Any) -> Any:
    """The value of a new kit in each situation."""
    return net.apply(params, x, budget, method="look")[1]


# --- the commander -------------------------------------------------------------------------------------------


KitPolicy = Callable[[KitRequest], Chosen]


@dataclass(frozen=True)
class KitCommander:
    """A commander that also chooses kits: `orders` leads the bots as before, `kits` answers each `KitRequest`."""

    orders: Any
    kits: KitPolicy

    def __call__(self, obs: Any) -> Any:
        return self.orders(obs)


def policy_of(  # noqa: PLR0917
    net: KitNet, params: Any, shop: Shop, limit: float, key: Any = None, calls: list[dict[str, Any]] | None = None
) -> KitPolicy:
    """The head as a policy for kits. `params` are the commander's and `limit` is the round's time limit (`features`).
    Without a `key` it takes its best choice each time. `calls` gets what each call saw and chose, for the update."""
    own, count = weights(params), 0

    def policy(request: KitRequest) -> Chosen:
        nonlocal count
        x = seen(features(request.inputs, limit), request.inputs.alive)
        k = jax.random.key(0) if key is None else jax.random.fold_in(key, count)
        count += 1
        out = choose(net, own, shop.items, x, request.budget, request.ask, request.free, k, key is not None)
        if calls is not None:
            row = {"seen": x, "budget": request.budget, "ask": request.ask, **out._asdict()}
            calls.append({name: np.asarray(v) for name, v in row.items()})
        return out

    return policy


def training_rows(  # noqa: PLR0917
    calls: Sequence[Mapping[str, np.ndarray[Any, Any]]],
    at: Sequence[int],
    rewards: np.ndarray[Any, Any],
    last: np.ndarray[Any, Any],
    gamma: float,
    lam: float,
) -> dict[str, np.ndarray[Any, Any]]:
    """The decisions of one rollout, one row each. `at` is the second (a row of `rewards`) that each call began."""
    asked, value = np.zeros(rewards.shape, bool), np.zeros(rewards.shape)
    for s, call in zip(at, calls, strict=True):
        asked[s], value[s] = call["ask"], np.where(call["ask"], call["value"], 0.0)
    advantage, target = returns(rewards, asked, value, last, gamma, lam)
    names = ("seen", "budget", "klass", "choices", "free", "logp")
    out = {k: np.concatenate([call[k][call["ask"]] for call in calls]) for k in names}
    for name, table in (("advantage", advantage), ("target", target)):
        out[name] = np.concatenate([table[s][call["ask"]] for s, call in zip(at, calls, strict=True)]).astype(
            np.float32
        )
    return out


def fixed_kits(shop: Shop, klass: int, names: Sequence[str]) -> KitPolicy:
    """A policy that always buys the same: the items of `names` in their order, each that the points pay for. An upgrade
    goes on the last gun bought before it. For tests and measurements."""

    def choice_of(cart: Cart, name: str) -> int:
        if name in shop.names:
            return shop.names.index(name)
        guns = int((np.asarray(cart.guns) >= 0).sum())
        return len(shop.names) + (max(guns, 1) - 1) * len(shop.upgrades) + shop.upgrades.index(name)

    def cart_of(budget: int) -> np.ndarray[Any, Any]:
        cart, row, left = kit_items.start(shop.items, klass, budget), list[int](), list(names)
        # First the gear that changes slots, then the rest.
        for _ in range(2):
            for name in tuple(left):
                choice = choice_of(cart, name)
                if bool(kit_items.mask(shop.items, cart)[choice]):
                    cart = kit_items.take(shop.items, cart, choice)
                    row.append(choice)
                    left.remove(name)
            cart = kit_items.take(shop.items, cart, DONE)
            row.append(DONE)
        return np.asarray(row + [DONE] * (MAX_CHOICES - len(row)), np.int32)

    kept: dict[int, np.ndarray[Any, Any]] = {}

    def policy(request: KitRequest) -> Chosen:
        for points in np.unique(request.budget):
            kept.setdefault(int(points), cart_of(int(points)))
        shape = request.ask.shape
        choices = np.stack([[kept[int(b)] for b in row] for row in request.budget])
        zero = np.zeros(shape, np.float32)
        free = np.ones((*shape, len(shop.classes)), bool)
        return Chosen(np.full(shape, klass, np.int32), choices, zero, zero, free)

    return policy


def shop_of(kinds: Sequence[str] = ALL_KINDS) -> Shop:
    return kit_items.live(tuple(kinds))


# --- training ------------------------------------------------------------------------------------------------


def returns(  # noqa: PLR0917
    rewards: np.ndarray[Any, Any],
    asked: np.ndarray[Any, Any],
    value: np.ndarray[Any, Any],
    last: np.ndarray[Any, Any],
    gamma: float,
    lam: float,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """The advantage and the target of each decision (S x R x P; 0 where `asked` is false). `rewards` (S x R x P) is the
    reward of each second, `asked` marks the seconds that began with a decision of the bot, `value` holds the head's
    value there, and `last` (R x P) the value of the state after the last second. A decision lasts to the bot's next
    one: generalised advantage estimation over these steps."""
    advantage, target = np.zeros_like(rewards), np.zeros_like(rewards)
    ahead, carry = np.array(last, float), np.zeros_like(last, float)  # the discounted future of a decision made now
    since = np.zeros_like(ahead)  # the rewards since then
    gone = np.ones_like(ahead)  # the discount from now to the next decision
    for s in range(len(rewards) - 1, -1, -1):
        since, gone = rewards[s] + gamma * since, gamma * gone
        delta = since + gone * ahead - value[s]
        gain = delta + gone * lam * carry
        now = asked[s]
        advantage[s], target[s] = np.where(now, gain, 0.0), np.where(now, gain + value[s], 0.0)
        ahead, carry = np.where(now, value[s], ahead), np.where(now, gain, carry)
        since, gone = np.where(now, 0.0, since), np.where(now, 1.0, gone)
    return advantage, target


def evaluate(net: KitNet, params: Any, items: Items, batch: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    """The log-probability, the entropy and the value of each decision of `batch` under `params` (B each)."""
    shelf = net.apply(params, items, method="shelf")
    h, value = net.apply(params, batch["seen"], batch["budget"], method="look")

    def entropy(logits: Any) -> Any:
        logp = jax.nn.log_softmax(logits)
        p = jnp.exp(logp)
        return -(p * jnp.where(p > 0, logp, 0.0)).sum(-1)

    logits = net.apply(params, shelf, h, batch["free"], method="class_logits")
    class_logp, class_entropy = _logp(logits, batch["klass"]), entropy(logits)

    def kit(h_: Any, klass: Any, budget: Any, choices: Any) -> tuple[Any, Any]:
        @jax.checkpoint
        def step(cart: Cart, choice: Any) -> tuple[Cart, tuple[Any, Any]]:
            row = net.apply(params, items, shelf, h_, cart, method="choice_logits")
            row = jnp.asarray(row) * ~cart.finished
            logp, spread = _logp(row, choice), entropy(row)
            live = ~cart.finished
            return kit_items.take(items, cart, choice), (jnp.where(live, logp, 0.0), jnp.where(live, spread, 0.0))

        _, (logp, spread) = jax.lax.scan(step, kit_items.start(items, klass, budget), choices)
        return logp.sum(), spread.sum()

    kit_logp, kit_entropy = jax.vmap(kit)(h, batch["klass"], batch["budget"], batch["choices"])
    return class_logp + kit_logp, class_entropy + kit_entropy, value


def loss(  # noqa: PLR0917
    net: KitNet,
    params: Any,
    items: Items,
    batch: Mapping[str, Any],
    clip: float,
    value_coef: float,
    entropy_coef: float,
) -> tuple[Any, dict[str, Any]]:
    """The clipped PPO objective of the head over a batch of decisions; ``weight`` is 0 for a filler row."""
    logp, spread, value = evaluate(net, params, items, batch)
    w = batch["weight"]
    norm = jnp.maximum(w.sum(), 1.0)
    ratio = jnp.exp(logp - batch["logp"])
    gain = batch["advantage"]
    policy = -(jnp.minimum(ratio * gain, jnp.clip(ratio, 1.0 - clip, 1.0 + clip) * gain) * w).sum() / norm
    critic = ((value - batch["target"]) ** 2 * w).sum() / norm
    ent = (spread * w).sum() / norm
    return policy + value_coef * critic - entropy_coef * ent, {
        "kit_policy": policy,
        "kit_value_loss": critic,
        "kit_entropy": ent,
        "kit_approx_kl": ((batch["logp"] - logp) * w).sum() / norm,
    }


def training_batch(rows: Mapping[str, np.ndarray[Any, Any]]) -> dict[str, Any]:
    """The decisions of an update with normalised advantages, filled up to a power of two: a new count of decisions
    then seldom needs a new compile."""
    count = len(rows["logp"])
    size = 2 ** int(np.ceil(np.log2(max(count, 1))))
    out = {k: np.concatenate([v, np.repeat(v[:1], size - count, axis=0)]) for k, v in rows.items()}
    gain = rows["advantage"]
    out["advantage"] = (out["advantage"] - gain.mean()) / (gain.std() + 1e-6)
    out["weight"] = (np.arange(size) < count).astype(np.float32)
    return {k: jnp.asarray(v) for k, v in out.items()}


__all__ = [
    "KIT_HEAD",
    "Chosen",
    "KitCommander",
    "KitNet",
    "KitPolicy",
    "choose",
    "evaluate",
    "fixed_kits",
    "initial",
    "loss",
    "policy_of",
    "returns",
    "seen",
    "seen_width",
    "shop_of",
    "training_batch",
    "training_rows",
    "values",
    "weights",
]
