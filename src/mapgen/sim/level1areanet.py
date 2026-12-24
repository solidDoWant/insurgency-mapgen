"""The level-1 network's reading of the area set: one attention layer over the rows of `mapgen.sim.areafeatures`.

Each learner reads up to `Level1Config.area_rows` rows (zero and masked where there is no area). One self-attention
layer, 64 wide with 4 heads, lets each area read the others; the rows hold the path lengths from the bot and to
the goal and the relative centre, so the layer can follow the map. The pooled rows and the flat part of the input
go through a two-layer MLP of 128 units. The Move head is a score for each row, so the policy picks a slot, never an
area id; the host turns the slot back into an area with `Observation.area_ids`. A masked row gets a score of
`MASKED`. The value head gives one value per learner (with `critic_width` it also reads the true team state, which no
policy head sees). With `urgency` on, a head of three logits (no mask) chooses the
urgency of the order.

The layer is permutation-equivariant: the scores follow the rows when they are reordered, because nothing in the
input names an area.

With `guns` on, the end of the flat input holds one row for each gun the bot carries (`mapgen.sim.level1guns`). Every
row goes through the same layer, the mean of the rows joins the flat part, and the switch head scores each row, so the
order of the guns changes nothing either.
"""

from __future__ import annotations

from typing import Any, Final

import flax.linen as nn
import jax.numpy as jnp

from mapgen.sim import level1guns
from mapgen.sim.level1heads import HEAD_SIZES

WIDTH: Final = 64
HEADS: Final = 4
HIDDEN: Final = 128
MASKED: Final = -1e9
URGENCY_CHOICES: Final = 3  # the length of `ordercontract.URGENCIES`


def critic_width_of(params: Any) -> int:
    """The width of the critic input that the saved `params` were trained with: the rows of the value kernel past the
    two copies of the hidden layer (0 for a net without a critic input)."""
    layers = params.get("params", params)
    rows = int(layers["value"]["kernel"].shape[0])
    return 0 if rows == HIDDEN else rows - 2 * HIDDEN


def reads_guns(params: Any) -> bool:
    """Whether the saved `params` are those of a net with `AreaNet.guns`."""
    return "gun_row" in params.get("params", params)


def _rare(_key: Any, shape: Any, dtype: Any = jnp.float32) -> Any:
    """The bias of a yes/no head whose "yes" comes about once in 3,000 decisions in a new net."""
    return jnp.asarray([0.0, -8.0], dtype).reshape(shape)


# The bias a new net starts with; 0 for the other heads. An even start would end every bot's life in its first
# decisions, so nothing else could be learned. It is a start and no rule: training moves it like any other weight.
_START: Final = {"suicide": _rare}


def head_on(name: str, *, urgency: bool, pickup: bool, switch: bool = False, gun_orders: bool = False) -> bool:
    """Whether a net with action heads has the head `name`: the urgency head only with `urgency`, the pickup head
    only with `pickup`, the weapon-switch head only with `switch`, the fire-mode, bipod, light, charge and
    sights heads only with `gun_orders`, every other head always."""
    if name == "urgency":
        return urgency
    if name == "pickup":
        return pickup
    if name == "switch":
        return switch
    if name in {"fire_mode", "bipod", "siderail", "night_vision", "charge", "sights", "suicide"}:
        return gun_orders
    return True


class AreaNet(nn.Module):
    """Scores for the rows of the area set (R x L x rows) and a value (R x L)."""

    width: int = WIDTH
    heads: int = HEADS
    hidden: int = HIDDEN
    # Adds the Urgency head: logits over `ordercontract.URGENCIES` (no mask), returned as a third output.
    urgency: bool = False
    # Adds the heads of `mapgen.sim.level1heads` (speed, stance, aim, fire, primitive, reload, throw and, with
    # `urgency`, urgency): the third output is then a dict of logits by head name, in place of the urgency array.
    action_heads: bool = False
    # With `action_heads`: adds the pickup head of `mapgen.sim.level1heads` (`Level1Config.contract`).
    pickup: bool = False
    # With `action_heads`: adds the weapon-switch head of `mapgen.sim.level1heads` (`Level1Config.secondary_gun`).
    switch: bool = False
    # With `action_heads`: adds the fire-mode, bipod, light and sights heads of `mapgen.sim.level1heads`
    # (`Level1Config.contract`).
    gun_orders: bool = False
    # The end of the flat input holds the rows of the bot's guns (`Level1Config.sees_guns`). The switch head needs them.
    guns: bool = False
    # The width of the critic's own input (0: none). The value head then reads it next to the hidden layer, and a second
    # copy of the hidden layer times the last column: how much a reward at the end of the round counts now. What that
    # reward will be depends on the state, so the value needs the product. The policy heads read the hidden layer only.
    critic_width: int = 0

    @nn.compact
    def __call__(self, areas: Any, mask: Any, flat: Any, critic: Any = None) -> tuple[Any, ...]:
        """`areas` is R x L x rows x features, `mask` R x L x rows (true for a real row), `flat` R x L x D. `critic`
        is R x L x `critic_width`, used by the value only; None (a policy playing) reads zeros."""
        x = nn.relu(nn.Dense(self.width)(areas))
        keep = (mask[..., None, :] & mask[..., :, None])[..., None, :, :]  # R x L x 1 x rows x rows
        attended = nn.MultiHeadDotProductAttention(num_heads=self.heads)(x, x, mask=keep)
        x = nn.LayerNorm()(x + attended)
        x = nn.LayerNorm()(x + nn.relu(nn.Dense(self.width)(x)))
        weight = mask[..., None].astype(x.dtype)
        pooled = (x * weight).sum(axis=-2) / jnp.maximum(weight.sum(axis=-2), 1.0)
        read = [pooled, flat]
        carried = None
        if self.guns:
            rest, gun_rows, gun_mask = level1guns.split_tail(flat)
            carried = nn.relu(nn.Dense(self.width, name="gun_row")(gun_rows))
            real = gun_mask[..., None].astype(carried.dtype)
            read = [pooled, rest, (carried * real).sum(axis=-2) / jnp.maximum(real.sum(axis=-2), 1.0)]
        h = nn.relu(nn.Dense(self.hidden)(jnp.concatenate(read, axis=-1)))
        h = nn.relu(nn.Dense(self.hidden)(h))
        row = nn.Dense(self.width)(h)[..., None, :] + x
        scores = nn.Dense(1, name="slot")(nn.relu(row))[..., 0]
        if self.critic_width:
            seen = jnp.zeros((*h.shape[:-1], self.critic_width), h.dtype) if critic is None else critic
            value = nn.Dense(1, name="value")(jnp.concatenate([h, seen, h * seen[..., -1:]], axis=-1))[..., 0]
        else:
            value = nn.Dense(1, name="value")(h)[..., 0]
        scored = jnp.where(mask, scores, MASKED)
        if self.action_heads:
            on = {"urgency": self.urgency, "pickup": self.pickup, "switch": self.switch, "gun_orders": self.gun_orders}
            names = [n for n in HEAD_SIZES if head_on(n, **on)]
            sizes = {n: 1 if n == "switch" else HEAD_SIZES[n] for n in names}
            logits = {
                n: nn.Dense(size, name=f"head_{n}", bias_init=_START.get(n, nn.initializers.zeros))(h)
                for n, size in sizes.items()
            }
            if self.switch:
                if carried is None:
                    raise ValueError("the switch head points at the gun rows: turn AreaNet.guns on")
                # "Keep" is a score of its own; every row gets one from the same layer.
                asked = nn.relu(nn.Dense(self.width, name="switch_query")(h)[..., None, :] + carried)
                points = nn.Dense(1, name="switch_row")(asked)[..., 0]
                logits["switch"] = jnp.concatenate([logits["switch"], points], axis=-1)
            return scored, value, logits
        if self.urgency:
            return scored, value, nn.Dense(URGENCY_CHOICES, name="urgency")(h)
        return scored, value


__all__ = [
    "HEADS",
    "HIDDEN",
    "MASKED",
    "URGENCY_CHOICES",
    "WIDTH",
    "AreaNet",
    "critic_width_of",
    "head_on",
    "reads_guns",
]
