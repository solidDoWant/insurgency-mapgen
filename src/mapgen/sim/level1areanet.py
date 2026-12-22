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
"""

from __future__ import annotations

from typing import Any, Final

import flax.linen as nn
import jax.numpy as jnp

from mapgen.sim.level1heads import HEAD_SIZES

WIDTH: Final = 64
HEADS: Final = 4
HIDDEN: Final = 128
MASKED: Final = -1e9
URGENCY_CHOICES: Final = 3  # the length of `ordercontract.URGENCIES`


def critic_width_of(params: Any) -> int:
    """The width of the critic input that the saved `params` were trained with: the rows of the value kernel past the
    hidden layer (0 for a net without the team critic)."""
    layers = params.get("params", params)
    return int(layers["value"]["kernel"].shape[0]) - HIDDEN


def head_on(name: str, *, urgency: bool, pickup: bool, switch: bool = False, gun_orders: bool = False) -> bool:
    """Whether a net with action heads has the head `name`: the urgency head only with `urgency`, the pickup head
    only with `pickup`, the weapon-switch head only with `switch`, the fire-mode, bipod and light heads only
    with `gun_orders`, every other head always."""
    if name == "urgency":
        return urgency
    if name == "pickup":
        return pickup
    if name == "switch":
        return switch
    if name in {"fire_mode", "bipod", "siderail", "night_vision"}:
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
    # With `action_heads`: adds the fire-mode, bipod and light heads of `mapgen.sim.level1heads`
    # (`Level1Config.contract`).
    gun_orders: bool = False
    # The width of the critic's team input (0: none). The value head then reads it next to the hidden layer, so the
    # value head has more input rows; the policy heads read the hidden layer only.
    critic_width: int = 0

    @nn.compact
    def __call__(self, areas: Any, mask: Any, flat: Any, critic: Any = None) -> tuple[Any, ...]:
        """`areas` is R x L x rows x features, `mask` R x L x rows (true for a real row), `flat` R x L x D. `critic`
        is R x L x `critic_width`, the true team state, used by the value only; None (a policy playing) reads zeros."""
        x = nn.relu(nn.Dense(self.width)(areas))
        keep = (mask[..., None, :] & mask[..., :, None])[..., None, :, :]  # R x L x 1 x rows x rows
        attended = nn.MultiHeadDotProductAttention(num_heads=self.heads)(x, x, mask=keep)
        x = nn.LayerNorm()(x + attended)
        x = nn.LayerNorm()(x + nn.relu(nn.Dense(self.width)(x)))
        weight = mask[..., None].astype(x.dtype)
        pooled = (x * weight).sum(axis=-2) / jnp.maximum(weight.sum(axis=-2), 1.0)
        h = nn.relu(nn.Dense(self.hidden)(jnp.concatenate([pooled, flat], axis=-1)))
        h = nn.relu(nn.Dense(self.hidden)(h))
        row = nn.Dense(self.width)(h)[..., None, :] + x
        scores = nn.Dense(1, name="slot")(nn.relu(row))[..., 0]
        if self.critic_width:
            seen = jnp.zeros((*h.shape[:-1], self.critic_width), h.dtype) if critic is None else critic
            value = nn.Dense(1, name="value")(jnp.concatenate([h, seen], axis=-1))[..., 0]
        else:
            value = nn.Dense(1, name="value")(h)[..., 0]
        scored = jnp.where(mask, scores, MASKED)
        if self.action_heads:
            on = {"urgency": self.urgency, "pickup": self.pickup, "switch": self.switch, "gun_orders": self.gun_orders}
            names = [n for n in HEAD_SIZES if head_on(n, **on)]
            return scored, value, {n: nn.Dense(HEAD_SIZES[n], name=f"head_{n}")(h) for n in names}
        if self.urgency:
            return scored, value, nn.Dense(URGENCY_CHOICES, name="urgency")(h)
        return scored, value


__all__ = ["HEADS", "HIDDEN", "MASKED", "URGENCY_CHOICES", "WIDTH", "AreaNet", "critic_width_of", "head_on"]
