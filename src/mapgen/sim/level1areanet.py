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
import jax
import jax.numpy as jnp

from mapgen.sim import level1guns
from mapgen.sim.level1heads import HEAD_SIZES
from mapgen.sim.rl_norm import PopArtState, popart_denormalize, symlog, twohot_decode
from mapgen.sim.rl_rnn import GRUCellBlock, init_gru_carry

WIDTH: Final = 64
HEADS: Final = 4
HIDDEN: Final = 128
MASKED: Final = -1e9
URGENCY_CHOICES: Final = 3  # the length of `ordercontract.URGENCIES`


def critic_width_of(params: Any, hidden: int = HIDDEN) -> int:
    """The width of the critic input that the saved `params` were trained with: the rows of the value kernel past the
    two copies of the hidden layer (0 for a net without a critic input)."""
    layers = params.get("params", params)
    base = reads_gru(params) or hidden
    rows = int(layers["value"]["kernel"].shape[0])
    return 0 if rows == base else rows - 2 * base


def reads_gru(params: Any) -> int:
    """The hidden width of the compact GRU cell in `params`, or 0 when the net has none."""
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
    # Compact GRU hidden size placed after the MLP encoder (0: feedforward only).
    gru_hidden: int = 0
    # Compress continuous area and flat observations with `rl_norm.symlog` before encoding.
    symlog_obs: bool = False
    # Number of two-hot symlog bins for the value head (0: scalar value prediction).
    value_bins: int = 0
    twohot_low: float = -20.0
    twohot_high: float = 20.0

    def init_carry(self, batch_shape: tuple[int, ...], dtype: Any = jnp.float32) -> jax.Array:
        """Allocate a zero-initialized GRU hidden state matching `batch_shape`."""
        size = max(self.gru_hidden, 0)
        flat = 1
        for dim in batch_shape:
            flat *= dim
        return init_gru_carry(flat, size, dtype=dtype).reshape((*batch_shape, size))

    def _run_gru(self, h: Any, carry: Any, prev_done: Any) -> tuple[Any, Any]:
        lead = h.shape[:-1]
        flat_n = 1
        for dim in lead:
            flat_n *= dim
        c_in = (
            init_gru_carry(flat_n, self.gru_hidden, dtype=h.dtype)
            if carry is None
            else jnp.asarray(carry, dtype=h.dtype).reshape((flat_n, self.gru_hidden))
        )
        d_in = (
            jnp.zeros((flat_n,), dtype=jnp.bool_)
            if prev_done is None
            else jnp.asarray(prev_done, dtype=jnp.bool_).reshape((flat_n,))
        )
        c_out, h_out = GRUCellBlock(hidden_size=self.gru_hidden, name="gru")(
            c_in, h.reshape((flat_n, h.shape[-1])), d_in
        )
        return c_out.reshape((*lead, self.gru_hidden)), h_out.reshape((*lead, self.gru_hidden))

    @nn.compact
    def __call__(  # noqa: PLR0917
        self,
        areas: Any,
        mask: Any,
        flat: Any,
        critic: Any = None,
        carry: Any = None,
        prev_done: Any = None,
        *,
        return_carry: bool = False,
    ) -> tuple[Any, ...]:
        """`areas` is R x L x rows x features, `mask` R x L x rows (true for a real row), `flat` R x L x D. `critic`
        is R x L x `critic_width`, used by the value only; None (a policy playing) reads zeros. When `gru_hidden > 0`,
        `carry` (`*lead, gru_hidden`) is reset wherever `prev_done` is True."""
        areas_in = jnp.where(mask[..., None], symlog(areas).astype(areas.dtype), 0.0) if self.symlog_obs else areas
        flat_in = symlog(flat).astype(flat.dtype) if self.symlog_obs else flat
        x = nn.relu(nn.Dense(self.width)(areas_in))
        keep = (mask[..., None, :] & mask[..., :, None])[..., None, :, :]  # R x L x 1 x rows x rows
        attended = nn.MultiHeadDotProductAttention(num_heads=self.heads)(x, x, mask=keep)
        x = nn.LayerNorm()(x + attended)
        x = nn.LayerNorm()(x + nn.relu(nn.Dense(self.width)(x)))
        weight = mask[..., None].astype(x.dtype)
        pooled = (x * weight).sum(axis=-2) / jnp.maximum(weight.sum(axis=-2), 1.0)
        read = [pooled, flat_in]
        carried = None
        if self.guns:
            rest, gun_rows, gun_mask = level1guns.split_tail(flat_in)
            carried = nn.relu(nn.Dense(self.width, name="gun_row")(gun_rows))
            real = gun_mask[..., None].astype(carried.dtype)
            read = [pooled, rest, (carried * real).sum(axis=-2) / jnp.maximum(real.sum(axis=-2), 1.0)]
        h = nn.relu(nn.Dense(self.hidden)(jnp.concatenate(read, axis=-1)))
        h = nn.relu(nn.Dense(self.hidden)(h))
        new_carry: Any = None
        if self.gru_hidden > 0:
            new_carry, h = self._run_gru(h, carry, prev_done)
        row = nn.Dense(self.width)(h)[..., None, :] + x
        scores = nn.Dense(1, name="slot")(nn.relu(row))[..., 0]
        v_features = self.value_bins if self.value_bins > 0 else 1
        if self.critic_width:
            seen = jnp.zeros((*h.shape[:-1], self.critic_width), h.dtype) if critic is None else critic
            raw_value = nn.Dense(v_features, name="value")(jnp.concatenate([h, seen, h * seen[..., -1:]], axis=-1))
        else:
            raw_value = nn.Dense(v_features, name="value")(h)
        value = raw_value if self.value_bins > 0 else raw_value[..., 0]
        scored = jnp.where(mask, scores, MASKED)
        outputs: tuple[Any, ...]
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
            outputs = (scored, value, logits)
        elif self.urgency:
            outputs = (scored, value, nn.Dense(URGENCY_CHOICES, name="urgency")(h))
        else:
            outputs = (scored, value)
        return (*outputs, new_carry) if (return_carry and self.gru_hidden > 0) else outputs


__all__ = [
    "HEADS",
    "HIDDEN",
    "MASKED",
    "URGENCY_CHOICES",
    "WIDTH",
    "AreaNet",
    "critic_width_of",
    "decode_value",
    "head_on",
    "reads_gru",
    "reads_guns",
]
