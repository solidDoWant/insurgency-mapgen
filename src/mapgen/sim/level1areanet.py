"""The level-1 network's reading of the area set: one attention layer over the rows of `mapgen.sim.areafeatures`.

Each learner reads up to `Level1Config.area_rows` rows (zero and masked where there is no area). One self-attention
layer, 64 wide with 4 heads, lets each area read the others; the rows hold the path lengths from the bot and to
the goal and the relative centre, so the layer can follow the map. The pooled rows and the flat part of the input
go through a two-layer MLP of 128 units. The Move head is a score for each row, so the policy picks a slot, never an
area id; the host turns the slot back into an area with `Observation.area_ids`. A masked row gets a score of
`MASKED`. The value head gives one value per learner.

The layer is permutation-equivariant: the scores follow the rows when they are reordered, because nothing in the
input names an area.
"""

from __future__ import annotations

from typing import Any, Final

import flax.linen as nn
import jax.numpy as jnp

WIDTH: Final = 64
HEADS: Final = 4
HIDDEN: Final = 128
MASKED: Final = -1e9


class AreaNet(nn.Module):
    """Scores for the rows of the area set (R x L x rows) and a value (R x L)."""

    width: int = WIDTH
    heads: int = HEADS
    hidden: int = HIDDEN

    @nn.compact
    def __call__(self, areas: Any, mask: Any, flat: Any) -> tuple[Any, Any]:
        """`areas` is R x L x rows x features, `mask` R x L x rows (true for a real row), `flat` R x L x D."""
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
        value = nn.Dense(1, name="value")(h)[..., 0]
        return jnp.where(mask, scores, MASKED), value


__all__ = ["HEADS", "HIDDEN", "MASKED", "WIDTH", "AreaNet"]
