"""Heard fire at level 2: what a commander learns of the sounds and shots its bots perceived.

`mapgen.sim.jaxbatch.JaxPolicies` keeps, for each team, how much of each kind of sound its living bots perceived near
each nav area, fading over a few seconds. Nothing is in it that no bot perceived. The number of areas differs from map
to map, so the commander gets the `SOUND_SLOTS` loudest areas (`loudest`): the place of each and its amount of every
kind. The bots call it out like the rest of what they report: it arrives after `report_delay`, and at
each decision the call of an area is lost with the chance `report_drop` (`mapgen.sim.level2reports`).
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp

# The kinds of sound, by column. The hook state of a kind is `area_KIND.TEAM`; a kind without one has no amount.
SOUND_KINDS: Final = ("fire", "pass", "step")
# The areas a commander hears of at once.
SOUND_SLOTS: Final = 16
# The entries of the hook state with the loudest areas of a team (`Sounds`), each as `NAME.TEAM`.
LOUDEST: Final = ("loud_place", "loud_amount")


class Sounds(NamedTuple):
    """The loudest areas of each of R rounds, loudest first. A slot without sound holds zeros."""

    place: Any  # R x SOUND_SLOTS x 3: the center of the area
    amount: Any  # R x SOUND_SLOTS x len(SOUND_KINDS)


@jax.jit
def loudest(amounts: Any, centers: Any) -> Sounds:
    """The areas with the largest sum over the kinds, of `amounts` (R x areas x kinds) at `centers` (areas x 3)."""
    total = amounts.sum(axis=-1)
    count = min(SOUND_SLOTS, total.shape[1])
    top, at = jax.lax.top_k(total, count)
    heard = (top > 0.0)[..., None]
    pad = partial(jnp.pad, pad_width=((0, 0), (0, SOUND_SLOTS - count), (0, 0)))
    place = jnp.where(heard, centers[at], 0.0)
    amount = jnp.where(heard, jnp.take_along_axis(amounts, at[..., None], axis=1), 0.0)
    return Sounds(pad(place), pad(amount))


def all_kinds(heard: Mapping[str, Any], team: int) -> Any:
    """What `team` hears in every area (... x areas x kinds), from the entries `area_KIND.TEAM`; 0 for a kind that is
    not kept."""
    kinds = [heard.get(f"area_{kind}.{team}") for kind in SOUND_KINDS]
    some = next(k for k in kinds if k is not None)
    return jnp.stack([jnp.zeros_like(some) if k is None else k for k in kinds], axis=-1)


__all__ = ["LOUDEST", "SOUND_KINDS", "SOUND_SLOTS", "Sounds", "all_kinds", "loudest"]
