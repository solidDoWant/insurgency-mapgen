"""Heard fire at level 2: what a commander learns of the sounds and shots its bots perceived.

`mapgen.sim.jaxbatch.JaxPolicies` keeps, for each team, how much of each kind of sound its living bots perceived near
each nav area, fading over a few seconds. Nothing is in it that no bot perceived. The number of areas differs from map
to map, so the commander gets the `SOUND_SLOTS` loudest areas (`loudest`): the place of each and its amount of every
kind. The bots call it out like the rest of what they report: it arrives after `report_delay`, and at
each decision the call of an area is lost with the chance `report_drop` (`SoundReports.delivered`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.jaxbatch import peek

# The kinds of sound, by column. The hook state of a kind is `area_KIND.TEAM`; a kind without one has no amount.
SOUND_KINDS: Final = ("fire", "pass", "step")
# The areas a commander hears of at once.
SOUND_SLOTS: Final = 16
# The entries of the hook state with the loudest areas of a team (`Sounds`), each as `NAME.TEAM`.
LOUDEST: Final = ("loud_place", "loud_amount")
# The stream of the loss draws, apart from the other draws of the level-2 environment.
_DROP_STREAM: Final = 9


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


def team_sounds(hook: Mapping[str, Any], team: int) -> Sounds:
    """The loudest areas of `team` now, copied from the hook state of `JaxPolicies`, which picks them in every tick."""
    return Sounds(*(np.array(peek(hook, f"{name}.{team}"), np.float32) for name in LOUDEST))


@dataclass
class SoundReports:
    """What one side's bots heard at each recent tick, oldest first."""

    heard: list[tuple[float, Sounds]] = field(default_factory=list)

    def record(self, now: float, sounds: Sounds, horizon: float) -> None:
        """Add what is heard `now`, and drop what is older than `horizon` but for the newest of it."""
        self.heard.append((now, sounds))
        while len(self.heard) > 1 and self.heard[1][0] <= horizon:
            self.heard.pop(0)

    def delivered(self, now: float, delay: float, drop: float, entropy: list[int]) -> Sounds:
        """What the bots heard `delay` seconds ago, less the areas whose call was lost, each with the chance `drop`
        drawn from `entropy`; nothing before the first of it."""
        at = next((i for i, (t, _) in reversed([*enumerate(self.heard)]) if t <= now - delay + 1e-6), None)
        if at is None:
            return Sounds(*(jnp.zeros_like(a) for a in self.heard[0][1]))
        old = Sounds(*map(jnp.asarray, self.heard[at][1]))
        if drop <= 0.0:
            return old
        rng = np.random.default_rng(np.random.SeedSequence([*entropy, _DROP_STREAM]))
        kept = jnp.asarray(rng.random(old.place.shape[:2]) >= drop)[..., None]
        return Sounds(*(jnp.where(kept, a, 0.0) for a in old))

    def save(self, arrays: dict[str, np.ndarray[Any, Any]], prefix: str) -> list[float]:
        """Write the arrays under `prefix`, and return their times for `load`."""
        for i, (_, sounds) in enumerate(self.heard):
            arrays.update({f"{prefix}.{i}.{name}": np.asarray(a) for name, a in sounds._asdict().items()})
        return [t for t, _ in self.heard]

    def load(self, arrays: Mapping[str, np.ndarray[Any, Any]], prefix: str, times: list[float]) -> None:
        self.heard = [
            (float(t), Sounds(*(jnp.asarray(arrays[f"{prefix}.{i}.{name}"]) for name in Sounds._fields)))
            for i, t in enumerate(times)
        ]


__all__ = ["LOUDEST", "SOUND_KINDS", "SOUND_SLOTS", "SoundReports", "Sounds", "all_kinds", "loudest", "team_sounds"]
