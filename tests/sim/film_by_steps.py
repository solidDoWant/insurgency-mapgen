"""The log of a play (`mapgen.sim.level1film`) of an environment that a test steps by hand."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
import numpy as np

from mapgen.sim.level1film import Film


class FilmSteps:
    """Takes the frame before the first decision now, and one after each decision with `step`."""

    def __init__(self, env: Any, entries: Sequence[tuple[str | int, str]], *, sight: bool = False) -> None:
        self.env, self.entries, self.sight = env, tuple(dict.fromkeys(entries)), sight
        self._frames: list[dict[str, Any]] = []
        self._ticks: list[int] = []
        self.step()

    def step(self) -> None:
        batch = self.env.batch
        held = {"core": batch.state, "memory": self.env.remembers}
        frame = {
            name: np.array((held[at] if isinstance(at, str) else batch.hook_state[at])[name])
            for at, name in self.entries
        }
        if self.sight:
            core = {name: np.asarray(value) for name, value in batch.state.items()}
            frame["pair_sight"] = np.asarray(jax.vmap(batch.pair_sight, in_axes=(0, None))(core, int(batch.tick)))
        self._frames.append(frame)
        self._ticks.append(int(batch.tick))

    def film(self) -> Film:
        frames = {name: np.stack([frame[name] for frame in self._frames]) for name in self._frames[0]}
        return Film(frames, np.asarray(self._ticks), None, None)


__all__ = ["FilmSteps"]
