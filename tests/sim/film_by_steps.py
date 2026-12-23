"""The log of a play (`mapgen.sim.level1film`) of an environment that a test steps by hand."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
import numpy as np

from mapgen.sim.level1film import Film


class FilmSteps:
    """Takes the frame before the first decision now, and one after each decision with `step`, which wants what
    `Level1Env.step` gave where the test reads `Film.info`."""

    def __init__(self, env: Any, entries: Sequence[tuple[str | int, str]], *, sight: bool = False) -> None:
        self.env, self.entries, self.sight = env, tuple(dict.fromkeys(entries)), sight
        self._frames: list[dict[str, Any]] = []
        self._ticks: list[int] = []
        self._infos: list[Any] = []
        self.step()

    def step(self, info: Any = None) -> None:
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
        if info is not None:
            self._infos.append(jax.tree.map(np.asarray, info))

    def film(self) -> Film:
        info: Any = jax.tree.map(lambda *x: np.stack(x), *self._infos) if self._infos else None
        frames = {name: np.stack([frame[name] for frame in self._frames]) for name in self._frames[0]}
        return Film(frames, np.asarray(self._ticks), info, None)


__all__ = ["FilmSteps"]
