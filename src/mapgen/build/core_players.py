"""The puppets that a model of `mapgen.sim.core` plays: one copy of the model, one hidden state for each puppet.

`CorePlayers` is what every round of a build shares: the model, the tables of the map and the compiled functions.
`CoreTeam` is one team in one round server. As in the training, a hidden state starts at zero in a new round, and
neither a death nor a new stage resets it. The plugin sends nothing for a dead puppet, so the model goes on with the
last report of it, with no health and nobody in sight. The model decides every `stride` ticks and the puppet repeats
the action in between.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.build.core_policy import CoreModel, CoreModelError, core_intents, input_vectors, load_core_model
from mapgen.sim.core.map_bridge import map_spec_from_simmap
from mapgen.sim.core.state import TEAM_SECURITY
from mapgen.sim.intent import Intent
from mapgen.sim.map import SimMap
from mapgen.sim.policy import Observation, PolicyFormatError

log = logging.getLogger(__name__)

# Seconds between two requests of the plugin.
REQUEST_SECONDS: Final = 0.1
# The puppets that a team can have. The functions are compiled for this number, so a puppet that joins costs nothing.
ROWS: Final = 32


class CorePlayers:
    """A model and a map, compiled. The teams of all rounds of a build may use it."""

    def __init__(self, model: CoreModel, sim_map: SimMap) -> None:
        period = model.stride * model.dt
        if period < REQUEST_SECONDS - 1e-6:
            raise CoreModelError(f"the model decides every {period:.3f} s, a puppet is asked every {REQUEST_SECONDS} s")
        if model.team != TEAM_SECURITY:
            raise CoreModelError(f"the model plays team {model.team}; the puppets of a model are Security players")
        self.model = model
        self.digest = model.digest
        with jax.default_device(jax.devices("cpu")[0]):
            self.spec = map_spec_from_simmap(sim_map, num_rays=model.rays)
            self._act = jax.jit(model.policy.act_fn)
            self.hidden_size = int(model.policy.params.enc_b1.shape[0])
            # Compile now, so the first request of a round is not late.
            nobody = Observation(0.0, 0, (0.0, 0.0, 0.0), 0, (0.0, 0.0), 0)
            actions, _ = self.decide([nobody] * ROWS, self.no_memory(), np.ones(ROWS, np.bool_))
            core_intents(actions, [nobody])
        if model.maps and self.spec.map_name not in model.maps:
            log.warning("the model was trained on %s, this map is %s", ", ".join(model.maps), self.spec.map_name)

        self._places = {s.index: s.objective.position for s in sim_map.stages if s.objective is not None}
        self._checked: set[int] = set()

    def check_stage(self, o: Observation) -> None:
        """Warn once for each stage when the game's objective index is not the index of the map's stage: the model takes
        its way from the stage, so it would walk to another place."""
        if o.objective is None or o.objective.index in self._checked:
            return
        self._checked.add(o.objective.index)
        at = o.objective.position
        nearest = min(self._places, key=lambda s: (math.dist(self._places[s], at), s), default=None)
        if nearest != o.objective.index:
            log.warning("the game's objective %d stands at stage %s of the map", o.objective.index, nearest)

    def team(self, team: int) -> CoreTeam:
        if team != self.model.team:
            raise PolicyFormatError(f"the model plays team {self.model.team}, not team {team}")
        return CoreTeam(self)

    def no_memory(self) -> np.ndarray:
        return np.zeros((ROWS, self.hidden_size), np.float32)

    def decide(
        self, observations: Sequence[Observation], hidden: np.ndarray, fresh: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The actions and the next hidden states of `ROWS` puppets. A `fresh` row starts with an empty memory."""
        with jax.default_device(jax.devices("cpu")[0]):
            vectors = input_vectors(observations, self.model.team, self.spec, self.model)
            actions, after, _ = self._act(vectors, jnp.asarray(hidden), prev_done=jnp.asarray(fresh))
            return np.asarray(actions), np.asarray(after)


def load_players(folder: Path, sim_map: SimMap) -> CorePlayers:
    """The model that a trainer saved in `folder`, ready to play on the map. `CoreModelError` when it can't."""
    return CorePlayers(load_core_model(folder), sim_map)


class CoreTeam:
    """The puppets of one team in the rounds of one server."""

    def __init__(self, players: CorePlayers) -> None:
        self._players = players
        self._period = players.model.stride * players.model.dt
        self.restart()

    def restart(self) -> None:
        """A new round: nobody has a memory."""
        self._rows: dict[int, int] = {}  # by user id
        self._hidden = self._players.no_memory()
        self._fresh = np.ones(ROWS, np.bool_)
        self._last: list[Observation | None] = [None] * ROWS
        self._due = np.zeros(ROWS)
        self._held: np.ndarray | None = None

    def _row(self, player: int, present: set[int]) -> int:
        """The row of a puppet. When all rows are taken, a new puppet gets the one that was silent for the longest."""
        if player in self._rows:
            return self._rows[player]
        row = len(self._rows)
        if row == ROWS:
            silent = [(self._time(r), r, user) for user, r in self._rows.items() if user not in present]
            if not silent:
                raise PolicyFormatError(f"more than {ROWS} puppets in a team")
            _, row, user = min(silent)
            del self._rows[user]
        self._rows[player] = row
        self._fresh[row] = True
        self._last[row] = None
        return row

    def _time(self, row: int) -> float:
        last = self._last[row]
        return -1.0 if last is None else last.time

    def intents(self, observations: Sequence[Observation]) -> list[Intent]:
        """The orders of the puppets that the plugin reports, in their order."""
        if not observations:
            return []
        now = observations[0].time
        self._players.check_stage(observations[0])
        present = {o.player for o in observations}
        rows = [self._row(o.player, present) for o in observations]
        reports = dict(zip(rows, observations, strict=True))
        seen: list[Observation] = []
        for row in range(ROWS):
            last = reports.get(row) or self._last[row]
            if last is None:
                last = replace(observations[0], health=0)
            elif row not in reports:
                # The objective is the same for the whole team, also for a dead player.
                last = replace(last, health=0, enemies=(), objective=observations[0].objective)
            seen.append(last)
        for row, o in reports.items():
            self._last[row] = o
        used = np.zeros(ROWS, np.bool_)
        used[list(self._rows.values())] = True
        # The requests don't come exactly on the ticks of core: the nearest one counts.
        due = used & (self._fresh | (now >= self._due - REQUEST_SECONDS / 2))
        if due.any():
            timed = [replace(o, time=now) for o in seen]
            actions, after = self._players.decide(timed, self._hidden, self._fresh)
            self._held = actions if self._held is None else np.where(due[:, None], actions, self._held)
            self._hidden = np.where(due[:, None], after, self._hidden)
            self._due = np.where(due, now + self._period, self._due)
            self._fresh = self._fresh & ~due
        assert self._held is not None
        # All rows, the asked ones first: the decoder is compiled for one size only.
        order = [*rows, *(row for row in range(ROWS) if row not in reports)]
        return core_intents(self._held[order], observations, ticks=REQUEST_SECONDS / self._players.model.dt)
