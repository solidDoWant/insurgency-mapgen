"""The sounds that a change of a player's state makes, as a table (`sound_events.json`): a row names the sound script's
entry, the entry of the batch's state that makes it, the change (`rise`: from 0, `fall`: back to 0, `new`: another value
of 0 or more, `given`: the entry's value is the loudness itself, as the share of a step's gain, because the item in
hand sets it), the script's level and volume (no level in the script: the engine's default of 75 dB), and the class of
the sound, one of `stepperception.SOUND_CLASSES`: what a listener takes it for. A new sound is a new row.

A player hears such a sound by the rule of a footstep (`mapgen.sim.stepperception`): as far as the client plays it, and
it takes the walker's row in the heard steps. So of one player a listener keeps the last sound alone, and of two in one
tick the louder.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, NamedTuple

import jax.numpy as jnp

from mapgen.sim.stepperception import SOUND_CLASSES, STEP_CLASS, STEP_DB


class Event(NamedTuple):
    name: str
    script: str
    state: str
    change: str
    sound: str
    # None for a `given` sound.
    level_db: float = 0.0
    volume: float = 0.0

    @property
    def number(self) -> int:
        """The column of its class in the inputs."""
        return SOUND_CLASSES.index(self.sound)


EVENTS: Final = tuple(
    Event(**row) for row in json.loads(Path(__file__).with_name("sound_events.json").read_text(encoding="utf-8"))
)
# The state entries that are read, and what each holds when nothing has happened (the value before the first tick).
STATES: Final = {e.state: -1.0 if e.change == "new" else 0.0 for e in EVENTS}


def share(event: Event) -> float:
    """The event's loudness as the share of a step's gain, which `stepperception.step_range` turns into a range."""
    return float(event.volume * 10.0 ** ((event.level_db - STEP_DB) / 20.0))


def made(core: Mapping[str, Any], before: Mapping[str, Any], heard: Any) -> tuple[Any, Any, dict[str, Any]]:
    """The loudest sound each agent makes by a change in this tick (A, a share of a step's gain; 0 for none), its class
    (A), and the values of the state entries for the next tick. `before` holds those of the last tick, `heard` (A) who
    can have made a sound: alive in this tick and in the last one. A state entry that the batch does not have makes no
    sound."""
    loudest, sound = jnp.zeros(heard.shape, jnp.float32), jnp.full(heard.shape, STEP_CLASS, jnp.int8)
    now = {name: core[name].astype(jnp.float32) for name in STATES if name in core}
    for event in EVENTS:
        if event.state not in now:
            continue
        value, last = now[event.state], before[event.state]
        if event.change == "given":
            happens = value > 0.0
        elif event.change == "rise":
            happens = (value != 0.0) & (last == 0.0)
        elif event.change == "fall":
            happens = (value == 0.0) & (last != 0.0)
        else:
            happens = (value >= 0.0) & (value != last)
        loud = value if event.change == "given" else jnp.float32(share(event))
        loud = jnp.where(happens & heard, loud, 0.0)
        sound = jnp.where(loud > loudest, jnp.int8(event.number), sound)
        loudest = jnp.maximum(loudest, loud)
    return loudest, sound, {name: now.get(name, before[name]) for name in STATES}


__all__ = ["EVENTS", "STATES", "Event", "made", "share"]
