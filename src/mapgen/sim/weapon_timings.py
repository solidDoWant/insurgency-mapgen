"""Weapon timing columns derived from the model sequences of the weapons' view models.

The theater holds no reload, rack or draw time; the engine plays them as model sequences. Each weapon's view
model (and the models it ``$includemodel``s, read by `mapgen.sim.mdl_sequences`) gives them:

* ``tactical``: the time of the ammo-fill animation event (`FILL_EVENT`) in the ``ACT_VM_RELOAD`` sequence;
  ``empty``: the same event in ``ACT_VM_RELOADEMPTY``. The weapon can fire from that event on, not at the end
  of the sequence.
* ``rack``: the length of the ``ACT_VM_READY`` sequence (the first draw after the game gives the weapon).
* ``draw``: the length of the ``ACT_VM_DRAW`` sequence.

Each is the time rounded up to the next server tick, the way the engine acts on it. Playback rates
(``reload_speed``, ``draw_speed``) are 1 in the theaters the simulator plays. When an activity is on several
sequences, the first in file order wins (the model first, then its includes in order). A value the models do
not hold is `None`; there is no fallback. The same files give byte-identical output (`table_json`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Final

from mapgen.analyze.output import dumps
from mapgen.sim import mdl_sequences

SCHEMA_VERSION: Final = 1
TICK: Final = 1 / 64
FILL_EVENT: Final = 46
COLUMNS: Final = ("tactical", "empty", "rack", "draw")


def to_tick(seconds: float) -> float:
    """`seconds` rounded up to the next server tick, to 4 decimals as the measured tables hold them."""
    ticks = math.ceil(round(seconds / TICK, 6))
    return round(ticks * TICK, 4)


def _first(models: list[mdl_sequences.Model], activity: str) -> mdl_sequences.Sequence | None:
    for model in models:
        for seq in model.sequences:
            if seq.activity == activity:
                return seq
    return None


def _fill_time(seq: mdl_sequences.Sequence | None) -> float | None:
    if seq is None:
        return None
    cycles = [c for c, event in seq.events if event == FILL_EVENT and 0.0 <= c <= 1.0]
    return to_tick(cycles[0] * seq.duration) if cycles else None


def derive(models: list[mdl_sequences.Model]) -> dict[str, float | None]:
    """The timing columns of one weapon from its view model and includes (see the module docstring)."""
    rack, draw = _first(models, "ACT_VM_READY"), _first(models, "ACT_VM_DRAW")
    return {
        "tactical": _fill_time(_first(models, "ACT_VM_RELOAD")),
        "empty": _fill_time(_first(models, "ACT_VM_RELOADEMPTY")),
        "rack": None if rack is None else to_tick(rack.duration),
        "draw": None if draw is None else to_tick(draw.duration),
    }


def derive_all(
    view_models: Mapping[str, str], read: Callable[[str], bytes | None]
) -> dict[str, dict[str, float | None]]:
    """`derive` for each weapon (name to view model game path), in weapon-name order."""
    return {w: derive(mdl_sequences.load(read, view_models[w])) for w in sorted(view_models)}


def table_json(timings: Mapping[str, Mapping[str, float | None]]) -> str:
    """The committed table: numbers and weapon names only (no model content)."""
    return dumps({"schema_version": SCHEMA_VERSION, "tick": TICK, "weapons": timings}).decode()
