"""The times of a weapon switch, from the theater's rates and the animation lengths of the view models.

A switch puts the old weapon away and then draws the new one, each as long as a sequence of that weapon's view model:

* ``put_away``: ``ACT_VM_HOLSTER``, over the theater's ``holster_speed``.
* ``draw``: ``ACT_VM_DRAW``, over ``draw_speed``.
* ``first_draw``: ``ACT_VM_READY``, the first draw after the game gives the weapon, over ``draw_speed``.
* ``put_away_empty``, ``draw_empty``: the ``_EMPTY`` sequences, only where one differs from the loaded one.

Seconds, cut to 4 decimals and not rounded to a tick. A key is absent when the models hold no such sequence, and a
weapon is absent when its view model is not among the game files; each is logged. A reader plays its own draw time
without ``draw``, no put-away without ``put_away``, the draw without ``first_draw`` and the loaded time without an
empty one. The bots of a co-op round's bot team play ``draw``, ``first_draw`` and ``draw_empty``
``coop_bot_draw_rate`` times as fast (`mapgen.sim.guns.BOT_DRAW_RATE`, a constant of the server library and no
cvar). The rates of slings and perks are not in these times.

``python -m mapgen.sim.weapon_switch <theater path> <game directory> [<game directory> ...]`` writes `TABLE_FILE`
from the theater that `mapgen.sim.weapon_stats` reads and the game's model files; the first directory that holds a
file wins, so a mod's directory goes before the game's. The table holds weapon names and numbers only.
"""

from __future__ import annotations

import json
import logging
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

from mapgen.analyze.output import dumps
from mapgen.build import theater as theater_files
from mapgen.sim import mdl_sequences, weapon_timings
from mapgen.sim.guns import BOT_DRAW_RATE

SCHEMA_VERSION: Final = 1
TABLE_FILE: Final = Path(__file__).with_name("weapon_switch.json")
# Each time: its activity and the theater key of its playback rate.
TIMES: Final = {
    "put_away": ("ACT_VM_HOLSTER", "holster_speed"),
    "draw": ("ACT_VM_DRAW", "draw_speed"),
    "first_draw": ("ACT_VM_READY", "draw_speed"),
}
# The times with a sequence of their own for an empty weapon.
EMPTY_TIMES: Final = ("put_away", "draw")

_LOG: Final = logging.getLogger(__name__)


def derive(models: list[mdl_sequences.Model], rates: dict[str, float]) -> dict[str, float]:
    """The switch times of the weapon whose view model and includes are `models`, with its theater rates `rates`."""
    lengths: dict[str, float] = {}
    for model in models:
        for seq in model.sequences:
            lengths.setdefault(seq.activity, seq.duration)

    def time(activity: str, rate: str) -> float | None:
        if activity not in lengths:
            return None
        return math.floor(lengths[activity] / rates.get(rate, 1.0) * 10_000 + 1e-6) / 10_000

    out = {name: value for name, key in TIMES.items() if (value := time(*key)) is not None}
    for name in EMPTY_TIMES:
        activity, rate = TIMES[name]
        empty = time(f"{activity}_EMPTY", rate)
        if empty is not None and empty != out.get(name):
            out[f"{name}_empty"] = empty
    return out


def _rates(definition: theater_files.Node) -> dict[str, float]:
    out: dict[str, float] = {}
    for _, key in TIMES.values():
        text = definition.leaf(key)
        if text is None:
            continue
        value = float(text)
        if not (value > 0 and math.isfinite(value)):
            raise ValueError(f"{definition.name}: {key} {text!r} is not a positive rate")
        out[key] = value
    return out


def table(theater: theater_files.Theater, read: Callable[[str], bytes | None]) -> dict[str, Any]:
    """The switch times of every weapon of `theater`, with the models that `read` gives (`mdl_sequences.load`)."""
    block = theater.root.child("weapons")
    definitions = [] if block is None else theater_files.resolve_imports(block)
    weapons = {}
    for definition in definitions:
        name = definition.name.lower()
        view_model = definition.leaf("view_model")
        if not view_model:
            _LOG.warning("%s: no view_model, so no switch times", name)
            continue
        try:
            models = mdl_sequences.load(read, view_model)
        except mdl_sequences.MdlError as error:
            _LOG.warning("%s: no switch times: %s", name, error)
            continue
        row = derive(models, _rates(definition))
        if lacking := [time for time in ("put_away", "draw") if time not in row]:
            _LOG.warning("%s: its models have no %s sequence", name, " and no ".join(lacking))
        if row:
            weapons[name] = row
    return {"schema_version": SCHEMA_VERSION, "coop_bot_draw_rate": BOT_DRAW_RATE, "weapons": weapons}


def load(path: Path = TABLE_FILE) -> dict[str, Any]:
    """The committed table (`TABLE_FILE`): ``coop_bot_draw_rate`` and ``weapons``."""
    doc: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path.name}: schema version {doc.get('schema_version')!r}, not {SCHEMA_VERSION}")
    return doc


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 2:
        usage = "usage: python -m mapgen.sim.weapon_switch <theater path> <game directory> [<game directory> ...]"
        print(usage, file=sys.stderr)
        return 2
    readers = [weapon_timings.directory_reader(Path(folder)) for folder in args[1:]]

    def read(name: str) -> bytes | None:
        return next((data for reader in readers if (data := reader(name)) is not None), None)

    TABLE_FILE.write_bytes(dumps(table(theater_files.load_path(Path(args[0])), read)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
