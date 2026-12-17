"""Weapon timing columns derived from the theater's rates and the model sequences of the weapons' view models.

The theater holds no reload, rack or draw time; the engine plays them as model sequences, each at a playback
rate the theater sets (``docs/design/game-mechanics.md``, "Weapon timing gaps in the server library"). Each
weapon's view model (and the models it ``$includemodel``s, read by `mapgen.sim.mdl_sequences`) gives:

* ``tactical``: the time of the ammo-fill animation event (`FILL_EVENT`) in the ``ACT_VM_RELOAD`` sequence;
  ``empty``: the same event in ``ACT_VM_RELOADEMPTY``. The weapon can fire from that event on, not only at the
  end of the sequence. Both are divided by the weapon's ``reload_speed``.
* ``rack``: the length of the ``ACT_VM_READY`` sequence (the first draw after the game gives the weapon), and
  ``draw``: the length of the ``ACT_VM_DRAW`` sequence; both divided by the weapon's ``draw_speed``.

A rate the theater leaves unset is 1. Each time is rounded up to the next server tick, the way the engine acts on
it. When an activity is on several sequences, the first in file order wins (the model first, then its includes in
order). A value the models do not hold is `None`; there is no fallback.

``python -m mapgen.sim.weapon_timings <game directory> <view models json> [<out>]`` writes `TABLE_FILE` from the
game's model files: ``<view models json>`` maps each weapon to its view model's game path (the corpus
manifest's ``weapon_models_by_weapon``). The table holds weapon names and numbers only, never model content
(principle 1), and the same files give byte-identical output.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Final

from mapgen.analyze.output import dumps
from mapgen.sim import mdl_sequences

SCHEMA_VERSION: Final = 1
TICK: Final = 1 / 64
FILL_EVENT: Final = 46
COLUMNS: Final = ("tactical", "empty", "rack", "draw")
TABLE_FILE: Final = Path(__file__).with_name("weapon_timings.json")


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


def _fill_time(seq: mdl_sequences.Sequence | None, rate: float) -> float | None:
    if seq is None:
        return None
    cycles = [c for c, event in seq.events if event == FILL_EVENT and 0.0 <= c <= 1.0]
    return to_tick(cycles[0] * seq.duration / rate) if cycles else None


def _length(seq: mdl_sequences.Sequence | None, rate: float) -> float | None:
    return None if seq is None else to_tick(seq.duration / rate)


def _rate(rates: Mapping[str, Any], key: str) -> float:
    value = rates.get(key, 1.0)
    if not isinstance(value, int | float) or not value > 0:
        raise ValueError(f"{key} {value!r} is not a positive rate")
    return float(value)


def derive(models: list[mdl_sequences.Model], rates: Mapping[str, Any] | None = None) -> dict[str, float | None]:
    """The timing columns of one weapon from its view model and includes and its theater values `rates`
    (``reload_speed``, ``draw_speed``; see the module docstring)."""
    rates = rates or {}
    reload, draw = _rate(rates, "reload_speed"), _rate(rates, "draw_speed")
    return {
        "tactical": _fill_time(_first(models, "ACT_VM_RELOAD"), reload),
        "empty": _fill_time(_first(models, "ACT_VM_RELOADEMPTY"), reload),
        "rack": _length(_first(models, "ACT_VM_READY"), draw),
        "draw": _length(_first(models, "ACT_VM_DRAW"), draw),
    }


def derive_all(
    view_models: Mapping[str, str],
    read: Callable[[str], bytes | None],
    rates: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, float | None]]:
    """`derive` for each weapon (name to view model game path), in weapon-name order. `rates` maps a weapon to
    its theater values (the stat table's ``values``); a weapon not in it plays every sequence at rate 1."""
    rates = rates or {}
    return {w: derive(mdl_sequences.load(read, view_models[w]), rates.get(w)) for w in sorted(view_models)}


def table_json(timings: Mapping[str, Mapping[str, float | None]]) -> bytes:
    """The committed table: numbers and weapon names only (no model content)."""
    return dumps({"schema_version": SCHEMA_VERSION, "tick": TICK, "weapons": timings})


def directory_reader(root: Path) -> Callable[[str], bytes | None]:
    """A `mapgen.sim.mdl_sequences.load` reader of the game files under `root`, confined to it."""
    base = root.resolve()

    def read(name: str) -> bytes | None:
        path = (base / name).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            return None
        return path.read_bytes()

    return read


def main(argv: list[str] | None = None) -> int:
    from mapgen.sim import weapon_stats  # noqa: PLC0415 (the stat table imports the gun table, which reads this one)

    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (2, 3):
        print("usage: python -m mapgen.sim.weapon_timings <game directory> <view models json> [<out>]", file=sys.stderr)
        return 2
    views = json.loads(Path(args[1]).read_text(encoding="utf-8"))
    view_models = {w: v["view_model"] if isinstance(v, Mapping) else v for w, v in views.items()}
    rates = {w: d["values"] for w, d in weapon_stats.load()["weapons"].items()}
    out = Path(args[2]) if len(args) == 3 else TABLE_FILE
    out.write_bytes(table_json(derive_all(view_models, directory_reader(Path(args[0])), rates)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
