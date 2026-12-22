"""The aimed zoom of a weapon: how much farther the player sees a target when the sights are up.

In the client library the player's view FOV with a weapon fully aimed (no focus) is ``F + s * fov_plr_ironsight``.
F is the player's own FOV setting (``fov_desired``, 90 by default), and s is F / 90 when F is below 90 and 1
otherwise. ``fov_plr_ironsight`` is a key of the weapon's ``fov`` block in the stock theater (a negative number).
The target looks ``tan(F / 2) / tan(aimed / 2)`` times larger, so the engagement model's half distance (the
distance where the kill rate halves) is that many times longer while the gun is aimed. The source offsets are in
``docs/design/game-mechanics.md``.

A magnified optic (an optic upgrade whose ``optics_fov_override`` sets ``fov_wpn_scope`` above 0, which is what the
server's ``HasScope`` tests) shows the view through its lens at that FOV: the aimed FOV is ``fov_wpn_scope``
itself, whatever F is. Iron sights and red dots, which set no scope FOV, keep the weapon's aimed FOV.

`document` reads one report of ``mapgen theater-records`` (the stock theater, schema 3 or later) and keeps each
weapon's ``fov_plr_ironsight`` with its file and key; the document holds numbers, names and key paths only, and
is sorted. ``python -m mapgen.sim.aimed_zoom <report>`` rewrites `ZOOM_FILE` (or the file named second).
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any, Final

from mapgen.analyze.output import dumps

SCHEMA_VERSION: Final = 1
ZOOM_FILE: Final = Path(__file__).with_name("aimed_zoom.json")
REPORT_SCHEMA: Final = 3
KEY: Final = "fov/fov_plr_ironsight"
SCOPE_KEY: Final = "optics_fov_override/fov_wpn_scope"
# The player's FOV setting that the client takes by default, and the FOV below which the zoom shrinks with it.
DEFAULT_FOV: Final = 90.0
FOV_SCALE_BELOW: Final = 90.0


class AimedZoomError(ValueError):
    """A theater report or a zoom document that this module cannot read."""


def document(report: Mapping[str, object]) -> dict[str, object]:
    """The zoom document of a stock theater report that has read the weapons' ``fov`` block."""
    version = report.get("schema_version")
    if not isinstance(version, int) or version < REPORT_SCHEMA:
        raise AimedZoomError("the aimed zoom needs a theater report of schema 3 or later")
    records = report.get("records")
    rows = records.get("weapons") if isinstance(records, Mapping) else None
    if not isinstance(rows, list):
        raise AimedZoomError("theater report: no weapon records")
    weapons: dict[str, object] = {}
    for row in rows:
        values = row.get("values") if isinstance(row, Mapping) else None
        cell = values.get(KEY) if isinstance(values, Mapping) else None
        if cell is None:
            continue
        if not isinstance(cell, Mapping) or not cell.get("file") or not cell.get("key"):
            raise AimedZoomError(f"{row['name']}: a value needs its file and key")
        if not isinstance(cell.get("value"), int | float):
            raise AimedZoomError(f"{row['name']}: fov_plr_ironsight is not a number")
        weapons[str(row["name"])] = {"file": cell["file"], "key": cell["key"], "value": cell["value"]}
    if not weapons:
        raise AimedZoomError("theater report: no weapon has fov_plr_ironsight")
    upgrades = records.get("weapon_upgrades") if isinstance(records, Mapping) else None
    optics: dict[str, object] = {}
    for row in upgrades if isinstance(upgrades, list) else []:
        values = row.get("values") if isinstance(row, Mapping) else None
        cell = values.get(SCOPE_KEY) if isinstance(values, Mapping) else None
        if cell is None or not str(row["name"]).startswith("optic_"):
            continue
        if not cell.get("file") or not cell.get("key") or not isinstance(cell.get("value"), int | float):
            raise AimedZoomError(f"{row['name']}: fov_wpn_scope needs a number, its file and key")
        optics[str(row["name"])] = {"file": cell["file"], "key": cell["key"], "value": cell["value"]}
    theater = report.get("theater")
    sha = theater.get("sha256") if isinstance(theater, Mapping) else None
    return {
        "schema_version": SCHEMA_VERSION,
        "theater_sha256": sha,
        "weapons": dict(sorted(weapons.items())),
        "scopes": dict(sorted(optics.items())),
    }


def load(path: Path = ZOOM_FILE) -> dict[str, object]:
    loaded = json.loads(path.read_text(encoding="ascii"))
    if not isinstance(loaded, dict) or loaded.get("schema_version") != SCHEMA_VERSION:
        raise AimedZoomError(f"{path} is not a zoom document of schema {SCHEMA_VERSION}")
    return loaded


@cache
def _committed() -> Mapping[str, object]:
    """The values of `ZOOM_FILE`, read once in a process: a round asks for them for each agent. Do not change them."""
    return load()


def aimed_fov(base: float, delta: float) -> float:
    """The player's FOV with the sights fully up: `base` plus `delta` (``fov_plr_ironsight``) scaled by
    base / 90 when `base` is below 90."""
    scale = base / FOV_SCALE_BELOW if base < FOV_SCALE_BELOW else 1.0
    return base + scale * delta


def scope_fov(optic: str, values: Mapping[str, object] | None = None) -> float:
    """The scope FOV of `optic`, 0 for iron sights and red dots. Without `values`, an optic that the stock theater does
    not have takes the value of the server's theater (`mapgen.sim.weapon_stats`)."""
    scopes = (_committed() if values is None else values)["scopes"]
    scope = scopes.get(optic) if isinstance(scopes, Mapping) else None
    if scope is not None:
        return float(scope["value"])
    return 0.0 if values is not None else _server_scopes().get(optic, 0.0)


@cache
def _server_scopes() -> Mapping[str, float]:
    from mapgen.sim import weapon_stats  # noqa: PLC0415 - it imports this module

    upgrades: Any = weapon_stats.load()["upgrades"]
    return {name: float(row["values"][SCOPE_KEY]) for name, row in upgrades.items() if SCOPE_KEY in row["values"]}


def magnifies(optic: str, values: Mapping[str, object] | None = None) -> bool:
    """Whether `optic` is a magnified optic: its theater scope FOV is above 0. Iron sights ("none") and red dots are
    not."""
    return scope_fov(optic, values) > 0


def zoom_factor(
    weapon: str,
    base_fov: float = DEFAULT_FOV,
    values: Mapping[str, object] | None = None,
    optic: str = "none",
) -> float:
    """How many times longer the half distance is while `weapon` is aimed: tan(base / 2) / tan(aimed / 2).
    A magnified `optic` sets the aimed FOV to its scope FOV. Otherwise a weapon the theater gives no
    ``fov_plr_ironsight`` (grenades, knives) has factor 1."""
    scope = scope_fov(optic, values)
    weapons = (_committed() if values is None else values)["weapons"]
    cell = weapons.get(weapon) if isinstance(weapons, Mapping) else None
    if scope > 0:
        aimed = scope
    elif cell is None:
        return 1.0
    else:
        aimed = aimed_fov(base_fov, float(cell["value"]))
    if not 0.0 < aimed < 180.0:
        raise AimedZoomError(f"{weapon}: the aimed FOV {aimed} is outside 0 to 180 degrees")
    return math.tan(math.radians(base_fov) / 2) / math.tan(math.radians(aimed) / 2)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (1, 2):
        print("usage: python -m mapgen.sim.aimed_zoom <stock theater report> [<out>]", file=sys.stderr)
        return 2
    report = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    out = Path(args[1]) if len(args) == 2 else ZOOM_FILE
    out.write_bytes(dumps(document(report)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
