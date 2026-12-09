"""The ``mapgen_puppet measure hitgroup`` lines of an engine measurement run: the hit-group map of each stance.

The plugin (``images/builder/sourcemod/mapgen_hitgroup.inc``) settles the puppet in each stance
(``STANCES``) at a station, facing +x, and casts a grid of rays at it from two views (``VIEWS``):
``front`` rays travel along -x and the grid's axis across them is y; ``side`` rays travel along -y and the
axis across them is x. Each line is one row of a grid, at the height ``z`` above the puppet's origin: one
character per ray, from ``from`` along the axis in steps of ``step`` units, which is the hit group of the
ray (``TR_GetHitGroup``) as one hexadecimal digit, or ``.`` when the ray missed the player. Positions are
relative to the puppet's origin.

``HitGroups.rows`` gives one row per stance and view, for the measurement document: the weapon the puppet
held and its yaw, the step, the grid rows sorted by height and the area each hit group covers in the view
(cells times the step squared), keyed by ``GROUP_NAMES``. When a stance and view hold the same height
twice, the first line counts. ``hit_group_map`` turns that section into the file the sim loads, keyed by
stance name and view; ``main`` writes it from a ``measure.json``. The output is sorted, so the same input
gives the same bytes.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA_VERSION = 1
# Player stances as the game numbers them (m_iCurrentStance), and their names in the map file.
STANCES = (0, 1, 2)
STANCE_NAMES = ("stand", "crouch", "prone")
VIEWS = ("front", "side")
# The hit groups of the Source SDK's shareddefs.h, which Insurgency keeps; an id outside this table keeps
# its number as its name.
GROUP_NAMES = {
    0: "generic",
    1: "head",
    2: "chest",
    3: "stomach",
    4: "leftarm",
    5: "rightarm",
    6: "leftleg",
    7: "rightleg",
    10: "gear",
}
MISS = "."
# The most rays in one row (the longest value a measurement line carries), and the bounds of a position,
# a step and a yaw.
MAX_CELLS = 64
MAX_OFFSET = 256.0
MAX_STEP = 16.0
MAX_YAW = 360.0
FIELDS = frozenset({"map", "uid", "stance", "view", "weapon", "yaw", "z", "from", "step", "cells"})
_CELLS = re.compile(rf"[.0-9a-f]{{1,{MAX_CELLS}}}")
_WEAPON = re.compile(r"[A-Za-z0-9_]{1,64}")


class HitGroupError(ValueError):
    """A hit-group line or map section that is not valid."""


def _float(fields: Mapping[str, str], key: str, bound: float) -> float:
    try:
        value = float(fields[key])
    except ValueError as exc:
        raise HitGroupError(f"{key} is not a number: {fields[key]!r}") from exc
    if not math.isfinite(value) or abs(value) > bound:
        raise HitGroupError(f"{key} is out of range: {fields[key]!r}")
    return value


def group_name(group: int) -> str:
    return GROUP_NAMES.get(group, str(group))


@dataclass
class _View:
    weapon: str
    yaw: float
    step: float
    rows: dict[float, tuple[float, str]] = field(default_factory=dict)

    def row(self) -> dict[str, object]:
        counts: dict[str, int] = {}
        for _, cells in self.rows.values():
            for cell in cells:
                if cell != MISS:
                    name = group_name(int(cell, 16))
                    counts[name] = counts.get(name, 0) + 1
        return {
            "weapon": self.weapon,
            "yaw": self.yaw,
            "step": self.step,
            "rows": [{"z": z, "from": start, "cells": cells} for z, (start, cells) in sorted(self.rows.items())],
            "area": {name: count * self.step * self.step for name, count in sorted(counts.items())},
        }


@dataclass
class HitGroups:
    """The hit-group lines read so far, by stance and view."""

    views: dict[tuple[int, str], _View] = field(default_factory=dict)

    def add(self, fields: Mapping[str, str]) -> None:
        stance_text = fields["stance"]
        if stance_text not in {str(s) for s in STANCES}:
            raise HitGroupError(f"stance must be one of {list(STANCES)}: {stance_text!r}")
        view = fields["view"]
        if view not in VIEWS:
            raise HitGroupError(f"view must be one of {list(VIEWS)}: {view!r}")
        weapon = fields["weapon"]
        if _WEAPON.fullmatch(weapon) is None:
            raise HitGroupError(f"weapon is not a name: {weapon!r}")
        cells = fields["cells"]
        if _CELLS.fullmatch(cells) is None:
            raise HitGroupError(f"cells must be 1 to {MAX_CELLS} of '.' and 0-9a-f: {cells!r}")
        step = _float(fields, "step", MAX_STEP)
        if step <= 0.0:
            raise HitGroupError(f"step must be above 0: {fields['step']!r}")
        yaw = _float(fields, "yaw", MAX_YAW)
        z = _float(fields, "z", MAX_OFFSET)
        start = _float(fields, "from", MAX_OFFSET)
        if abs(start + (len(cells) - 1) * step) > MAX_OFFSET:
            raise HitGroupError(f"the row from {start} by {step} leaves the {MAX_OFFSET}-unit bound")
        found = self.views.setdefault((int(stance_text), view), _View(weapon, yaw, step))
        if found.step != step:
            raise HitGroupError(f"stance {stance_text} view {view} mixes the steps {found.step} and {step}")
        found.rows.setdefault(z, (start, cells))

    def rows(self) -> list[dict[str, object]]:
        return [{"stance": stance, "view": view, **found.row()} for (stance, view), found in sorted(self.views.items())]


def hit_group_map(section: Sequence[object]) -> dict[str, object]:
    """The map file of a measurement document's ``hitgroup`` section, checked as the lines are."""
    groups = HitGroups()
    for item in section:
        if not isinstance(item, Mapping) or not isinstance(item.get("rows"), list):
            raise HitGroupError("a hitgroup row must be an object with a rows list")
        for grid in item["rows"]:
            if not isinstance(grid, Mapping):
                raise HitGroupError("a grid row must be an object")
            keys = {"stance": item.get("stance"), "view": item.get("view"), "weapon": item.get("weapon")}
            keys |= {"yaw": item.get("yaw"), "step": item.get("step")}
            keys |= {"z": grid.get("z"), "from": grid.get("from"), "cells": grid.get("cells")}
            if not all(isinstance(v, str | int | float) and not isinstance(v, bool) for v in keys.values()):
                raise HitGroupError(f"a hitgroup row lacks a field: {sorted(k for k, v in keys.items() if v is None)}")
            groups.add({key: str(value) for key, value in keys.items()})
    stances: dict[str, dict[str, object]] = {}
    for (stance, view), found in sorted(groups.views.items()):
        stances.setdefault(STANCE_NAMES[stance], {})[view] = found.row()
    return {
        "schema_version": SCHEMA_VERSION,
        "groups": {str(group): name for group, name in sorted(GROUP_NAMES.items())},
        "miss": MISS,
        "stances": stances,
    }


def to_json(document: Mapping[str, object]) -> str:
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the per-stance hit-group map of a measure.json.")
    parser.add_argument("measure", type=Path, help="the measure.json of an engine check with the hitgroup step")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        document = json.loads(args.measure.read_text(encoding="utf-8"))
        section = document.get("hitgroup") if isinstance(document, dict) else None
        if not isinstance(section, list) or not section:
            raise HitGroupError("the document has no hitgroup rows")
        text = to_json(hit_group_map(section))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
