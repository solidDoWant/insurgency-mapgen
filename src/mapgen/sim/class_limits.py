"""The class slots, item costs and supply budget of the stock game as numbers, each with its file and key.

`document` reads one report of ``mapgen theater-records`` (the stock theater, schema 3) and keeps, per team,
the class template of each squad slot, the ``allowed_items`` of each class template,
and the cost of each kit item: ``weapon_cost`` of a weapon,
``upgrade_cost`` of a weapon upgrade and ``gear_cost`` of a gear item. The supply budget comes from the
checkpoint cfg keys in `SUPPLY_BUDGET` (the server config files are not in the theater report). Every value
carries its file and key, and a value without them is refused. The document holds numbers, definition names
and key paths only, never theater text (principle 1), and is sorted, so the same report gives the same bytes.

``python -m mapgen.sim.class_limits <report>`` rewrites `LIMITS_FILE` (or the file named second) from a report.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from mapgen.analyze.output import dumps

SCHEMA_VERSION: Final = 2
LIMITS_FILE: Final = Path(__file__).with_name("class_limits.json")
REPORT_SCHEMA: Final = 3
CHECKPOINT_CFG: Final = "insurgency/cfg/server_checkpoint.cfg"
# The checkpoint cfg sets both engine budgets to 120 (the game mechanics design page, settings profile table).
# The main server's ``gg2_supply`` plugin then sets each bot's tokens from its cvar ``sm_supply_bot_tokens``
# (35, read over rcon by the operator), on round start and when a bot joins a team. It only raises a bot that has
# fewer (static read of ``gg2_supply.sp``), so under the engine's 120 it changes nothing.
PLUGIN_CFG: Final = "gg2_supply plugin cvar (main server, read over rcon)"
SUPPLY_BUDGET: Final = {"mp_supply_token_base": 120, "mp_supply_token_bot_base": 120}
BOT_PLUGIN_BUDGET: Final = {"sm_supply_bot_tokens": 35}
# (report section, cost key, document section)
COSTS: Final = (
    ("weapons", "weapon_cost", "weapon_cost"),
    ("weapon_upgrades", "upgrade_cost", "upgrade_cost"),
    ("player_gear", "gear_cost", "gear_cost"),
)
TEAMS: Final = ("security", "insurgents")


class LimitsError(ValueError):
    """A theater report or limits document that this module cannot read."""


def _entry(row: object, what: str) -> dict[str, object]:
    """One value with its file and key; refuses a row that lacks any of the three."""
    if not isinstance(row, Mapping) or any(k not in row for k in ("value", "file", "key")):
        raise LimitsError(f"{what}: a value needs its file and key")
    if not row["file"] or not row["key"]:
        raise LimitsError(f"{what}: a value needs its file and key")
    return {"file": row["file"], "key": row["key"], "value": row["value"]}


def _costs(report: Mapping[str, object], section: str, key: str) -> dict[str, object]:
    records = report.get("records")
    rows = records.get(section) if isinstance(records, Mapping) else None
    if not isinstance(rows, list):
        raise LimitsError(f"theater report: no records.{section}")
    out: dict[str, object] = {}
    for row in rows:
        values = row.get("values") if isinstance(row, Mapping) else None
        if isinstance(values, Mapping) and key in values:
            name = str(row["name"])
            out[name] = _entry(values[key], f"{section}/{name}/{key}")
    return {k: out[k] for k in sorted(out)}


def _slots(report: Mapping[str, object]) -> dict[str, object]:
    squads = report.get("squads")
    if not isinstance(squads, Mapping):
        raise LimitsError("theater report: no squads")
    out: dict[str, object] = {}
    for team in TEAMS:
        rows = squads.get(team)
        if not isinstance(rows, list):
            raise LimitsError(f"theater report: no squads for {team}")
        out[team] = [
            [_entry(slot, f"squads/{team}/{n}/{i}") for i, slot in enumerate(squad)] for n, squad in enumerate(rows)
        ]
    return out


def _allowed_items(report: Mapping[str, object]) -> dict[str, object]:
    """Per class template with a block, its ``allowed_items`` as ``kind:item`` entries (``weapon:weapon_m4a1``),
    each with file and key."""
    records = report.get("records")
    rows = records.get("player_templates") if isinstance(records, Mapping) else None
    if not isinstance(rows, list):
        raise LimitsError("theater report: no records.player_templates")
    out: dict[str, object] = {}
    for row in rows:
        lists = row.get("lists") if isinstance(row, Mapping) else None
        items = lists.get("allowed_items") if isinstance(lists, Mapping) else None
        if not isinstance(items, list):
            continue
        name = str(row["name"])
        if not items:
            raise LimitsError(f"player_templates/{name}/allowed_items: the list is empty")
        out[name] = [_entry(item, f"player_templates/{name}/allowed_items/{i}") for i, item in enumerate(items)]
    return {k: out[k] for k in sorted(out)}


def document(report: Mapping[str, object]) -> dict[str, object]:
    """The limits document of a stock theater report of schema 3 or later."""
    version = report.get("schema_version")
    if not isinstance(version, int) or version < REPORT_SCHEMA:
        raise LimitsError("the limits need a theater report of schema 3 or later")
    theater = report.get("theater")
    sha = theater.get("sha256") if isinstance(theater, Mapping) else None
    return {
        "schema_version": SCHEMA_VERSION,
        "theater_sha256": sha,
        "squads": _slots(report),
        "allowed_items": _allowed_items(report),
        "costs": {name: _costs(report, section, key) for section, key, name in COSTS},
        "supply_budget": {
            **{
                key: {"file": CHECKPOINT_CFG, "key": key, "value": value}
                for key, value in sorted(SUPPLY_BUDGET.items())
            },
            **{
                key: {"file": PLUGIN_CFG, "key": key, "value": value}
                for key, value in sorted(BOT_PLUGIN_BUDGET.items())
            },
        },
    }


def _check(node: object, path: str) -> None:
    """Every leaf value of the document sits in a dict that holds ``value``, ``file`` and ``key``."""
    if isinstance(node, Mapping):
        if "value" in node:
            _entry(node, path)
            return
        for k, v in node.items():
            _check(v, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _check(v, f"{path}/{i}")


def to_bytes(values: Mapping[str, object]) -> bytes:
    for section in ("squads", "allowed_items", "costs", "supply_budget"):
        _check(values.get(section), section)
    return dumps(dict(values))


def load(path: Path = LIMITS_FILE) -> dict[str, object]:
    loaded = json.loads(path.read_text(encoding="ascii"))
    if not isinstance(loaded, dict) or loaded.get("schema_version") != SCHEMA_VERSION:
        raise LimitsError(f"{path} is not a limits document of schema {SCHEMA_VERSION}")
    return loaded


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (1, 2):
        print("usage: python -m mapgen.sim.class_limits <stock theater report> [<out>]", file=sys.stderr)
        return 2
    report = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    out = Path(args[1]) if len(args) == 2 else LIMITS_FILE
    out.write_bytes(to_bytes(document(report)))
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["LIMITS_FILE", "LimitsError", "document", "load", "to_bytes"]
