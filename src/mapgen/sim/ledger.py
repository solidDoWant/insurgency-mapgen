"""The mechanics ledger: reads `ledger.yaml`, checks its rows and writes `docs/dev/mechanics-ledger.md`.

Run as `python -m mapgen.sim.ledger <path>`; `scripts/docs/generate-reference.sh` does, and `make docs-check`
fails when the committed page differs.
"""

from __future__ import annotations

import ast
import importlib
import re
import sys
from pathlib import Path
from typing import Any, Final

from ruamel.yaml import YAML

LEDGER_PATH: Final = Path(__file__).with_name("ledger.yaml")
SOURCES: Final = (
    "theater",
    "engine",
    "measured",
    "human_trace",
    "derived",
    "model_choice",
    "placeholder",
    "not_modelled",
)
# Sources that need an owner: an issue or an owner comment that settles the value.
NEEDS_OWNER: Final = ("placeholder", "model_choice", "not_modelled")
COLUMNS: Final = (
    "id",
    "rule",
    "source",
    "value",
    "implemented_at",
    "engine_check",
    "parity_case",
    "used_by",
    "owner",
)
LEVELS: Final = frozenset({"level0", "level1", "level2"})
# The `parity_case` of a rule that more than one level plays names a case of the parity guard, or says `unguarded`;
# the page lists those by name.
UNGUARDED: Final = "unguarded"
# A rule that no level plays has nothing to stage: its `parity_case` says so. Only a `not_modelled` row with no
# implementation may say it, and its `value` gives the reason.
NOT_MODELLED_CASE: Final = "not_modelled"
ROOT: Final = Path(__file__).resolve().parents[3]
PARITY_GUARD: Final = "tests/sim/test_parity_guard.py"
_OWNER = re.compile(r"#\d+")

# A rule played in two places is allowed only here, each with the issue that removes the copy.
KNOWN_DUPLICATES: Final[dict[str, str]] = {
    "ladder.mount_dismount": "#3865",
    "w2.fire_modes": "#3927",
    "w3.burst_fire": "#3927",
    "w5.spread_cone": "#3928",
    "w12.ammo_count_noise": "#3927",
    "w14.reload_start": "#3927",
    "w17.racking": "#3927",
    "w27.hit_silhouette": "#3928",
    "w28.hit_disc": "#3928",
    "w30.kill_rate": "#3928",
    "w31.bullet_damage_model": "#3928",
    "w34.shotgun_pellets": "#3928",
    "w36.armour": "#3928",
    "w38.damage_falloff": "#3928",
    "w44.throw_area_level": "#3929",
    "w45.throw_flight": "#3929",
    "w46.release_and_fuse": "#3929",
    "w54.launcher_flight": "#3962",
    "w55.launcher_level0": "#3962",
}


def load(path: Path = LEDGER_PATH) -> list[dict[str, Any]]:
    data = YAML(typ="safe").load(path.read_text(encoding="utf-8"))
    return [dict(row) for row in data["rows"]]


def resolve(name: str) -> bool:
    """Whether `module.attr[.attr]` names something that exists."""
    parts = name.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            found: Any = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for attr in parts[cut:]:
            if not hasattr(found, attr):
                return False
            found = getattr(found, attr)
        return True
    return False


def test_exists(node: str, root: Path) -> bool:
    """Whether a `path::name` test node id names a function in an existing file."""
    file, _, name = node.partition("::")
    path = root / file
    return (
        path.is_file() and re.search(rf"^def {re.escape(name)}\(", path.read_text(encoding="utf-8"), re.M) is not None
    )


def shared(row: dict[str, Any]) -> bool:
    """Whether more than one level plays the rule."""
    return len(LEVELS & set(row["used_by"])) > 1


def _guard_tree(root: Path) -> ast.Module:
    return ast.parse((root / PARITY_GUARD).read_text(encoding="utf-8"))


def _assigned(tree: ast.Module, name: str) -> ast.expr | None:
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            return node.value
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node.value
    return None


def guard_cases(root: Path = ROOT) -> list[str]:
    """The rule ids of the parity guard: the keys of its `RULES` table."""
    table = _assigned(_guard_tree(root), "RULES")
    return [str(k.value) for k in table.keys if isinstance(k, ast.Constant)] if isinstance(table, ast.Dict) else []


def guard_disagreements(root: Path = ROOT) -> list[tuple[str, str, str]]:
    """The `(case, level, reason)` entries of the guard's `DISAGREE` table, sorted."""
    tree = _guard_tree(root)
    table = _assigned(tree, "DISAGREE")
    found: list[tuple[str, str, str]] = []
    if not isinstance(table, ast.Dict):
        return found
    for key, value in zip(table.keys, table.values, strict=True):
        if not isinstance(key, ast.Tuple):
            continue
        case, level = (str(ast.literal_eval(e)) for e in key.elts)
        text = value
        if isinstance(value, ast.Name):
            text = _assigned(tree, value.id) or value
        found.append((case, level, str(ast.literal_eval(text))))
    return sorted(found)


def unchecked(rows: list[dict[str, Any]]) -> list[str]:
    """The ids of the measured and engine rows with no engine check."""
    return [str(r["id"]) for r in rows if r["source"] in ("engine", "measured") and r["engine_check"] == "none"]


def problems(rows: list[dict[str, Any]], root: Path) -> list[str]:
    """Every way the rows break the ledger's rules, one line each."""
    found: list[str] = []
    seen: set[str] = set()
    for row in rows:
        rid = str(row.get("id"))
        missing = [c for c in COLUMNS if c not in row]
        if missing:
            found.append(f"{rid}: missing columns {missing}")
            continue
        if rid in seen:
            found.append(f"{rid}: id repeated")
        seen.add(rid)
        if row["source"] not in SOURCES:
            found.append(f"{rid}: source {row['source']!r} is not one of {SOURCES}")
        if row["source"] in NEEDS_OWNER and not _OWNER.search(str(row["owner"])):
            found.append(f"{rid}: a {row['source']} row names no issue or owner comment")
        found += [f"{rid}: implemented_at {n!r} does not exist" for n in row["implemented_at"] if not resolve(n)]
        check = row["engine_check"]
        if check != "none" and not test_exists(check, root):
            found.append(f"{rid}: engine_check {check!r} does not exist")
        case = row["parity_case"]
        if shared(row) and case == "none":
            found.append(f"{rid}: played by {sorted(LEVELS & set(row['used_by']))} and has no parity_case")
        if case == NOT_MODELLED_CASE and (row["source"] != "not_modelled" or row["implemented_at"]):
            found.append(f"{rid}: parity_case 'not_modelled' needs a not_modelled row that nothing implements")
        elif case == NOT_MODELLED_CASE and not str(row["value"]).strip():
            found.append(f"{rid}: parity_case 'not_modelled' needs the reason in `value`")
        elif case not in ("none", UNGUARDED, NOT_MODELLED_CASE) and case not in guard_cases(root):
            found.append(f"{rid}: parity_case {case!r} is not a case of the parity guard")
        if len(row["implemented_at"]) > 1 and rid not in KNOWN_DUPLICATES:
            found.append(f"{rid}: implemented in {len(row['implemented_at'])} places and not in KNOWN_DUPLICATES")
    return found


def stale_duplicates(rows: list[dict[str, Any]]) -> list[str]:
    """The `KNOWN_DUPLICATES` entries whose row no longer has two places: the copy is gone, so drop the entry."""
    return [rid for rid in KNOWN_DUPLICATES if not any(r["id"] == rid and len(r["implemented_at"]) > 1 for r in rows)]


_HEADER = """\
# Mechanics ledger

For: people who change the simulator. You know Python and this repository.

This page is made from `src/mapgen/sim/ledger.yaml` by `scripts/docs/generate-reference.sh`. Do not edit it by hand. `tests/sim/test_ledger.py` checks the rows.

Each row is one game rule. `source` says where the value comes from: `theater`, `engine`, `measured`, `human_trace`, `derived`, `model_choice`, `placeholder` or `not_modelled`. A row that is a placeholder, a model choice or not modelled names the issue or owner comment that settles it. A row that the simulator plays in more than one place is listed in `KNOWN_DUPLICATES` with the issue that removes the copy. `engine_check` is the test that compares the simulator with `tests/fixtures/engine_golden.json`. `parity_case` is the case of `tests/sim/test_parity_guard.py` that plays the rule at each level. A rule that more than one level plays names a case, or `unguarded`. A rule that no level plays says `not_modelled`, and `value` gives the reason. Where the simulator disagrees with a measurement, the row holds the measured value, and `owner` is the issue that fixes it.

| Id | Rule | Source | Value | Implemented at | Engine check | Parity case | Used by | Owner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
"""  # noqa: E501 (Markdown paragraphs are one line each)


def _cell(value: Any) -> str:
    text = ", ".join(f"`{v}`" for v in value) if isinstance(value, list) else str(value)
    text = text.replace("|", "\\|")
    return text or "none"


def _section(title: str, intro: str, ids: list[str]) -> str:
    return f"\n## {title}\n\n{intro}\n\n" + "".join(f"- `{i}`\n" for i in ids)


def render(rows: list[dict[str, Any]], root: Path = ROOT) -> str:
    lines = ["| " + " | ".join(_cell(f"`{r[c]}`" if c == "id" else r[c]) for c in COLUMNS) + " |" for r in rows]
    page = _HEADER + "\n".join(lines) + "\n"
    none = unchecked(rows)
    open_cases = [str(r["id"]) for r in rows if r["parity_case"] == UNGUARDED]
    page += _section(
        "Measured, not checked",
        f"{len(none)} rows come from the engine or a measurement and have no engine check:",
        none,
    )
    page += _section(
        "Shared rules with no parity case",
        f"{len(open_cases)} rules that more than one level plays have no guard case:",
        open_cases,
    )
    page += "\n## Where the guard disagrees\n\n"
    page += "The `DISAGREE` entries of the parity guard: a level that plays a rule differently from level 0.\n\n"
    page += "".join(f"- `{case}`, {level}: {reason}\n" for case, level, reason in guard_disagreements(root))
    return page


def main(argv: list[str]) -> int:
    Path(argv[1]).write_text(render(load()), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
