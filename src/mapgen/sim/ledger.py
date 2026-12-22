"""The mechanics ledger: reads `ledger.yaml`, checks its rows and writes `docs/dev/mechanics-ledger.md`.

Run as `python -m mapgen.sim.ledger <path>`; `scripts/docs/generate-reference.sh` does, and `make docs-check`
fails when the committed page differs. `python -m mapgen.sim.ledger --owners` asks GitHub (through `gh`) whether each
`not_modelled` row still has an open owner; `make precheck` runs it when a branch changes the ledger. It is not a CI
test, because closing an issue would then turn an unrelated run red.
"""

from __future__ import annotations

import ast
import functools
import importlib
import re
import subprocess
import sys
from collections.abc import Callable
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
# The only rows that may still say `unguarded`. The list gets shorter, never longer: a new shared rule comes with its
# case, and a row that gets one leaves the list.
OPEN_CASES: Final = frozenset(
    {
        "aim.tracking_lag",
        "armour.blasts",
        "collision.route_links",
        "door.bullets",
        "explosives.direct_hit",
        "explosives.fire_out",
        "gun.attachment_recoil_spread",
        "gun.bipod",
        "gun.laser",
        "kill.credit",
        "latency.order",
        "perception.seen_impacts",
        "respawn.new_kit",
        "round.no_waves",
        "round.spawn_points",
        "settings.ranges",
        "sight.area_matrix",
        "sound.silencer",
        "tick.order_of_a_shot",
        "view.hit_kick",
        "w19.draw_after_throw",
        "w39.bullet_friendly_fire",
        "w42.armour_misread",
        "w45.impact_explosives",
        "w48.blast_damage",
        "w51.fire_area",
        "w55.launcher_order",
        "w55.launcher_rounds",
        "w56.cache_blast",
        "w56.cache_by_explosive",
        "w57.suppression",
        "w57.suppression_from_blasts",
        "w58.suppression_sway",
        "w64.resupply",
        "w65.class_kits",
    }
)
# A rule that no level plays has nothing to stage: its `parity_case` says so. Only a `not_modelled` row with no
# implementation may say it, and its `value` gives the reason.
NOT_MODELLED_CASE: Final = "not_modelled"
ROOT: Final = Path(__file__).resolve().parents[3]
PARITY_GUARD: Final = "tests/sim/test_parity_guard.py"
_OWNER = re.compile(r"#(\d+)")
# The decision log. An owner cites a decision as "#50: what was decided"; the bare number says nothing.
DECISION_LOG: Final = 50
_DECISION = re.compile(rf"#{DECISION_LOG}: *\w")

# Code that an environment gets through another module: the hull field is built from the collision mesh, and the
# curriculum features play the door rules. An environment that imports the module on the right uses the code on the
# left, though it does not name it.
CARRIED_BY: Final[dict[str, str]] = {
    "mapgen.geometry.collision": "mapgen.sim.hullfield",
    "mapgen.sim.hullfield.mesh_triangles": "mapgen.sim.hullfield",
    "mapgen.sim.doors": "mapgen.sim.features",
    "mapgen.sim.foliage": "mapgen.sim.jaxbatch.JaxBatch",
}

# A rule whose code a level imports but can never play, with the reason. `used_by` then leaves the level out.
IMPORTED_NOT_PLAYED: Final[dict[tuple[str, str], str]] = {
    ("round.cache_destroy", "level1"): "every level 1 map has one stage, and its objective is None",
    ("w56.cache_by_explosive", "level1"): "every level 1 map has one stage, and its objective is None",
    ("round.counterattack", "level1"): "every level 1 map has one stage, and its objective is None",
    ("round.capture_progress", "level1"): "every level 1 map has one stage, and its objective is None",
    ("round.capture_respawn", "level1"): "every level 1 map has one stage, and its objective is None",
    ("round.capture_heal", "level1"): "every level 1 map has one stage, and its objective is None",
    ("sight.flashlight", "level2"): "darkness hides nobody there: level 2 has no position noise",
    ("sight.night_vision", "level2"): "darkness hides nobody there: level 2 has no position noise",
    (
        "sight.things_on_the_floor",
        "level2",
    ): "only level 1 calls it: the commander reads neither fires nor dropped items",
    ("w45.grenade_bounce", "level1"): "a throw is cooked to go off as it lands",
    ("w45.grenade_bounce", "level2"): "a throw is cooked to go off as it lands",
    ("stock_bot.teammate_in_line", "level1"): "no bot of level 1 plays as one of the game's own bots",
    ("w58.suppression_sway", "level1"): "no round reads the sway",
    ("w58.suppression_sway", "level2"): "no round reads the sway",
    ("w37.penetration", "level0"): "level 0 has one opposing body, so a round meets nobody behind it",
}

# A rule whose code is written and that no level plays yet, with the reason. Nothing in `src` reads its
# `implemented_at`, so its engine check proves the code and not what a bot meets.
WRITTEN_NOT_PLAYED: Final[dict[str, str]] = {
    "w58.suppression_sway": "no round reads the sway",
}

# A rule whose `switch` is off in the final configuration of a level, with the reason. An "open" reason is work that is
# not done; "decided" is a decision of the owner. An entry whose switch is on is an error, so this list only shrinks.
SWITCHED_OFF: Final[dict[tuple[str, str], str]] = {
    **dict.fromkeys(
        [(row, level) for row in ("stance.slide", "stance.slide.start") for level in ("level0", "level1")],
        "open: `stages` turns the slide on with its level-0 stage",
    ),
    ("w24.aimed_zoom", "level1"): "decided: it zooms with every sight, and only magnified optics zoom",
    **dict.fromkeys(
        [
            (f"c4.{r}", level)
            for r in ("blast", "throw", "trigger", "times", "owner_death", "one_charge", "set_off_by_blast", "hold")
            for level in ("level1", "level2")
        ],
        "open: no stage plays the C4 and the IED yet",
    ),
    ("c4.seen", "level1"): "open: no stage plays the C4 and the IED yet",
    ("c4.orders", "level1"): "open: no stage plays the C4 and the IED yet",
    **dict.fromkeys(
        [
            ("move.jump", "level0"),
            *((rule, level) for rule in ("move.jump", "move.jump.links") for level in ("level1", "level2")),
        ],
        "open: `stages` turns the jump on with the stage and the exam of the jump",
    ),
}

# A rule played in two places is allowed only here, each with the issue that removes the copy.
KNOWN_DUPLICATES: Final[dict[str, str]] = {
    "door.blocks": "#4314",
    "ladder.mount_dismount": "#3865",
    "w2.fire_modes": "#3927",
    "w5.spread_cone": "#3928",
    "w12.ammo_count_noise": "#3927",
    "w14.reload_start": "#3927",
    "w17.racking": "#3927",
    "w27.hit_silhouette": "#3928",
    "w30.kill_rate": "#3928",
    "w31.bullet_damage_model": "#3928",
    "w34.shotgun_pellets": "#3928",
    "w36.armour": "#3928",
    "w38.damage_falloff": "#3928",
    "w54.launcher_flight": "#3962",
    "w55.launcher_level0": "#3962",
    "w55.launcher_order": "#3962",
}


# The committed files that hold the game's own numbers (or, for the human limits, those of people in recorded rounds),
# and the module that reads each. A test that reads one of them
# (itself, or through a helper of the tests) compares the simulator with the game.
_GAME_DATA: Final = re.compile(
    r"engine_golden|theater_values|theater_reads|weapon_timings|weapon_stats|kit_values|class_limits|weapon_slots"
    r"|launcher_table|live_classes|hit_groups|aimed_zoom.load|human_limits\.json|human_aim_hold\.json|human_first_aim\.json"
)
# The engine checks that read no such file, each with the source of the number that the test states. An `engine_check`
# that neither reads a file nor is listed there compares the simulator with itself, and `problems` refuses it.
QUOTES_PATH: Final = Path(__file__).with_name("ledger_quotes.yaml")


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


@functools.cache
def quoted_checks() -> dict[str, str]:
    """The checks of `ledger_quotes.yaml`, each with the source of its number."""
    quotes: dict[str, str] = YAML(typ="safe").load(QUOTES_PATH)
    return quotes


def _definitions(tree: ast.Module) -> dict[str, ast.stmt]:
    """The top-level statement that gives each name of a module its value."""
    found: dict[str, ast.stmt] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            found[node.name] = node
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            found |= {n.id: node for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
        elif isinstance(node, ast.ImportFrom):
            found |= {a.asname or a.name: node for a in node.names}
    return found


def uses_game_data(node: str, root: Path) -> bool:
    """Whether a `path::name` test reads a file of the game's numbers, itself or through what it uses in the tests."""
    file, _, name = node.partition("::")
    todo, done = [(file, name)], set[tuple[str, str]]()
    while todo:
        at = todo.pop()
        if at in done or not (root / at[0]).is_file():
            continue
        done.add(at)
        text = (root / at[0]).read_text(encoding="utf-8")
        found = _definitions(ast.parse(text)).get(at[1])
        if found is None:
            continue
        if isinstance(found, ast.ImportFrom):
            module = found.module or ""
            real = next(a.name for a in found.names if at[1] in (a.asname, a.name))
            if _GAME_DATA.search(f"{module}.{real}"):
                return True
            if module.startswith("tests."):
                todo.append((module.replace(".", "/") + ".py", real))
            continue
        if _GAME_DATA.search(ast.unparse(found)):
            return True
        todo += [(at[0], n.id) for n in ast.walk(found) if isinstance(n, ast.Name)]
        todo += [(at[0], n.arg) for n in ast.walk(found) if isinstance(n, ast.arg)]
    return False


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
    """The rule ids of the parity guard: the keys of its `RULES` table and of its modules `parity_cases_*.py`."""
    files = [root / PARITY_GUARD, *sorted((root / PARITY_GUARD).parent.glob("parity_cases_*.py"))]
    tables = [_assigned(ast.parse(path.read_text(encoding="utf-8")), "RULES") for path in files]
    return [str(k.value) for t in tables if isinstance(t, ast.Dict) for k in t.keys if isinstance(k, ast.Constant)]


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


@functools.cache
def environment_imports(level: str) -> frozenset[str]:
    """The dotted names that the environment module of `level` imports or reads from a module it imports, with the
    modules themselves. The source is read, not run."""
    tree = ast.parse(Path(__file__).with_name(f"{level}env.py").read_text(encoding="utf-8"))
    bound: dict[str, str] = {}
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            bound |= {a.asname or a.name: f"{node.module}.{a.name}" for a in node.names}
    found |= set(bound.values())
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in bound:
            found.add(f"{bound[node.value.id]}.{node.attr}")
    return frozenset(found)


def _within(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(f"{prefix}.")


def imports_code(level: str, name: str) -> bool:
    """Whether the environment of `level` holds the code `name` (`module.attr[.attr]`), imports it, or gets it through
    the module that `CARRIED_BY` names."""
    imported = environment_imports(level)
    if _within(name, f"mapgen.sim.{level}env"):
        return True
    if any(_within(name, code) and carrier in imported for code, carrier in CARRIED_BY.items()):
        return True
    parts = name.split(".")
    # A module alone is not enough: an environment that imports one function of a module does not use the others.
    return any(".".join(parts[:cut]) in imported and not _is_module(parts[:cut]) for cut in range(2, len(parts) + 1))


def _is_module(parts: list[str]) -> bool:
    path = Path(__file__).resolve().parents[2].joinpath(*parts)
    return path.is_dir() or path.with_suffix(".py").is_file()


def owner_issues(row: dict[str, Any]) -> list[int]:
    """The issues the row's owner names, without the decision log."""
    return [n for n in map(int, _OWNER.findall(str(row["owner"]))) if n != DECISION_LOG]


def cites_decision(row: dict[str, Any]) -> bool:
    return _DECISION.search(str(row["owner"])) is not None


def switches(row: dict[str, Any]) -> dict[str, list[str]]:
    """By level, the settings that must be on for the rule to be played; no entry means that nothing turns it off."""
    return {level: [names] if isinstance(names, str) else list(names) for level, names in row.get("switch", {}).items()}


def switch_problems(rows: list[dict[str, Any]], is_on: Callable[[str, str], bool]) -> list[str]:
    """The rules that the final configuration of a level leaves out without an entry in `SWITCHED_OFF`, the switches
    that do not exist, and the entries whose switch is on or gone. `is_on` is `finalconfigs.switch_is_on`."""
    found: list[str] = []
    off: set[tuple[str, str]] = set()
    for row in rows:
        for level, names in switches(row).items():
            for name in names:
                try:
                    on = is_on(level, name)
                except KeyError:
                    found.append(f"{row['id']}: {level} has no setting {name!r}")
                    continue
                if not on:
                    off.add((row["id"], level))
                    if (row["id"], level) not in SWITCHED_OFF:
                        found.append(f"{row['id']}: {name!r} is off in the final configuration of {level}")
    found += [f"{rid}: SWITCHED_OFF names {level}, where it is on" for rid, level in sorted(set(SWITCHED_OFF) - off)]
    return found


def ownerless(rows: list[dict[str, Any]], is_open: Callable[[int], bool]) -> list[str]:
    """The `not_modelled` rows that cite no decision and whose issues are all closed, one line each."""
    return [
        f"{r['id']}: not_modelled, and its owner {r['owner']!r} is neither an open issue nor a decision on "
        f"#{DECISION_LOG}"
        for r in rows
        if r["source"] == "not_modelled" and not cites_decision(r) and not any(map(is_open, owner_issues(r)))
    ]


@functools.cache
def _open_on_github(number: int) -> bool:
    command = ["gh", "issue", "view", str(number), "--json", "state", "--jq", ".state"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip() == "OPEN"


def unchecked(rows: list[dict[str, Any]]) -> list[str]:
    """The ids of the measured and engine rows with no engine check."""
    return [str(r["id"]) for r in rows if r["source"] in ("engine", "measured") and r["engine_check"] == "none"]


def _check_problems(rid: str, check: str, root: Path) -> list[str]:
    if check == "none":
        return []
    if not test_exists(check, root):
        return [f"{rid}: engine_check {check!r} does not exist"]
    if check not in quoted_checks() and not uses_game_data(check, root):
        return [f"{rid}: engine_check {check!r} uses no game data"]
    return []


def _open_case(rid: str, case: str) -> list[str]:
    """Whether a row may say `unguarded`: only the rows of `OPEN_CASES`. A row on that list that has its case is no
    error: cases land at the same time from several branches, and each would else make the others red."""
    if case == UNGUARDED and rid not in OPEN_CASES:
        return [
            f"{rid}: a new shared rule may not be 'unguarded'. Add a case to `RULES` in "
            "tests/sim/test_parity_guard.py that plays it at each level and name it in `parity_case`. If at most one "
            "level plays the rule, write 'none', take the other levels out of `used_by` and give the reason in "
            "IMPORTED_NOT_PLAYED"
        ]
    return []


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
        elif row["source"] == "not_modelled" and not cites_decision(row) and not owner_issues(row):
            found.append(f"{rid}: a not_modelled row names an issue, or says what #{DECISION_LOG} decided")
        found += [f"{rid}: implemented_at {n!r} does not exist" for n in row["implemented_at"] if not resolve(n)]
        found += [
            f"{rid}: the environment of {level} imports {name}, and used_by does not list {level}"
            for level in sorted(LEVELS - set(row["used_by"]))
            for name in row["implemented_at"]
            if imports_code(level, name) and (rid, level) not in IMPORTED_NOT_PLAYED
        ]
        found += [
            f"{rid}: switch names {level}, which used_by does not list"
            for level in switches(row)
            if level not in LEVELS & set(row["used_by"])
        ]
        found += _check_problems(rid, row["engine_check"], root)
        case = row["parity_case"]
        if shared(row) and case == "none":
            found.append(f"{rid}: played by {sorted(LEVELS & set(row['used_by']))} and has no parity_case")
        if case == NOT_MODELLED_CASE and (row["source"] != "not_modelled" or row["implemented_at"]):
            found.append(f"{rid}: parity_case 'not_modelled' needs a not_modelled row that nothing implements")
        elif case == NOT_MODELLED_CASE and not str(row["value"]).strip():
            found.append(f"{rid}: parity_case 'not_modelled' needs the reason in `value`")
        elif case not in ("none", UNGUARDED, NOT_MODELLED_CASE) and case not in guard_cases(root):
            found.append(f"{rid}: parity_case {case!r} is not a case of the parity guard")
        found += _open_case(rid, case)
        if len(row["implemented_at"]) > 1 and rid not in KNOWN_DUPLICATES:
            found.append(f"{rid}: implemented in {len(row['implemented_at'])} places and not in KNOWN_DUPLICATES")
    return found


@functools.cache
def _names_read() -> frozenset[str]:
    """Each name that the code under `src` reads, as a bare name or as an attribute."""
    found: set[str] = set()
    for path in (ROOT / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute):
                found.add(node.attr)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                found.add(node.id)
    return frozenset(found)


def not_played(rows: list[dict[str, Any]]) -> list[str]:
    """The rows that name code which nothing in `src` reads: the simulator cannot play it from there."""
    return [r["id"] for r in rows if any(p.rpartition(".")[2] not in _names_read() for p in r["implemented_at"])]


_NO_EFFECT = re.compile(
    r"\bno (?:effect|wider|difference)\b|\bchanges? (?:no|nothing)\b|\b(?:does|do|did) not change\b", re.IGNORECASE
)
_CONTROL = re.compile(r"\bControl: *\w")


def without_control(rows: list[dict[str, Any]]) -> list[str]:
    """The rows that say that something has no effect in the game and name no control: what shows that the condition was
    on in the measured run. A row that rests on a static read says so instead."""
    found = []
    for row in rows:
        value = str(row["value"])
        read = row["source"] == "engine" and "static read" in value.lower()
        claims = row["source"] in {"engine", "measured"} and _NO_EFFECT.search(f"{row['rule']} {value}")
        if claims and not read and not _CONTROL.search(value):
            found.append(row["id"])
    return found


def stale_quotes(rows: list[dict[str, Any]]) -> list[str]:
    """The checks of `ledger_quotes.yaml` that no row names."""
    return sorted(set(quoted_checks()) - {str(r["engine_check"]) for r in rows})


def stale_duplicates(rows: list[dict[str, Any]]) -> list[str]:
    """The `KNOWN_DUPLICATES` entries whose row no longer has two places: the copy is gone, so drop the entry."""
    return [rid for rid in KNOWN_DUPLICATES if not any(r["id"] == rid and len(r["implemented_at"]) > 1 for r in rows)]


_HEADER = """\
# Mechanics ledger

For: people who change the simulator. You know Python and this repository.

This page is made from `src/mapgen/sim/ledger.yaml` by `scripts/docs/generate-reference.sh`. Do not edit it by hand. `tests/sim/test_ledger.py` checks the rows.

Each row is one game rule. `source` says where the value comes from: `theater`, `engine`, `measured`, `human_trace`, `derived`, `model_choice`, `placeholder` or `not_modelled`. A row that is a placeholder, a model choice or not modelled names the issue or owner comment that settles it. A row that the simulator plays in more than one place is listed in `KNOWN_DUPLICATES` with the issue that removes the copy. `engine_check` is the test that compares the simulator with `tests/fixtures/engine_golden.json`. `parity_case` is the case of `tests/sim/test_parity_guard.py` that plays the rule at each level. A rule that more than one level plays names a case. `unguarded` marks the rows whose case is still missing (`OPEN_CASES`): no new row may say it. A rule that no level plays says `not_modelled`, and `value` gives the reason. `used_by` lists every level whose environment imports the code in `implemented_at`, directly or through the hull field or the curriculum features. A setting can still keep the rule off at that level. The field `switch` in the data file names that setting, and the list at the end of this page has the rules that the final configurations in `trainer/` leave out. Where the simulator disagrees with a measurement, the row holds the measured value, and `owner` is the issue that fixes it.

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
    page += "\n## Rules that a final configuration leaves out\n\n"
    page += "The rule's switch is off in the final configuration of the level (`SWITCHED_OFF`).\n\n"
    page += "".join(f"- `{rid}`, {level}: {reason}\n" for (rid, level), reason in sorted(SWITCHED_OFF.items()))
    page += "\n## Where the guard disagrees\n\n"
    page += "The `DISAGREE` entries of the parity guard: a level that plays a rule differently from level 0.\n\n"
    page += "".join(f"- `{case}`, {level}: {reason}\n" for case, level, reason in guard_disagreements(root))
    return page


def main(argv: list[str]) -> int:
    if argv[1] == "--owners":
        found = ownerless(load(), _open_on_github)
        print("\n".join(found) or "every not_modelled row has an open issue or a decision")
        return 1 if found else 0
    Path(argv[1]).write_text(render(load()), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
