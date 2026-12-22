"""The combat rule steps of the measurement puppet: the plan of their tries, their wiring and their log lines."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from srctools import Keyvalues

from mapgen.build import engine_check as ec
from mapgen.build.measure import STEP_NAMES, read_measurements
from mapgen.build.measure_combat import CASES, FIELDS, GAITS, PROTECTION_CASES, STEPS

ROOT = Path(__file__).resolve().parents[2]
BUILDER = ROOT / "images" / "builder"
SOURCEMOD = BUILDER / "sourcemod"
COMBAT = (SOURCEMOD / "mapgen_combat.inc").read_text()
MEASURE = (SOURCEMOD / "mapgen_measure.inc").read_text()
# One value for each conversion of a line format.
VALUES = {"s": "weapon_m4a1", "d": 1, "f": 0.5}


def _strings(source: str, name: str) -> list[str]:
    found = re.search(rf"char {name}\[\]\[\] = \{{([^}}]*)\}};", source)
    assert found is not None, name
    return re.findall(r'"(\w+)"', found.group(1))


def _floats(name: str) -> list[float]:
    found = re.search(rf"float {name}\[\] = \{{([^}}]*)\}};", COMBAT)
    assert found is not None, name
    return [float(value) for value in found.group(1).split(",")]


def _defined(name: str) -> str:
    found = re.search(rf"#define {name} (\S+)", COMBAT)
    assert found is not None, name
    return found.group(1).strip('"')


def _formats() -> dict[str, str]:
    formats = re.findall(r'LogToGame\("mapgen_puppet measure (\w+) ([^"]*)"', COMBAT)
    assert len(formats) == len(dict(formats))
    return dict(formats)


def test_every_line_of_the_plugin_has_the_fields_that_the_reader_takes() -> None:
    logged = {kind: {pair.split("=")[0] for pair in text.split()} for kind, text in _formats().items()}
    assert logged == {kind: set(fields) for kind, fields in FIELDS.items()}


def test_the_reader_reads_the_lines_that_the_plugin_formats() -> None:
    fixed: dict[str, dict[str, Any]] = {
        "hit_slow": {"gait": "run", "case": "chest", "traced": 2, "top": 200.0},
        "spawn_protection": {"case": "early"},
        "bot_damage": {"hitgroup": 2},
    }
    lines = []
    for kind in ("hit_slow_tick", "hit_slow", "spawn_protection", "bot_damage_victim", "bot_damage", "bot_damage_try"):
        pairs = [pair.split("=") for pair in _formats()[kind].split()]
        values = tuple(
            {"map": "fixture_measure"}.get(key, fixed.get(kind, {}).get(key, VALUES[form[-1]])) for key, form in pairs
        )
        lines.append(f"mapgen_puppet measure {kind} {_formats()[kind] % values}")
    document: Any = read_measurements(lines, {})
    assert document["hit_slow"][0]["tries"] == 1
    assert document["spawn_protection"][0]["tries"] == 1
    assert document["bot_damage"][0]["hits"] == 1
    assert document["bot_damage_victim"]["client"] == "yes"
    assert document["bot_damage_values"][0]["pellets"] == 1


def test_the_plugin_and_the_reader_name_the_same_cases_and_steps() -> None:
    assert sorted(_strings(COMBAT, "HIT_SLOW_GAITS")) == sorted(GAITS)
    assert _strings(COMBAT, "HIT_SLOW_CASES") == list(CASES)
    assert sorted(_strings(COMBAT, "PROTECTION_CASES")) == sorted(PROTECTION_CASES)
    names = _strings(MEASURE, "MEASURE_STEP_NAMES")
    for step in STEPS:
        number = re.search(rf"#define MEASURE_STEP_{step.upper()} (\d+)", MEASURE)
        assert number is not None, step
        assert names[int(number.group(1))] == step
        assert step in STEP_NAMES


def test_the_plugin_plans_the_hit_groups_of_each_case() -> None:
    found = re.search(r"int HIT_SLOW_GROUPS\[\]\[2\] = \{(.*)\};", COMBAT)
    assert found is not None
    groups = [tuple(sorted({int(a), int(b)})) for a, b in re.findall(r"\{(\d), (\d)\}", found.group(1))]
    # The game's numbers: head 1, chest 2, stomach 3, arms 4 and 5, legs 6 and 7.
    assert dict(zip(_strings(COMBAT, "HIT_SLOW_CASES"), groups, strict=True)) == {
        "head": (1,),
        "chest": (2,),
        "stomach": (3,),
        "arm": (4, 5),
        "leg": (6, 7),
        "leg_arm": (6, 7),
        "chest_armour": (2,),
    }


def test_the_protection_shots_and_acts_are_at_the_asked_seconds_after_the_spawn() -> None:
    cases = _strings(COMBAT, "PROTECTION_CASES")
    acts = re.search(r"int PROTECTION_ACTS\[\] = \{([^}]*)\};", COMBAT)
    assert acts is not None
    kinds = [name.strip().removeprefix("PROTECTION_") for name in acts.group(1).split(",")]
    plan = dict(
        zip(cases, zip(_floats("PROTECTION_SHOT"), kinds, _floats("PROTECTION_ACT_AT"), strict=True), strict=True)
    )
    assert plan == {
        "early": (10.0, "NONE", 0.0),
        "late": (31.0, "NONE", 0.0),
        "fired_early": (10.0, "FIRE", 3.0),
        "fired_late": (10.0, "FIRE", 6.0),
        "thrown": (10.0, "THROW", 6.0),
        "outside": (10.0, "NONE", 0.0),
        "wave": (10.0, "NONE", 0.0),
    }
    assert int(_defined("PROTECTION_CASE_OUTSIDE")) == cases.index("outside")
    assert int(_defined("PROTECTION_CASE_WAVE")) == cases.index("wave")


def test_the_runner_is_watched_for_three_seconds_in_three_tries_of_each_case() -> None:
    assert float(_defined("HIT_SLOW_WATCH")) == 3.0
    assert int(_defined("HIT_SLOW_TRIES")) == 3
    assert float(_defined("HIT_SLOW_SECOND")) == 0.5


def test_the_plugin_uses_the_weapons_that_the_check_looks_for_in_the_theater() -> None:
    assert _defined("PROTECTION_GUN") == ec.COMBAT_WEAPON
    assert _defined("PROTECTION_GRENADE") == ec.COMBAT_GRENADE
    assert int(_defined("BOT_DAMAGE_VALUES")) >= len(ec.BOT_DAMAGE_VALUES)


def test_every_setting_of_the_combat_runs_is_a_convar_of_the_plugin() -> None:
    created = set(re.findall(r'CreateConVar\("(\w+)"', COMBAT))
    common = {"mapgen_puppet_measure", "mapgen_puppet_measure_steps"}
    runs = ec.CombatRuleWork(ec.COMBAT_RULE_STEPS, "heavy_armor").runs()
    assert {name for run in runs for name, _ in run.convars} - common == created


@pytest.mark.parametrize("path", [BUILDER / "Dockerfile", ROOT / ".dockerignore"])
def test_the_image_build_gets_the_combat_file(path: Path) -> None:
    assert "mapgen_combat.inc" in path.read_text()


def test_the_game_functions_of_the_combat_tries_have_a_symbol_in_the_gamedata() -> None:
    assert '#include "mapgen_combat.inc"' in (SOURCEMOD / "mapgen_puppet.sp").read_text()
    wanted = set(re.findall(r'(?:SDKConf_Signature|CombatPrepareAnswer\(conf), "([\w:]+)"', COMBAT))
    assert wanted == {
        "CINSRules::RespawnPlayers",
        "CINSPlayer::HasSpawnProtection",
        "CINSPlayer::InSpawnZone",
        "CBasePlayer::IsBot",
    }
    tree = Keyvalues.parse((SOURCEMOD / "mapgen_director.games.txt").read_text())
    signatures = tree.find_key("Games").find_key("insurgency").find_key("Signatures")
    assert wanted <= {entry.real_name for entry in signatures}


def test_the_runner_is_hit_in_each_group_at_a_run_and_a_sprint_and_in_the_leg_while_crouched() -> None:
    planned = "gait == HIT_SLOW_CROUCH ? which == HIT_SLOW_LEG : gait == HIT_SLOW_SPRINT || which <= HIT_SLOW_LEG"
    assert f"bool planned = {planned};" in COMBAT
    cases = _strings(COMBAT, "HIT_SLOW_CASES")
    assert cases[int(_defined("HIT_SLOW_LEG"))] == "leg"
    assert cases[int(_defined("HIT_SLOW_LEG_ARM"))] == "leg_arm"
    assert cases[int(_defined("HIT_SLOW_ARMOUR"))] == "chest_armour"
    assert set(cases[: int(_defined("HIT_SLOW_LEG")) + 1]) == {"head", "chest", "stomach", "arm", "leg"}
    gaits = _strings(COMBAT, "HIT_SLOW_GAITS")
    assert [gaits[int(_defined(f"HIT_SLOW_{name}"))] for name in ("RUN", "SPRINT", "CROUCH")] == gaits


def test_a_wave_comes_from_the_call_that_the_game_makes_for_a_respawn_wave() -> None:
    assert "SDKCall(g_respawnPlayers, false, true, SECURITY_TEAM, false);" in COMBAT


def test_the_shooter_of_each_step_is_on_the_team_that_the_step_needs() -> None:
    team = COMBAT[COMBAT.index("int CombatMeasureTeam()") : COMBAT.index("void CombatAddTries()")]
    protection = team.index("g_measureProtection.GetString(")
    insurgent = team.index("return INSURGENT_TEAM;")
    slowed = team.index("g_measureHitSlow.GetString(")
    assert protection < insurgent < slowed < team.index("? 0 : SECURITY_TEAM;")
    seating = (SOURCEMOD / "mapgen_seating.inc").read_text()
    chosen = seating[seating.index("int MeasurePuppet()") :]
    assert chosen.index("int team = CombatMeasureTeam();") < chosen.index("g_puppetTeam[i] != team")


def test_every_end_of_a_combat_try_puts_bot_damage_back() -> None:
    def body(source: str, name: str) -> str:
        found = re.search(rf"\nvoid {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", source, re.S)
        assert found is not None, name
        return found.group(1)

    act = body(COMBAT, "BotDamageAct")
    kept, changed = act.find("g_botDamageWas = factor.FloatValue;"), act.find("factor.FloatValue = value;")
    assert -1 < kept < changed
    back = re.compile(r"if \(g_botDamageSet\)\s*\{.*factor\.FloatValue = g_botDamageWas;", re.S)
    assert back.search(body(COMBAT, "CombatCleanup"))
    for source, name in ((COMBAT, "CombatEnd"), (MEASURE, "MeasureFail"), (MEASURE, "MeasureReset")):
        assert "CombatCleanup();" in body(source, name), name


def test_the_victim_of_a_stock_bot_keeps_its_health_between_two_tries() -> None:
    # With 100 health put back, the bot, which goes on shooting, killed the puppet 0.3 s into the next try.
    clean = COMBAT.split("\nvoid CombatCleanup()")[1].split("\n}\n")[0]
    assert "CombatHealth(g_botDamageVictim, BOT_DAMAGE_HEALTH);" in clean
    assert "CombatHealth(g_botDamageVictim, 100);" not in clean
