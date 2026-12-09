"""The engine check's damage lane: the planned runs, and the damage rows of the results."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from srctools.vpk import VPK

from mapgen.build import engine_check as ec
from mapgen.build.engine_damage import damage_work
from mapgen.build.theater import Theater, load
from tests.build.test_engine_check_activity import RUNS, STAMP, _check, _setup, _step

WEAPON_TABLE = {"weapon_m4a1": "rifle", "weapon_m590": "shotgun"}


def _block(name: str, body: str) -> str:
    return f'    "{name}"\n    {{\n{body}\n    }}\n'


def theater_text(weapons: dict[str, str], armour: list[str], thrown: frozenset[str] = frozenset()) -> str:
    """A theater: each weapon with its ammo type, one rifleman class that can carry them all, the armour.

    An ammo type in ``thrown`` has no damage curve, as a grenade's has none.
    """
    guns = "".join(
        _block(name, f'        "ammo_clip"\n        {{\n            "ammo_type" "{ammo}"\n        }}')
        for name, ammo in weapons.items()
    )
    ammo = "".join(
        _block(
            a, '        "carry" "2"' if a in thrown else '        "damage"\n        {\n            "10" "40"\n        }'
        )
        for a in sorted(set(weapons.values()))
    )
    gear = "".join(
        _block(a, '        "damagehitgroups"\n        {\n            "hitgroup_chest" "0.5"\n        }') for a in armour
    )
    allowed = "".join(f'                "weapon" "{name}"\n' for name in weapons)
    return (
        '"theater"\n{\n'
        + _block("weapons", guns)
        + _block("ammo", ammo)
        + _block("player_gear", gear)
        + _block(
            "player_templates",
            '        "template_rifleman"\n        {\n            "allowed_items"\n            {\n'
            + allowed
            + "            }\n        }",
        )
        + _block(
            "teams",
            '        "security"\n        {\n            "squads"\n            {\n'
            '                "#Alpha"\n                {\n'
            '                    "#Rifleman" "template_rifleman"\n                }\n            }\n        }',
        )
        + "}\n"
    )


def _theater(weapons: dict[str, str], armour: list[str]) -> Theater:
    return load(lambda _name: theater_text(weapons, armour).encode("latin-1"), "t.theater")


def _guns(count: int) -> dict[str, str]:
    return {f"weapon_g{n:02d}": f"ammo{n:02d}" for n in range(count)}


def _damage_runs(lanes: list[list[ec.EngineRun]]) -> list[ec.EngineRun]:
    return sorted((r for lane in lanes for r in lane if r.name.startswith("damage-")), key=lambda r: r.name)


def test_the_pairs_split_into_runs_of_at_most_eight_each_pair_once() -> None:
    work = damage_work(_theater(_guns(17), ["gear_a"]))
    runs = _damage_runs(ec.plan(WEAPON_TABLE, None, work))
    sizes = [len(dict(r.convars)["mapgen_puppet_measure_damage"].split(",")) for r in runs]
    assert sizes == [8, 8, 1]
    given = [p for r in runs for p in dict(r.convars)["mapgen_puppet_measure_damage"].split(",")]
    assert sorted(given) == sorted(f"{w}={a}" for w, a in _guns(17).items())


def test_a_damage_run_sets_the_damage_step_and_the_armour_names() -> None:
    work = damage_work(_theater(_guns(2), ["gear_b", "gear_a"]))
    (run,) = _damage_runs(ec.plan(WEAPON_TABLE, None, work))
    convars = dict(run.convars)
    assert convars["mapgen_puppet_measure_steps"] == "damage"
    assert convars["mapgen_puppet_measure_armour"] == "gear_a,gear_b"
    assert convars["mapgen_puppet_measure_damage"] == "weapon_g00=ammo00,weapon_g01=ammo01"
    assert convars["mapgen_puppet_measure_classes"] == "weapon_g00=0:0,weapon_g01=0:0"


def test_named_armour_replaces_the_theater_gear() -> None:
    work = damage_work(_theater(_guns(1), ["gear_a", "gear_b"]), ["gear_b"])
    assert work.armour == ("gear_b",)


def test_one_weapon_is_taken_for_each_ammo_type() -> None:
    work = damage_work(_theater({"weapon_b": "ammo_x", "weapon_a": "ammo_x", "weapon_c": "ammo_y"}, []))
    assert work.pairs == (("weapon_a", "ammo_x"), ("weapon_c", "ammo_y"))


def test_a_weapon_whose_ammo_has_no_damage_curve_is_left_out() -> None:
    weapons = {"weapon_rifle": "ball", "weapon_smoke": "grenade_smoke"}
    text = theater_text(weapons, [], thrown=frozenset({"grenade_smoke"}))
    work = damage_work(load(lambda _name: text.encode("latin-1"), "t.theater"))
    assert work.pairs == (("weapon_rifle", "ball"),)


@pytest.mark.parametrize("armour", [9])
def test_more_armour_items_than_the_plugin_takes_is_an_error(armour: int) -> None:
    with pytest.raises(ec.EngineCheckError):
        damage_work(_theater(_guns(1), [f"gear_{n}" for n in range(armour)]))


def test_the_damage_runs_leave_the_other_runs_as_they_were_and_the_planned_time_grows() -> None:
    plain = ec.plan(WEAPON_TABLE)
    work = damage_work(_theater(_guns(17), ["gear_a"]))
    lanes = ec.plan(WEAPON_TABLE, None, work)
    without = [r for lane in lanes for r in lane if not r.name.startswith("damage-")]
    assert [r for lane in plain for r in lane] == without
    extra = sum(ec.planned_seconds(a, WEAPON_TABLE) for a in lanes) - sum(
        ec.planned_seconds(a, WEAPON_TABLE) for a in plain
    )
    assert extra == 3 * ec.RUN_START_SECONDS + 17 * 2 * ec.STEP_COST_SECONDS["damage"]


def _damage_line(weapon: str, ammo: str) -> str:
    return (
        f"{STAMP} measure damage map=fixture_measure uid=2 weapon={weapon} ammo={ammo} armour=none "
        "hitgroup=chest traced=chest distance=250 lost=20"
    )


def test_the_damage_rows_and_the_theater_comparison_are_written(tmp_path: Path) -> None:
    runs = dict(RUNS)
    for number, index in ((1, 1), (2, 8)):
        weapon = f"weapon_g{index:02d}"
        runs[f"damage-{number}"] = [
            _damage_line(weapon, f"ammo{index:02d}"),
            _step("damage", weapon),
            RUNS["ladder"][-1],
        ]
    acts, folder = _setup(tmp_path, runs)
    archive = VPK(tmp_path / "server" / "insurgency" / "insurgency_misc_dir.vpk", mode="w")
    archive.add_file(
        "scripts/theaters/default_checkpoint.theater", theater_text(_guns(9), ["gear_a"]).encode("latin-1")
    )
    archive.write_dirfile()
    result = _check(acts, damage=True)
    assert result.status == "ok", result.errors
    measure = json.loads((folder / "measure.json").read_text())
    assert {row["weapon"] for row in measure["damage"]} == {"weapon_g01", "weapon_g08"}
    compare = json.loads((folder / "theater_compare.json").read_text())
    assert {row["weapon"] for row in compare["rows"]} == {"weapon_g01", "weapon_g08"}
    assert "theater_compare.json" in result.files
    seen = [json.loads(line) for line in (tmp_path / "seen.jsonl").read_text().splitlines()]
    assert sorted(e["run"] for e in seen if e["run"].startswith("damage")) == ["damage-1", "damage-2"]


def test_a_damage_measurement_line_counts_as_progress_but_other_lines_do_not() -> None:
    progress = ec.RunProgress()
    damage = "L 12/08/2026 - 16:27:19: mapgen_puppet measure damage map=m uid=2 weapon=weapon_m40a1 lost=100"
    assert progress.read(damage, 5.0)
    assert progress.last_step_at is None
    assert not progress.read("L 12/08/2026 - 16:27:19: mapgen_puppet measure_failed uid=2 reason=no_armour", 6.0)
    step = "mapgen_puppet measure step map=m uid=2 name=damage weapon=weapon_m40a1 status=failed reason=no_armour"
    assert progress.read(step, 7.0)
    assert progress.last_step_at == 7.0


def test_the_damage_step_cost_is_the_measured_seconds_of_a_weapon_and_armour_item() -> None:
    # 17 weapons took 3936 game seconds at timescale 4 for 8 of their 10 tries: 14.5 s a weapon and item.
    assert ec.STEP_COST_SECONDS["damage"] == round(3936 / 4 / 17 * 10 / 8 / 5)
