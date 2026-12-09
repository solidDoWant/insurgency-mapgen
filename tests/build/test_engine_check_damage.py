"""The engine check's damage lane: the planned runs, and the damage rows of the results."""

from __future__ import annotations

import json
import math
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


def theater_text(
    weapons: dict[str, str],
    armour: list[str],
    thrown: frozenset[str] = frozenset(),
    rpm: dict[str, int] | None = None,
) -> str:
    """A theater: each weapon with its ammo type, one rifleman class that can carry them all, the armour.

    An ammo type in ``thrown`` has no damage curve, as a grenade's has none. ``rpm`` gives the
    ``rounds_per_minute`` of a weapon; by default every weapon has 600, the others none.
    """
    rates = dict.fromkeys(weapons, 600) if rpm is None else rpm
    guns = "".join(
        _block(
            name,
            f'        "ammo_clip"\n        {{\n            "ammo_type" "{ammo}"\n        }}'
            + (f'\n        "rounds_per_minute" "{rates[name]}"' if name in rates else ""),
        )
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


def _theater(weapons: dict[str, str], armour: list[str], rpm: dict[str, int] | None = None) -> Theater:
    return load(lambda _name: theater_text(weapons, armour, rpm=rpm).encode("latin-1"), "t.theater")


def _guns(count: int) -> dict[str, str]:
    return {f"weapon_g{n:02d}": f"ammo{n:02d}" for n in range(count)}


def _damage_runs(lanes: list[list[ec.EngineRun]]) -> list[ec.EngineRun]:
    return sorted((r for lane in lanes for r in lane if r.name.startswith("damage-")), key=lambda r: r.name)


def _run_pairs(run: ec.EngineRun) -> list[str]:
    return dict(run.convars)["mapgen_puppet_measure_damage"].split(",")


def _run_seconds(run: ec.EngineRun, work: ec.DamageWork) -> float:
    return ec.planned_seconds([run], WEAPON_TABLE, work)


def test_the_pairs_split_into_runs_of_at_most_eight_each_pair_once() -> None:
    work = damage_work(_theater(_guns(17), ["gear_a"]))
    runs = _damage_runs(ec.plan(WEAPON_TABLE, None, work))
    sizes = sorted(len(_run_pairs(r)) for r in runs)
    assert sizes == [5, 6, 6]
    given = [p for r in runs for p in _run_pairs(r)]
    assert sorted(given) == sorted(f"{w}={a}" for w, a in _guns(17).items())


def _stock_like_work() -> ec.DamageWork:
    """17 pairs and 4 armour items, as the stock theater has, with 3 weapons that cycle by hand."""
    guns = _guns(17)
    hand = {"weapon_g08", "weapon_g09", "weapon_g10"}
    rpm = {name: 700 for name in guns if name not in hand}
    return damage_work(_theater(guns, ["gear_a", "gear_b", "gear_c", "gear_d"], rpm))


def test_a_weapon_without_rounds_per_minute_cycles_by_hand() -> None:
    assert _stock_like_work().manual == {"weapon_g08", "weapon_g09", "weapon_g10"}


def test_no_damage_run_plans_more_than_its_share_of_the_run_limit() -> None:
    work = _stock_like_work()
    runs = _damage_runs(ec.plan(WEAPON_TABLE, None, work))
    assert all(_run_seconds(run, work) <= ec.DAMAGE_RUN_SECONDS for run in runs)
    # The stock theater's longest damage steps, over 4 items and none: 59 wall seconds for a weapon with a
    # rate of fire and 167 for one without. Each run stays well below the worker's 600 s limit.
    measured = [
        ec.RUN_START_SECONDS + sum(167 if p.split("=")[0] in work.manual else 59 for p in _run_pairs(run))
        for run in runs
    ]
    assert max(measured) <= 600 / 2


def test_the_weapons_that_cycle_by_hand_are_spread_over_the_runs() -> None:
    work = _stock_like_work()
    runs = _damage_runs(ec.plan(WEAPON_TABLE, None, work))
    by_hand = [sum(p.split("=")[0] in work.manual for p in _run_pairs(run)) for run in runs]
    assert max(by_hand) == 1


def test_a_run_holds_damage_work_up_to_the_planned_limit_and_not_past_it() -> None:
    # One armour item and no rate of fire: as many pairs as fit within the run's planned limit share a run.
    per_pair = 2 * ec.STEP_COST_SECONDS["damage_manual"]
    count = (ec.DAMAGE_RUN_SECONDS - ec.RUN_START_SECONDS) // per_pair
    one_run = damage_work(_theater(_guns(count), ["gear_a"], rpm={}))
    assert len(_damage_runs(ec.plan(WEAPON_TABLE, None, one_run))) == 1
    over = damage_work(_theater(_guns(count + 1), ["gear_a"], rpm={}))
    assert len(_damage_runs(ec.plan(WEAPON_TABLE, None, over))) == 2


def test_a_pair_longer_than_a_run_may_plan_gets_a_run_of_its_own() -> None:
    work = damage_work(_theater(_guns(2), [f"gear_{n}" for n in range(8)], rpm={}))
    assert work.pair_seconds("weapon_g00") > ec.DAMAGE_RUN_SECONDS - ec.RUN_START_SECONDS
    runs = _damage_runs(ec.plan(WEAPON_TABLE, None, work))
    assert [len(_run_pairs(r)) for r in runs] == [1, 1]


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


def test_the_damage_step_costs_are_the_measured_seconds_of_a_weapon_and_armour_item() -> None:
    # The longest damage steps of the stock theater, 4 armour items and none, at timescale 4: 236 game
    # seconds for a weapon with a rate of fire, 668 for a bolt action.
    assert ec.STEP_COST_SECONDS["damage"] == math.ceil(236 / 4 / 5)
    assert ec.STEP_COST_SECONDS["damage_manual"] == math.ceil(668 / 4 / 5)


def test_the_runs_after_a_run_with_bots_on_its_lane_play_without_its_nav(tmp_path: Path) -> None:
    # The damage runs play after the light run, whose stock bot needs the fixture's nav mesh.
    runs = dict(RUNS)
    for number, index in ((1, 1), (2, 8)):
        weapon = f"weapon_g{index:02d}"
        runs[f"damage-{number}"] = [
            _damage_line(weapon, f"ammo{index:02d}"),
            _step("damage", weapon),
            RUNS["ladder"][-1],
        ]
    acts, _ = _setup(tmp_path, runs)
    archive = VPK(tmp_path / "server" / "insurgency" / "insurgency_misc_dir.vpk", mode="w")
    archive.add_file(
        "scripts/theaters/default_checkpoint.theater", theater_text(_guns(9), ["gear_a"]).encode("latin-1")
    )
    archive.write_dirfile()
    result = _check(acts, damage=True)
    assert result.status == "ok", result.errors
    seen = [json.loads(line) for line in (tmp_path / "seen.jsonl").read_text().splitlines()]
    lanes = [[e["run"] for e in seen if e["port"] == port] for port in sorted({e["port"] for e in seen})]
    after = [run for lane in lanes if "light" in lane for run in lane[lane.index("light") + 1 :]]
    assert after
    assert not [e["run"] for e in seen if e["run"] in after and e["nav"]]
