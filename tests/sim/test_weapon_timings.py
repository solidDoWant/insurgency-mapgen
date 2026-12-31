"""Weapon timing columns from model sequences."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Final

import pytest

from mapgen.build import theater as theater_files
from mapgen.sim import level0recoil, theater_reads, weapon_stats, weapon_switch
from mapgen.sim import mdl_sequences as M
from mapgen.sim import weapon_timings as T
from mapgen.sim.guns import BOT_DRAW_RATE, GUNS, MEASURED, PISTOLS, stat_row
from tests.sim.mdl_builder import build_mdl, reader


def _files() -> dict[str, bytes]:
    return {
        "v_a.mdl": build_mdl(
            [
                ("ready", "ACT_VM_READY", 30.0, 61, [(0.1, 46)]),
                ("draw", "ACT_VM_DRAW", 30.0, 22, []),
                ("put", "ACT_VM_HOLSTER", 34.0, 20, []),
                ("rl", "ACT_VM_RELOAD", 30.0, 91, [(0.1, 5004), (0.5, 46)]),
            ],
            ["v_a_anims.mdl"],
        ),
        "v_a_anims.mdl": build_mdl(
            [("rle", "ACT_VM_RELOADEMPTY", 20.0, 61, [(0.7, 46)]), ("d2", "ACT_VM_DRAW", 30.0, 2, [])]
        ),
    }


def test_columns_come_from_the_activities_with_the_first_sequence_winning() -> None:
    derived = T.derive(M.load(reader(_files()), "v_a.mdl"))
    # ready: 2.0 s; draw: 0.7 s; tactical: event at 0.5 of 3.0 s; empty: 0.7 of 3.0 s (included model)
    assert derived == {
        "tactical": 1.5,
        "empty": pytest.approx(2.1, abs=T.TICK),
        "rack": 2.0,
        "draw": pytest.approx(0.7, abs=T.TICK),
        # 19 frames at 34 a second, cut to 4 decimals and not rounded up to a tick.
        "holster": 0.5588,
        # The rest of the sequence after the event, up to a tick, and one tick more.
        "reload_fire_gap": pytest.approx(1.5 + T.TICK, abs=1e-3),
        "empty_fire_gap": pytest.approx(0.90625 + T.TICK, abs=1e-3),
    }
    assert (derived["empty"] or 0) >= 2.1
    assert (derived["draw"] or 0) >= 0.7


def test_a_value_the_models_do_not_hold_is_none() -> None:
    files = {"v_b.mdl": build_mdl([("ready", "ACT_VM_READY", 30.0, 61, [])])}
    derived = T.derive(M.load(reader(files), "v_b.mdl"))
    assert derived == {**dict.fromkeys(T.COLUMNS), "rack": 2.0}


@pytest.mark.parametrize(
    ("seconds", "tick"), [(1.0, 1.0), (1.0 + 1e-9, 1.0), (1.001, 1.0156), (0.71875, 0.7187), (0.0, 0.0)]
)
def test_times_round_up_to_the_next_tick(seconds: float, tick: float) -> None:
    assert T.to_tick(seconds) == tick


def test_the_table_is_byte_identical_across_runs() -> None:
    files = _files()
    views = {"weapon_b": "v_a.mdl", "weapon_a": "v_a.mdl"}
    first = T.table_json(T.derive_all(views, reader(files)))
    second = T.table_json(T.derive_all(views, reader(files)))
    assert first == second
    doc = json.loads(first)
    assert list(doc["weapons"]) == ["weapon_a", "weapon_b"]
    assert doc["schema_version"] == T.SCHEMA_VERSION


def test_theater_rates_divide_the_reload_and_draw_times() -> None:
    models = M.load(reader(_files()), "v_a.mdl")
    derived = T.derive(models, {"reload_speed": 1.5, "draw_speed": 2.0})
    assert derived["tactical"] == 1.0
    assert derived["rack"] == 1.0
    assert derived["draw"] == pytest.approx(0.35, abs=T.TICK)
    assert (derived["draw"] or 0) >= 0.35


def test_the_holster_rate_of_the_theater_divides_the_holster() -> None:
    models = M.load(reader(_files()), "v_a.mdl")
    assert T.derive(models, {"holster_speed": 2.0})["holster"] == 0.2794


@pytest.mark.parametrize("rate", [0, -1.0, "fast"])
def test_a_rate_that_is_not_positive_is_refused(rate: object) -> None:
    with pytest.raises(ValueError, match="not a positive rate"):
        T.derive(M.load(reader(_files()), "v_a.mdl"), {"reload_speed": rate})


def test_include_paths_with_backslashes_and_capitals_resolve() -> None:
    files = {
        "models/v_a.mdl": build_mdl([], ["models\\V_A_Anims.mdl"]),
        "models/v_a_anims.mdl": build_mdl([("rl", "ACT_VM_RELOAD", 30.0, 31, [(0.5, 46)])]),
    }
    assert T.derive(M.load(reader(files), "models/v_a.mdl"))["tactical"] == 0.5


def test_the_directory_reader_stays_inside_its_directory(tmp_path: Path) -> None:
    (tmp_path / "game").mkdir()
    (tmp_path / "game" / "a.mdl").write_bytes(b"x")
    (tmp_path / "secret.mdl").write_bytes(b"y")
    read = T.directory_reader(tmp_path / "game")
    assert read("a.mdl") == b"x"
    assert read("../secret.mdl") is None
    assert read("missing.mdl") is None


@pytest.mark.parametrize(("column", "count"), [("tactical", 64), ("draw", 71)])
def test_every_derived_cell_is_within_a_tick_of_the_measured_weapon(column: str, count: int) -> None:
    table = T.load()
    checked = 0
    for weapon, gun in MEASURED.items():
        measured = getattr(gun, column)
        if measured is None or column in T.MEASURED_CELLS.get(weapon, frozenset()):
            continue
        derived = table[weapon][column]
        assert derived is not None, weapon
        # The measured reloads are cut to 3 decimals, the racks and draws to 4.
        assert abs(derived - measured) <= T.TICK + 1e-3, (weapon, derived, measured)
        checked += 1
    # The measured weapons less the cells the derivation does not settle.
    assert checked == count


def _near(value: float | None, measured: float) -> bool:
    return value is not None and abs(value - measured) <= T.TICK + 1e-3


def test_a_measured_empty_reload_is_the_empty_sequence_or_a_tactical_reload_with_the_chamber_loaded() -> None:
    table, counts = T.load(), {"empty": 0, "tactical": 0}
    for weapon, gun in MEASURED.items():
        if gun.empty is not None:
            # The older runs emptied the clip and left the round in the chamber of some weapons.
            kind = "empty" if _near(table[weapon]["empty"], gun.empty) else "tactical"
            assert _near(table[weapon][kind], gun.empty), weapon
            counts[kind] += 1
    assert counts == {"empty": 36, "tactical": 28}


def test_a_measured_rack_is_the_rack_sequence_or_the_redraw_of_a_gun_given_outside_a_spawn_zone() -> None:
    table = T.load()
    redraws = []
    for weapon, gun in MEASURED.items():
        if gun.rack is None or "rack" in T.MEASURED_CELLS.get(weapon, frozenset()):
            continue
        if not _near(table[weapon]["rack"], gun.rack):
            assert _near(0.7187 if weapon in ("weapon_m1014", "weapon_doi2ins_m1897") else gun.draw, gun.rack), weapon
            assert GUNS[weapon].rack_in_zone if weapon in GUNS else stat_row(weapon).rack_in_zone, weapon
            redraws.append(weapon)
    assert len(redraws) == 23


def test_the_model_gap_is_at_most_a_few_ticks_from_each_measured_one() -> None:
    table = T.load()
    for column, count in (("reload_fire_gap", 3), ("empty_fire_gap", 5)):
        measured = {w: getattr(g, column) for w, g in MEASURED.items() if getattr(g, column) is not None}
        assert len(measured) == count
        for weapon, gap in measured.items():
            derived = table[weapon][column]
            assert derived is not None
            # A shot too early is worse than one a tick late, so the derived gap never undercuts by more than a tick.
            assert -T.TICK - 1e-3 <= derived - gap <= T.TICK, (weapon, derived, gap)


def test_a_measured_cell_is_one_the_derivation_does_not_settle() -> None:
    table = T.load()
    for weapon, columns in T.MEASURED_CELLS.items():
        for column in columns:
            measured = getattr({**MEASURED, **PISTOLS}[weapon], column)
            derived = table.get(weapon, {}).get(column)
            assert measured is not None, (weapon, column)
            if column.endswith("_fire_gap"):
                continue  # measured to the tick of the shot, so the gun plays it although the model agrees
            # The class-kit pistols keep their engine-measured columns, agreeing or not.
            assert weapon in PISTOLS or derived is None or abs(derived - measured) > T.TICK + 1e-3, (weapon, column)


def test_the_gun_table_plays_the_derived_value_except_in_a_measured_cell() -> None:
    # The m4a1's tactical reload: measured 2.843 s (cut to 3 decimals), the fill event's tick is 2.84375 s.
    assert GUNS["weapon_m4a1"].tactical == 2.8437
    # The acr's old empty run (2.312 s) had a round in the chamber: with none the fill event comes later.
    assert GUNS["weapon_acr"].empty == 2.5468
    # The m1014's draw is a measured cell: two ticks off the model's.
    assert GUNS["weapon_m1014"].draw == 0.7655


def test_apply_takes_the_measured_value_only_where_the_derivation_does_not_settle_it() -> None:
    measured = {"tactical": 2.0, "empty": 3.0, "rack": 1.0, "draw": None}
    table = {"weapon_a": {"tactical": 2.01, "empty": 2.5, "rack": None, "draw": 0.7}}
    got = T.apply("weapon_a", measured, table, round_by_round=False, measured_cells={"weapon_a": frozenset({"empty"})})
    gaps = {"holster": None, "reload_fire_gap": None, "empty_fire_gap": None}
    assert got == {"tactical": 2.01, "empty": 3.0, "rack": 1.0, "draw": 0.7, **gaps}
    assert T.apply("weapon_b", measured, table, round_by_round=False, measured_cells={}) == {**measured, **gaps}
    rounds = T.apply("weapon_a", measured, table, round_by_round=True, measured_cells={})
    assert rounds == {**dict.fromkeys(T.COLUMNS), "rack": 1.0, "draw": 0.7}


def test_the_models_give_the_measured_loading_times_of_a_gun_that_loads_round_by_round() -> None:
    table = T.load_rounds()
    measured = {w: g for w, g in MEASURED.items() if g.round_by_round}
    # The insert sequence of the ksg has no fill event.
    assert set(measured) - set(table) == {"weapon_ksg"}
    for weapon in sorted(set(measured) & set(table)):
        for column in T.ROUND_COLUMNS:
            # Measured times are cut to 3 or 4 decimals. The end of a load is within one tick.
            slack = 0.0011 if column in ("first_round", "per_round") else T.TICK + 0.0011
            want = getattr(measured[weapon], column)
            assert table[weapon][column] == pytest.approx(want, abs=slack), (weapon, column)


def test_the_revolver_loads_in_the_times_of_its_own_model() -> None:
    doc = weapon_stats.load()
    gun = weapon_stats.gun(doc, weapon_stats.configure(doc, "weapon_cobra"))
    # The start of 2.3881 s, up to a tick, and a round at the first instant of each insert of 0.9827 s.
    assert (gun.first_round, gun.per_round, gun.finish) == (2.3906, 0.9843, 0.9843)
    # A press after a round waits for the rest of its insert, the end of 1.7391 s and one tick.
    assert gun.interrupt == 2.75


def test_loading_times_need_a_start_a_fill_event_and_an_end() -> None:
    start = ("s", "ACT_VM_RELOAD", 30.0, 31, [])
    insert = ("i", "ACT_VM_RELOAD_INSERT", 30.0, 16, [(0.5, 46)])
    end = ("e", "ACT_VM_RELOAD_END", 30.0, 16, [])

    def rounds(*sequences: Any) -> dict[str, float] | None:
        return T.derive_rounds(M.load(reader({"v.mdl": build_mdl(list(sequences))}), "v.mdl"))

    # Start 1 s and insert 0.5 s with the round at 0.25 s; the end takes 0.5 s.
    assert rounds(start, insert, end) == {"first_round": 1.25, "per_round": 0.5, "finish": 0.25, "interrupt": 0.7656}
    assert rounds(start, insert) is None
    assert rounds(insert, end) is None
    assert rounds(start, ("i", "ACT_VM_RELOAD_INSERT", 30.0, 16, []), end) is None


def test_a_reload_plays_the_sequence_of_its_state_and_upgrade_when_the_model_has_it() -> None:
    tails = ("", "EMPTY", "_DEPLOYED", "EMPTY_DEPLOYED", "NEAREMPTY", "_MAG1", "EMPTY_MAG1", "_DEPLOYED_MAG1")
    model = build_mdl([(f"s{i}", f"ACT_VM_RELOAD{t}", 30.0, 31 + 30 * i, [(0.5, 46)]) for i, t in enumerate(tails)])
    ends = [("i", "ACT_VM_RELOAD_INSERT", 30.0, 16, [(0.5, 46)]), ("e", "ACT_VM_RELOAD_END", 30.0, 16, [])]
    files = {"v.mdl": model, "w.mdl": build_mdl(ends, ["v.mdl"])}
    table = T.derive_reloads(M.load(reader(files), "w.mdl"))
    assert set(table) == set(tails)

    def tail(**state: Any) -> str:
        found = T.reload_sequence(table, **state)
        return next(name for name, row in table.items() if row is found)

    assert tail() == ""
    assert tail(dry=True) == "EMPTY"
    assert tail(low=True) == "NEAREMPTY"
    # No sequence for a low magazine on the bipod here: the one of the bipod plays.
    assert tail(low=True, bipod=True) == "_DEPLOYED"
    assert tail(bipod=True, suffixes=("_FOREGRIP", "_MAG1")) == "_DEPLOYED_MAG1"
    assert tail(dry=True, suffixes=("_MAG1",)) == "EMPTY_MAG1"
    # The model has no drum sequence for a dry gun on the bipod.
    assert tail(dry=True, bipod=True, suffixes=("_MAG1",)) == "EMPTY_DEPLOYED"
    assert T.reload_sequence({}) is None


def test_a_ready_event_ends_the_wait_before_the_sequence_ends() -> None:
    reload = ("r", "ACT_VM_RELOAD", 30.0, 121, [(0.25, 46), (0.75, "AE_WPN_READY")])
    models = M.load(reader({"v.mdl": build_mdl([reload])}), "v.mdl")
    # Rounds in at 1 s of 4 s, ready at 3 s, and the tick at which the round leaves.
    assert T.derive_reloads(models)[""] == {"in": [1.0], "gap": 2.0156}


@pytest.mark.corpus
def test_the_committed_table_is_what_the_game_models_give(corpus_dir: Path, tmp_path: Path) -> None:
    views = json.loads((corpus_dir / "MANIFEST.json").read_text())["weapon_models_by_weapon"]
    (tmp_path / "views.json").write_text(json.dumps(views))
    for name in ("one.json", "two.json"):
        assert T.main([str(corpus_dir), str(tmp_path / "views.json"), str(tmp_path / name)]) == 0
    assert (tmp_path / "one.json").read_bytes() == (tmp_path / "two.json").read_bytes()
    assert (tmp_path / "one.json").read_bytes() == T.TABLE_FILE.read_bytes()


# The operator's read of the game's view models: weapon -> (draw, empty, rack, tactical) as the gun plays them. A
# round-by-round weapon has no magazine reload; the m9 and makarov keep their engine-measured tactical reload and draw.
_PLAYED_FROM_VIEW_MODELS = {
    "weapon_9mmsidearm": (0.4687, 1.2343, 1.2812, 1.2343),
    "weapon_asval": (0.7187, 2.1718, 1.8125, 2.1718),
    "weapon_at4": (0.9687, None, 3.3906, None),
    "weapon_beretta93r": (0.7343, 3.2187, 1.6718, 2.4375),
    "weapon_cobra": (0.4687, None, 2.5468, None),
    "weapon_combatcommander": (0.4375, 1.5468, 1.2812, 1.7812),
    "weapon_deagle": (0.4687, 1.9375, 1.2812, 1.9375),
    "weapon_doi2ins_m1897": (0.7499, None, 2.1718, None),
    "weapon_fiveseven": (0.5, 1.9687, 1.2812, 1.9375),
    "weapon_glock17": (0.7187, 1.9375, 1.5781, 1.9375),
    "weapon_glock18": (0.7187, 1.9375, 1.5781, 1.9375),
    "weapon_glock33": (0.5, 1.9687, 1.2812, 1.9375),
    "weapon_hkusp": (0.5, 1.7343, 1.875, 1.8437),
    "weapon_law": (1.0468, None, 3.3906, None),
    "weapon_m1014": (0.7655, None, 2.2031, None),
    "weapon_m1911seriespistol": (0.4687, 1.2968, 1.2812, 1.2968),
    "weapon_m45seriespistol": (0.4687, 1.2968, 1.2812, 1.2968),
    "weapon_m79": (1.0, None, 1.6093, 3.875),
    "weapon_m79_napalm": (1.0, None, 1.6093, 3.875),
    "weapon_m79_smoke": (1.0, None, 1.6093, 3.875),
    "weapon_m9": (0.4687, 1.9687, 1.2812, 1.968),
    "weapon_makarov": (0.4687, 2.5156, 1.2812, 2.14),
    "weapon_mk18_m0": (0.7187, 2.875, 2.25, 2.7031),
    "weapon_mp443": (0.7031, 1.9375, 1.2031, 1.9375),
    "weapon_rpg7": (1.1562, None, 4.7187, 2.7812),
    "weapon_saiga12auto": (0.7187, 2.1718, 2.0468, 2.1718),
    "weapon_sigp220": (0.5, 1.5, 1.3125, 1.5),
    "weapon_sigp226": (0.4687, 1.9687, 1.2812, 1.9687),
}


@pytest.mark.parametrize(("weapon", "times"), sorted(_PLAYED_FROM_VIEW_MODELS.items()))
def test_a_weapon_read_from_its_view_model_plays_those_times(weapon: str, times: tuple[float | None, ...]) -> None:
    gun = stat_row(weapon)
    assert (gun.draw, gun.empty, gun.rack, gun.tactical) == times


def test_the_played_gun_of_a_view_model_weapon_takes_no_stand_in_reload() -> None:
    doc = weapon_stats.load()
    gun = weapon_stats.gun(doc, weapon_stats.configure(doc, "weapon_asval"))
    assert (gun.tactical, gun.empty, gun.rack, gun.draw) == (2.1718, 2.1718, 1.8125, 0.7187)


# Launcher -> host rifle -> (reload, draw), as read from the host's view model.
_M4 = (2.8437, 0.7187)
_M203_HOSTS = dict.fromkeys(("weapon_hk417", "weapon_m16a4", "weapon_m4a1", "weapon_m4a1sopmod", "weapon_scar"), _M4)
_GP25_HOSTS = dict.fromkeys(("weapon_ak74", "weapon_akm"), (1.6562, 0.7187))
_UNDERBARREL = {
    "weapon_gp25_he": _GP25_HOSTS,
    "weapon_gp25_smoke": _GP25_HOSTS,
    "weapon_m203_he": {**_M203_HOSTS, "weapon_l85a2": (2.8437, 0.75)},
    "weapon_m203_incid": _M203_HOSTS,
    "weapon_m203_smoke": {**_M203_HOSTS, "weapon_l85a2": (2.8437, 0.75)},
    "weapon_rifle_grenade": {"weapon_enfield": (4.1562, 1.4062)},
}


def test_the_table_holds_each_underbarrel_launcher_under_each_of_its_rifles() -> None:
    got = {
        launcher: {host: (row["empty"], row["draw"]) for host, row in hosts.items()}
        for launcher, hosts in T.load_underbarrel().items()
    }
    assert got == _UNDERBARREL


@pytest.mark.parametrize(
    ("host", "upgrade", "seconds"),
    [
        ("weapon_akm", "underbarrel_gp25_he", 1.6562),
        ("weapon_m4a1", "underbarrel_m203_he", 2.8437),
        ("weapon_enfield", "underbarrel_rifle_grenade", 4.1562),
    ],
)
def test_a_kit_vector_reloads_the_launcher_in_its_hosts_time(host: str, upgrade: str, seconds: float) -> None:
    doc = weapon_stats.load()
    block = weapon_stats.kit_vector(doc, host, [upgrade])
    for name in ("reload_tactical", "reload_empty"):
        _, low, high = weapon_stats.SCALES[name]
        lo, hi = math.log1p(low), math.log1p(high)
        expected = 2 * (math.log1p(seconds) - lo) / (hi - lo) - 1
        assert block[weapon_stats.KIT_LAYOUT.index(f"underbarrel_{name}")] == pytest.approx(expected, abs=1e-5)


def test_the_underbarrel_times_come_from_the_launcher_set_up_activities() -> None:
    files = {
        "v_a.mdl": build_mdl(
            [
                ("rle", "ACT_VM_RELOADEMPTY", 30.0, 31, [(0.5, 46)]),
                ("draw", "ACT_VM_DRAW", 30.0, 31, []),
                ("glr", "ACT_VM_RELOADEMPTY_GLSETUP", 30.0, 91, [(0.5, 46)]),
                ("gld", "ACT_VM_DRAW_GLSETUP", 30.0, 61, []),
            ]
        )
    }
    assert T.derive_underbarrel(M.load(reader(files), "v_a.mdl")) == {"empty": 1.5, "draw": 2.0}


def test_the_hosts_of_a_launcher_join_every_upgrade_that_attaches_it() -> None:
    upgrades: dict[str, dict[str, Any]] = {
        "a": {"attach_weapon": "weapon_gl", "allowed_weapons": ["weapon_d"]},
        "b": {"attach_weapon": "weapon_gl", "allowed_weapons": ["weapon_a", "weapon_b"]},
        "c": {"attach_weapon": None, "allowed_weapons": ["weapon_c"]},
    }
    assert T.underbarrel_hosts(upgrades) == {"weapon_gl": ["weapon_a", "weapon_b", "weapon_d"]}


def test_a_read_keeps_the_committed_rows_it_has_no_view_model_for(tmp_path: Path) -> None:
    (tmp_path / "v_a.mdl").write_bytes(build_mdl([("draw", "ACT_VM_DRAW", 30.0, 31, [])]))
    (tmp_path / "idle.mdl").write_bytes(build_mdl([("idle", "ACT_VM_IDLE", 30.0, 31, [])]))
    (tmp_path / "views.json").write_text(json.dumps({"weapon_new": "v_a.mdl", "weapon_idle": "idle.mdl"}))
    out = tmp_path / "out.json"
    assert T.main([str(tmp_path), str(tmp_path / "views.json"), str(out)]) == 0
    doc = json.loads(out.read_bytes())
    assert doc["weapons"] == {**T.load(), "weapon_new": {**dict.fromkeys(T.COLUMNS), "draw": 1.0}}
    assert doc["underbarrel"] == T.load_underbarrel()


def test_the_bipod_times_are_the_deploy_sequences_and_every_gun_that_can_have_a_bipod_has_them() -> None:
    files = {
        "v_a.mdl": build_mdl(
            [
                ("in", "ACT_VM_DEPLOYED_IN", 30.0, 46, []),
                ("out", "ACT_VM_DEPLOYED_OUT", 30.0, 31, []),
            ]
        ),
        "v_b.mdl": build_mdl([("in", "ACT_VM_DEPLOYED_IN", 30.0, 46, [])]),
    }
    assert T.derive_bipod(M.load(reader(files), "v_a.mdl")) == {"down": 1.5, "up": 1.0}
    assert T.derive_bipod(M.load(reader(files), "v_b.mdl")) is None
    fitted = theater_reads.load()["bipod"]["upgrades"].values()
    can = {w for w in GUNS if level0recoil.has_bipod(w)} | {w for up in fitted for w in up["allowed"]}
    assert set(T.load_bipod()) == can


_SWITCH_THEATER: Final = """
"theater"
{
    "weapons"
    {
        "weapon_base_gun"
        {
            "IsBase"    "1"
            "view_model"    "v_a.mdl"
        }
        "weapon_modded"
        {
            "import"    "weapon_base_gun"
        }
        "weapon_quick"
        {
            "import"    "weapon_base_gun"
            "draw_speed"    "2"
            "holster_speed"    "4"
        }
        "weapon_gone"
        {
            "view_model"    "v_gone.mdl"
        }
        "weapon_bare"
        {
        }
    }
}
"""


def test_a_modded_weapon_takes_its_switch_times_from_its_own_models(caplog: pytest.LogCaptureFixture) -> None:
    files = {
        "v_a.mdl": build_mdl(
            [
                ("ready", "ACT_VM_READY", 30.0, 61, []),
                ("draw", "ACT_VM_DRAW", 30.0, 22, []),
                ("put", "ACT_VM_HOLSTER", 30.0, 16, []),
                ("put_empty", "ACT_VM_HOLSTER_EMPTY", 30.0, 31, []),
            ],
            ["v_anims.mdl"],
        ),
        "v_anims.mdl": build_mdl([("draw_empty", "ACT_VM_DRAW_EMPTY", 30.0, 22, [])]),
        "theater/mod.theater": _SWITCH_THEATER.encode(),
    }
    doc = weapon_switch.table(theater_files.load(reader(files), "theater/mod.theater"), reader(files))
    assert doc["coop_bot_draw_rate"] == BOT_DRAW_RATE
    assert doc["weapons"] == {
        # The empty draw is as long as the loaded one, so it has no key.
        "weapon_modded": {"put_away": 0.5, "draw": 0.7, "first_draw": 2.0, "put_away_empty": 1.0},
        "weapon_quick": {"put_away": 0.125, "draw": 0.35, "first_draw": 1.0, "put_away_empty": 0.25},
    }
    # A weapon without its model has no row, and the log says so.
    assert "weapon_gone: no switch times" in caplog.text
    assert "weapon_bare: no view_model" in caplog.text


# Seconds measured in the game on the build service's round servers: put-away, draw and first draw.
_MEASURED_SWITCHES: Final = {
    "m16a4 mk18 m4a1": (0.56, 0.71, 2.25),
    "galil_sar": (0.56, 0.71, 2.60),
    "akm aks74u": (0.56, 0.71, 2.03),
    "ak74": (0.56, 0.71, 2.18),
    "fal l1a1": (0.56, 0.71, 1.80),
    "mini14 m14 sks": (0.56, 0.71, 1.50),
    "m1a1": (0.67, 0.73, 1.50),
    "mp5 ump45": (0.56, 0.65, 1.17),
    "mp40": (0.56, 0.69, 1.73),
    "sterling": (0.67, 0.73, 2.67),
    "m590 toz": (0.56, 0.71, 2.17),
    "m249": (0.63, 0.90, 2.60),
    "rpk": (0.69, 0.94, 2.18),
    "m40a1": (0.56, 0.71, 2.96),
    "mosin": (0.56, 0.73, 2.96),
    "m9": (0.46, 0.46, 1.27),
    "makarov": (0.46, 0.43, 1.27),
    "rpg7": (0.91, 1.14, 4.71),
    "at4": (1.00, 0.97, 3.39),
    # The knives have no sequence for a first draw.
    "kabar gurkha": (0.43, 0.63, None),
}


def test_the_committed_switch_times_are_within_a_tick_of_the_measured_ones() -> None:
    rows = weapon_switch.load()["weapons"]
    for names, measured in _MEASURED_SWITCHES.items():
        for name in names.split():
            row = rows[f"weapon_{name}"]
            for key, seconds in zip(("put_away", "draw", "first_draw"), measured, strict=True):
                if seconds is None:
                    assert key not in row
                else:
                    assert row[key] == pytest.approx(seconds, abs=T.TICK), f"{name} {key}"
    assert rows["weapon_mp40"]["put_away_empty"] == pytest.approx(0.61, abs=T.TICK)
    assert rows["weapon_mp40"]["draw_empty"] == pytest.approx(0.71, abs=T.TICK)
    assert rows["weapon_at4"]["put_away_empty"] == pytest.approx(1.29, abs=T.TICK)
    assert weapon_switch.load()["coop_bot_draw_rate"] == 3.0
