"""The theater values hold the damage curves and hit-group factors, and the damage function reads them."""

import pytest

from mapgen.sim import bullet_damage as bd
from mapgen.sim import theater_values as tv

TUG_GROUPS = {
    "head": 3.0,
    "chest": 3.0,
    "stomach": 2.5,
    "leftarm": 1.6,
    "rightarm": 1.65,
    "leftleg": 0.7,
    "rightleg": 0.75,
}


def test_the_values_file_holds_the_m4_curve_and_the_hit_group_tables() -> None:
    values = tv.load()
    # The curve of the weapon's own ammo block, taken whole (a parent block's points are not merged in).
    assert bd.ammo_curve(values, "weapon_m4a1") == [(10.0, 110.0), (450.0, 80.0), (10000.0, 46.0)]
    for group, factor in TUG_GROUPS.items():
        assert tv.stock_value(values, "weapon_ammo", "weapon_m4a1", f"damagehitgroups/hitgroup_{group}") == 1
        hit = bd.hit(values, "weapon_m4a1", group, 100, "tug")
        assert (hit.ammo_factor, hit.player_factor) == (1.0, factor)


def test_a_theater_that_does_not_set_the_player_table_gives_no_player_factor() -> None:
    values = {
        "rows": [
            {
                "section": "weapon_ammo",
                "definition": "weapon_m4a1",
                "key": "damage/10",
                "stock": {"state": "set", "value": 100},
            },
            {
                "section": "player",
                "definition": "player_settings",
                "key": "damage/damagehitgroups/hitgroup_head",
                "stock": {"state": "unset"},
            },
        ]
    }
    assert bd.hit(values, "weapon_m4a1", "head", 100).player_factor is None


POINTS = [(10.0, 100.0), (8000.0, 60.0), (12000.0, 80.0)]


@pytest.mark.parametrize(
    ("distance", "damage"),
    [(0, 100), (10, 100), (4005, 80), (8000, 60), (10000, 70), (12000, 80), (50000, 80)],
)
def test_the_curve_is_flat_outside_its_points_and_linear_between(distance: float, damage: float) -> None:
    assert bd.curve_damage(POINTS, distance) == pytest.approx(damage)


def test_the_curve_does_not_depend_on_the_order_of_its_points() -> None:
    assert bd.curve_damage(POINTS[::-1], 4005) == pytest.approx(80)


def test_the_committed_curve_is_read_from_the_file_at_its_points() -> None:
    assert bd.committed_hit("weapon_akm", "chest", 10).curve_damage == 100
    assert bd.committed_hit("weapon_akm", "chest", 12000).curve_damage == 80


def test_an_unknown_hit_group_is_refused() -> None:
    with pytest.raises(ValueError, match="hit group"):
        bd.committed_hit("weapon_m4a1", "neck", 10)


# Health lost from one bullet with no armour, measured in the engine by the operator's damage runs on the
# stock theater (each row passed the theater comparison).
MEASURED_LOSS = [
    ("weapon_akm", "leftleg", 300, 70),
    ("weapon_akm", "rightleg", 3000, 71),
    ("weapon_m16a4", "leftleg", 300, 75),
    ("weapon_m16a4", "rightleg", 300, 80),
    ("weapon_m4a1", "leftleg", 300, 63),
    ("weapon_m4a1", "rightleg", 3000, 53),
    ("weapon_mp5", "chest", 3000, 99),
    ("weapon_mp5", "stomach", 300, 89),
    ("weapon_mp5", "stomach", 3000, 82),
    ("weapon_ump45", "stomach", 3000, 89),
]


@pytest.mark.parametrize(("weapon", "group", "distance", "lost"), MEASURED_LOSS)
def test_health_lost_per_hit_matches_the_engine_measurement(
    weapon: str, group: str, distance: float, lost: int
) -> None:
    assert bd.health_lost(tv.load(), weapon, group, distance) == lost


def test_a_hit_takes_at_most_full_health() -> None:
    # An M4A1 head hit at 300 units is about 85 x 3 = 255 before the cap.
    assert bd.health_lost(tv.load(), "weapon_m4a1", "head", 300) == 100


def _table(curve: float, ammo: float, player: float) -> dict[str, object]:
    def row(section: str, definition: str, key: str, value: float) -> dict[str, object]:
        return {"section": section, "definition": definition, "key": key, "stock": {"state": "set", "value": value}}

    return {
        "rows": [
            row("weapon_ammo", "w", "damage/10", curve),
            row("weapon_ammo", "w", "damagehitgroups/hitgroup_leftleg", ammo),
            row("player", "player_settings", "damage/damagehitgroups/hitgroup_leftleg", player),
        ]
    }


@pytest.mark.parametrize(("curve", "lost"), [(70.0, 35), (70.98, 35), (71.0, 36), (199.0, 100), (200.0, 100)])
def test_health_lost_multiplies_both_factors_and_rounds_half_up(curve: float, lost: int) -> None:
    # 0.5 x 1.0: the loss is half the curve, rounded as the engine rounds (add 0.5, truncate).
    assert bd.health_lost(_table(curve, 1.0, 0.5), "w", "leftleg", 100) == lost
    assert bd.health_lost(_table(curve, 0.5, 1.0), "w", "leftleg", 100) == lost


def test_health_lost_refuses_a_hit_group_factor_the_theater_does_not_set() -> None:
    values = _table(100.0, 1.0, 1.0)
    rows = values["rows"]
    assert isinstance(rows, list)
    del rows[2]
    with pytest.raises(ValueError, match="hit-group factor"):
        bd.health_lost(values, "w", "leftleg", 100)


# Health lost with armour, measured in the engine by the operator's damage runs (each row passed the theater
# comparison) on the TUG theater: weapon, armour, hit group, distance, lost.
MEASURED_ARMOURED_LOSS = [
    ("weapon_m249", "ins_heavy_armor", "chest", 300, 32),
    ("weapon_m249", "ins_heavy_armor", "chest", 3000, 24),
    ("weapon_m249", "ins_heavy_armor", "leftleg", 300, 75),
    ("weapon_m249", "ins_heavy_armor", "stomach", 3000, 20),
    ("weapon_m249", "ins_light_armor", "chest", 3000, 95),
    ("weapon_m249", "ins_light_armor", "stomach", 3000, 79),
    ("weapon_m249", "sec_heavy_armor", "stomach", 300, 27),
]


@pytest.mark.parametrize(("weapon", "armour", "group", "distance", "lost"), MEASURED_ARMOURED_LOSS)
def test_health_lost_in_armour_matches_the_engine_measurement(
    weapon: str, armour: str, group: str, distance: float, lost: int
) -> None:
    assert bd.health_lost(tv.load(), weapon, group, distance, "tug", armour=armour) == lost


def _armour_table(*, loss: float | None, with_curves: bool = True) -> dict[str, object]:
    def row(section: str, definition: str, key: str, value: float) -> dict[str, object]:
        return {"section": section, "definition": definition, "key": key, "stock": {"state": "set", "value": value}}

    rows = [
        row("weapon_ammo", "w", "damage/10", 80.0),
        row("weapon_ammo", "w", "damagehitgroups/hitgroup_chest", 1.0),
        row("player", "player_settings", "damage/damagehitgroups/hitgroup_chest", 1.0),
        row("player_gear", "vest", "damagehitgroups/hitgroup_chest", 0.5),
    ]
    if with_curves:
        rows += [
            row("weapon_ammo", "w", "penetrationdamage/0", 1.0),
            row("weapon_ammo", "w", "penetrationdamage/100", 0.5),
            row("weapon_ammo", "w", "penetrationpower/10", 100.0),
            row("weapon_ammo", "w", "penetrationpower/1010", 50.0),
        ]
    if loss is not None:
        rows.append(row("player_gear", "vest", "penetration_power_loss", loss))
    return {"rows": rows}


@pytest.mark.parametrize(
    ("loss", "lost"),
    [(None, 40), (0.0, 40), (50.0, 30), (100.0, 0)],
)
def test_armour_scales_by_its_hit_group_factor_and_the_penetration_damage_at_its_loss(
    loss: float | None, lost: int
) -> None:
    # 80 x 0.5 (gear), x 1 / 0.75 / stopped (the penetration damage at the loss; power 100 at distance 10).
    assert bd.health_lost(_armour_table(loss=loss), "w", "chest", 10, armour="vest") == lost


def test_a_bullet_whose_power_just_exceeds_the_loss_is_not_stopped() -> None:
    table = _armour_table(loss=99.0)
    assert bd.health_lost(table, "w", "chest", 10, armour="vest") == 20  # 40 x 0.505 (the curve at 99)
    assert bd.health_lost(_armour_table(loss=100.0), "w", "chest", 10, armour="vest") == 0


def test_armour_without_penetration_curves_only_applies_the_hit_group_factor() -> None:
    assert bd.health_lost(_armour_table(loss=80.0, with_curves=False), "w", "chest", 10, armour="vest") == 40


def test_armour_without_a_hit_group_entry_leaves_the_damage_unchanged() -> None:
    assert bd.health_lost(_armour_table(loss=None), "w", "chest", 10, armour="unlisted") == 80
