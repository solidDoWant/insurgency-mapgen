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
    assert bd.ammo_curve(values, "weapon_m4a1") == [
        (10.0, 110.0),
        (450.0, 80.0),
        (2700.0, 80.0),
        (8000.0, 60.0),
        (10000.0, 46.0),
        (12000.0, 46.0),
    ]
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
    assert bd.committed_hit("weapon_akm", "chest", 8000).curve_damage == 60
    assert bd.committed_hit("weapon_akm", "chest", 12000).curve_damage == 80


def test_an_unknown_hit_group_is_refused() -> None:
    with pytest.raises(ValueError, match="hit group"):
        bd.committed_hit("weapon_m4a1", "neck", 10)
