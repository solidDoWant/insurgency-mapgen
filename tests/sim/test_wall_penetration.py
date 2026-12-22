"""A round goes through thin walls by the engine's rule and a thick wall stops it."""

import pytest

from mapgen.sim import theater_values as tv
from mapgen.sim import wall_penetration as wp
from mapgen.sim.wall_penetration import Surface

# 5.45 ammo: power 150 near the muzzle; the penetration-damage curve is 1 at 0, 0.5 at 100 and 0.1 at 200.
WEAPON = "weapon_ak74"


def run(*surfaces: Surface) -> wp.Passage:
    return wp.passage(tv.load(), WEAPON, surfaces)


def test_a_thin_wood_wall_is_passed_and_costs_power_by_the_rule() -> None:
    # Wood costs 30 * 0.5 = 15 a unit; 4 units use 60, and the damage curve at 60 is 0.7.
    result = run(Surface("CHAR_TEX_WOOD", 10, 4))
    assert result.stopped_at is None
    assert result.value == pytest.approx(60.0)
    assert result.damage_factor == pytest.approx(0.7)


def test_a_thick_wood_wall_stops_the_round() -> None:
    result = run(Surface("CHAR_TEX_WOOD", 10, 12))
    assert result.stopped_at == 0


@pytest.mark.parametrize(("thickness", "stopped"), [(3, False), (4, True)])
def test_concrete_stops_the_round_just_above_the_power_left(thickness: float, stopped: bool) -> None:
    # Power 150 at 10 units, cost 50: 3 units use exactly 150 and pass, 4 units use 200 and stop.
    assert (run(Surface("CHAR_TEX_CONCRETE", 10, thickness)).stopped_at == 0) is stopped


def test_the_second_wall_sees_the_power_the_first_one_used() -> None:
    # Wood 4 units uses 60, leaving 90; a second wood wall of 6 units uses 90 and passes, 7 units stops.
    assert run(Surface("char_tex_wood", 10, 4), Surface("char_tex_wood", 10, 6)).stopped_at is None
    second = run(Surface("char_tex_wood", 10, 4), Surface("char_tex_wood", 10, 7))
    assert second.stopped_at == 1
    assert second.value == pytest.approx(60.0)


def test_the_power_curve_is_read_at_the_distance_of_the_hit() -> None:
    # At 8000 units the 5.45 power is 90: 4 units of wood (60) pass, 7 units (105) stop.
    assert run(Surface("char_tex_wood", 8000, 4)).stopped_at is None
    assert run(Surface("char_tex_wood", 8000, 7)).stopped_at == 0


def test_an_unlisted_material_pays_the_default_cost() -> None:
    # Default cost 10: 15 units use exactly 150 and pass, 16 stop.
    assert run(Surface("char_tex_unknown", 10, 15)).stopped_at is None
    assert run(Surface("char_tex_unknown", 10, 16)).stopped_at == 0


def test_a_surface_thicker_than_the_longest_penetration_stops_the_round() -> None:
    # A free material and strong ammo, so only the distance limit can stop it.
    player = {"damage/bulletpenetrationpower/char_tex_glass": 0.0, "damage/max_penetration_distance": 300.0}
    ammo = {"penetrationpower/10": 1000.0}
    assert wp.pass_through(ammo, player, [Surface("char_tex_glass", 10, 300)]).stopped_at is None
    assert wp.pass_through(ammo, player, [Surface("char_tex_glass", 10, 301)]).stopped_at == 0


def test_metal_pays_half_its_cost_as_wood_does() -> None:
    # Metal costs 60 * 0.5 = 30 a unit: 5 units use exactly 150 and pass, 6 units stop.
    assert run(Surface("CHAR_TEX_METAL", 10, 5)).stopped_at is None
    assert run(Surface("CHAR_TEX_METAL", 10, 6)).stopped_at == 0


# Health lost by a teammate of the shooter with no armour, hit in the chest, 200 units away, 10 bullets a row,
# all alike. Measured in the engine by the operator's wall run on the TUG theater, which left bullet_ff_through_walls
# as the server had it (0 is the default): the measured thickness of the wood wall, 26 units from the eye (0: no
# wall), and the health lost.
MEASURED_TEAMMATE_LOSS = [(0.0, 244), (4.06, 0), (12.08, 0)]


@pytest.mark.parametrize(("thickness", "lost"), MEASURED_TEAMMATE_LOSS)
def test_a_teammate_behind_a_wall_loses_what_the_engine_measured(thickness: float, lost: int) -> None:
    walls = [Surface("CHAR_TEX_WOOD", 26, thickness)] if thickness else []
    assert wp.health_lost_behind(tv.load(), WEAPON, "chest", 200, walls, teammate=True) == lost


@pytest.mark.parametrize(
    ("thickness", "lost"),
    [
        # 81.24 at 200 units, times 3 for the chest: 243.7. The use 4.06 * 15 = 60.9 leaves 0.6955 of it.
        (4.06, 170),
        # The use 12.08 * 15 = 181.2 is above the 5.45 power.
        (12.08, 0),
    ],
)
def test_an_opponent_behind_a_wood_wall_loses_the_damage_the_round_has_left(thickness: float, lost: int) -> None:
    walls = [Surface("CHAR_TEX_WOOD", 26, thickness)]
    assert wp.health_lost_behind(tv.load(), WEAPON, "chest", 200, walls) == lost
