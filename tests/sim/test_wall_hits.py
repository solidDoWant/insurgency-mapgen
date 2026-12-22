"""Walls and bodies in one chain: a round loses its power to both, by the rule of `mapgen.sim.wall_penetration`."""

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.materials import NAMES
from mapgen.sim import bullet_pierce, wall_penetration
from mapgen.sim import theater_values as tv
from mapgen.sim.hullfield import MAX_WALLS, Walls
from mapgen.sim.wall_penetration import BRUSH_MATERIAL, Surface

CODE = {name: code for code, name in NAMES.items()}
LONGEST = 300.0
BODY = 200.0
SHARE = bullet_pierce.BODY_SHARE_FRONT


def _walls(surfaces: list[Surface], stop_at: float = np.inf) -> Walls:
    """The walls of one round's line, as `walls_on_line` gives them."""
    empty = MAX_WALLS - len(surfaces)
    return Walls(
        jnp.asarray([[*(CODE[s.material] for s in surfaces), *[0] * empty]], jnp.uint8),
        jnp.asarray([[*(s.distance for s in surfaces), *[np.inf] * empty]], jnp.float32),
        jnp.asarray([[*(s.thickness for s in surfaces), *[0.0] * empty]], jnp.float32),
        jnp.asarray([len(surfaces)]),
        jnp.asarray([stop_at], jnp.float32),
    )


def _factors(weapon: str, walls: Walls, bodies: tuple[float, ...] = (BODY,)) -> list[float]:
    """The damage factor of a round of `weapon` at each of `bodies` (distances) behind `walls`."""
    table = bullet_pierce.pierce_table([weapon], "tug")
    distance, there, use = bullet_pierce.wall_hits(walls, bullet_pierce.wall_costs(), LONGEST)
    count = len(bodies)
    factors = bullet_pierce.chain_factors(
        power_x=jnp.asarray(table.power_x),
        power_y=jnp.asarray(table.power_y),
        scale_x=jnp.asarray(table.scale_x),
        scale_y=jnp.asarray(table.scale_y),
        distance=jnp.concatenate([distance, jnp.asarray([bodies])], axis=1),
        hit=jnp.concatenate([there, jnp.ones((1, count), bool)], axis=1),
        use=jnp.concatenate([use, jnp.zeros((1, count))], axis=1),
        share=jnp.concatenate([jnp.ones(use.shape), jnp.full((1, count), SHARE)], axis=1),
    )
    found: list[float] = np.asarray(factors)[0, -count:].tolist()
    return found


@pytest.mark.parametrize("weapon", ["weapon_ak74", "weapon_fal"])
@pytest.mark.parametrize(
    "surfaces",
    [
        [],
        [Surface(BRUSH_MATERIAL, 26, 4.06)],
        [Surface(BRUSH_MATERIAL, 26, 12.08)],
        [Surface(BRUSH_MATERIAL, 26, 23.0)],
        [Surface("char_tex_wood", 26, 4.0)],
        [Surface("char_tex_wood", 26, 4.0), Surface("char_tex_wood", 60, 4.0), Surface("char_tex_glass", 90, 8.0)],
        [Surface("char_tex_glass", 26, LONGEST + 1.0)],
    ],
)
def test_a_body_behind_walls_takes_the_share_of_the_wall_rule(weapon: str, surfaces: list[Surface]) -> None:
    way = wall_penetration.passage(tv.load(), weapon, surfaces)
    expected = 0.0 if way.stopped_at is not None else way.damage_factor
    assert _factors(weapon, _walls(surfaces)) == [pytest.approx(expected, abs=1e-5)]


def test_the_round_ends_where_the_wall_query_ends() -> None:
    # A wall of unknown material, or the one after the last slot: a body in front of it is hit, one behind it is not.
    assert _factors("weapon_fal", _walls([], stop_at=100.0), (50.0,)) == [pytest.approx(1.0)]
    assert _factors("weapon_fal", _walls([], stop_at=100.0), (150.0,)) == [0.0]


def test_a_wall_and_a_body_take_damage_from_the_same_round() -> None:
    # The body takes no power, so the wall behind it is as open as without it, and what comes out has lost to both.
    thin = _walls([Surface(BRUSH_MATERIAL, 100, 4.06)])
    first, second = _factors("weapon_fal", thin, (50.0, 200.0))
    assert first == pytest.approx(1.0)
    assert second == pytest.approx(0.1 * SHARE)
    thick = _walls([Surface(BRUSH_MATERIAL, 100, 12.08)])
    assert _factors("weapon_fal", thick, (200.0,)) == [pytest.approx(0.1)]
    assert _factors("weapon_fal", thick, (50.0, 200.0))[1] == pytest.approx(0.1 * SHARE)
