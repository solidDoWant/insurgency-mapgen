"""The dust of an explosion hides players for a few seconds: wholly from stock bots, by depth from our bots."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mapgen.sim._jaxmotor_kinematics import CROUCH_EYE_HEIGHT, STAND_EYE_HEIGHT
from mapgen.sim.concealment import cover_volumes, depth_through
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import (
    DUST,
    DUST_ROWS,
    Dust,
    ExplosiveCommand,
    ExplosiveFeatures,
    dust_of,
    smoke_blocks,
    smoke_radii,
    ticks,
)
from tests.sim.test_explosive_use import _batch, corridor_map


def _after_frag(seconds: float) -> dict[str, Any]:
    """The clouds of a round `seconds` after its one frag went off."""
    batch, _ = _batch(
        "jax",
        corridor_map(),
        (1, 6),
        [{"frag": 1}, {}],
        [ExplosiveCommand(0, 1, 0, "frag", 4)],
        features=ExplosiveFeatures(frag=True, smoke=True),
    )
    until = None
    for _ in range(200):
        batch.step()
        state = {k: np.asarray(batch.state[k])[0] for k in ("smoke_center", "smoke_until", "dust")}
        if (state["dust"] > 0).any():
            until = int(state["smoke_until"].max())
            break
    assert until is not None, "the frag raised no dust"
    return {**state, "tick": batch.tick + ticks(seconds), "seen": batch.tick}


def _hidden(world: dict[str, Any]) -> tuple[bool, float]:
    """Whether a stock bot's line across the blast is blocked, and the depth of dust that our bots look through."""
    centre = world["smoke_center"][world["dust"] > 0][0]
    eyes = centre + np.asarray([[-400.0, 0.0, 0.0], [400.0, 0.0, 0.0]])
    cloud: dict[str, Any] = {"radius": 270.0, "tick": world["tick"], "dust": world["dust"]}
    blocked = smoke_blocks(np, eyes, world["smoke_center"], world["smoke_until"], **cloud)[0, 1]
    volumes = cover_volumes(
        np,
        (),
        smoke_center=world["smoke_center"],
        smoke_until=world["smoke_until"],
        smoke_radius=270.0,
        tick=world["tick"],
        dust=world["dust"],
    )
    return bool(blocked), float(depth_through(np, eyes[:1], eyes[1:], **volumes)[0, 0])


def test_a_frag_between_two_players_hides_them_at_2_seconds_and_not_at_6() -> None:
    blocked, depth = _hidden(_after_frag(2.0))
    assert blocked
    # After 1 s it starts to shrink, to a quarter of its radius over 4 s.
    assert depth == pytest.approx(2 * (135.0 - 101.25 / 4.0), rel=0.03)
    assert _hidden(_after_frag(6.0)) == (False, 0.0)


def _opens(kind: str, height: float) -> float:
    """The seconds after a blast on the floor until a stock bot sees again across it, both 150 units away with their
    eyes `height` over the floor."""
    row = 1 + list(DUST).index(kind)
    life = ticks(DUST[kind].seconds)
    eyes = np.asarray([[-150.0, 0.0, height], [150.0, 0.0, height]])
    cloud: dict[str, Any] = {
        "centers": np.zeros((1, 3)),
        "until": np.asarray([life + 1]),
        "dust": np.asarray([row]),
        "radius": 270.0,
    }
    clear = [t for t in range(life + 2) if not smoke_blocks(np, eyes, **cloud, tick=t)[0, 1]]
    return clear[0] * TICK


# Seconds without sight of a stock bot after an AT4 hit the floor halfway to its target, both standing 300 units apart.
MEASURED_AT4 = (1.70, 1.73, 1.73, 1.77, 1.80, 1.81, 1.88, 1.97)
# The game moves the radius every 0.25 s, so what it shows can be this much late.
ENGINE_REFRESH = 0.25


def test_an_at4_hides_a_standing_target_for_as_long_as_in_the_game() -> None:
    opens = _opens("rocket", STAND_EYE_HEIGHT)
    assert min(MEASURED_AT4) - ENGINE_REFRESH <= opens <= max(MEASURED_AT4)


@pytest.mark.parametrize(
    ("kind", "standing", "crouched"),
    [("rocket", 1.6, 2.9), ("frag", 3.7, 4.6), ("c4", 4.0, 4.1), ("fire", 25.1, 25.1)],
)
def test_a_line_over_the_blast_opens_when_the_sphere_has_shrunk_below_it(
    kind: str, standing: float, crouched: float
) -> None:
    assert _opens(kind, STAND_EYE_HEIGHT) == pytest.approx(standing)
    assert _opens(kind, CROUCH_EYE_HEIGHT) == pytest.approx(crouched)


def test_smoke_keeps_its_own_radius_beside_dust() -> None:
    until, dust = np.asarray([51, 51]), np.asarray([2, 0])
    now = smoke_radii(np, until, peak=270.0, tick=5, life=250, dust=dust)
    assert now[0] == DUST["frag"].radius
    assert now[1] == smoke_radii(np, until, peak=270.0, tick=5, life=250)[1]


def test_each_explosive_raises_its_own_dust() -> None:
    def raised(kind: str, definition: str) -> Dust:
        return DUST_ROWS[dust_of(kind, definition)]

    assert raised("launcher", "rocket_rpg7") == DUST["rocket"]
    assert raised("launcher", "grenade_m203_he") == raised("frag", "grenade_m67") == DUST["frag"]
    assert raised("fire", "grenade_molotov") == raised("incendiary", "grenade_anm14") == DUST["fire"]
    assert raised("c4", "grenade_c4") == DUST["c4"]
    assert dust_of("smoke", "grenade_m18") == dust_of("flash", "grenade_m84") == 0


def test_the_clouds_of_several_rounds_have_the_radii_of_each_round_alone() -> None:
    until = np.asarray([[30, 45, 60], [35, 50, 20]], np.int32)
    dust = np.asarray([[0, 1, 2], [3, 4, 0]], np.int32)
    settings: dict[str, Any] = {"peak": 270.0, "tick": 10}
    together = smoke_radii(np, until, dust=dust, **settings)
    alone = [smoke_radii(np, u, dust=d, **settings) for u, d in zip(until, dust, strict=True)]
    assert together.shape == until.shape
    np.testing.assert_array_equal(together, np.stack(alone))
