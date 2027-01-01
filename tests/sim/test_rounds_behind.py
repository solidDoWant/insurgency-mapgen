"""A round hits only players in front of its shooter, at every level."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bullet_hits
from mapgen.sim._jaxmotor_kinematics import landing_damage, plain_shape
from tests.sim import test_parity_guard as guard
from tests.sim.test_trigger_and_hits import _hits

RIFLE = "weapon_m14"


@pytest.mark.parametrize(("off", "hit"), [(0.0, True), (89.0, False), (91.0, False), (180.0, False), (-180.0, False)])
def test_level_0_hits_only_a_target_on_its_line(off: float, hit: bool) -> None:
    group, lost = np.asarray(landing_damage(plain_shape(), off, 0.0, 300.0))
    assert (group != bullet_hits.MISS) == hit
    assert (lost > 0.0) == hit


@pytest.mark.parametrize("mates", [[], [1]], ids=["enemy", "teammate"])
@pytest.mark.parametrize(("off", "hit"), [(0.0, True), (89.0, False), (91.0, False), (180.0, False)])
def test_levels_1_and_2_hit_only_players_on_the_line(off: float, hit: bool, mates: list[int]) -> None:
    other = (200.0 * float(np.cos(np.radians(off))), 200.0 * float(np.sin(np.radians(off))), 0.0)
    hits = _hits(RIFLE, [(0.0, 0.0, 0.0), other, (400.0, 0.0, 0.0)], mates=mates)
    assert (float(hits.lost[1]) > 0.0) == hit
    assert float(hits.lost[2]) > 0.0


def test_a_round_passes_a_player_by_the_tangent_up_to_a_quarter_turn() -> None:
    # Close by, a round just below a quarter turn off still passes near enough to hit: only beyond it is a sure miss.
    near = np.asarray(bullet_hits._offsets(jnp.asarray(0.1), jnp.radians(jnp.asarray([89.0, 91.0, 180.0])), jnp))
    np.testing.assert_allclose(near[0], 0.1 * np.tan(np.radians(89.0)), rtol=1e-3)
    assert (near[1:] > 1e5).all()


@pytest.mark.parametrize("level", ["level0", *guard.LEVELS])
def test_the_parity_case_fails_at_a_level_where_the_tangent_alone_decides(
    level: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def by_the_tangent(distance: Any, error: Any, xp: Any) -> Any:
        return distance * xp.tan(error)

    assert guard.RULES["shot_behind"][0](level) > 0.0
    monkeypatch.setattr(bullet_hits, "_offsets", by_the_tangent)
    with pytest.raises(AssertionError, match=r"from a player 180\.0 degrees off the shot"):
        guard.RULES["shot_behind"][0](level)
