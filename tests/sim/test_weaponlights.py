"""Weapon lights, lasers and night vision: what they light, who sees them, and what a stock bot notices."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import weaponlights as wl
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.guns import GUNS
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, JaxPolicies, JaxTeam
from mapgen.sim.settings import Darkness, PositionNoise
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_position_noise import SHOOTER, TARGET, _record

EAST, WEST = 0.0, 180.0


def _batch(*, lit_areas: tuple[int, ...] = (), **accessory: bool) -> JaxBatch:
    """64 rounds of one attacker (agent 0) and one defender (agent 1) that see each other, in total darkness but for
    `lit_areas` and the first area, where nobody is: full light there. A dark target is missed nine times in ten."""
    base = corridor_map(sight=4)
    sim_map = replace(
        base, areas=tuple(replace(a, light=100.0 if a.id in (1, *lit_areas) else 0.0) for a in base.areas)
    )
    agents = [AgentSpec(ATTACK, ((TARGET,),)), AgentSpec(DEFEND, ((SHOOTER,),))]
    init = lambda players: jnp.zeros((2, 3), jnp.float32)  # noqa: E731
    teams = {t: JaxTeam(_record, init, jnp.float32(0)) for t in (ATTACK, DEFEND)}
    dark = Darkness(full_light=100.0, per_dark=0.0, miss_dark=0.9)
    noise = PositionNoise(near=0.0, per_range=0.0, fire_time=0.0)
    gun = replace(GUNS["weapon_m4a1"], **accessory)
    return JaxBatch(
        sim_map,
        agents,
        seed=5,
        rounds=64,
        time_limit=30.0,
        hooks=(
            JaxEngagement(["rifle"] * 2, rate_scales=[0.0] * 2, guns=[gun] * 2),
            JaxPolicies(sim_map, teams, [TARGET], fire_perception=True, position_noise=noise),
        ),
        ends_on_arrival=False,
        low_light=dark,
        low_light_strength=1.0,
    )


def _order(batch: JaxBatch, name: str, agent: int) -> None:
    on = np.zeros((64, 2), bool)
    on[:, agent] = True
    batch.state[name] = on


def _seen(batch: JaxBatch, steps: int = 5) -> int:
    """In how many rounds the attacker saw the defender."""
    for _ in range(steps):
        batch.step()
    state = batch.hook_state[-1]
    key = next(k for k in state if k.startswith(f"state.{ATTACK}."))
    return int(np.any(np.asarray(state[key]) != 0.0, axis=-1).sum())


def test_a_flashlight_shows_a_target_in_the_dark_and_a_laser_does_not() -> None:
    seen = {}
    for name, accessory, orders in (
        ("nothing", {}, ()),
        ("off", {"flashlight": True}, ()),
        ("flashlight", {"flashlight": True}, ("siderail_order",)),
        ("laser", {"laser": True}, ("siderail_order",)),
    ):
        batch = _batch(lit_areas=(), **accessory)
        for order in orders:
            _order(batch, order, 0)
        seen[name] = _seen(batch)
    assert seen["nothing"] == seen["off"] == seen["laser"] < 64
    assert seen["flashlight"] > seen["nothing"]


def test_night_vision_goggles_show_a_target_in_the_dark_to_their_wearer_alone() -> None:
    seen = {}
    for name, orders, wearer in (
        ("nothing", (), 0),
        ("order only", ("night_vision_order",), 0),
        ("off", ("night_vision_gear",), 0),
        ("on", ("night_vision_order", "night_vision_gear"), 0),
        ("on the enemy", ("night_vision_order", "night_vision_gear"), 1),
    ):
        batch = _batch()
        for order in orders:
            _order(batch, order, wearer)
        seen[name] = _seen(batch)
    assert seen["nothing"] == seen["order only"] == seen["off"] == seen["on the enemy"] < 64
    assert seen["on"] == 64


def test_goggles_that_have_just_gone_on_take_the_view_for_a_moment() -> None:
    # The items' 0.1 s of black screen and 0.3 s of clearing; in full light the goggles add nothing afterwards.
    share = wl.glare_share(jnp.ones(6, bool), jnp.arange(6))
    np.testing.assert_allclose(share, [0.0, 1.0, 1.0, 2 / 3, 1 / 3, 0.0], atol=1e-6)
    assert np.asarray(wl.glare_share(jnp.zeros(6, bool), jnp.arange(6))).tolist() == [0.0] * 6
    plain, just_on, worn = (_batch(lit_areas=(TARGET, SHOOTER)) for _ in range(3))
    for batch in (just_on, worn):
        _order(batch, "night_vision_order", 0)
        _order(batch, "night_vision_gear", 0)
    just_on.state["night_vision_worn"] = np.ones((64, 2), np.int32)
    worn.state["night_vision_worn"] = np.full((64, 2), 100, np.int32)
    assert _seen(just_on, 1) == 0
    assert _seen(plain, 1) == _seen(worn, 1) > 0


def test_a_lit_lamp_shows_its_user_in_the_dark() -> None:
    # The attacker stands in light, so the defender sees them and looks at them, and its lamp faces them.
    dark, lit = (_batch(lit_areas=(TARGET,), flashlight=True) for _ in range(2))
    _order(lit, "siderail_order", 1)
    assert _seen(dark) < _seen(lit) == 64


def test_a_laser_changes_no_shot_and_an_order_without_an_accessory_lights_nothing() -> None:
    # In full light: in the dark the laser shows its user, who is then shot at more.
    plain, laser = _batch(lit_areas=(TARGET, SHOOTER)), _batch(lit_areas=(TARGET, SHOOTER), laser=True)
    for batch in (plain, laser):
        _order(batch, "siderail_order", 0)
        for _ in range(20):
            batch.step()
    assert not np.any(np.asarray(plain.state["siderail_on"]))
    assert np.asarray(laser.state["siderail_on"]).tolist() == [[True, False]] * 64
    for name in ("shots_fired", "health", "fired_at"):
        np.testing.assert_array_equal(np.asarray(plain.state[name]), np.asarray(laser.state[name]))


def _noticed(kind: int, away: float, **change: Any) -> list[int]:
    """Whose light each of three bots (users of agent 0's light) notices; the bots stand `away` units off."""
    facts: dict[str, Any] = {
        "kind": jnp.array([kind, 0, 0, 0]),
        "on": jnp.array([True, False, False, False]),
        "positions": jnp.array([[0.0, 0, 0], [away, 0, 0], [away, 10, 0], [away, 20, 0]]),
        "enemy": jnp.array([[False, True, True, True]] + [[True, False, False, False]] * 3),
        "user_in_view": jnp.zeros((4, 4), bool),
        "spot_in_view": jnp.ones((4, 4), bool),
        "bots": jnp.array([False, True, True, True]),
    }
    return np.asarray(wl.noticed(**{**facts, **change})).tolist()


def test_a_stock_bot_notices_the_spot_of_a_light_within_its_range() -> None:
    assert _noticed(wl.FLASHLIGHT, 490.0) == [-1, 0, 0, 0]
    assert _noticed(wl.FLASHLIGHT, 510.0) == [-1, -1, -1, -1]
    assert _noticed(wl.LASER, 290.0) == [-1, 0, 0, 0]
    assert _noticed(wl.LASER, 310.0) == [-1, -1, -1, -1]
    assert _noticed(wl.LASER, 290.0, spot_in_view=jnp.zeros((4, 4), bool)) == [-1, -1, -1, -1]
    assert _noticed(wl.LASER, 290.0, on=jnp.zeros(4, bool)) == [-1, -1, -1, -1]


def test_a_flashlight_that_blinds_a_near_bot_ends_the_test_of_the_later_ones() -> None:
    sees_user = jnp.zeros((4, 4), bool).at[2, 0].set(True)
    assert _noticed(wl.FLASHLIGHT, 150.0, user_in_view=sees_user) == [-1, 0, -1, -1]
    assert _noticed(wl.LASER, 150.0, user_in_view=sees_user) == [-1, 0, 0, 0]


@pytest.mark.parametrize(("kind", "off", "shown"), [(wl.FLASHLIGHT, 80, True), (wl.FLASHLIGHT, 100, False)])
def test_a_flashlight_shows_from_the_front(kind: int, off: float, shown: bool) -> None:
    eyes = jnp.array([[0.0, 0, 0], [100.0, 0, 0]])
    # Agent 1 stands east of agent 0 and looks `off` degrees away from it.
    seen = wl.shows_to(
        eyes, jnp.array([EAST, WEST + off]), jnp.zeros(2), jnp.array([0, kind]), jnp.array([False, True])
    )
    assert np.asarray(seen).tolist() == [[False, shown], [False, False]]


def test_the_light_falls_on_the_farthest_area_ahead_that_the_user_sees() -> None:
    centers = jnp.array([[0.0, 0, 0], [200.0, 0, 0], [900.0, 0, 0], [0.0, 500, 0]])
    sees = jnp.array([[True, True, False, True]] * 2)
    spots = wl.spot_area(jnp.zeros((2, 3)), jnp.array([EAST, WEST]), centers, sees, jnp.array([0, 0]))
    assert spots.tolist() == [1, 0]


def _beams(eyes: Any, sight: Any = None) -> np.ndarray:
    """V x T: the light in each agent's picture while agent 0 shines east."""
    eyes = jnp.asarray(eyes, jnp.float32)
    n = len(eyes)
    sees = jnp.ones((n, n), bool) if sight is None else jnp.asarray(sight)
    return np.asarray(wl.beam_light(eyes, jnp.zeros(n), jnp.zeros(n), sight=sees, lit=jnp.arange(n) == 0))


@pytest.mark.parametrize(
    ("target", "light"),
    [
        ((100.0, 0.0), 1.0),  # full light up to 130 units
        ((520.0, 0.0), 0.25),
        ((2080.0, 0.0), 0.0625 * 0.5),  # half way through the fade at the end of the reach
        ((2700.0, 0.0), 0.0),
        ((400.0, 170.0), 130.0 / np.hypot(400.0, 170.0)),  # 23 degrees off the middle: inside the cone
        ((400.0, 190.0), 0.0),  # 25 degrees: outside
        ((-100.0, 0.0), 0.0),
    ],
)
def test_a_user_sees_by_the_cone_of_its_own_flashlight(target: tuple[float, float], light: float) -> None:
    assert _beams([(0, 0, 0), (*target, 0), (0, -5000, 0)])[0, 1] == pytest.approx(light, abs=1e-4)


def test_the_beam_has_the_numbers_read_from_the_client_library() -> None:
    golden = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text("utf-8"))
    (read,) = (r["expected"] for r in golden["static_reads"] if r["name"] == "sight.flashlight")
    assert read == {
        "cone": 2.0 * wl.CONE_HALF_ANGLE,
        "reach": wl.CONE_REACH,
        "full": wl.CONE_FULL,
        "others_reach": wl.OTHERS_REACH,
        "others_radius": wl.OTHERS_RADIUS,
    }


def test_another_player_sees_only_a_ball_of_light_at_the_end_of_the_beam() -> None:
    def seen(*others: tuple[float, float]) -> list[float]:
        beams = _beams([(0, 0, 0), *((x, y, 0) for x, y in others), (0, -5000, 0)])
        return beams[-1, 1:-1].tolist()

    assert seen((150, 0)) == pytest.approx([1.0])  # the beam ends on this player
    assert seen((200, 50)) == pytest.approx([0.5])  # beside the end of the beam, 200 units ahead
    assert seen((250, 0)) == pytest.approx([0.5])
    assert seen((60, 0), (200, 0)) == pytest.approx([1.0, 0.0])  # the first player ends the beam
    assert seen((400, 0)) == [0.0]
    assert _beams([(0, 0, 0), (400, 0, 0), (0, -5000, 0)])[0, 1] > 0.3  # the user itself sees that one


def test_a_beam_lights_nobody_its_user_has_no_line_to() -> None:
    assert not _beams([(0, 0, 0), (100, 0, 0), (0, -5000, 0)], sight=np.eye(3, dtype=bool)).any()
