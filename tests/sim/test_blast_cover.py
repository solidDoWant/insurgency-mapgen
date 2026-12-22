"""What a blast or a fire does to each player: the distance to the eye, the cover on the line, and a flash's effect."""

from __future__ import annotations

import functools
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import explosives, jaxsuppression
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import (
    FIRE,
    FLASH,
    FRAG,
    INCENDIARY,
    PENDING,
    ExplosiveFeatures,
)
from mapgen.sim.flash import MAX_ALPHA
from mapgen.sim.jaxbatch import DeviceState, JaxBatch, device_tree
from mapgen.sim.jaxexplosives import BODY_SHARE, JaxExplosives
from tests.sim.test_explosive_use import NO_WALL
from tests.sim.test_one_sight import _field, _strip

ON = ExplosiveFeatures(frag=True, flash=True, fire=True)
KIND_NAMES = {FRAG: "frag", FLASH: "flash", FIRE: "fire", INCENDIARY: "incendiary"}
STAND, CROUCH, PRONE = "stand", "crouch", "prone"
# The eye of each stance above the point 1 unit over a blast at the same feet.
EYES = {STAND: 68.0, CROUCH: 43.0, PRONE: 15.0}
FULL = 1000.0
THROWER, ENEMY = 2, 3
GOLDEN_FILE = Path(__file__).parents[1] / "fixtures" / "engine_golden.json"
GOLDEN = {row["name"]: row for row in json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))["values"]}


@functools.cache
def _started(
    boxes: tuple[tuple[float, ...], ...], victims: int, team: int
) -> tuple[JaxBatch, dict[str, Any], dict[str, Any]]:
    """The strip of nav areas with `boxes` on it after its first tick, and its state and hook state then. The thrower,
    agent 0, stands at its far end. The compiled steps serve every test on the same world."""
    sim = _strip()
    agents = [AgentSpec(THROWER, ((5,),))] + [AgentSpec(team, ((0,),))] * victims
    hook = JaxExplosives(
        explosives.build_tables(sim, NO_WALL),
        [dict.fromkeys(KIND_NAMES.values(), 1)] + [{}] * victims,
        [],
        features=ON,
        policy_throws=True,
    )
    field = _field(list(boxes))
    batch = JaxBatch(
        sim, agents, seed=1, rounds=1, time_limit=60.0, hooks=(hook,), hull_field=field, ends_on_arrival=False
    )
    for name in ("throw_request_kind", "throw_request_area"):
        batch.state[name] = jnp.full((1, victims + 1), -1, jnp.int32)
    # The tests place the players themselves.
    batch.state["motor_driven"] = jnp.ones((1, victims + 1), jnp.bool_)
    batch.state["crouched"] = jnp.zeros((1, victims + 1), jnp.bool_)
    batch.step()
    return batch, device_tree(batch.state), device_tree(batch.hook_state[0])


def _go_off(batch: JaxBatch, kind: int, at: tuple[float, float, float]) -> None:
    """Put a grenade of the thrower's own slot at `at`, to go off in the next tick."""
    own = batch.hook_state[0]
    changes = {"command_kind": kind, "command_state": PENDING, "blast_tick": batch.tick + 1, "land_point": at}
    for name, value in changes.items():
        column = np.array(own[name])
        column[0, 1] = value  # slot 0 is that of the scripted commands
        own[name] = jnp.asarray(column)


def _hurt(
    victims: list[tuple[float, float, str]],
    kind: int,
    at: tuple[float, float, float],
    *,
    boxes: Sequence[tuple[float, ...]] | None = None,
    ticks: int = 1,
    team: int = ENEMY,
) -> tuple[JaxBatch, list[list[float]]]:
    """What each victim (x, y, stance) has lost after each tick from the blast on, and the batch."""
    batch, began, own = _started(tuple(boxes or ()), len(victims), team)
    batch.tick, batch.state, batch.hook_state[0] = 1, DeviceState(dict(began)), DeviceState(dict(own))
    state = batch.state
    positions, crouched = np.array(state["positions"]), np.zeros((1, len(victims) + 1), bool)
    prone = crouched.copy()
    for i, (x, y, stance) in enumerate(victims, start=1):
        positions[0, i] = (x, y, 0.0)
        crouched[0, i], prone[0, i] = stance == CROUCH, stance == PRONE
    state["crouched"], state["prone"] = jnp.asarray(crouched), jnp.asarray(prone)
    state["health"] = jnp.full(crouched.shape, FULL, jnp.float32)
    _go_off(batch, kind, at)
    lost = []
    for _ in range(ticks):
        batch.state["positions"] = jnp.asarray(positions)
        batch.step()
        lost.append([FULL - float(h) for h in np.asarray(batch.state["health"])[0, 1:]])
    return batch, lost


def test_a_frag_at_the_feet_hurts_by_the_distance_to_the_eye_of_each_stance() -> None:
    for stance, expected in ((STAND, 145.5), (CROUCH, 150.8), (PRONE, 156.8)):
        _, lost = _hurt([(0.0, 0.0, stance)], FRAG, (0.0, 0.0, 0.0))
        assert lost[0][0] == pytest.approx(160.0 * (1.0 - EYES[stance] / 750.0), abs=0.01)
        assert lost[0][0] == pytest.approx(expected, abs=0.1)


@pytest.mark.parametrize(("kind", "damage", "radius", "period"), [(FIRE, 18.0, 240.0, 5), (INCENDIARY, 76.0, 120.0, 4)])
def test_a_fire_grenade_hits_once_and_then_ticks_one_period_later(
    kind: int, damage: float, radius: float, period: int
) -> None:
    _, lost = _hurt([(0.0, 0.0, PRONE)], kind, (0.0, 0.0, 0.0), ticks=period + 1)
    burst = 100.0 * (1.0 - EYES[PRONE] / 240.0)
    assert [row[0] for row in lost[:period]] == pytest.approx([burst] * period, abs=0.01)
    tick = lost[period][0] - lost[period - 1][0]
    assert tick == pytest.approx(damage * (1.0 - EYES[PRONE] / radius), rel=0.01)
    assert tick < burst


# A wall 40 units high between the blast and the victim: it hides a crouched eye, and a standing eye looks over it.
LOW_WALL = (60.0, -100.0, 0.0, 76.0, 100.0, 40.0)


@pytest.mark.parametrize("kind", [FRAG, FIRE])
def test_a_crouched_player_behind_a_low_wall_loses_nothing_and_a_standing_one_is_hurt(kind: int) -> None:
    for stance, hurt in ((STAND, True), (CROUCH, False)):
        _, lost = _hurt([(90.0, 0.0, stance)], kind, (0.0, 0.0, 0.0), boxes=[LOW_WALL], ticks=8)
        assert (lost[-1][0] > 0.0) == hurt


def test_a_wall_nearer_than_the_penetration_radius_does_not_stop_a_frag_and_stops_a_fire() -> None:
    wall = [(20.0, -100.0, 0.0, 36.0, 100.0, 200.0)]
    assert _hurt([(90.0, 0.0, STAND)], FRAG, (0.0, 0.0, 0.0), boxes=wall)[1][0][0] > 0.0
    assert _hurt([(90.0, 0.0, STAND)], FIRE, (0.0, 0.0, 0.0), boxes=wall)[1][0][0] == 0.0
    # The same wall from 60 units away is out of the frag's 40.
    assert _hurt([(90.0, 0.0, STAND)], FRAG, (-40.0, 0.0, 0.0), boxes=wall)[1][0][0] == 0.0


def test_another_player_on_the_line_takes_a_share_off_and_one_beside_it_does_not() -> None:
    far = (300.0, 0.0, STAND)
    open_line = _hurt([far, (150.0, 60.0, STAND)], FRAG, (0.0, 0.0, 0.0))[1][0][0]
    behind = _hurt([far, (150.0, 0.0, STAND)], FRAG, (0.0, 0.0, 0.0))[1][0][0]
    assert behind == pytest.approx(open_line * (1.0 - BODY_SHARE), rel=1e-4)
    # A prone player lies under the line at that place.
    over = _hurt([far, (150.0, 0.0, PRONE)], FRAG, (0.0, 0.0, 0.0))[1][0][0]
    assert over == pytest.approx(open_line, rel=1e-4)


def test_a_flash_takes_no_health_and_suppresses_by_distance_and_facing() -> None:
    batch, lost = _hurt([(200.0, 0.0, STAND), (200.0, 60.0, STAND)], FLASH, (0.0, 0.0, 0.0))
    assert lost[0] == [0.0, 0.0]
    rise, eye = np.asarray(batch.state["blast_rise"])[0], np.hypot(200.0, EYES[STAND])
    assert int(np.asarray(batch.state["blast_strike_tick"])[0, 1]) == batch.tick
    full = jaxsuppression.FLASH_RISE * (1.0 - eye / 1500.0)
    assert any(rise[1] == pytest.approx(full * share, rel=0.01) for share in jaxsuppression.FLASH_SIDE_SHARES)


@pytest.mark.parametrize("kind", [FIRE, INCENDIARY])
def test_the_first_hit_of_a_fire_grenade_is_burn_damage_and_suppresses_nobody(kind: int) -> None:
    batch, lost = _hurt([(0.0, 0.0, STAND)], kind, (0.0, 0.0, 0.0))
    assert lost[0][0] == pytest.approx(100.0 * (1.0 - EYES[STAND] / 240.0), abs=0.01)
    assert int(np.asarray(batch.state["blast_strike_tick"])[0, 1]) == -1


def test_a_slope_under_the_blast_is_no_cover() -> None:
    """A ramp of 1 in 2 in steps finer than a cell, uphill from the blast to a prone player."""
    steps: list[Any] = [(8.0 * i, -100.0, 0.0, 8.0 * (i + 1), 100.0, 4.0 * i + 2.0) for i in range(1, 25)]
    from mapgen.sim.hullfield import blast_lines  # noqa: PLC0415
    from tests.sim.test_field_walls import _grid  # noqa: PLC0415

    grid = _grid(_field(steps))
    for x in (40.0, 80.0, 160.0):
        eye = jnp.asarray([[x, 0.0, x / 2 + 16.0]], jnp.float32)
        assert bool(blast_lines(grid, jnp.asarray([4.0, 0.0, 1.0], jnp.float32), eye, 0.0, 750.0)[0])


@pytest.mark.parametrize("weapon", ["weapon_molotov", "weapon_anm14"])
def test_a_teammate_beside_a_fire_loses_what_the_game_took(weapon: str) -> None:
    """The dropped fire grenades of the engine check: a standing teammate 48 units away, over the 8 s of the step."""
    row = GOLDEN[f"grenade_death.{weapon}.teammate_damage"]
    kind = FIRE if weapon == "weapon_molotov" else INCENDIARY
    _, lost = _hurt([(48.0, 0.0, STAND)], kind, (0.0, 0.0, 0.0), ticks=80, team=THROWER)
    assert abs(min(lost[-1][0], 100.0) - row["expected"]) <= row["tolerance"]


@pytest.mark.parametrize("distance", [200, 600, 1200])
@pytest.mark.parametrize("angle", [0, 44, 90, 180])
def test_a_flash_blinds_as_measured_in_the_game(distance: int, angle: int) -> None:
    # The victim looks at the thrower, along +x. The flash is at the height of its eye, so its line is level.
    turn = np.radians(angle)
    at = (distance * float(np.cos(turn)), distance * float(np.sin(turn)), EYES[STAND])
    batch, _ = _hurt([(0.0, 0.0, STAND)], FLASH, at)
    name = f"flash.clear.{distance}.0.{angle}.0"
    peak, ticks = (float(np.asarray(batch.state[k])[0, 1]) for k in ("blind_peak", "blind_ticks"))
    assert peak * MAX_ALPHA == pytest.approx(GOLDEN[f"{name}.alpha"]["expected"], abs=1.0)
    assert ticks * TICK == pytest.approx(GOLDEN[f"{name}.duration"]["expected"], abs=TICK)


def test_a_second_flash_adds_the_time_that_is_left_of_the_first() -> None:
    at = (200.0, 0.0, EYES[STAND])
    batch, _ = _hurt([(0.0, 0.0, STAND)], FLASH, at, ticks=20)
    first = int(np.asarray(batch.state["blind_ticks"])[0, 1])
    assert int(np.asarray(batch.state["blind_from"])[0, 1]) == batch.tick - 19
    _go_off(batch, FLASH, (-200.0, 0.0, EYES[STAND]))
    batch.step()
    # A flash behind the player is weaker (180 of 255) and shorter (0.6): the stronger strength stays.
    assert int(np.asarray(batch.state["blind_ticks"])[0, 1]) == first - 20 + round(0.6 * 8.0 / TICK)
    assert float(np.asarray(batch.state["blind_peak"])[0, 1]) == 1.0
