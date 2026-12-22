"""What a blast or a fire does to each player: the distance to the eye, the cover on the line, and a flash's effect."""

from __future__ import annotations

import functools
import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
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
from mapgen.sim.flashlines import CORNER_SHARE
from mapgen.sim.jaxbatch import DeviceState, JaxBatch, device_tree
from mapgen.sim.jaxexplosives import BODY_SHARE, JaxExplosives
from mapgen.sim.sightfield import solid_grid_of
from tests.sim.test_explosive_use import NO_WALL
from tests.sim.test_hull_clip import _box_mesh
from tests.sim.test_one_sight import _field, _strip

ON = ExplosiveFeatures(frag=True, flash=True, fire=True)
KIND_NAMES = {FRAG: "frag", FLASH: "flash", FIRE: "fire", INCENDIARY: "incendiary"}
STAND, CROUCH, PRONE = "stand", "crouch", "prone"
# The eye of each stance above the point 1 unit over the origin of a grenade at the same feet, which lies 2 units up.
EYES = {STAND: 66.0, CROUCH: 41.0, PRONE: 13.0}
FULL = 1000.0
THROWER, ENEMY = 2, 3
GOLDEN_FILE = Path(__file__).parents[1] / "fixtures" / "engine_golden.json"
GOLDEN = {row["name"]: row for row in json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))["values"]}


@functools.cache
def _started(
    boxes: tuple[tuple[float, ...], ...], victims: int, team: int, glass: bool, rocket: bool
) -> tuple[JaxBatch, dict[str, Any], dict[str, Any]]:
    """The strip of nav areas with `boxes` on it after its first tick, and its state and hook state then. The thrower,
    agent 0, stands at its far end. With `glass` the boxes are of glass, and with
    `rocket` a frag has the blast of an RPG-7 rocket. The compiled steps serve every test on the same world."""
    sim = _strip()
    agents = [AgentSpec(THROWER, ((5,),))] + [AgentSpec(team, ((0,),))] * victims
    hook = JaxExplosives(
        explosives.build_tables(sim, NO_WALL),
        [dict.fromkeys(KIND_NAMES.values(), 1)] + [{}] * victims,
        [],
        features=ON,
        policy_throws=True,
        definitions={"frag": "rocket_rpg7"} if rocket else {},
    )
    field = _field(list(boxes), glass=glass)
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
    glass: bool = False,
    rocket: bool = False,
) -> tuple[JaxBatch, list[list[float]]]:
    """What each victim (x, y, stance) has lost after each tick from the blast on, and the batch."""
    batch, began, own = _started(tuple(boxes or ()), len(victims), team, glass, rocket)
    batch.tick, batch.state, batch.hook_state[0] = 1, DeviceState(dict(began)), DeviceState(dict(own))
    state = batch.state
    positions, crouched = np.array(state["positions"]), np.zeros((1, len(victims) + 1), bool)
    prone = crouched.copy()
    # Beside every line of these tests: a player on the line of a flash or a blast would be in its way.
    positions[0, 0] = (480.0, 90.0, 0.0)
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
    for stance, expected in ((STAND, 145.9), (CROUCH, 151.3), (PRONE, 157.2)):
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


def test_a_wall_takes_a_quarter_of_a_frag_from_an_eye_within_40_units_and_all_from_a_farther_one() -> None:
    wall = [(8.0, -100.0, 0.0, 24.0, 100.0, 200.0)]
    for x, share in ((34.0, 1.0 - BODY_SHARE), (60.0, 0.0)):
        open_line, behind = (_hurt([(x, 0.0, PRONE)], FRAG, (0.0, 0.0, 0.0), boxes=b)[1][0][0] for b in ([], wall))
        assert open_line > 100.0
        assert behind == pytest.approx(open_line * share, rel=1e-4)
        golden = GOLDEN[f"blast_cover.weapon_m67.{'inside' if share else 'outside'}_radius"]
        assert behind / open_line == pytest.approx(golden["expected"], abs=golden["tolerance"])
    # Every wall stops a fire.
    assert _hurt([(34.0, 0.0, PRONE)], FIRE, (0.0, 0.0, 0.0), boxes=wall)[1][0][0] == 0.0


def test_a_wall_takes_a_quarter_of_a_rocket_within_200_units() -> None:
    wall = [(8.0, -100.0, 0.0, 24.0, 100.0, 200.0)]
    for x, name in ((150.0, "inside"), (260.0, "outside")):
        open_line, behind = (
            _hurt([(x, 0.0, PRONE)], FRAG, (0.0, 0.0, 0.0), boxes=b, rocket=True)[1][0][0] for b in ([], wall)
        )
        golden = GOLDEN[f"blast_cover.weapon_rpg7.{name}_radius"]
        assert open_line > 100.0
        assert behind / open_line == pytest.approx(golden["expected"], abs=golden["tolerance"])


@pytest.mark.parametrize("distance", [240, 294])
def test_a_frag_in_the_open_takes_what_the_game_took(distance: int) -> None:
    golden = GOLDEN[f"blast_open.weapon_m67.damage_at_{distance}"]
    beside = float(np.sqrt(distance**2 - EYES[STAND] ** 2))
    _, lost = _hurt([(beside, 0.0, STAND)], FRAG, (0.0, 0.0, 0.0))
    assert lost[0][0] == pytest.approx(golden["expected"], abs=golden["tolerance"])


def test_a_pane_stops_a_blast_and_a_fire_and_lets_a_flash_through() -> None:
    pane = [(60.0, -100.0, 0.0, 64.0, 100.0, 200.0)]
    victim, at = [(150.0, 0.0, STAND)], (0.0, 0.0, 0.0)
    for kind in (FRAG, FIRE):
        assert _hurt(victim, kind, at)[1][0][0] > 0.0
        assert _hurt(victim, kind, at, boxes=pane, glass=True)[1][0][0] == 0.0
    behind, clear, walled = (
        _flashed(_hurt(victim, FLASH, at, boxes=boxes, glass=glass)[0])
        for boxes, glass in ((pane, True), ([], False), (pane, False))
    )
    assert behind == clear > 0
    assert walled == 0


def _flashed(batch: JaxBatch) -> int:
    """The ticks that the first victim is blind."""
    return int(np.asarray(batch.state["blind_ticks"])[0, 1])


# Between a flash at x 0 and a player at x 150: past one side of it, over it, past both sides, and none of these.
@pytest.mark.parametrize(
    ("wall", "points"),
    [
        ((60.0, -100.0, 0.0, 76.0, 30.0, 200.0), 1),
        ((60.0, -100.0, 0.0, 76.0, 100.0, 50.0), 1),
        ((60.0, -20.0, 0.0, 76.0, 20.0, 200.0), 2),
        ((60.0, -100.0, 0.0, 76.0, 100.0, 200.0), 0),
    ],
)
def test_a_flash_reaches_round_an_edge_for_a_sixth_of_its_time_by_each_point(
    wall: tuple[float, ...], points: int
) -> None:
    victim, at = [(150.0, 0.0, STAND)], (0.0, 0.0, 0.0)
    full = _hurt(victim, FLASH, at)[0]
    batch = _hurt(victim, FLASH, at, boxes=[wall])[0]
    assert _flashed(batch) == pytest.approx(CORNER_SHARE * points * _flashed(full), abs=1.0)
    # The strength stays that of the whole flash.
    peak = [float(np.asarray(b.state["blind_peak"])[0, 1]) for b in (full, batch)]
    assert peak[1] == (peak[0] if points else 0.0)


def test_another_player_on_the_line_hides_a_flash_but_for_the_points_beside_it() -> None:
    far, at = (300.0, 0.0, STAND), (0.0, 0.0, 0.0)
    full = _flashed(_hurt([far, (150.0, 90.0, STAND)], FLASH, at)[0])
    behind = _flashed(_hurt([far, (150.0, 0.0, STAND)], FLASH, at)[0])
    # Both sides see past the other player. The line from above meets it.
    assert behind == pytest.approx(2 * CORNER_SHARE * full, abs=1.0)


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
    from mapgen.sim.sightfield import grid_of  # noqa: PLC0415
    from tests.sim.test_field_walls import _grid  # noqa: PLC0415

    field = _field(steps)
    grid, view = _grid(field), grid_of(field)
    for x in (40.0, 80.0, 160.0):
        eye = jnp.asarray([[x, 0.0, x / 2 + 16.0]], jnp.float32)
        assert bool(blast_lines(grid, view, jnp.asarray([4.0, 0.0, 1.0], jnp.float32), eye, 750.0)[0])


@pytest.mark.parametrize("weapon", ["weapon_molotov", "weapon_anm14"])
def test_a_teammate_beside_a_fire_loses_what_the_game_took(weapon: str) -> None:
    """The dropped fire grenades of the engine check: a standing teammate 48 units away, over the 8 s of the step."""
    row = GOLDEN[f"grenade_death.{weapon}.teammate_damage"]
    kind = FIRE if weapon == "weapon_molotov" else INCENDIARY
    _, lost = _hurt([(48.0, 0.0, STAND)], kind, (0.0, 0.0, 0.0), ticks=80, team=THROWER)
    assert abs(min(lost[-1][0], 100.0) - row["expected"]) <= row["tolerance"]


@pytest.mark.parametrize("stance", ["standing", "crouched"])
def test_a_fire_60_units_away_takes_what_the_game_took_at_both_eye_heights(stance: str) -> None:
    row = GOLDEN[f"fire_height.{stance}.first_tick_damage"]
    _, lost = _hurt([(60.0, 0.0, STAND if stance == "standing" else CROUCH)], FIRE, (0.0, 0.0, 0.0))
    assert abs(lost[0][0] - row["expected"]) <= row["tolerance"]


@pytest.mark.parametrize("weapon", ["molotov", "anm14"])
def test_a_fire_burns_as_long_and_grows_as_far_as_measured(weapon: str) -> None:
    measured = {k: GOLDEN[f"fire_burn.weapon_{weapon}.{k}"] for k in ("tick_damage", "tick_seconds", "seconds")}
    sim = _strip()
    hook = JaxExplosives(explosives.build_tables(sim, NO_WALL), [{"fire": 1}], [], features=ON)
    fire = hook.fire_values["fire" if weapon == "molotov" else "incendiary"]
    assert abs(fire.damage - measured["tick_damage"]["expected"]) <= measured["tick_damage"]["tolerance"]
    assert abs(fire.tick_seconds - measured["tick_seconds"]["expected"]) <= measured["tick_seconds"]["tolerance"]
    # The first hit comes with the start of the fire, and the game's time runs from there to the last tick.
    ticks = int(fire.lifetime / fire.tick_seconds)
    last = ticks * fire.tick_seconds
    assert ticks == round(measured["seconds"]["expected"] / measured["tick_seconds"]["expected"])
    assert abs(last - measured["seconds"]["expected"]) <= measured["seconds"]["tolerance"]
    for name, seconds in (("first_radius", fire.tick_seconds), ("last_radius", last)):
        row = GOLDEN[f"fire_burn.weapon_{weapon}.{name}"]
        assert abs(fire.radius_at(seconds) - row["expected"]) <= row["tolerance"]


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


@pytest.mark.parametrize("marks", [{}, {"glass": True}, {"grate": True}])
def test_a_wall_a_pane_and_a_fence_stop_a_grenade_that_its_runner_carries(marks: dict[str, bool]) -> None:
    batch, _, _ = _started((), 1, ENEMY, glass=False, rocket=False)
    hook: Any = batch.hooks[0]
    point, way = jnp.asarray([100.0, 0.0, 8.0]), jnp.asarray([300.0, 0.0])
    free, _ = hook._shift(batch, point, 0, way)
    assert np.asarray(free).tolist() == pytest.approx([400.0, 0.0, 8.0])
    field = _field([(200.0, -100.0, 0.0, 204.0, 100.0, 200.0)], **marks)
    world: Any = SimpleNamespace(
        _hull_grid=tuple(jnp.asarray(x) for x in (field.floors, field.free, field.origin)),
        _solid_grid=solid_grid_of(field),
    )
    stopped, _ = hook._shift(world, point, 0, way)
    assert 170.0 <= float(stopped[0]) <= 200.0


def test_the_area_table_of_a_blast_is_shut_by_glass_and_open_through_a_fence() -> None:
    sim = _strip()
    mesh = _box_mesh([(-500.0, -500.0, -20.0, 5000.0, 500.0, 0.0), (90.0, -500.0, 0.0, 94.0, 500.0, 300.0)])
    marked = np.arange(len(mesh.faces)) >= 12
    reaches = [
        explosives.build_tables(sim, CollisionMesh(mesh.vertices, mesh.faces, **{mark: marked})).blast_reaches(
            750.0, 0, 2
        )
        for mark in ("glass_faces", "grate_faces")
    ]
    assert reaches == [False, True]
