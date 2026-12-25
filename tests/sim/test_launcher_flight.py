"""Launcher rounds in flight on both cores: walls, spread, arming and where a round lands."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import kit_draw, thrown
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.explosive_use import ExplosiveCommand
from mapgen.sim.grenadeenv import BLAST_RISE
from mapgen.sim.jaxkits import JaxKits
from mapgen.sim.kit_draw import DrawnGun, DrawnKit
from mapgen.sim.kit_table import table
from mapgen.sim.launcher_flight import (
    KIT_LAUNCHERS,
    acts_as,
    area_grid,
    deafens,
    flight_times,
    fly,
    kit_launchers,
    launcher_in_use,
    round_values,
    rounds_held,
    under_gun,
    under_launchers,
    wobble_count,
    wobble_turns,
)
from mapgen.sim.launchers import LauncherTableError, load_table
from mapgen.sim.settings import ROUND_SERVER
from mapgen.sim.sightfield import solid_grid_of
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.support import BACKENDS, checkpoint_rules, new_batch
from tests.sim.test_explosive_use import ALL_ON, _batch, _cache_map, _hook, _own, _tables
from tests.sim.test_kit_table import POOL, RIFLEMAN
from tests.sim.test_one_sight import _field

GRENADE = {"frag": "grenade_m67", "smoke": "grenade_m18", "launcher": "grenade_m203_he"}
ROCKET = {"frag": "grenade_m67", "smoke": "grenade_m18", "launcher": "rocket_rpg7"}


def _fired(
    backend: str,
    target: int,
    *,
    sight: int = 10,
    places: tuple[int, int] = (1, 10),
    rocket: bool = False,
    team: int = DEFEND,
    health: float = 100.0,
) -> tuple[Any, Any]:
    """Agent 0 fires one round at `target` at tick 2; the batch after 20 ticks."""
    batch, hook = _batch(
        backend,
        corridor_map(sight=sight),
        places,
        [{"launcher": 1}, {}],
        [ExplosiveCommand(0, 2, 0, "launcher", target)],
        features=ALL_ON,
        definitions=ROCKET if rocket else GRENADE,
        team=team,
    )
    batch.state["health"] = np.full_like(np.asarray(batch.state["health"]), health)
    for _ in range(20):
        batch.step()
    return batch, hook


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_round_stops_at_the_wall_short_of_a_target_out_of_sight(backend: str) -> None:
    # Area 1 sees only up to area 4: the round aimed at area 6 stops in area 4, the last area it was seen in.
    batch, hook = _fired(backend, 6, sight=3)
    own = _own(backend, batch, hook)
    assert int(own["command_target"][0]) == 3
    assert 300.0 <= float(own["launch_point"][0][0]) <= 400.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_round_in_sight_lands_in_the_area_it_was_aimed_at(backend: str) -> None:
    batch, hook = _fired(backend, 6)
    own = _own(backend, batch, hook)
    assert int(own["command_target"][0]) == 5


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_round_that_lands_before_it_is_armed_makes_no_blast(backend: str) -> None:
    # Area 3 is 200 units away, inside the 40 mm round's 360 units of arming: a dud. The defender one area past
    # where it lands would take a blast of about 140 (170 damage, 600 radius) from an armed round.
    batch, _ = _fired(backend, 3, places=(1, 4))
    assert float(np.asarray(batch.health)[0, 1]) == 100.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_armed_round_blasts_the_player_beside_where_it_lands(backend: str) -> None:
    # The same layout further out: area 6 is 500 units away, past the arming distance; the defender is in area 7.
    batch, _ = _fired(backend, 6, places=(1, 7))
    assert not bool(np.asarray(batch.alive)[0, 1])


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_armed_round_goes_off_on_the_player_on_its_way(backend: str) -> None:
    # Aimed at area 10, 900 units away, with the defender in area 7, 600 units away.
    batch, hook = _fired(backend, 10, places=(1, 7), health=1000.0)
    own = _own(backend, batch, hook)
    assert bool(own["launch_armed"][0])
    assert float(own["launch_point"][0][0]) == pytest.approx(float(np.asarray(batch.positions)[0, 1, 0]), abs=20.0)
    assert float(np.asarray(batch.health)[0, 1]) < 1000.0 - 150.0


@pytest.mark.parametrize("team", [DEFEND, ATTACK])
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_dud_hurts_the_enemy_it_hits_by_its_speed_and_no_teammate(backend: str, team: int) -> None:
    # Area 3 is 200 units away. The game: 139 to 140 to an enemy at 300 units, nothing to a teammate.
    batch, hook = _fired(backend, 3, places=(1, 3), team=team, health=1000.0)
    own = _own(backend, batch, hook)
    assert not bool(own["launch_armed"][0])
    lost = 1000.0 - float(np.asarray(batch.health)[0, 1])
    assert lost == (0.0 if team == ATTACK else pytest.approx(140.0, abs=1.5))


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_rocket_arms_on_touch_and_blasts_inside_the_grenade_arming_distance(backend: str) -> None:
    batch, _ = _fired(backend, 3, places=(1, 4), rocket=True)
    assert float(np.asarray(batch.health)[0, 1]) < 100.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_cache_falls_only_when_the_round_lands_on_it(backend: str) -> None:
    # A rocket starts at 200 units per second: it takes about 12 ticks to fly the 500 units to the cache.
    sim = _cache_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    hook = _hook(
        backend,
        _tables(sim),
        [{"launcher": 1}, {}],
        [ExplosiveCommand(0, 2, 0, "launcher", 6)],
        features=ALL_ON,
        definitions=ROCKET,
    )
    rules = checkpoint_rules(backend, sim, ROUND_SERVER)
    batch = new_batch(
        backend, sim, agents, seed=1, rounds=1, time_limit=30.0, hooks=(hook, rules), ends_on_arrival=False
    )

    def done() -> bool:
        stage = np.asarray(batch.hook_state[1]["stage_done"])
        return bool(np.isfinite(stage[0, 0]) and stage[0, 0] >= 0)

    for _ in range(6):
        batch.step()
    assert not done()
    for _ in range(14):
        batch.step()
    assert done()


def _landings(
    backend: str,
    spread: float | dict[str, float],
    seed: int = 1,
    rounds: int = 16,
    *,
    aim_spread: tuple[float, float] = (0.0, 0.0),
    route: tuple[int, ...] = (1,),
    shift: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray[Any, Any]:
    """Where agent 0's round lands in each of `rounds` rounds, fired at area 6 at tick 2 with this launcher spread
    (one value for every stance, or degrees by stance) and these aim error knobs of the two agents."""
    sim = corridor_map(shift=shift)
    agents = [AgentSpec(ATTACK, (route,)), AgentSpec(DEFEND, ((10,),))]
    stances = spread if isinstance(spread, dict) else {"stand": spread, "move": spread, "aimed": spread}
    hook = _hook(
        backend,
        _tables(sim),
        [{"launcher": 1}, {}],
        [ExplosiveCommand(r, 2, 0, "launcher", 6) for r in range(rounds)],
        features=ALL_ON,
        definitions=GRENADE,
        launcher_spread=stances,
        aim_spread=list(aim_spread),
    )
    batch = new_batch(
        backend, sim, agents, seed=seed, rounds=rounds, time_limit=30.0, hooks=(hook,), ends_on_arrival=False
    )
    for _ in range(10):
        batch.step()
    state = batch.hook_state[0]
    return np.asarray(state["launch_point"])[:, 0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_launcher_spread_scatters_where_rounds_land(backend: str) -> None:
    still = _landings(backend, 0.0)
    scattered = _landings(backend, 3.0)
    assert np.ptp(still[:, 1]) == 0.0
    # 3 degrees at about 500 units is about 26 units sideways: 16 rounds spread over more than 20 units.
    assert np.ptp(scattered[:, 1]) > 20.0


def test_launcher_landings_are_the_same_bytes_in_two_runs() -> None:
    assert _landings("jax", 3.0).tobytes() == _landings("jax", 3.0).tobytes()


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_shooter_with_a_wider_aim_error_scatters_more(backend: str) -> None:
    # Only the shooter's own aim error knob counts: the other agent's knob changes nothing.
    # The middle round of each is compared: the aim error has far outliers, and the corridor cuts them off.
    middle = _landings(backend, 0.0)[0, 1]
    sloppy, steady = (
        np.median(np.abs(_landings(backend, 0.0, aim_spread=knobs)[:, 1] - middle))
        for knobs in ((6.0, 0.5), (0.5, 6.0))
    )
    assert sloppy > 2.0 * steady > 0.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_move_spread_scatters_a_shooter_that_moved_and_not_one_that_stood(backend: str) -> None:
    # The map is shifted off whole units, so a standing shooter's position is not exact in single precision.
    spread = {"stand": 0.0, "move": 3.0, "aimed": 0.0}
    stood = _landings(backend, spread, shift=(0.1, 0.1))
    moved = _landings(backend, spread, route=(1, 10), shift=(0.1, 0.1))
    assert np.ptp(stood[:, 1]) == 0.0
    assert np.ptp(moved[:, 1]) > 20.0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda row: row["projectile"].pop("gravity"), "gravity"),
        (lambda row: (row["arming"].pop("delay"), row["arming"].pop("arm_after_launch")), "arming delay"),
        (lambda row: row["projectile"].pop("impact_seen"), "impact_seen"),
    ],
)
def test_a_launcher_row_missing_a_flight_value_is_refused(change: Any, message: str) -> None:
    rows = copy.deepcopy(load_table())
    for row in rows.values():
        if row["entity"] == "grenade_m79":
            change(row)
    with pytest.raises(LauncherTableError, match=message):
        round_values("grenade_m79", rows)


def test_a_round_fired_straight_down_hits_at_its_speed_plus_its_fall() -> None:
    # The speed along the line and the fall add up when both point down; at right angles they would not.
    rects = np.array([[-100.0, -100.0, 100.0, 100.0]])
    heights = np.zeros((1, 4))
    times = np.asarray(flight_times())
    values = np.array([3000.0, 0.0, 3000.0, 800.0, 0.0, 0.0, 0.0])
    _, _, _, _, speed = fly(
        np, np.array([0.0, 0.0, 100.0]), np.array([0.0, 0.0, -1.0]), values, 0, rects, heights,
        np.ones((1, 1), bool), times, area_grid(rects),
    )  # fmt: skip
    # It lands at one of the flight's sample times t, at 3000 + 800 t; at right angles it would be about 3000.
    assert np.isclose(float(speed), 3000.0 + 800.0 * times, rtol=0.0, atol=1e-6).any()


@pytest.mark.parametrize("backend", BACKENDS)
def test_two_launcher_shots_due_in_one_tick_fly_one_tick_apart(backend: str) -> None:
    batch, hook = _batch(
        backend,
        corridor_map(),
        (1, 10),
        [{"launcher": 2}, {}],
        [ExplosiveCommand(0, 2, 0, "launcher", 6), ExplosiveCommand(0, 2, 0, "launcher", 6)],
        features=ALL_ON,
        definitions=GRENADE,
    )
    for _ in range(3):
        batch.step()
    own = _own(backend, batch, hook)
    assert int(own["count"][0][2]) == 0
    assert int(own["blast_tick"][1]) == int(own["blast_tick"][0]) + 1


def test_level1_gives_each_bot_its_own_sampled_aim_knob() -> None:
    from mapgen.sim.level1env import Level1Env  # noqa: PLC0415
    from tests.sim.test_level1env import _config, _region_map, _tables  # noqa: PLC0415

    env = Level1Env(_region_map(), _config(1, live_grenades=True), 3, explosive_tables=_tables())
    knobs = [k.aim_spread for k in env.episode.knobs]
    hook = env._explosives
    assert hook is not None
    assert hook.aim_spread == pytest.approx(knobs[: len(hook.aim_spread)])
    assert len(set(hook.aim_spread)) > 1


@pytest.mark.parametrize(
    ("entity", "gravity", "drag"),
    [
        ("grenade_m203_he", 675.0, 92.0),
        ("grenade_m79_smoke", 675.0, 92.0),
        ("grenade_m79_napalm", 680.0, 0.0),
        ("grenade_rifle_enfield", 800.0, 0.0),
        ("rocket_rpg7", 0.0, 0.0),
        ("rocket_at4", 0.0, 0.0),
    ],
)
def test_the_launcher_table_holds_the_measured_gravity_and_drag_with_their_source(
    entity: str, gravity: float, drag: float
) -> None:
    values = round_values(entity)
    assert (values.gravity, values.drag) == (gravity, drag)
    row = next(r for r in load_table().values() if r["entity"] == entity)
    assert "operator measurement" in row["projectile"]["gravity"]["source"]
    assert "operator measurement" in row["projectile"]["drag"]["source"]


@pytest.mark.parametrize(
    ("entity", "arms"),
    [
        ("grenade_m203_he", 0.165),
        ("grenade_m203_incid", 0.165),
        ("grenade_m79", 0.165),
        ("grenade_m203_smoke", 0.10),
        ("grenade_m79_napalm", 0.0),
        ("grenade_rifle_enfield", 0.0),
        ("rocket_rpg7", 0.0),
        ("rocket_at4", 0.0),
    ],
)
def test_a_round_arms_after_the_measured_time_from_the_launch(entity: str, arms: float) -> None:
    assert round_values(entity).arm_delay == arms


def test_a_rocket_speeds_up_per_game_tick_and_appears_after_the_trigger() -> None:
    rpg, at4 = round_values("rocket_rpg7"), round_values("rocket_at4")
    assert (rpg.start_speed, rpg.top_speed, rpg.acceleration) == (200.0, 2600.0, 25600.0)
    assert (at4.top_speed, at4.appear_delay, rpg.appear_delay) == (3500.0, 0.34, 0.31)


def _stop(values: list[float]) -> tuple[int, Any]:
    rects = np.array([[-5000.0, -100.0, 5000.0, 100.0]])
    tick, point, *_ = fly(
        np, np.array([0.0, 0.0, 50.0]), np.array([1.0, 0.0, 0.0]), np.array(values), 0, rects, np.zeros((1, 4)),
        np.ones((1, 1), bool), np.asarray(flight_times()), area_grid(rects),
    )  # fmt: skip
    return int(tick), point


def _first_turns(shots: int) -> np.ndarray[Any, Any]:
    """The yaw and pitch (degrees) of `shots` rockets at the third game tick after the launch, as the
    game's were read."""
    rpg = round_values("rocket_rpg7")
    values = [rpg.start_speed, rpg.acceleration, rpg.top_speed, 0.0, 0.0, 0.0, 0.0]
    draws = np.random.default_rng(5).uniform(-1.0, 1.0, (shots, wobble_count(rpg.wobble_interval), 2))
    at = np.array([3 / 64])
    return np.degrees([wobble_turns(np, at, values, rpg.wobble, rpg.wobble_interval, d)[0] for d in draws])


def test_a_rocket_leaves_as_wide_as_measured() -> None:
    golden = {r["name"]: r for r in json.loads(Path("tests/fixtures/engine_golden.json").read_text())["values"]}
    axis, most = (golden[f"rocket_spread.weapon_rpg7.{k}_degrees"] for k in ("axis", "max"))
    turns = _first_turns(4000)
    assert np.sqrt((turns**2).mean(axis=0)) == pytest.approx([axis["expected"]] * 2, abs=axis["tolerance"])
    # The largest of 20 shots, in the middle of 200 such series.
    largest = np.median(np.hypot(*turns.T).reshape(200, 20).max(axis=1))
    assert largest == pytest.approx(most["expected"], abs=most["tolerance"])


def test_the_turns_of_a_rocket_add_up_and_the_flight_follows_them() -> None:
    rpg = round_values("rocket_rpg7")
    values = np.array([rpg.start_speed, rpg.acceleration, rpg.top_speed, 0.0, 0.0, 0.0, 0.0])
    times = np.asarray(flight_times())
    draws = np.zeros((wobble_count(rpg.wobble_interval), 2))
    draws[:3, 0] = 1.0
    turns = wobble_turns(np, times, values, rpg.wobble, rpg.wobble_interval, draws)
    assert np.degrees(turns[-1]) == pytest.approx([3.0 * rpg.wobble, 0.0], abs=0.01)
    rects = np.array([[-9e4, -9e4, 9e4, 9e4]])
    fired = (np.array([0.0, 0.0, 50.0]), np.array([1.0, 0.0, 0.0]), values, 0, rects, np.full((1, 4), -10.0))
    _, point, *_ = fly(np, *fired, np.ones((1, 1), bool), times, area_grid(rects), turns)
    # Straight ahead at first and 3 degrees off for most of the flight.
    assert 2.5 < math.degrees(math.atan2(point[1], point[0])) < 3.0


def test_a_round_that_appears_late_stops_later() -> None:
    # 1000 units/s over a 10000-unit strip: the round leaves the strip at tick 10 with no delay, tick 15 with 0.5 s.
    plain_tick, _ = _stop([1000.0, 0.0, 1000.0, 0.0, 0.0, 0.0, 0.0])
    late_tick, _ = _stop([1000.0, 0.0, 1000.0, 0.0, 0.0, 0.0, 0.5])
    assert late_tick == plain_tick + 5


def test_drag_slows_the_round_by_half_its_deceleration_times_the_time_squared() -> None:
    times = np.asarray(flight_times())
    _, slowed = _stop([1000.0, 0.0, 1000.0, 0.0, 0.0, 100.0, 0.0])
    assert np.isclose(float(slowed[0]), 1000.0 * times - 50.0 * times**2, atol=1e-3).any()
    assert not np.isclose(float(slowed[0]), 1000.0 * times, atol=1e-3).any()


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_rocket_fired_at_a_near_wall_goes_off_after_it_has_appeared(backend: str) -> None:
    # Area 3 is 200 units away: the rocket covers that in under a tick once it exists, but it exists only 0.31 s
    # (3.1 ticks of 0.1 s) after the trigger at tick 2, so it cannot go off before tick 5.
    batch, hook = _fired(backend, 3, places=(1, 4), rocket=True)
    assert int(_own(backend, batch, hook)["blast_tick"][0]) >= 5


def _stop_tick_with_drag(backend: str, drag: float, monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(
        "mapgen.sim.explosive_use.round_values", lambda e, *a: dataclasses.replace(round_values(e, *a), drag=drag)
    )
    batch, hook = _fired(backend, 9, sight=12, places=(1, 10))
    return int(_own(backend, batch, hook)["blast_tick"][0])


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_draggy_round_stops_later_than_a_drag_free_one_on_each_core(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    free = _stop_tick_with_drag(backend, 0.0, monkeypatch)
    draggy = _stop_tick_with_drag(backend, 20000.0, monkeypatch)
    assert draggy > free


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_dud_makes_no_blast_in_the_environment(backend: str) -> None:
    # A round that lands before it arms: the hook records no blast and no blast reaches the defender.
    batch, hook = _fired(backend, 3, places=(1, 4))
    own = _own(backend, batch, hook)
    assert int(own["blast_kills"]) == 0
    assert float(np.asarray(batch.health)[0, 1]) == 100.0
    assert not bool(own["launch_armed"][0])


WALL = (300.0, -100.0, 0.0, 304.0, 100.0, 200.0)


def _field_stop(boxes: list[tuple[float, ...]], direction: tuple[float, float, float], **marks: bool) -> np.ndarray:
    """Where a rocket stops that leaves (0, 0, 60) in `direction` over the strip of the sight tests."""
    field = _field(boxes, **marks)
    rects = np.array([[-1000.0, -1000.0, 1000.0, 1000.0]], np.float32)
    values = np.array([200.0, 7000.0, 3500.0, 0.0, 0.0, 0.0, 0.0], np.float32)
    _, point, *_ = fly(
        jnp, jnp.array([0.0, 0.0, 60.0]), jnp.array(direction), jnp.asarray(values), 0, jnp.asarray(rects),
        jnp.zeros((1, 4)), jnp.ones((1, 1), bool), jnp.asarray(flight_times(), jnp.float32),
        jax.tree.map(jnp.asarray, area_grid(rects)), None, solid_grid_of(field),
    )  # fmt: skip
    return np.asarray(point)


def test_a_wall_a_pane_and_a_fence_stop_a_rocket() -> None:
    ahead = (1.0, 0.0, 0.0)
    free = _field_stop([], ahead)
    assert free[0] > 600.0
    for marks in ({}, {"glass": True}, {"grate": True}):
        stop = _field_stop([WALL], ahead, **marks)
        assert 285.0 <= stop[0] <= 300.0
        assert stop[2] == pytest.approx(60.0)
    # Over the wall nothing stops it.
    assert _field_stop([(300.0, -100.0, 0.0, 304.0, 100.0, 40.0)], ahead)[0] == pytest.approx(free[0])


def test_a_rocket_that_meets_the_floor_of_the_field_stops_on_it() -> None:
    down = np.array([1.0, 0.0, -0.3]) / math.hypot(1.0, 0.3)
    stop = _field_stop([], (float(down[0]), 0.0, float(down[2])))
    assert stop[0] == pytest.approx(200.0, abs=30.0)
    assert -1.0 <= stop[2] <= 8.0


def test_every_launcher_that_a_kit_can_hold_is_listed() -> None:
    of_kind = {name for name, kind in thrown.kinds().items() if kind == "launcher"}
    assert of_kind == {name for name in KIT_LAUNCHERS if not under_gun(load_table()[name])}
    acts = {name: acts_as(load_table()[name]) for name in sorted(of_kind)}
    assert acts == {
        "weapon_at4": "launcher",
        "weapon_law": "launcher",
        "weapon_m79": "launcher",
        "weapon_m79_napalm": "fire",
        "weapon_m79_smoke": "smoke",
        "weapon_rpg7": "launcher",
    }
    # The theater turns the deafening off for the incendiary round, and not for the napalm.
    assert deafens(load_table()["weapon_m79_napalm"])
    assert not deafens(load_table()["weapon_m203_incid+underbarrel_m203_incid"])


def test_a_launcher_that_lacks_a_measurement_or_has_a_clip_of_several_rounds_is_an_error() -> None:
    rows = copy.deepcopy(load_table())
    del rows["weapon_m79"]["timing"]["reload_time"]
    with pytest.raises(LauncherTableError, match="weapon_m79: no reload_time"):
        kit_launchers(rows)
    rows = copy.deepcopy(load_table())
    rows["weapon_m79"]["rounds"]["clip_rounds"]["value"] = 4
    with pytest.raises(LauncherTableError, match="more than one round in a clip"):
        kit_launchers(rows)


def test_a_player_holds_the_loaded_round_and_the_clips_up_to_the_carry_of_the_ammunition() -> None:
    rows = load_table()
    # The M79 gets 6 clips and may carry 5; a launcher under a gun gets only what the vest gives.
    assert rounds_held(rows["weapon_m79"]) == 6
    assert rounds_held(rows["weapon_rpg7"]) == rounds_held(rows["weapon_at4"]) == 1
    under = rows["weapon_m203_he+underbarrel_m203_he"]
    assert [rounds_held(under, extra) for extra in (0, 3, 9)] == [1, 4, 6]
    two = DrawnKit(RIFLEMAN, "security", explosives=(("weapon_m79", 1), ("weapon_rpg7", 1)))
    with pytest.raises(kit_draw.KitDrawError, match="another launcher"):
        table(POOL, [two], np.zeros((1, 1, 1), int), np.zeros((1, 1)))


GUN_OF = {row: (gun, upgrade) for (gun, upgrade), row in under_launchers().items()}


def holding(name: str) -> DrawnKit:
    """A kit whose only explosive is the launcher `name`, on a gun where it is under one."""
    row = KIT_LAUNCHERS.index(name)
    if row not in GUN_OF:
        return DrawnKit(RIFLEMAN, "security", explosives=((name, 1),))
    gun, upgrade = GUN_OF[row]
    return DrawnKit(RIFLEMAN, "security", guns=(DrawnGun(gun, (upgrade,)),))


def test_a_kit_uses_its_own_launcher_first_and_then_the_one_under_its_gun() -> None:
    m203 = KIT_LAUNCHERS.index("weapon_m203_he+underbarrel_m203_he")
    gun = DrawnGun("weapon_m4a1", ("underbarrel_m203_he",))
    both = DrawnKit(RIFLEMAN, "security", guns=(gun,), explosives=(("weapon_rpg7", 1),), gear=("sec_chest_rig",))
    kits = table(POOL, [both, holding("weapon_rpg7")], np.zeros((1, 1, 1), int), np.zeros((1, 1)))
    # The vest gives 2 rounds for a primary weapon, beside the loaded one.
    assert kits.under.tolist() == [[m203, 3, 0], [-1, 0, 0]]
    assert kits.explosives[:, 2].tolist() == [4, 1]
    core = {"kit_under": jnp.asarray(kits.under), "kit_launcher": jnp.asarray(kits.launchers)}
    rpg = KIT_LAUNCHERS.index("weapon_rpg7")
    used = [int(launcher_in_use(core, 0, count)[0]) for count in (4, 3, 2, 1)]
    assert used == [rpg, m203, m203, m203]
    assert int(launcher_in_use(core, 1, 1)[0]) == rpg
    two = dataclasses.replace(both, guns=(gun, DrawnGun("weapon_scar", ("underbarrel_m203_smoke",))))
    with pytest.raises(kit_draw.KitDrawError, match="2 launchers under guns"):
        table(POOL, [two], np.zeros((1, 1, 1), int), np.zeros((1, 1)))


def _of_kits(target: int, places: tuple[int, int], health: float, ticks: int) -> tuple[Any, list[int]]:
    """A round for each of `KIT_LAUNCHERS`, whose attacker holds it and fires it at `target` in tick 2; after `ticks`.
    And the rounds that each held at the start."""
    held = [holding(name) for name in KIT_LAUNCHERS]
    count = len(held)
    lives = np.array([[[k], [count]] for k in range(count)])
    kits = table(POOL, [*held, DrawnKit(RIFLEMAN, "security")], lives, np.zeros((count, 2)))
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((places[0],),)), AgentSpec(DEFEND, ((places[1],),))]
    commands = [ExplosiveCommand(r, 2, 0, "launcher", target) for r in range(count)]
    hook = _hook(
        "jax", _tables(sim), [{}, {}], commands, features=dataclasses.replace(ALL_ON, fire=True), definitions=ROCKET
    )
    batch = new_batch(
        "jax", sim, agents, seed=1, rounds=count, time_limit=30.0, hooks=(JaxKits(kits), hook), ends_on_arrival=False
    )
    batch.state["health"] = np.full_like(np.asarray(batch.state["health"]), health)
    for _ in range(ticks):
        batch.step()
    return batch, kits.explosives[:count, 2].tolist()


def test_the_round_of_each_kit_hurts_by_its_own_damage_and_radius_and_costs_one_round() -> None:
    batch, held = _of_kits(8, (1, 10), 1000.0, 25)
    own = batch.hook_state[1]
    assert np.asarray(own["count"])[:, 0, 2].tolist() == [n - 1 for n in held]
    explodes = [acts_as(load_table()[name]) == "launcher" for name in KIT_LAUNCHERS]
    lost = 1000.0 - np.asarray(batch.state["health"])[:, 1]
    eye = np.asarray(batch.state["positions"])[:, 1] + [0.0, 0.0, EYE_HEIGHT]
    away = np.linalg.norm(eye - np.asarray(own["launch_point"])[:, 0] - [0.0, 0.0, BLAST_RISE], axis=-1)
    rows = [load_table()[name]["blast"] for name, blows in zip(KIT_LAUNCHERS, explodes, strict=True) if blows]
    lost, away = lost[explodes], away[explodes]
    damage, radius = (np.array([r[k]["value"] for r in rows]) for k in ("detonatedamage", "detonatedamageradius"))
    np.testing.assert_allclose(lost, damage * (1 - away / radius), rtol=0.02)
    assert (lost > 0).all()


def test_a_smoke_round_makes_a_cloud_and_a_napalm_round_burns_where_they_stop() -> None:
    batch, _ = _of_kits(7, (1, 10), 1000.0, 25)
    own, state = batch.hook_state[1], batch.state
    smokes, burns = KIT_LAUNCHERS.index("weapon_m79_smoke"), KIT_LAUNCHERS.index("weapon_m79_napalm")
    stops = np.asarray(own["launch_point"])[:, 0]
    # Any other explosion raises dust.
    acts = [acts_as(load_table()[name]) for name in KIT_LAUNCHERS]
    clouds = (np.asarray(state["smoke_until"]) >= 0) & (np.asarray(state["dust"]) == 0)
    assert clouds.sum(axis=1).tolist() == [int(a == "smoke") for a in acts]
    assert np.asarray(state["smoke_center"])[smokes][clouds[smokes]][0] == pytest.approx(stops[smokes], abs=1e-3)
    assert float(state["health"][smokes, 1]) == 1000.0
    fires = np.asarray(state["fire_start"]) >= 0
    assert fires.any(axis=(1, 2)).tolist() == [a == "fire" for a in acts]
    np.testing.assert_allclose(np.asarray(state["fire_center"])[burns][fires[burns]][0], stops[burns], atol=1e-3)
    # The defender stands outside the fire and in the first hit, which has the values of the round.
    eye = np.asarray(state["positions"])[burns, 1] + [0.0, 0.0, EYE_HEIGHT]
    away = np.linalg.norm(eye - stops[burns] - [0.0, 0.0, BLAST_RISE])
    assert away > 260
    assert 1000.0 - float(state["health"][burns, 1]) == pytest.approx(200.0 * (1 - away / 550.0), rel=0.02)


def test_each_rocket_of_a_kit_flies_with_its_own_speeds() -> None:
    # One round each for the RPG-7, the AT4 and the LAW: the same shot, at the same area.
    held = [holding(name) for name in KIT_LAUNCHERS]
    bare = DrawnKit(RIFLEMAN, "security")
    kits = table(
        POOL, [*held, bare], np.array([[[k], [len(held)]] for k in range(len(held))]), np.zeros((len(held), 2))
    )
    drawn = {"kit_under": kits.under, "kit_launcher": kits.launchers}
    rows = [int(launcher_in_use(drawn, k, 1)[0]) for k in range(len(held))]
    assert rows == [*range(len(held))]
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    hook = _hook(
        "jax",
        _tables(sim),
        [{}, {}],
        [ExplosiveCommand(r, 2, 0, "launcher", 6) for r in range(len(held))],
        features=ALL_ON,
        definitions=ROCKET,
    )
    batch = new_batch(
        "jax",
        sim,
        agents,
        seed=1,
        rounds=len(held),
        time_limit=30.0,
        hooks=(JaxKits(kits), hook),
        ends_on_arrival=False,
    )
    for _ in range(12):
        batch.step()
    speeds = np.asarray(batch.hook_state[1]["launch_speed"])[:, 0]
    # The LAW fires the AT4's rocket (theater: ``rocket_at4``), not the RPG-7's.
    top = {"weapon_rpg7": 2600, "weapon_at4": 3500, "weapon_law": 3500}
    speed = dict(zip(KIT_LAUNCHERS, speeds, strict=True))
    assert {name: load_table()[name]["projectile"]["rockettopspeed"]["value"] for name in top} == top
    np.testing.assert_allclose([speed[name] for name in top], list(top.values()), rtol=1e-3)
    # A 40 mm round leaves with its full speed, without a motor.
    assert speed["weapon_m79"] == pytest.approx(3000.0, rel=1e-3)
