"""A bot hears and sees fire near it from a hidden shooter, and perceives nothing out of range."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import fireperception as fp
from mapgen.sim import guns, jaxguns, theater_reads, weapon_stats
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.guns import Gun
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, JaxPolicies, JaxTeam
from mapgen.sim.policy import TeamObservations, TeamOrders
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

THEATER = theater_reads.load()

# Agents: 0 is the hidden shooter, 1 faces the doorway, 2 is out of range, 3 stands near 1.
# No round passes 1 or 3 within `PASS_DISTANCE`.
POSITIONS = np.array([[0, 0, 0], [600, 250, 0], [9000, 0, 0], [700, -250, 0]], np.float32)
DOORWAY = np.array([1000.0, 0.0, 0.0], np.float32)


def _idle(obs: TeamObservations, state: Any, params: Any, key: Any) -> tuple[TeamOrders, Any]:
    count = obs.alive.shape[0]
    nobody = jnp.full(count, -1, jnp.int32)
    return TeamOrders(nobody, jnp.zeros(count, jnp.int32), nobody, jnp.zeros(count, bool)), state


def _shots(*, db: float = fp.UNSILENCED_DB, kind: int = fp.IMPACT, tracer: bool = False) -> fp.Shots:
    return fp.Shots(
        live=jnp.array([True, False]),
        shooter=jnp.array([0, 0]),
        origin=jnp.array([POSITIONS[0], POSITIONS[0]]),
        impact=jnp.array([DOORWAY, DOORWAY]),
        level_db=jnp.array([db, db]),
        kind=jnp.array([kind, 0]),
        tracer=jnp.array([tracer, False]),
    )


def _observe(
    shots: fp.Shots,
    buffers: fp.FireBuffers | None = None,
    *,
    now: float = 1.0,
    yaw: tuple[float, float, float] = (0.0, 0.0, 0.0),
    sees: tuple[bool, bool, bool] = (True, False, True),
    seed: int = 0,
    gun: bool = False,
) -> fp.FireBuffers:
    players = jnp.array([1, 2, 3])
    visible = jnp.array([[s, s] for s in sees])
    return fp.observe_fire(
        buffers or fp.empty_buffers(3),
        shots,
        now=now,
        players=players,
        positions=jnp.asarray(POSITIONS),
        yaw=jnp.array(yaw, jnp.float32),
        alive=jnp.ones(3, bool),
        impact_visible=visible,
        origin_visible=jnp.full((3, 2), gun),
        key=jax.random.PRNGKey(seed),
    )


def test_a_round_that_ends_in_the_own_body_is_not_seen_and_one_beside_it_is() -> None:
    for offset, seen in ((0.0, False), (30.0, True)):
        spot = jnp.asarray(POSITIONS[1] + np.array([offset, 0.0, 0.0], np.float32))
        after = _observe(_shots()._replace(impact=jnp.stack([spot, spot])))
        assert bool((after.seen_fire_kind[0] == fp.IMPACT).any()) is seen


def test_hearing_range_follows_the_sound_level() -> None:
    # 2000 / attenuation, with attenuation 20 / (dB - 50) above 50 dB and 4 at or below it.
    assert float(fp.hearing_range(75.0)) == pytest.approx(2500.0)
    assert float(fp.hearing_range(94.0)) == pytest.approx(4400.0)
    assert float(fp.hearing_range(110.0)) == pytest.approx(6000.0)
    assert float(fp.hearing_range(50.0)) == pytest.approx(500.0)
    assert float(fp.hearing_range(40.0)) == pytest.approx(500.0)
    assert np.isinf(float(fp.hearing_range(0.0)))


def test_a_gunshot_is_heard_as_far_as_the_client_plays_it() -> None:
    """The gain of the client at its default settings, worked out by hand from its formula, and the range where it
    falls to 0.01."""
    distances = jnp.array([3000.0, 6000.0])
    assert np.asarray(fp.gunshot_gain(94.0, distances)) == pytest.approx([0.1902, 0.0301], abs=1e-4)
    assert float(fp.gunshot_gain(60.0, 1000.0)) == pytest.approx(0.0245, abs=1e-4)
    assert float(fp.gunshot_range(fp.UNSILENCED_DB)) == pytest.approx(8090.0, abs=2.0)
    assert float(fp.gunshot_range(fp.SILENCED_DB)) == pytest.approx(7195.0, abs=2.0)


def test_a_bot_facing_the_doorway_hears_and_sees_the_hidden_shooter_fire_there() -> None:
    b = _observe(_shots())
    assert float(b.heard_time[0, 0]) == 1.0
    # The shooter is west of the bot at (600, 250): about 157 degrees, give or take the noise.
    assert abs(abs(float(b.heard_yaw[0, 0])) - 157.4) < 60
    assert abs(float(b.heard_distance[0, 0]) - 650.0) < 650.0 * 0.5
    assert float(b.seen_fire_time[0, 0]) == 1.0
    assert int(b.seen_fire_kind[0, 0]) == fp.IMPACT
    assert np.asarray(b.seen_fire_position[0, 0]).tolist() == DOORWAY.tolist()


def test_a_bot_out_of_hearing_range_perceives_nothing() -> None:
    b = _observe(_shots())
    assert np.isnan(np.asarray(b.heard_time[1])).all()
    assert (np.asarray(b.seen_fire_kind[1]) == -1).all()


def test_a_bot_facing_away_hears_but_does_not_see_the_impact() -> None:
    b = _observe(_shots(), yaw=(180.0, 0.0, 0.0))
    assert float(b.heard_time[0, 0]) == 1.0
    assert (np.asarray(b.seen_fire_kind[0]) == -1).all()


def test_an_impact_behind_cover_is_not_seen() -> None:
    b = _observe(_shots(), sees=(False, False, False))
    assert (np.asarray(b.seen_fire_kind[0]) == -1).all()
    assert float(b.heard_time[0, 0]) == 1.0


def test_a_silenced_shot_is_heard_over_a_shorter_range() -> None:
    # 7700 units away: inside the unsilenced range (8090), outside the silenced one (7195).
    moved = POSITIONS.copy()
    moved[0] = [-7100, 250, 0]

    def heard(db: float) -> bool:
        shots = _shots(db=db)._replace(origin=jnp.array([moved[0], moved[0]]))
        out = fp.observe_fire(
            fp.empty_buffers(3),
            shots,
            now=1.0,
            players=jnp.array([1, 2, 3]),
            positions=jnp.asarray(moved),
            yaw=jnp.zeros(3),
            alive=jnp.ones(3, bool),
            impact_visible=jnp.zeros((3, 2), bool),
            origin_visible=jnp.zeros((3, 2), bool),
            key=jax.random.PRNGKey(0),
        )
        return not np.isnan(float(out.heard_time[0, 0]))

    assert heard(fp.UNSILENCED_DB)
    assert not heard(fp.SILENCED_DB)


def test_a_tracer_is_seen_from_its_origin_when_the_impact_is_out_of_view() -> None:
    shots = _shots(tracer=True)
    players = jnp.array([1, 2, 3])
    out = fp.observe_fire(
        fp.empty_buffers(3),
        shots,
        now=1.0,
        players=players,
        positions=jnp.asarray(POSITIONS),
        yaw=jnp.array([180.0, 0.0, 0.0]),
        alive=jnp.ones(3, bool),
        impact_visible=jnp.zeros((3, 2), bool),
        origin_visible=jnp.array([[True, True]] * 3),
        key=jax.random.PRNGKey(0),
    )
    assert int(out.seen_fire_kind[0, 0]) == fp.IMPACT


def _errors(shots: fp.Shots, *, gun: bool = False, impact: bool = False, yaw: float = 180.0) -> tuple[float, float]:
    """How far off player 2 (9,000 units from the gun, out of earshot) places the shot: degrees and units; NaN when it
    does not know of it."""
    out = fp.observe_fire(
        fp.empty_buffers(3),
        shots,
        now=1.0,
        players=jnp.array([1, 2, 3]),
        positions=jnp.asarray(POSITIONS),
        yaw=jnp.full(3, yaw),
        alive=jnp.ones(3, bool),
        impact_visible=jnp.full((3, 2), impact),
        origin_visible=jnp.full((3, 2), gun),
        key=jax.random.PRNGKey(0),
    )
    bearing = float(out.heard_yaw[1, 0]) % 360.0 - 180.0
    return abs(bearing), abs(float(out.heard_distance[1, 0]) - 9000.0)


def test_the_line_of_a_tracer_tells_where_the_gun_is_also_out_of_earshot() -> None:
    line = _shots(tracer=True)
    assert np.isnan(_errors(_shots(), gun=True, impact=True)).all(), "without a line the shot is not heard"
    at_gun, at_impact = _errors(line, gun=True), _errors(line, impact=True)
    # The same draws, so the errors are in the ratio of their deviations.
    assert at_gun[0] == pytest.approx(at_impact[0], abs=1e-3)
    assert at_gun[0] < 4 * fp.BEARING_NOISE[0]
    ratio = fp.DISTANCE_NOISE[1] / fp.DISTANCE_NOISE[0]
    assert at_impact[1] == pytest.approx(ratio * at_gun[1], rel=0.01), "only who sees the gun knows how far it is"


def test_the_line_of_a_round_that_hit_nothing_tells_of_the_gun_and_of_no_impact() -> None:
    nowhere = _shots(tracer=True)._replace(impact=jnp.full((2, 3), jnp.nan))
    out = _observe(nowhere, yaw=(180.0, 180.0, 180.0), gun=True)
    assert np.isfinite(np.asarray(out.heard_distance[:, 0])).all()
    assert np.isnan(np.asarray(out.seen_fire_time)).all()


def test_a_line_out_of_view_or_behind_a_wall_tells_nothing() -> None:
    line = _shots(tracer=True)
    assert np.isnan(_errors(line)).all()
    assert np.isnan(_errors(line, gun=True, impact=True, yaw=0.0)).all()


def test_the_line_goes_with_every_few_rounds_and_with_the_last_ones() -> None:
    """The theater's tracers of the M4 and the M16 and the ball rounds of the M249, counted out by hand."""

    def lines(ammo: str, held: int, shots: int = 1) -> list[int]:
        tracer = jnp.tile(jnp.asarray(guns.tracer_rounds(ammo)), (held, 1))
        count = jnp.arange(1, held + 1)
        fired = jnp.minimum(shots, count)
        return np.asarray(count)[np.asarray(jaxguns.draws_line(tracer, count - fired, fired))].tolist()

    cells = THEATER["tracers"]["556_tracer_stanag_m4"]
    assert [cells[k]["value"] for k in ("tracer_frequency", "tracer_lowammo")] == [4.0, 5.0]
    assert lines("556_tracer_stanag_m4", 21) == [1, 2, 3, 4, 5, 8, 12, 16, 20]
    assert lines("556_tracer_stanag", 16) == [1, 2, 3, 4, 5, 6, 9, 12, 15]
    assert lines("556_m27", 20) == [*range(1, 10), 12, 16, 20]
    assert lines("556_stanag_m4", 30) == []
    # Two rounds in one tick: a line when either draws one.
    assert lines("556_tracer_stanag_m4", 13, shots=2) == [1, 2, 3, 4, 5, 6, 8, 9, 12, 13]
    # A gun that fires nothing draws nothing.
    assert not jaxguns.draws_line(jnp.asarray([[4, 5]]), jnp.asarray([4]), jnp.asarray([0])).any()


def test_a_gun_has_the_tracers_of_the_ammunition_it_is_loaded_with() -> None:
    doc = weapon_stats.load()

    def tracer(weapon: str, *upgrades: str) -> tuple[int, int]:
        return weapon_stats.gun(doc, weapon_stats.configure(doc, weapon, upgrades)).tracer

    assert tracer("weapon_m16a4") == (0, 0)
    assert tracer("weapon_m16a4", "ammo_tracer_m16a4") == guns.tracer_rounds("556_tracer_stanag") == (3, 5)
    # The belts and drums of the machine guns draw lines with every ammunition.
    assert tracer("weapon_m249") == (4, 9)
    assert tracer("weapon_rpk") == (3, 7)


def _heard_of(tracer: tuple[int, int]) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """How far off (R x `SLOTS`: degrees, and units) a player places the shots in a small round. The nearest ones are
    those of a teammate 300 units away, in its sight, who fights an enemy."""
    gun = Gun(cycle=0.1, magazine=30, spares=3, chamber=True, tactical=2.0, empty=3.0, rack=0.1, tracer=tracer)
    sim_map = corridor_map(sight=4)
    agents = [AgentSpec(ATTACK, ((6,),)), AgentSpec(ATTACK, ((3,),)), AgentSpec(DEFEND, ((10,),))]
    team = JaxTeam(_idle, lambda players: jnp.zeros(players, jnp.float32), jnp.float32(0))
    fight = JaxEngagement(["rifle"] * 3, rate_scales=[0.0] * 3, guns=[gun] * 3)
    views = JaxPolicies(sim_map, {ATTACK: team, DEFEND: team}, [3], fire_perception=True)
    batch = JaxBatch(sim_map, agents, seed=5, rounds=2, time_limit=30.0, hooks=(fight, views), ends_on_arrival=False)
    # Without such a gun the batch keeps no lines of sight for it.
    assert ("open_line" in batch.state) is any(tracer)
    for _ in range(30):
        batch.step()
    own, at = batch.hook_state[1], np.asarray(batch.state["positions"])
    away = at[:, 0] - at[:, 1]
    true = np.degrees(np.arctan2(away[:, 1], away[:, 0]))[:, None]
    heard = np.asarray(own[f"perceived.heard_yaw.{ATTACK}"])[:, 1]
    distance = np.asarray(own[f"perceived.heard_distance.{ATTACK}"])[:, 1]
    off = np.abs((heard - true + 180.0) % 360.0 - 180.0)
    return off, np.abs(distance - np.linalg.norm(away, axis=1)[:, None])


def test_in_a_round_a_player_places_the_shots_of_a_gun_with_tracers_better() -> None:
    line, plain = _heard_of((1, 0)), _heard_of((0, 0))
    # The same draws, so each single error is smaller.
    for with_line, without in zip(line, plain, strict=True):
        assert np.isfinite(without).all()
        assert (with_line < without).all()


def test_events_are_forgotten_after_the_recent_window_and_the_newest_comes_first() -> None:
    b = _observe(_shots(), now=1.0)
    b = _observe(_shots(), b, now=2.0)
    assert [float(t) for t in b.heard_time[0, :2]] == [2.0, 1.0]
    quiet = _shots()._replace(live=jnp.array([False, False]))
    b = _observe(quiet, b, now=2.0 + fp.RECENT_SECONDS + 0.5)
    assert np.isnan(np.asarray(b.heard_time[0])).all()
    assert (np.asarray(b.seen_fire_kind[0]) == -1).all()


def test_the_buffers_keep_a_fixed_number_of_events() -> None:
    b = fp.empty_buffers(3)
    for i in range(fp.SLOTS + 3):
        b = _observe(_shots(), b, now=1.0 + 0.1 * i)
    assert b.heard_time.shape == (3, fp.SLOTS)
    assert float(b.heard_time[0, 0]) == pytest.approx(1.0 + 0.1 * (fp.SLOTS + 2))


def plain_obs() -> TeamObservations:
    return TeamObservations(
        time=0.0, players=0, active=True, alive=0, positions=0, nav_area=0, enemies=0, squared_distance=0,
        objective_index=0, counterattack=False,
    )  # fmt: skip


def test_the_fields_fit_the_team_observation_and_default_to_none() -> None:
    b = _observe(_shots())
    fields = fp.observation_fields(b)
    obs = TeamObservations(
        time=0.0, players=0, active=True, alive=0, positions=0, nav_area=0, enemies=0, squared_distance=0,
        objective_index=0, counterattack=False, **fields,
    )  # fmt: skip
    assert obs.heard_time is b.heard_time
    # None fields are not pytree leaves: level-0 inputs and the frozen weights that read them are unchanged.
    assert len(jax.tree_util.tree_leaves(obs)) - len(jax.tree_util.tree_leaves(plain_obs())) == len(fields)
    assert plain_obs().heard_time is None


def test_the_same_inputs_give_the_same_bytes() -> None:
    a, b = _observe(_shots(), seed=7), _observe(_shots(), seed=7)
    assert all(np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(a, b, strict=True))


def _passes(beside: float, *, ahead: float = 600.0, now: float = 1.0, seed: int = 0, **kw: Any) -> fp.FireBuffers:
    """What agent 1 keeps of a round from the origin along +x, when it stands `beside` its path, `ahead` of the muzzle.
    It looks away, so it sees no impact."""
    spots = POSITIONS.copy()
    spots[1] = (ahead, beside, 0)
    shots = _shots()._replace(origin=jnp.zeros((2, 3)))
    return fp.observe_fire(
        kw.pop("buffers", None) or fp.empty_buffers(1),
        shots,
        now=now,
        players=jnp.array([1]),
        positions=jnp.asarray(spots),
        yaw=jnp.array([180.0]),
        alive=jnp.ones(1, bool),
        impact_visible=jnp.zeros((1, 2), bool),
        origin_visible=jnp.zeros((1, 2), bool),
        key=jax.random.PRNGKey(seed),
        **kw,
    )


def test_a_round_that_hit_nothing_still_passes_on_its_way() -> None:
    nowhere = jnp.full((2, 3), jnp.nan)
    past = jnp.asarray([[8000.0, 0.0, 0.0]] * 2)
    at, alive = jnp.asarray([[600.0, 250.0, 0.0], [600.0, 150.0, 0.0]]), jnp.ones(1, bool)
    shots = _shots()._replace(origin=jnp.zeros((2, 3)), shooter=jnp.array([0, 0]), impact=nowhere)
    for given, heard in ((None, False), (past, True)):
        passes = fp.passing_rounds(shots._replace(past=given), players=jnp.array([1]), positions=at, alive=alive)
        assert bool(passes.any()) is heard


def test_a_round_that_passes_within_200_units_is_heard_and_one_farther_off_or_behind_is_not() -> None:
    for beside, ahead, heard in ((199.0, 600.0, True), (201.0, 600.0, False), (50.0, -10.0, False)):
        after = _passes(beside, ahead=ahead)
        assert (int(after.seen_fire_kind[0, 0]) == fp.NEAR_MISS) is heard
    assert int(_passes(50.0, hearing=jnp.zeros(1)).seen_fire_kind[0, 0]) == -1  # deaf


def test_a_passing_round_is_heard_by_the_distance_side_and_pause_of_the_game() -> None:
    golden = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())
    read = next(r["expected"] for r in golden["static_reads"] if r["name"] == "sound.bullet_passes")
    away, pause = read["head_distance"], read["pause_seconds"]
    assert read["min_dot"] == 0.0  # beside the muzzle is the limit
    for beside, ahead, heard in (
        (away - 1, 600.0, True),
        (away + 1, 600.0, False),
        (50, 10.0, True),
        (50, -10.0, False),
    ):
        assert (int(_passes(beside, ahead=ahead).seen_fire_kind[0, 0]) == fp.NEAR_MISS) is heard
    first = _passes(50.0)
    for later, heard in ((pause / 2, False), (pause, True)):
        after = _passes(50.0, now=1.0 + later, buffers=first)
        assert float(after.seen_fire_time[0, 0]) == pytest.approx(1.0 + later if heard else 1.0)


def test_a_passing_round_gives_a_rough_bearing_of_the_shooter_and_no_distance() -> None:
    bearings = []
    for seed in range(200):
        way = np.asarray(_passes(0.0, seed=seed).seen_fire_position)[0, 0] - np.array([600.0, 0.0, 0.0])
        assert np.linalg.norm(way) == pytest.approx(200.0, abs=0.01)
        bearings.append((np.degrees(np.arctan2(way[1], way[0])) - 180.0 + 180.0) % 360.0 - 180.0)
    assert abs(np.mean(bearings)) < 7.0
    assert np.std(bearings) == pytest.approx(30.0, rel=0.2)


def test_a_burst_past_the_head_keeps_one_row_and_leaves_the_impacts() -> None:
    first = _passes(50.0)
    impact = first._replace(
        seen_fire_time=first.seen_fire_time.at[0, 1].set(0.9),
        seen_fire_kind=first.seen_fire_kind.at[0, 1].set(fp.IMPACT),
    )
    again = _passes(50.0, now=1.1, buffers=impact)
    assert np.asarray(again.seen_fire_kind)[0].tolist() == [fp.NEAR_MISS, fp.IMPACT, -1, -1]
    assert np.asarray(again.seen_fire_time)[0, :2] == pytest.approx([1.1, 0.9])
    # A second round within 0.1 s makes no new sound.
    assert float(_passes(50.0, now=1.05, buffers=impact).seen_fire_time[0, 0]) == pytest.approx(1.0)
