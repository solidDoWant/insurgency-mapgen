"""Recoil and weapon spread of the level-0 gun: the rules of the design's reading of the game libraries."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import kit_values, level0draw, level0weapons, weapon_stats
from mapgen.sim import level0recoil as lr
from mapgen.sim.guns import GUNS, Gun
from mapgen.sim.kits import attacker_weapons
from mapgen.sim.level0env import Level0Config, reset, scripted_policy, step

KEY = jax.random.key(0)
F = jnp.float32


def _table(**over: Any) -> lr.RecoilTable:
    """Fixed numbers, so each draw is exact: vertical kick 2, aim punch share 0.5, no lateral kick."""
    values: dict[str, Any] = {
        "vertical": jnp.asarray([2.0, 2.0], F),
        "lateral": jnp.asarray([0.0, 0.0], F),
        "aim_punch": jnp.asarray([0.5, 0.5], F),
        "additive_factor": F(0.85),
        "additive_max": F(0.0),
        "rest_rate": F(5.0),
        "rest_add": F(2.5),
        "rest_max_shots": F(5.0),
        "rest_delay": F(0.12),
        "reset_time": F(0.5),
        "spread": F(0.0),
    }
    values.update({k: (jnp.asarray(v, F) if isinstance(v, list) else F(v)) for k, v in over.items()})
    return lr.RecoilTable(**values)


def _state(pitch: float = 0.0, shots: int = 0, since: float = 0.0) -> lr.RecoilState:
    return lr.RecoilState(F(pitch), jnp.int32(shots), F(since), jnp.zeros(2, F), F(lr.LONG_AGO))


def test_the_aim_punch_builds_up_over_a_burst_by_the_additive_factor() -> None:
    table, st = _table(), _state()
    pitches = []
    for _ in range(3):
        st, _ = lr.after_shots(table, st, jnp.int32(1), KEY, 0.1)
        pitches.append(float(st.pitch))
    # Each round adds the aim punch share of the vertical kick (1.0) to 0.85 of what is there.
    assert pitches == pytest.approx([1.0, 1.85, 2.5725])
    assert int(st.shots) == 3


def test_the_rest_of_the_kick_turns_the_view_and_a_replaced_kick_turns_it_less() -> None:
    table = _table(lateral=[1.0, 1.0])
    _, one = lr.after_shots(table, _state(), jnp.int32(1), KEY, 0.1)
    # The view gets (1 - 0.5) of the kick: 1.0 up and 0.5 sideways, times what has played of the kick by the end of the
    # step: 6.4 of its 7 ticks.
    played = float(lr.turn_after(0.1))
    assert 1.7285 < played < lr.KICK_FULL
    assert np.asarray(one).tolist() == pytest.approx([-0.5 * played, 1.0 * played])
    # The second round leaves 6 ticks after the first one; its own kick has played for 1/160 s when the step ends.
    after, two = lr.after_shots(table, _state(), jnp.int32(2), KEY, 0.1)
    assert float(two[1]) == pytest.approx(1.7285 + float(lr.turn_after(0.1 - 6 / 64)), abs=1e-3)
    # A step later it has played for 6.8 of its 7 ticks, so the end of it comes in the step after.
    still, rest = lr.after_shots(table, after, jnp.int32(0), KEY, 0.1)
    _, end = lr.after_shots(table, still, jnp.int32(0), KEY, 0.1)
    assert float(two[1] + rest[1] + end[1]) == pytest.approx(1.7285 + lr.KICK_FULL, abs=1e-3)


@pytest.mark.parametrize("first", [0.0, 0.03, 0.09])
def test_a_single_shot_turns_the_view_by_the_full_kick_over_two_steps(first: float) -> None:
    after, kick = lr.after_shots(_table(), _state(), jnp.int32(1), KEY, 0.1, first=first)
    assert float(kick[1]) == pytest.approx(float(lr.turn_after(0.1 - first)), abs=1e-3)
    still, rest = lr.after_shots(_table(), after, jnp.int32(0), KEY, 0.1)
    assert float(kick[1] + rest[1]) == pytest.approx(1.8496, abs=1e-3)
    _, none = lr.after_shots(_table(), still, jnp.int32(0), KEY, 0.1)
    assert float(none[1]) == pytest.approx(0.0, abs=1e-5)


def test_the_kick_that_plays_before_the_next_round_turns_that_round_off_the_view() -> None:
    # A round 0.03 s before the end of the step, 6 ticks to the next one: the rest of the 6 ticks is still to come.
    after, seen = lr.after_shots(_table(), _state(), jnp.int32(1), KEY, 0.1, first=0.07)
    to_come = lr.kick_before_shot(_table(), after)
    assert float(seen[1] + to_come[1]) == pytest.approx(1.7285, abs=1e-3)
    # A round that leaves later than the kick lasts has nothing to come.
    later, _ = lr.after_shots(_table(), after, jnp.int32(0), KEY, 0.1)
    assert np.asarray(lr.kick_before_shot(_table(), later)).tolist() == pytest.approx([0.0, 0.0])


@pytest.mark.parametrize(("ticks", "part"), [(1, 0.288), (6, 0.288), (7, 0.121), (8, 0.0)])
def test_a_round_of_a_stock_bot_meets_the_kick_of_the_last_tick_alone(ticks: int, part: float) -> None:
    # A kick lasts 6.4 ticks. The bot has turned back what the ticks before the last one turned.
    assert float(lr.last_turn(ticks / 64.0)) == pytest.approx(part, abs=2e-3)


# The client check: how far the view rose in held fire, as a multiple of the sum of the drawn view kicks.
@pytest.mark.parametrize(("weapon", "measured"), [("weapon_m249", 1.43), ("weapon_m4a1", 1.74)])
def test_held_fire_climbs_as_far_as_the_client_measured(weapon: str, measured: float) -> None:
    from tests.sim import parity_world  # noqa: PLC0415

    held = parity_world.hold_level0(26, weapon)
    assert held.fired > 20
    # Every round of the helper draws 2.7 degrees up, and half of it is the aim punch.
    assert held.climbed / (held.fired * 2.7 * 0.5) == pytest.approx(measured, rel=0.03)


def test_the_aim_punch_waits_for_the_delay_then_decays_faster_with_the_shot_count() -> None:
    table = _table()
    held, _ = lr.after_shots(table, _state(6.0, 5, 0.0), jnp.int32(0), KEY, 0.1)
    assert float(held.pitch) == 6.0  # 0.1 s since the last round is under the 0.12 s delay
    later, _ = lr.after_shots(table, held, jnp.int32(0), KEY, 0.1)
    # n = 5: rate 5 + 2.5 * 5 = 17.5 degrees a second, times max(1, (0.2 - 0.12) * 5) = 1, over 0.1 s
    assert float(later.pitch) == pytest.approx(6.0 - 1.75)
    ends, _ = lr.after_shots(table, _state(1.0, 5, 5.0), jnp.int32(0), KEY, 0.1)
    assert float(ends.pitch) == 0.0
    assert int(ends.shots) == 0  # long past the delay and the reset time


def test_the_view_does_not_come_back_after_a_burst() -> None:
    st, up = _state(), 0.0
    for shots in (1, 1, 1, 1, 1, 0, 0):
        st, turned = lr.after_shots(_table(), st, jnp.int32(shots), KEY, 0.1)
        up += float(turned[1])
    assert up > 1.0
    # The game brings the view back only for a player with a controller. A puppet's stayed for the 0.5 s it was watched.
    for _ in range(50):
        st, turned = lr.after_shots(_table(), st, jnp.int32(0), KEY, 0.1)
        assert np.asarray(turned).tolist() == [0.0, 0.0]
    assert float(st.pitch) == 0.0  # the aim punch does come back


def test_the_shot_count_resets_only_after_the_delay_and_the_reset_time() -> None:
    table = _table()
    kept, _ = lr.after_shots(table, _state(0.0, 3, 0.5), jnp.int32(0), KEY, 0.1)  # 0.6 s: under 0.12 + 0.5
    assert int(kept.shots) == 3
    reset_now, _ = lr.after_shots(table, _state(0.0, 3, 0.53), jnp.int32(0), KEY, 0.1)  # 0.63 s
    assert int(reset_now.shots) == 0


def test_a_limit_on_the_carried_punch_holds_it_back() -> None:
    table = _table(additive_max=1.2)
    st = _state(5.0)
    st, _ = lr.after_shots(table, st, jnp.int32(1), KEY, 0.1)
    assert float(st.pitch) == pytest.approx(1.2 + 1.0)


@pytest.mark.parametrize(("follows", "up"), [(True, 3.0), (False, 0.0)], ids=["stock_bot", "puppet"])
def test_only_a_stock_bots_bullets_leave_off_the_view_by_the_aim_punch(follows: bool, up: float) -> None:
    table = _table(spread=0.22)
    seen = []
    for k in range(200):
        off = lr.bullets_off(table, _state(3.0), jax.random.key(k), False, 0.0, follows_punch=follows)
        seen.append(np.asarray(off) - np.asarray([0.0, up]))
    spread = np.asarray(seen)
    assert np.hypot(spread[:, 0], spread[:, 1]).max() <= 0.22 + 1e-6
    assert np.hypot(spread[:, 0], spread[:, 1]).max() > 0.15
    none = lr.bullets_off(_table(spread=0.0), _state(3.0), KEY, False, 0.0, follows_punch=follows)
    assert np.asarray(none).tolist() == [0.0, up]
    pellets = lr.pellets_off(_table(spread=0.0), _state(3.0), KEY, False, 0.0, 4, follows_punch=follows)
    assert np.asarray(pellets).tolist() == [[0.0, up]] * 4


def test_the_table_of_a_weapon_holds_its_theater_values() -> None:
    table = lr.table_of("weapon_m4a1")
    assert np.asarray(table.vertical).tolist() == pytest.approx([2.55, 2.85])
    assert np.asarray(table.lateral).tolist() == pytest.approx([-0.8, 1.05])
    assert float(table.spread) == pytest.approx(0.22)
    with pytest.raises(ValueError, match="no recoil values"):
        lr.table_of("weapon_nothing")


CONFIG = Level0Config(
    batch=8,
    episode_seconds=6.0,
    guns="aim",
    gun=Gun(cycle=0.1, magazine=5, spares=0, chamber=False, tactical=1.0, empty=1.0),
    map_seeds=1,
    knob_ranges={
        "reaction_time": (0.0, 0.0),
        "aim_spread": (0.0, 0.0),
        "tracking_lag": (0.0, 0.0),
        "decision_noise": (0.0, 0.0),
    },
)


def _hits(table: lr.RecoilTable | None) -> tuple[int, Any]:
    state, obs = reset(jax.random.key(3), CONFIG)
    if table is not None:
        state = state._replace(recoil_table=table)
    total, pitches = 0, []
    for k in range(60):
        result = step(state, scripted_policy(obs, jax.random.key(k)))
        state, obs = result.state, result.observation
        total += int(np.asarray(result.info.hit).sum())
        pitches.append(np.asarray(state.recoil.pitch))
    return total, np.stack(pitches)


def test_only_the_view_kick_takes_a_learners_rounds_off_the_target() -> None:
    plain, _ = _hits(_table(vertical=[0.0, 0.0], spread=0.0))
    punched, pitches = _hits(_table(vertical=[30.0, 30.0], aim_punch=[1.0, 1.0]))
    kicked, _ = _hits(_table(vertical=[30.0, 30.0], aim_punch=[0.0, 0.0]))
    assert plain > 20
    assert np.abs(pitches).max() > 30.0  # the punch is there, and turns no bullet
    assert punched == plain
    assert kicked < plain // 2


def test_the_aim_punch_takes_no_pellet_of_a_learners_shotgun_off_the_target() -> None:
    config = replace(
        CONFIG, guns="full", gun=None, episode_seconds=2.0, target_health=True, episode_loadout=True, weapon_draw=True
    )
    start, first = reset(jax.random.key(10), config)
    # Only a drawn weapon fires pellets, so each episode gets the same shotgun, ready to fire.
    index = level0weapons.pool().weapons.index("weapon_saiga12auto")
    row = level0weapons.episode_guns(index, jnp.ones(len(level0draw.FACTOR_NAMES), F))
    guns = jax.tree.map(lambda a: jnp.broadcast_to(a[None], (config.batch, *a.shape)), row)
    gun = {**start.gun, "wait": jnp.zeros_like(start.gun["wait"])}
    gun["clip"] = jnp.broadcast_to(guns.magazine, gun["clip"].shape).astype(gun["clip"].dtype)
    armed = start._replace(loadout_ammo=jnp.full(config.batch, index, jnp.int32), drawn_gun_table=guns, gun=gun)

    def taken(kick: float) -> tuple[Any, float]:
        """The health each step takes, and the largest punch, with a kick that all goes to a punch that stays."""
        own = armed.drawn_recoil_table
        table = own._replace(
            vertical=jnp.full_like(own.vertical, kick),
            lateral=jnp.zeros_like(own.lateral),
            aim_punch=jnp.ones_like(own.aim_punch),
            rest_delay=jnp.full_like(own.rest_delay, 100.0),
        )
        state, obs = armed._replace(drawn_recoil_table=table), first
        lost, punch = [], 0.0
        for k in range(12):
            before = np.asarray(state.target_health)
            result = step(state, scripted_policy(obs, jax.random.key(k)))
            state, obs = result.state, result.observation
            lost.append(before - np.asarray(state.target_health))
            punch = max(punch, float(np.asarray(state.recoil.pitch).max()))
        return np.stack(lost), punch

    (plain, none), (punched, most) = taken(0.0), taken(30.0)
    assert none == 0.0
    assert most > 30.0
    assert (plain > 0.0).sum() > 5
    np.testing.assert_allclose(punched, plain, rtol=1e-6, atol=1e-4)


# The root mean square of the angle, in degrees, between a puppet's view and its impacts on a wall in the engine: the
# mean over walls at 250, 500, 1000, 2000 and 3000 units, 200 rounds a wall for bursts of 10 rounds and 60 for single
# shots 0.5 s apart. Only the m4a1 fired single shots.
ENGINE_BURST_RMS = {"weapon_m4a1": 0.132, "weapon_m249": 0.144, "weapon_ump45": 0.241}
ENGINE_SINGLE_RMS = 0.130


@functools.cache
def _wall_rms(weapon: str, pause: int) -> float:
    """The same angle for the rounds of 64 learners that fire in 10 steps, with `pause` idle steps after each."""
    config = replace(CONFIG, batch=64, gun=None, weapon=weapon, episode_seconds=7.0)
    state, obs = reset(jax.random.key(5), config)
    angles = []
    for k in range(10 * (pause + 1)):
        action = scripted_policy(obs, jax.random.key(k))
        result = step(state, action._replace(fire=jnp.full(64, k % (pause + 1) == 0)))
        state, obs = result.state, result.observation
        fired = np.asarray(result.info.shots) > 0
        angles.append(np.asarray(state.motors.punch)[:, 0][fired])  # the turn of the step's bullets off the view
    rounds = np.concatenate(angles)
    assert len(rounds) > 500
    return float(np.sqrt(np.mean(np.sum(rounds**2, axis=-1))))


@pytest.mark.parametrize("weapon", sorted(ENGINE_BURST_RMS))
def test_a_held_burst_is_as_wide_as_the_engine_measured(weapon: str) -> None:
    assert _wall_rms(weapon, pause=0) == pytest.approx(ENGINE_BURST_RMS[weapon], rel=0.1)


def test_a_held_burst_is_no_wider_than_single_shots() -> None:
    single = _wall_rms("weapon_m4a1", pause=5)
    assert single == pytest.approx(ENGINE_SINGLE_RMS, rel=0.1)
    assert _wall_rms("weapon_m4a1", pause=0) == pytest.approx(single, rel=0.1)


def test_a_run_with_recoil_twice_gives_the_same_bytes() -> None:
    assert _hits(None)[1].tobytes() == _hits(None)[1].tobytes()
    assert _hits(None)[0] == _hits(None)[0]


def test_a_stage_with_no_gun_has_no_recoil() -> None:
    state, _ = reset(jax.random.key(0), Level0Config(batch=2, episode_seconds=1.0))
    assert state.recoil is None
    assert state.motors.punch is None


def test_a_replaced_kick_turns_the_view_by_the_ticks_of_the_fire_cycle() -> None:
    # Operator's client check, view rise per burst against the full turn: m4a1 1.73, M249 1.43, AKM 1.81.
    assert lr.replaced_turn(6 / 64) == pytest.approx(1.7285, abs=1e-3)
    assert lr.replaced_turn(0.0811) == pytest.approx(1.7285, abs=1e-3)  # m4a1: 5.19 ticks, so 6
    assert lr.replaced_turn(0.0774) == pytest.approx(1.43, rel=0.03)  # M249: 4.95 ticks, so 5
    assert lr.replaced_turn(0.1) == pytest.approx(1.81, rel=0.03)  # AKM: 6.4 ticks, so 7
    assert lr.replaced_turn(0.2) == pytest.approx(lr.KICK_FULL, abs=1e-3)
    assert lr.replaced_turn(6 / 64) < lr.replaced_turn(7 / 64) == pytest.approx(lr.KICK_FULL, abs=1e-3)


def test_the_table_of_a_weapon_takes_the_time_between_rounds_from_its_cycle() -> None:
    assert float(lr.table_of("weapon_m249").cycle) == pytest.approx(5 / 64)
    after, kick = lr.after_shots(_table(cycle=5 / 64), _state(), jnp.int32(2), KEY, 0.1)
    assert float(kick[1]) == pytest.approx(1.43 + float(lr.turn_after(0.1 - 5 / 64)), rel=0.01)
    assert float(after.played) == pytest.approx(0.1 - 5 / 64)


def _factors(
    *,
    base: float = 1.0,
    move: float = 1.5,
    stand: float = 1.0,
    crouch: float = 0.75,
    prone: float = 0.4,
    cap: float = 2.0,
) -> Any:
    return lr.WeightFactors(base=F(base), move=F(move), stand=F(stand), crouch=F(crouch), prone=F(prone), cap=F(cap))


@pytest.mark.parametrize(
    ("crouched", "speed", "expected"),
    [
        (False, 0.0, 1.0),  # standing still: base x stand
        (True, 0.0, 0.75),  # crouched still: base x crouch
        (False, 90.0, 1.25),  # half of the full-move speed: 1 + (1.5 - 1) x 0.5
        (False, 180.0, 1.5),  # exactly the full-move speed
        (False, 181.0, 1.5),  # past it the movement part stays at the move curve
        (True, 180.0, 1.125),  # crouched and moving
    ],
)
def test_the_recoil_scale_follows_speed_and_stance(crouched: bool, speed: float, expected: float) -> None:
    assert float(lr.recoil_scale(_factors(), crouched, speed)) == pytest.approx(expected)


def test_the_prone_curve_counts_whatever_the_crouch_says() -> None:
    for crouched in (False, True):
        assert float(lr.recoil_scale(_factors(), crouched, 0.0, prone=True)) == pytest.approx(0.4)


def test_missing_stamina_scales_the_kick_by_its_share_of_the_low_stamina_curve() -> None:
    tired = _factors()._replace(tired=F(1.4))
    assert float(lr.recoil_scale(tired, False, 0.0, spent=0.0)) == pytest.approx(1.0)
    assert float(lr.recoil_scale(tired, False, 0.0, spent=0.5)) == pytest.approx(1.2)
    assert float(lr.recoil_scale(tired, True, 0.0, spent=1.0)) == pytest.approx(0.75 * 1.4)
    # The max curve holds for the product.
    assert float(lr.recoil_scale(tired, False, 180.0, spent=1.0)) == pytest.approx(2.0)


@pytest.mark.parametrize("level", ["level0", "level1"])
def test_an_empty_bar_kicks_by_the_theaters_low_stamina_value_at_the_carried_weight(level: str) -> None:
    from mapgen.sim import kit_values  # noqa: PLC0415
    from tests.sim import parity_world  # noqa: PLC0415

    weapon = attacker_weapons(1)[0]
    weapons: Any = kit_values.load()["weapons"]
    values = weapons[weapon]
    light, heavy = (values[f"recoil/recoillowstaminafracbyweight/{w}"]["value"] for w in (60, 640))
    # The curve is flat outside its two points.
    expected = float(np.interp(lr.carried_weight(weapon), [60.0, 640.0], [light, heavy]))
    assert 1.1 < expected < 1.5
    # A tick gives a little of the bar back before the round leaves.
    assert parity_world.kick_share(level, parity_world.TIRED) == pytest.approx(expected, abs=2e-3)


@pytest.mark.parametrize("level", ["level0", "level1"])
@pytest.mark.parametrize("stance", ["crouch", "prone"])
def test_a_burst_kicks_by_the_theaters_stance_value_in_each_levels_default_config(level: str, stance: str) -> None:
    from tests.sim import parity_world  # noqa: PLC0415

    values = weapon_stats.load()["weapons"][attacker_weapons(1)[0]]["values"]
    points = {s: values[f"recoil/recoil{s}fracbyweight/0"] for s in ("stand", stance)}
    assert points["stand"] != points[stance]
    assert parity_world.kick_share(level, stance) == pytest.approx(points[stance] / points["stand"], abs=1e-3)


def test_the_recoil_scale_is_capped_by_the_max_curve_and_starts_from_the_base_curve() -> None:
    assert float(lr.recoil_scale(_factors(base=2.0, cap=2.5), False, 180.0)) == pytest.approx(2.5)
    assert float(lr.recoil_scale(_factors(base=2.0, cap=2.5), True, 0.0)) == pytest.approx(1.5)


def test_the_scale_multiplies_the_vertical_and_lateral_kick() -> None:
    table = _table(lateral=[1.0, 1.0])._replace(by_weight=_factors())
    st, kick = lr.after_shots(table, _state(), jnp.int32(1), KEY, 0.1, crouched=False, speed=180.0)
    # Vertical 2 x 1.5 = 3, of which 0.5 is the aim punch; the view gets the other half of 3 up and 1.5 sideways.
    played = float(lr.turn_after(0.1))
    assert float(st.pitch) == pytest.approx(1.5)
    assert np.asarray(kick).tolist() == pytest.approx([-0.75 * played, 1.5 * played])


def test_a_round_of_the_m4a1_kicks_by_the_curves_of_the_theater() -> None:
    # The theater at a weight of 350: base 0.99, crouched 0.75, moving 1.5 in full from 180 units per second on.
    factors = lr.table_of("weapon_m4a1", weight=350.0).by_weight
    assert factors is not None
    assert float(lr.recoil_scale(factors, False, 0.0)) == pytest.approx(0.99)
    assert float(lr.recoil_scale(factors, True, 0.0)) == pytest.approx(0.7425)
    assert float(lr.recoil_scale(factors, False, 90.0)) == pytest.approx(1.2375)
    assert float(lr.recoil_scale(factors, False, 250.0)) == pytest.approx(1.485)


def test_without_the_curves_the_stance_and_speed_change_nothing() -> None:
    table = _table(lateral=[1.0, 1.0])
    plain = lr.after_shots(table, _state(), jnp.int32(3), KEY, 0.1)
    moving = lr.after_shots(table, _state(), jnp.int32(3), KEY, 0.1, crouched=True, speed=250.0)
    assert np.asarray(plain[1]).tobytes() == np.asarray(moving[1]).tobytes()
    assert np.asarray(plain[0].pitch).tobytes() == np.asarray(moving[0].pitch).tobytes()


def test_a_curve_is_linear_between_points_flat_past_the_ends_and_one_when_unset() -> None:
    values = {"recoil/c/60": {"value": 1.6}, "recoil/c/640": {"value": 1.4}}
    assert lr.curve_at(values, "recoil/c", 350.0) == pytest.approx(1.5)
    assert lr.curve_at(values, "recoil/c", 0.0) == pytest.approx(1.6)
    assert lr.curve_at(values, "recoil/c", 900.0) == pytest.approx(1.4)
    assert lr.curve_at(values, "recoil/other", 350.0) == 1.0


def test_the_table_reads_the_stock_recoil_curves_at_the_carried_weight() -> None:
    factors = lr.table_of("weapon_m4a1", weight=350.0).by_weight
    assert factors is not None
    # Stock m4a1: move 1.6 at 60 and 1.4 at 640, base 1.01 and 0.97, crouch 0.75, stand 1, max 2.
    assert float(factors.move) == pytest.approx(1.5)
    assert float(factors.base) == pytest.approx(0.99)
    assert float(factors.crouch) == pytest.approx(0.75)
    assert float(factors.stand) == pytest.approx(1.0)
    assert float(factors.cap) == pytest.approx(2.0)


def _burst_hits(table: lr.RecoilTable, crouched: bool, speed: float, half_height: float, rounds: int = 10) -> int:
    """Rounds of a stock bot's bursts, held on the centre of a target `half_height` degrees tall either way, that hit
    it."""
    hits = 0
    for burst in range(20):
        st = lr.initial(1)._replace(pitch=F(0.0), shots=jnp.int32(0), since=F(1e6))
        key = jax.random.key(100 + burst)
        for j in range(rounds):
            k_off, k_shot = jax.random.split(jax.random.fold_in(key, j))
            off = np.asarray(lr.bullets_off(table, st, k_off, crouched, speed, follows_punch=True))
            hits += int(abs(off[1]) <= half_height and abs(off[0]) <= half_height)
            st, _ = lr.after_shots(table, st, jnp.int32(1), k_shot, 0.1, crouched=crouched, speed=speed)
    return hits


def test_a_still_crouched_stock_bot_hits_far_more_than_a_moving_one_with_the_curves() -> None:
    # A target 36 units across either way at 500 units, held on its centre for bursts of 10 rounds.
    half = float(np.degrees(np.arctan(36.0 / 500.0)))
    table = lr.table_of("weapon_m4a1", weight=387.0)
    still = _burst_hits(table, crouched=True, speed=0.0, half_height=half)
    moving = _burst_hits(table, crouched=False, speed=200.0, half_height=half)
    assert still > 1.5 * moving  # 110 and 54 of 200 rounds
    plain = table._replace(by_weight=None)
    assert _burst_hits(plain, True, 0.0, half) == _burst_hits(plain, False, 200.0, half)


def test_level0_plays_the_curves_at_the_kit_weight() -> None:
    state, _ = reset(jax.random.key(3), CONFIG)
    # The m4a1 is the demolitions class's primary, a kit that the checkpoint theater gives no weight: move is the
    # curve's first point.
    assert float(state.recoil_table.by_weight.move) == pytest.approx(1.6)
    # A drawn weapon has its own curves, at the weight of its class's kit or, with no class, of the default kit.
    drawn = level0weapons.catalogue().recoil.by_weight
    assert drawn is not None
    assert drawn.prone.shape == drawn.base.shape == (len(level0weapons.catalogue_weapons()),)
    assert np.asarray(drawn.prone).max() < 1.0


@pytest.mark.parametrize(
    ("lean", "expected"),
    [
        (0.0, 0.5),  # upright: the base curve alone
        (0.01, 0.5),  # a lean of 1% still counts as upright
        (-1.0, 0.25),  # full left: base x (1 + (base - 1) x 1)
        (1.0, 0.25),  # full right, the same
        (0.505, 0.375),  # half of the lean past the dead part: base x (1 + (base - 1) x 0.5)
    ],
)
def test_the_lean_scales_the_recoil_by_the_base_curve(lean: float, expected: float) -> None:
    factors = _factors(base=0.5, move=1.0, stand=1.0)
    assert float(lr.recoil_scale(factors, False, 0.0, lean)) == pytest.approx(expected, abs=1e-3)


def _env_pitches(config: Level0Config, table: lr.RecoilTable, crouch: bool = False, lean: int = 0) -> Any:
    """The aim punch of each episode after each step of the scripted shooter, which crouches or leans as asked."""
    state, obs = reset(jax.random.key(3), config)
    state = state._replace(recoil_table=table)
    pitches = []
    for k in range(40):
        action = scripted_policy(obs, jax.random.key(k))
        action = action._replace(crouch=jnp.full(action.crouch.shape, crouch))
        if config.lean:
            action = action._replace(lean=jnp.full(action.fire.shape, lean, jnp.int32))
        result = step(state, action)
        state, obs = result.state, result.observation
        pitches.append(np.asarray(state.recoil.pitch))
    return np.stack(pitches)


def _weighted(**factors: float) -> lr.RecoilTable:
    return lr.table_of("weapon_m4a1")._replace(spread=F(0.0), by_weight=_factors(**factors))


def test_the_env_gives_the_recoil_the_shooters_stance() -> None:
    config = replace(CONFIG, crouch=True)
    same, softer = _weighted(crouch=1.0, move=1.0), _weighted(crouch=0.5, move=1.0)
    assert _env_pitches(config, same).tobytes() == _env_pitches(config, softer).tobytes()
    crouched = _env_pitches(config, same, crouch=True), _env_pitches(config, softer, crouch=True)
    assert np.abs(crouched[0]).max() > 0
    assert crouched[0].tobytes() != crouched[1].tobytes()


def test_the_env_gives_the_recoil_the_shooters_speed_this_step() -> None:
    still, moving = _weighted(move=1.0), _weighted(move=0.0)
    first_still, first_moving = _env_pitches(CONFIG, still), _env_pitches(CONFIG, moving)
    assert np.abs(first_still).max() > 0
    assert first_still.tobytes() != first_moving.tobytes()
    # The speed is this step's: a stale speed of 1000 units a second left in the state changes nothing.
    state, obs = reset(jax.random.key(3), CONFIG)
    state = state._replace(recoil_table=moving)
    fresh = step(state, scripted_policy(obs, jax.random.key(0))).state.recoil.pitch
    stale = step(
        state._replace(velocity=jnp.full_like(state.velocity, 1000.0)), scripted_policy(obs, jax.random.key(0))
    )
    assert np.abs(np.asarray(fresh)).max() > 0
    assert np.asarray(fresh).tobytes() == np.asarray(stale.state.recoil.pitch).tobytes()


def test_the_env_gives_the_recoil_the_shooters_lean() -> None:
    config = replace(CONFIG, lean=True)
    # Base 0.5 and stand 2 give the same scale as 1 and 1 while upright; only a lean tells them apart.
    plain, based = _weighted(move=1.0), _weighted(base=0.5, stand=2.0, move=1.0)
    assert _env_pitches(config, plain).tobytes() == _env_pitches(config, based).tobytes()
    leaning = _env_pitches(config, plain, lean=1), _env_pitches(config, based, lean=1)
    assert np.abs(leaning[0]).max() > 0
    assert leaning[0].tobytes() != leaning[1].tobytes()


def test_every_gun_has_the_recoil_of_the_theater() -> None:
    """Also a gun of no stock class kit, which the class kits of the simulator hold."""
    stats = weapon_stats.load()["weapons"]
    kits: Any = kit_values.load()["weapons"]
    missing = []
    for weapon in sorted(set(GUNS) - set(kits)):
        values = stats[weapon]["values"]
        table = lr.table_of(weapon)
        read = [float(x) for x in np.ravel(table.vertical)]
        if read != pytest.approx(np.ravel(values.get("recoil/recoil_vertical_range", read)).tolist()):
            missing.append(weapon)
    assert not missing
    assert float(np.max(lr.table_of("weapon_sterling").vertical)) > 0.0
