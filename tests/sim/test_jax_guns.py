"""Fire cycles, magazines and reloads on the JAX engagement model, with guns built in code."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim import level0draw, level0weapons
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.guns import GUNS, Choice, Gun, with_rates
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxguns import FINISH, gun_state
from mapgen.sim.settings import AmmoNoise
from tests.sim.jax_support import ATTACK, DEFEND, ReloadOrders, corridor_map

RIFLE = Gun(cycle=0.08, magazine=30, spares=3, chamber=True, tactical=2.0, empty=3.0, rack=0.0)
BOLT = Gun(
    cycle=1.5,
    magazine=5,
    spares=10,
    round_by_round=True,
    first_round=1.0,
    per_round=0.8,
    chamber_time=0.4,
    interrupt=0.5,
    finish=0.3,
    rack=0.0,
)
PUMP = Gun(
    cycle=0.9,
    magazine=8,
    spares=24,
    round_by_round=True,
    first_round=1.1,
    per_round=0.7,
    chamber_time=0.0,
    interrupt=0.9,
    finish=0.3,
    rack=0.0,
)


# Both know their round count, so they order a reload when the gun is dry and not a few rounds early or late.
EXACT_COUNT = AmmoNoise(shot=0.0, under_fire=0.0, per_burst_round=0.0)


def _duel(guns: list[Gun], *, seconds: float = 20.0, rounds: int = 1, lethal: bool = False) -> JaxBatch:
    """Two agents in sight of each other at the ends of a short corridor; with `lethal` off nobody dies."""
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    engagement = JaxEngagement(
        ["rifle", "rifle"],
        reactions=[0.1, 0.1],
        rate_scales=[1.0 if lethal else 0.0] * 2,
        guns=guns,
        ammo_noise=EXACT_COUNT,
    )
    return JaxBatch(
        corridor_map(),
        agents,
        seed=3,
        rounds=rounds,
        time_limit=seconds,
        hooks=(ReloadOrders(), engagement),
        ends_on_arrival=False,
    )


def _steps(batch: JaxBatch, ticks: int) -> list[dict[str, np.ndarray[Any, Any]]]:
    """The gun state of round 0 after each of `ticks` ticks."""
    seen = []
    for _ in range(ticks):
        batch.step()
        own = batch.hook_state[-1]
        seen.append({k.removeprefix("gun_"): np.asarray(v)[0] for k, v in own.items() if k.startswith("gun_")})
    return seen


def _shot_times(states: list[dict[str, np.ndarray[Any, Any]]], agent: int) -> list[float]:
    return [float(s["shot_at"][agent]) for s in states if s["shots"][agent] > 0]


def test_a_bolt_action_rifle_never_fires_two_shots_closer_than_its_cycle() -> None:
    states = _steps(_duel([BOLT, BOLT]), 200)
    times = _shot_times(states, 0)
    assert len(times) >= 5
    assert all(s["shots"][0] <= 1 for s in states)
    assert min(np.diff(times)) >= BOLT.cycle - 1e-4  # ty: ignore[unsupported-operator]


def test_in_a_short_range_duel_the_shotgun_shots_are_spaced_by_its_cycle() -> None:
    states = _steps(_duel([PUMP, RIFLE]), 80)
    pump = _shot_times(states, 0)
    gaps = np.diff(pump[:8])  # one full tube, before the first reload
    assert len(gaps) == 7
    assert np.all(gaps >= PUMP.cycle - 1e-4)  # ty: ignore[unsupported-operator]
    assert np.all(gaps < PUMP.cycle + TICK)  # ty: ignore[unsupported-operator]
    rifle_rounds = sum(int(s["shots"][1]) for s in states[:10])
    assert rifle_rounds > sum(int(s["shots"][0]) for s in states[:10])


def test_in_the_kill_rate_model_only_a_gun_with_pellets_hits_an_enemy_beside_its_target() -> None:
    # Two defenders stand on one spot, so whatever is on the line to one of them is on the line to the other.
    def both_in_one_tick(pellets: int) -> int:
        agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),)), AgentSpec(DEFEND, ((10,),))]
        engagement = JaxEngagement(
            ["rifle"] * 3,
            reactions=[0.1] * 3,
            rate_scales=[1.0, 0.0, 0.0],
            guns=[replace(PUMP, pellets=pellets), RIFLE, RIFLE],
            ammo_noise=EXACT_COUNT,
        )
        batch = JaxBatch(
            corridor_map(),
            agents,
            seed=3,
            rounds=32,
            time_limit=20.0,
            hooks=(ReloadOrders(), engagement),
            ends_on_arrival=False,
        )
        count = 0
        for _ in range(60):
            before = np.asarray(batch.state["alive"])[:, 1:].copy()
            batch.step()
            count += int((before & ~np.asarray(batch.state["alive"])[:, 1:]).all(axis=1).sum())
        return count

    assert both_in_one_tick(9) > 0
    assert both_in_one_tick(1) == 0


def test_an_empty_gun_fires_nothing_while_it_reloads_and_takes_a_magazine_without_the_extra_round() -> None:
    states = _steps(_duel([RIFLE, RIFLE]), 80)
    empty_at = next(i for i, s in enumerate(states) if s["clip"][0] == 0)
    # The bot sees its gun dry after that tick and orders an empty reload in the next one, as at level 0.
    assert states[empty_at]["kind"][0] == 0
    assert states[empty_at + 1]["kind"][0] == 2
    back = next(i for i in range(empty_at, len(states)) if states[i]["clip"][0] > 0)
    # No round during the empty reload time, which starts at the end of the tick that emptied the gun.
    assert all(states[i]["shots"][0] == 0 for i in range(empty_at + 1, back))
    assert (back - empty_at) * TICK >= RIFLE.empty - 1e-4  # ty: ignore[unsupported-operator]
    first = next(i for i in range(back, len(states)) if states[i]["shots"][0] > 0)
    assert states[first]["shot_at"][0] >= (empty_at + 1) * TICK + RIFLE.empty - 1e-4  # ty: ignore[unsupported-operator]
    # The refill came from the list: one full magazine left it, the emptied one went to its end.
    assert int(states[back]["clip"][0]) + int(states[back]["shots"][0]) == RIFLE.magazine
    assert sorted(states[back]["mags"][0].tolist()) == [0, 30, 30]


def _agent_out_of_sight_with(clip: int, gun: Gun) -> tuple[JaxBatch, JaxEngagement]:
    agents = [AgentSpec(ATTACK, ((1,),))]
    engagement = JaxEngagement(["rifle"], guns=[gun])
    batch = JaxBatch(
        corridor_map(),
        agents,
        seed=3,
        rounds=1,
        time_limit=30.0,
        hooks=(ReloadOrders(), engagement),
        ends_on_arrival=False,
    )
    batch.hook_state[-1]["gun_clip"][:] = clip
    # The agent has counted its shots, so it believes the true count.
    batch.hook_state[-1]["gun_estimate"][:] = clip
    return batch, engagement


def _ordered(batch: JaxBatch, ticks: int) -> list[dict[str, np.ndarray[Any, Any]]]:
    """`_steps` from the tick of the first reload order on: the bot reads after one tick what its gun holds."""
    return _steps(batch, ticks + 1)[1:]


def test_a_tactical_reload_on_a_closed_bolt_gun_keeps_the_old_magazine_and_the_chambered_round() -> None:
    batch, _ = _agent_out_of_sight_with(12, RIFLE)
    states = _ordered(batch, 40)
    assert states[0]["kind"][0] == 1  # tactical
    done = next(i for i, s in enumerate(states) if s["kind"][0] == 0)
    assert done * TICK >= RIFLE.tactical - 1e-4  # ty: ignore[unsupported-operator]
    assert states[done]["clip"][0] == 31
    assert sorted(states[done]["mags"][0].tolist()) == [11, 30, 30]
    assert states[done]["mags"][0][-1] == 11  # the old magazine goes to the end of the list


def test_an_agent_that_believes_its_gun_is_full_starts_no_tactical_reload_even_when_it_is_low() -> None:
    batch, _ = _agent_out_of_sight_with(12, RIFLE)
    batch.hook_state[-1]["gun_estimate"][:] = RIFLE.magazine
    states = _ordered(batch, 40)
    assert all(s["kind"][0] == 0 for s in states)
    assert all(s["clip"][0] == 12 for s in states)


def test_an_agent_that_believes_its_gun_is_low_starts_a_tactical_reload_even_when_it_is_full() -> None:
    batch, _ = _agent_out_of_sight_with(30, RIFLE)
    batch.hook_state[-1]["gun_estimate"][:] = 12
    states = _ordered(batch, 3)
    assert states[0]["kind"][0] == 1


def test_a_tactical_reload_on_an_open_bolt_gun_gives_no_extra_round() -> None:
    open_bolt = Gun(cycle=0.08, magazine=30, spares=3, chamber=False, tactical=2.0, empty=3.0, rack=0.0)
    batch, _ = _agent_out_of_sight_with(12, open_bolt)
    states = _ordered(batch, 40)
    done = next(i for i, s in enumerate(states) if s["kind"][0] == 0)
    assert states[done]["clip"][0] == 30
    assert sorted(states[done]["mags"][0].tolist()) == [12, 30, 30]


def test_the_next_reload_takes_the_magazine_the_choice_rule_picks() -> None:
    rules: tuple[tuple[Choice, int], ...] = (("fullest", 30), ("next", 5))
    for choice, expected in rules:
        gun = Gun(cycle=0.08, magazine=30, spares=3, chamber=False, tactical=2.0, empty=3.0, choice=choice, rack=0.0)
        batch, _ = _agent_out_of_sight_with(2, gun)
        batch.hook_state[-1]["gun_mags"][0, 0] = [5, 30, 10]
        states = _steps(batch, 40)
        assert next(int(s["clip"][0]) for s in states if s["clip"][0] != 2) == expected


def test_a_round_by_round_reload_can_be_interrupted_to_fire() -> None:
    batch = _duel([BOLT, BOLT], seconds=60.0)
    states = _steps(batch, 400)
    loading = [i for i, s in enumerate(states) if s["kind"][0] == 3]
    assert loading
    # With an enemy in sight, the rifle fires as soon as one round is in, long before the magazine is full.
    clips_at_shots = [int(s["clip"][0]) + int(s["shots"][0]) for s in states if s["shots"][0] > 0]
    assert 1 in clips_at_shots[BOLT.magazine :]
    # The press ends the load: its end phase follows the round under way.
    interrupted = next(i for i in loading if states[i + 1]["kind"][0] == FINISH and states[i + 1]["clip"][0] < 5)
    assert states[interrupted + 1]["shots"][0] == 0  # the interrupt costs its time before the shot
    later = next(i for i in range(interrupted + 1, len(states)) if states[i]["shots"][0] > 0)
    assert later > interrupted


def test_rounds_with_guns_give_the_same_bytes_for_the_same_seed() -> None:
    def play() -> bytes:
        batch = _duel([PUMP, RIFLE], seconds=30.0, rounds=4, lethal=True)
        batch.run()
        guns = {k: np.asarray(v).tolist() for k, v in batch.hook_state[-1].items()}
        return dumps({"rounds": batch.document()["rounds"], "guns": guns})

    assert play() == play()


def test_the_weapon_table_marks_what_is_not_measured_yet() -> None:
    bare = Gun(cycle=None, magazine=None, spares=None, round_by_round=True)
    assert bare.missing() == (
        "cycle",
        "magazine",
        "spares",
        "first_round",
        "per_round",
        "chamber_time",
        "interrupt",
        "finish",
    )
    assert GUNS["weapon_toz"].missing() == ()
    assert GUNS["weapon_m4a1"].missing() == ()


def test_a_shooter_in_a_magazine_reload_fires_nothing_until_it_ends_even_with_rounds_in_the_gun() -> None:
    batch = _duel([RIFLE, RIFLE])
    own = batch.hook_state[-1]
    own["gun_clip"][0, 0], own["gun_kind"][0, 0], own["gun_reload"][0, 0] = 12, 1, RIFLE.tactical
    states = _steps(batch, 40)
    first = next(i for i, s in enumerate(states) if s["shots"][0] > 0)
    assert states[first]["shot_at"][0] >= RIFLE.tactical - 1e-4  # ty: ignore[unsupported-operator]
    assert states[first]["clip"][0] + states[first]["shots"][0] == 31


def _reload_once(gun: Gun, clip: int, mags: list[int]) -> dict[str, np.ndarray[Any, Any]]:
    """The gun state when an out-of-sight agent with `clip` rounds and `mags` has finished its reload."""
    batch, _ = _agent_out_of_sight_with(clip, gun)
    batch.hook_state[-1]["gun_mags"][0, :] = mags
    states = _ordered(batch, 60)
    return next(s for s in states if s["kind"][0] == 0)


def _fire_5_reload_fire_10_reload(gun: Gun) -> tuple[list[int], list[int]]:
    """The carried magazines after the first and the second reload of an engine-check pattern: 5 rounds
    fired from a full gun with a round racked, a reload, 10 rounds fired, a reload."""
    first = _reload_once(gun, 25, [30, 30, 30])
    second = _reload_once(gun, int(first["clip"][0]) - 10, first["mags"][0].tolist())
    return first["mags"][0].tolist(), second["mags"][0].tolist()


def test_reloads_keep_the_partial_magazines_with_their_rounds_and_refill_nothing() -> None:
    # Engine check, no upgrade and quick reload: 30_30_30 -> 30_30_24 -> 30_24_20.
    for gun in (RIFLE, with_rates(RIFLE, reload=1.5)):
        first, second = _fire_5_reload_fire_10_reload(gun)
        assert sorted(first) == [24, 30, 30]
        assert sorted(second) == [20, 24, 30]


def test_the_speed_reload_upgrade_drops_the_partial_magazine_and_reloads_faster() -> None:
    # Engine check: 30_30_30 -> 30_30 -> 30, reload 1.421 s against 2.843 s without it.
    first, second = _fire_5_reload_fire_10_reload(replace(with_rates(RIFLE, reload=2.0), drop_partial=True))
    assert sorted(m for m in first if m) == [30, 30]
    assert sorted(m for m in second if m) == [30]


def test_reload_upgrades_scale_the_magazine_reload_times_by_the_theater_speed() -> None:
    base = Gun(cycle=0.08, magazine=30, spares=3, chamber=True, tactical=2.843, empty=2.843, rack=0.0)
    quick = with_rates(base, reload=1.5)
    speed = replace(with_rates(base, reload=2.0), drop_partial=True)
    assert abs(quick.tactical - 1.890) < 0.01  # ty: ignore[unsupported-operator]
    assert abs(speed.tactical - 1.421) < 0.01  # ty: ignore[unsupported-operator]
    assert [base.drop_partial, quick.drop_partial, speed.drop_partial] == [False, False, True]


def test_a_player_who_reloads_often_ends_up_carrying_partial_magazines() -> None:
    batch, _ = _agent_out_of_sight_with(12, RIFLE)
    for _ in range(3):
        states = _steps(batch, 40)
        batch.hook_state[-1]["gun_clip"][:] = 12
        batch.hook_state[-1]["gun_estimate"][:] = 12
    mags = states[-1]["mags"][0]
    assert any(0 < m < RIFLE.magazine for m in mags.tolist())


def test_a_load_that_a_fire_press_cannot_stop_runs_to_a_full_magazine() -> None:
    states = _steps(_duel([replace(BOLT, no_interrupt=True), BOLT], seconds=60.0), 400)
    loading = [i for i, s in enumerate(states) if s["kind"][0] == 3]
    assert loading
    ends = [i for i in loading if states[i + 1]["kind"][0] == FINISH]
    assert ends
    assert all(states[i + 1]["clip"][0] == BOLT.magazine for i in ends)


def test_level_0_starts_with_every_entry_of_the_gun_state() -> None:
    """Level 0 writes its start itself but plays the shared gun rules, which read every entry."""
    ones = jnp.ones(len(level0draw.FACTOR_NAMES), jnp.float32)
    own = level0weapons.gun_start(level0weapons.episode_guns(0, ones))
    shared = gun_state([RIFLE], level0weapons.catalogue().guns, 1)
    # A level 0 agent has no other fighter to die by: `alive` is its own, the other levels take it from the round.
    assert {*own} - {"alive"} == {*shared}
    assert {k: own[k].dtype for k in shared} == {k: jnp.asarray(v).dtype for k, v in shared.items()}
