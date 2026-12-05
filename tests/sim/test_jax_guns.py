"""Fire cycles, magazines and reloads on the JAX engagement model, with guns built in code."""

from __future__ import annotations

from typing import Any

import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim.core import TICK, AgentSpec
from mapgen.sim.guns import GUNS, Choice, Gun
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

RIFLE = Gun(cycle=0.08, magazine=30, spares=3, chamber=True, tactical=2.0, empty=3.0)
BOLT = Gun(
    cycle=1.5,
    magazine=5,
    spares=10,
    round_by_round=True,
    first_round=1.0,
    per_round=0.8,
    chamber_time=0.4,
    interrupt=0.5,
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
)


def _duel(guns: list[Gun], *, seconds: float = 20.0, rounds: int = 1, lethal: bool = False) -> JaxBatch:
    """Two agents in sight of each other at the ends of a short corridor; with `lethal` off nobody dies."""
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    engagement = JaxEngagement(
        ["rifle", "rifle"], reactions=[0.1, 0.1], rate_scales=[1.0 if lethal else 0.0] * 2, guns=guns
    )
    return JaxBatch(
        corridor_map(), agents, seed=3, rounds=rounds, time_limit=seconds, hooks=(engagement,), ends_on_arrival=False
    )


def _steps(batch: JaxBatch, ticks: int) -> list[dict[str, np.ndarray[Any, Any]]]:
    """The gun state of round 0 after each of `ticks` ticks."""
    seen = []
    for _ in range(ticks):
        batch.step()
        own = batch.hook_state[0]
        seen.append({k.removeprefix("gun_"): np.asarray(v)[0] for k, v in own.items() if k.startswith("gun_")})
    return seen


def _shot_times(states: list[dict[str, np.ndarray[Any, Any]]], agent: int) -> list[float]:
    return [float(s["shot_at"][agent]) for s in states if s["shots"][agent] > 0]


def test_a_bolt_action_rifle_never_fires_two_shots_closer_than_its_cycle() -> None:
    states = _steps(_duel([BOLT, BOLT]), 200)
    times = _shot_times(states, 0)
    assert len(times) >= 5
    assert all(s["shots"][0] <= 1 for s in states)
    assert min(np.diff(times)) >= BOLT.cycle - 1e-4  # type: ignore[operator]


def test_in_a_short_range_duel_the_shotgun_shots_are_spaced_by_its_cycle() -> None:
    states = _steps(_duel([PUMP, RIFLE]), 80)
    pump = _shot_times(states, 0)
    gaps = np.diff(pump[:8])  # one full tube, before the first reload
    assert len(gaps) == 7
    assert np.all(gaps >= PUMP.cycle - 1e-4)  # type: ignore[operator]
    assert np.all(gaps < PUMP.cycle + TICK)  # type: ignore[operator]
    rifle_rounds = sum(int(s["shots"][1]) for s in states[:10])
    assert rifle_rounds > sum(int(s["shots"][0]) for s in states[:10])


def test_an_empty_gun_fires_nothing_while_it_reloads_and_takes_a_magazine_without_the_extra_round() -> None:
    states = _steps(_duel([RIFLE, RIFLE]), 80)
    empty_at = next(i for i, s in enumerate(states) if s["clip"][0] == 0)
    assert states[empty_at]["kind"][0] == 2  # an empty reload
    back = next(i for i in range(empty_at, len(states)) if states[i]["clip"][0] > 0)
    # No round during the empty reload time, which starts at the end of the tick that emptied the gun.
    assert all(states[i]["shots"][0] == 0 for i in range(empty_at + 1, back))
    assert (back - empty_at) * TICK >= RIFLE.empty - 1e-4  # type: ignore[operator]
    first = next(i for i in range(back, len(states)) if states[i]["shots"][0] > 0)
    assert states[first]["shot_at"][0] >= (empty_at + 1) * TICK + RIFLE.empty - 1e-4  # type: ignore[operator]
    # The refill came from the list: one full magazine left it, the emptied one went to its end.
    assert int(states[back]["clip"][0]) + int(states[back]["shots"][0]) == RIFLE.magazine
    assert sorted(states[back]["mags"][0].tolist()) == [0, 30, 30]


def _agent_out_of_sight_with(clip: int, gun: Gun) -> tuple[JaxBatch, JaxEngagement]:
    agents = [AgentSpec(ATTACK, ((1,),))]
    engagement = JaxEngagement(["rifle"], guns=[gun])
    batch = JaxBatch(
        corridor_map(), agents, seed=3, rounds=1, time_limit=30.0, hooks=(engagement,), ends_on_arrival=False
    )
    batch.hook_state[0]["gun_clip"][:] = clip
    # The agent has counted its shots, so it believes the true count.
    batch.hook_state[0]["gun_estimate"][:] = clip
    return batch, engagement


def test_a_tactical_reload_on_a_closed_bolt_gun_keeps_the_old_magazine_and_the_chambered_round() -> None:
    batch, _ = _agent_out_of_sight_with(12, RIFLE)
    states = _steps(batch, 40)
    assert states[0]["kind"][0] == 1  # tactical
    done = next(i for i, s in enumerate(states) if s["kind"][0] == 0)
    assert done * TICK >= RIFLE.tactical - 1e-4  # type: ignore[operator]
    assert states[done]["clip"][0] == 31
    assert sorted(states[done]["mags"][0].tolist()) == [11, 30, 30]
    assert states[done]["mags"][0][-1] == 11  # the old magazine goes to the end of the list


def test_an_agent_that_believes_its_gun_is_full_starts_no_tactical_reload_even_when_it_is_low() -> None:
    batch, _ = _agent_out_of_sight_with(12, RIFLE)
    batch.hook_state[0]["gun_estimate"][:] = RIFLE.magazine
    states = _steps(batch, 40)
    assert all(s["kind"][0] == 0 for s in states)
    assert all(s["clip"][0] == 12 for s in states)


def test_an_agent_that_believes_its_gun_is_low_starts_a_tactical_reload_even_when_it_is_full() -> None:
    batch, _ = _agent_out_of_sight_with(30, RIFLE)
    batch.hook_state[0]["gun_estimate"][:] = 12
    states = _steps(batch, 3)
    assert states[0]["kind"][0] == 1


def test_a_tactical_reload_on_an_open_bolt_gun_gives_no_extra_round() -> None:
    open_bolt = Gun(cycle=0.08, magazine=30, spares=3, chamber=False, tactical=2.0, empty=3.0)
    batch, _ = _agent_out_of_sight_with(12, open_bolt)
    states = _steps(batch, 40)
    done = next(i for i, s in enumerate(states) if s["kind"][0] == 0)
    assert states[done]["clip"][0] == 30
    assert sorted(states[done]["mags"][0].tolist()) == [12, 30, 30]


def test_the_next_reload_takes_the_magazine_the_choice_rule_picks() -> None:
    rules: tuple[tuple[Choice, int], ...] = (("fullest", 30), ("next", 5))
    for choice, expected in rules:
        gun = Gun(cycle=0.08, magazine=30, spares=3, chamber=False, tactical=2.0, empty=3.0, choice=choice)
        batch, _ = _agent_out_of_sight_with(2, gun)
        batch.hook_state[0]["gun_mags"][0, 0] = [5, 30, 10]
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
    interrupted = next(i for i in loading if states[i + 1]["kind"][0] == 0 and states[i + 1]["clip"][0] < 5)
    assert states[interrupted + 1]["shots"][0] == 0  # the interrupt costs its time before the shot
    later = next(i for i in range(interrupted + 1, len(states)) if states[i]["shots"][0] > 0)
    assert later > interrupted


def test_rounds_with_guns_give_the_same_bytes_for_the_same_seed() -> None:
    def play() -> bytes:
        batch = _duel([PUMP, RIFLE], seconds=30.0, rounds=4, lethal=True)
        batch.run()
        guns = {k: np.asarray(v).tolist() for k, v in batch.hook_state[0].items()}
        return dumps({"rounds": batch.document()["rounds"], "guns": guns})

    assert play() == play()


def test_the_weapon_table_marks_what_is_not_measured_yet() -> None:
    assert GUNS["weapon_toz"].missing() == ("cycle", "first_round", "per_round", "chamber_time", "interrupt")
    assert GUNS["weapon_m4a1"].missing() == ()


def test_a_shooter_in_a_magazine_reload_fires_nothing_until_it_ends_even_with_rounds_in_the_gun() -> None:
    batch = _duel([RIFLE, RIFLE])
    own = batch.hook_state[0]
    own["gun_clip"][0, 0], own["gun_kind"][0, 0], own["gun_reload"][0, 0] = 12, 1, RIFLE.tactical
    states = _steps(batch, 40)
    first = next(i for i, s in enumerate(states) if s["shots"][0] > 0)
    assert states[first]["shot_at"][0] >= RIFLE.tactical - 1e-4  # type: ignore[operator]
    assert states[first]["clip"][0] + states[first]["shots"][0] == 31
