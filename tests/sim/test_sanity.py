"""The sanity flags: synthetic rounds that trigger each one, a normal round that triggers none, and the summary."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.constants import TICK
from mapgen.sim.sanity import (
    FLAGS,
    MAX_LISTED_ROUNDS,
    MOTOR_SLACK,
    RoundFlags,
    SanitySettings,
    flags_block,
    sanity_init,
    sanity_tables,
    sanity_tick,
    zone_costs,
)

# Three areas of 1000 x 1000 units in a row; the objective of the only stage is area 2.
RECT = np.array([[0, 0, 1000, 1000], [1000, 0, 2000, 1000], [2000, 0, 3000, 1000]], dtype=np.float32)
SETTINGS = SanitySettings()
ATTACKERS = np.array([True, True, False, False])


def _tables(near_only_zone: bool = False) -> Any:
    zone = np.array([[False, True, False]])
    neighbours = [[1], [0, 2], [1]]
    if near_only_zone:
        neighbours = [[], [], []]
    return sanity_tables(
        attackers=ATTACKERS,
        zone=zone,
        neighbours=neighbours,
        has_objective=np.array([True]),
        rects=RECT,
        settings=SETTINGS,
    )


def _inputs(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "live": jnp.asarray(True),
        "alive": jnp.ones(4, bool),
        "position": jnp.asarray([[100, 100, 0], [200, 100, 0], [2800, 100, 0], [2900, 100, 0]], jnp.float32),
        "area": jnp.asarray([0, 0, 2, 2], jnp.int32),
        "seeing": jnp.zeros(4, bool),
        "holding": jnp.zeros(4, bool),
        "stage": 0,
        "progress": jnp.asarray(0.0, jnp.float32),
        "stages_done": 0,
    }
    return {**base, **changes}


def _play(seconds: float, make: Any, near_only_zone: bool = False) -> dict[str, bool]:
    """Run the rule for `seconds` of game time; `make(tick)` gives the inputs of a tick."""
    tables = _tables(near_only_zone)
    step = jax.jit(lambda own, tick, inputs: sanity_tick(tables, own, tick=tick, **inputs))
    own = {k: jnp.asarray(v) for k, v in sanity_init(4).items()}
    for tick in range(1, round(seconds / TICK) + 1):
        own = step(own, tick, make(tick))
    return dict(zip(FLAGS, np.asarray(own["flags"]).tolist(), strict=True))


def _moving(tick: int) -> dict[str, Any]:
    """Everyone walks 20 units a tick (far more than the idle radius over the idle time), kills happen
    often enough that the round never stalls, and progress rises."""
    shift = 20.0 * (tick % 40)
    position = np.array([[100, 100, 0], [200, 100, 0], [2050, 100, 0], [2100, 100, 0]], np.float32)
    position[:, 0] += shift
    return _inputs(position=jnp.asarray(position), progress=jnp.asarray(tick * 1e-4, jnp.float32))


def test_a_normal_round_has_no_flag() -> None:
    assert not any(_play(120, _moving).values())


def test_a_round_with_no_progress_or_kill_for_over_sixty_seconds_stalls() -> None:
    def make(tick: int) -> dict[str, Any]:
        return {**_moving(tick), "progress": jnp.asarray(0.0, jnp.float32)}

    assert _play(60, make)["stall"] is False
    assert _play(61, make)["stall"] is True


def test_a_stall_needs_both_teams_alive() -> None:
    def make(tick: int) -> dict[str, Any]:
        return {**_moving(tick), "progress": jnp.asarray(0.0, jnp.float32), "alive": jnp.asarray([1, 1, 0, 0], bool)}

    assert _play(120, make)["stall"] is False


def test_an_agent_that_stays_put_and_sees_nobody_is_idle_after_thirty_seconds() -> None:
    def make(tick: int) -> dict[str, Any]:
        return {**_moving(tick), "position": _inputs()["position"]}

    assert _play(30, make)["idle"] is False
    assert _play(32, make)["idle"] is True


def test_idle_time_after_a_team_is_dead_is_not_counted() -> None:
    def make(tick: int) -> dict[str, Any]:
        return {**_moving(tick), "position": _inputs()["position"], "alive": jnp.asarray([0, 0, 1, 1], bool)}

    assert _play(60, make)["idle"] is False


def test_an_agent_that_sees_an_enemy_or_holds_is_not_idle() -> None:
    def seeing(tick: int) -> dict[str, Any]:
        return {**_moving(tick), "position": _inputs()["position"], "seeing": jnp.ones(4, bool)}

    def holding(tick: int) -> dict[str, Any]:
        return {**_moving(tick), "position": _inputs()["position"], "holding": jnp.ones(4, bool)}

    assert _play(60, seeing)["idle"] is False
    assert _play(60, holding)["idle"] is False


def test_attackers_beside_the_objective_with_no_progress_camp_after_twenty_seconds() -> None:
    def make(tick: int) -> dict[str, Any]:
        return {**_moving(tick), "area": jnp.asarray([1, 1, 2, 2], jnp.int32), "progress": jnp.asarray(0.0)}

    assert _play(20, make)["camping"] is False
    assert _play(22, make)["camping"] is True


def test_a_kill_next_to_the_objective_keeps_attackers_from_camping() -> None:
    def fighting(victim_area: int) -> Any:
        def make(tick: int) -> dict[str, Any]:
            return {
                **_moving(tick),
                "progress": jnp.asarray(0.0),
                "alive": jnp.asarray([True, True, tick % 100 != 0, True]),
                "area": jnp.asarray([1, 1, victim_area, 2], jnp.int32),
            }

        return make

    # Without neighbours only area 1 (the zone) counts as near; area 2 lies outside it.
    assert _play(60, fighting(1), near_only_zone=True)["camping"] is False
    assert _play(60, fighting(2), near_only_zone=True)["camping"] is True


def test_attackers_that_capture_do_not_camp() -> None:
    def make(tick: int) -> dict[str, Any]:
        return {**_moving(tick), "area": jnp.asarray([1, 1, 2, 2], jnp.int32)}

    assert _play(60, make)["camping"] is False


def test_each_impossible_state_is_flagged() -> None:
    bad_positions = {
        "nan": [[np.nan, 100, 0], [200, 100, 0], [2800, 100, 0], [2900, 100, 0]],
        "outside the map": [[100, 100, 0], [-500, 100, 0], [2800, 100, 0], [2900, 100, 0]],
        "outside its area": [[100, 100, 0], [200, 100, 0], [1500, 100, 0], [2900, 100, 0]],
    }
    for position in bad_positions.values():
        found = _play(1, lambda tick, p=position: {**_moving(tick), "position": jnp.asarray(p, jnp.float32)})
        assert found["impossible"] is True
    off_graph = _play(1, lambda tick: {**_moving(tick), "area": jnp.asarray([0, 7, 2, 2], jnp.int32)})
    assert off_graph["impossible"] is True


@pytest.mark.parametrize(("off", "impossible"), [(64.0, False), (65.0, True)])
@pytest.mark.parametrize("side", ["the map", "its area"])
def test_a_bot_the_motor_moves_is_impossible_only_past_the_edge_of_the_hull_field(
    off: float, impossible: bool, side: str
) -> None:
    tables = _tables()._replace(slack=MOTOR_SLACK)
    place = [-off, 100, 0] if side == "the map" else [1000 + off, 100, 0]
    position = jnp.asarray([place, [200, 100, 0], [2800, 100, 0], [2900, 100, 0]], jnp.float32)
    own = {k: jnp.asarray(v) for k, v in sanity_init(4).items()}
    flags = sanity_tick(tables, own, tick=1, **_inputs(position=position))["flags"]
    assert bool(flags[FLAGS.index("impossible")]) is impossible


def test_a_stage_that_advances_twice_in_a_tick_is_impossible() -> None:
    def make(tick: int) -> dict[str, Any]:
        return {**_moving(tick), "stage": 0 if tick == 1 else 2}

    assert _play(0.1, make)["impossible"] is False
    assert _play(0.2, make)["impossible"] is True


def test_a_single_stage_advance_is_not_impossible() -> None:
    def make(tick: int) -> dict[str, Any]:
        return {**_moving(tick), "stage": min(tick // 10, 1), "stages_done": min(tick // 10, 1)}

    assert _play(2, make)["impossible"] is False


def _found(flags: list[list[bool]]) -> RoundFlags:
    rounds = len(flags)
    return RoundFlags(np.array(flags, bool), np.full(rounds, 10, np.int64), np.full(rounds, 100, np.int64))


def test_a_run_with_over_two_percent_flagged_rounds_is_suspect_and_lists_them() -> None:
    rows = [[False] * 4 for _ in range(100)]
    for r in (7, 3, 40):
        rows[r][1] = True
    block = flags_block(_found(rows))
    assert block["suspect"] is True
    assert block["idle"] == {"rounds": 3, "share": 0.03, "round_ids": [3, 7, 40]}
    assert block["idle_share"] == 0.1


def test_exactly_two_percent_is_not_suspect_and_a_clean_run_is_not() -> None:
    rows = [[False] * 4 for _ in range(100)]
    rows[5][0] = rows[9][0] = True
    assert flags_block(_found(rows))["suspect"] is False
    assert flags_block(_found([[False] * 4] * 10))["suspect"] is False


def test_listed_round_ids_are_capped_and_sorted() -> None:
    block = flags_block(_found([[True, False, False, False]] * 100))
    assert block["stall"]["round_ids"] == list(range(MAX_LISTED_ROUNDS))
    assert block["stall"]["rounds"] == 100


def test_the_flags_are_the_same_bytes_on_two_runs() -> None:
    first = _play(40, _moving)
    assert first == _play(40, _moving)


def test_the_bench_reports_flags() -> None:
    from mapgen.sim.bench import measure  # noqa: PLC0415
    from mapgen.sim.workload import objective_scenario  # noqa: PLC0415
    from tests.sim.jax_support import corridor_map  # noqa: PLC0415

    scenario = objective_scenario(corridor_map(), 2, 2, time_limit=30.0)
    jax_record, _ = measure(scenario, "jax", seed=3, rounds=4, batch_size=2)
    assert set(jax_record["flags"]) >= {*FLAGS, "idle_share", "suspect"}
    assert jax_record["flags"]["stall"]["rounds"] == 0


# A corridor of 200 areas of 100 x 100 units; the first stage's objective is the last one. One attacker, one defender.
CHAIN = 200


def _corridor(stall_stages: int | None = None, stages: int = 1) -> Any:
    rects = np.array([[i * 100, 0, i * 100 + 100, 100] for i in range(CHAIN)], dtype=np.float32)
    zone = np.zeros((stages, CHAIN), dtype=bool)
    zone[:, CHAIN - 1] = True
    source = np.arange(CHAIN - 1)
    target = source + 1
    cost = zone_costs(
        zone, np.concatenate([source, target]), np.concatenate([target, source]), np.full(2 * (CHAIN - 1), 100.0)
    )
    neighbours = [[j for j in (i - 1, i + 1) if 0 <= j < CHAIN] for i in range(CHAIN)]
    return sanity_tables(
        attackers=np.array([True, False]),
        zone=zone,
        neighbours=neighbours,
        has_objective=np.ones(stages, bool),
        rects=rects,
        settings=SETTINGS,
        cost=cost,
        stall_stages=stall_stages,
    )


def _walk(seconds: float, area_at: Any, tables: Any, stage_at: Any = lambda tick: 0) -> bool:
    """Whether the stall flag is set after `seconds`, with the attacker in area `area_at(tick)`."""
    step = jax.jit(
        lambda own, tick, area, stage: sanity_tick(
            tables,
            own,
            tick=tick,
            live=jnp.asarray(True),
            alive=jnp.ones(2, bool),
            position=jnp.asarray([[area * 100.0 + 50, 50, 0], [50, 50, 0]], jnp.float32),
            area=jnp.asarray([area, 0], jnp.int32),
            seeing=jnp.zeros(2, bool),
            holding=jnp.ones(2, bool),
            stage=stage,
            progress=jnp.asarray(0.0, jnp.float32),
            stages_done=stage,
        )
    )
    own = {k: jnp.asarray(v) for k, v in sanity_init(2).items()}
    for tick in range(1, round(seconds / TICK) + 1):
        own = step(own, tick, jnp.asarray(area_at(tick), jnp.int32), jnp.asarray(stage_at(tick), jnp.int32))
    return bool(np.asarray(own["flags"])[FLAGS.index("stall")])


def test_a_lone_attacker_walking_a_long_route_does_not_stall() -> None:
    # One area every 0.5 s for 100 s, with no kill and no capture progress.
    assert _walk(100, lambda tick: min(tick // 5, CHAIN - 1), _corridor()) is False


def test_an_attacker_stuck_in_one_area_stalls_after_sixty_seconds() -> None:
    assert _walk(60, lambda tick: 3, _corridor()) is False
    assert _walk(62, lambda tick: 3, _corridor()) is True


def test_an_attacker_pacing_back_and_forth_stalls() -> None:
    # It walks ten areas in the first ten seconds, then paces between areas 9 and 10, never closer than its best.
    def area(tick: int) -> int:
        return min(tick // 10, 10) if tick <= 100 else 9 + (tick // 5) % 2

    assert _walk(75, area, _corridor()) is True


def test_the_stall_clock_stops_at_the_first_stage_the_calibration_leaves_out() -> None:
    tables = _corridor(stall_stages=1, stages=2)
    # Stage 1 starts at second 5; the attacker then stands still for 100 s.
    assert _walk(105, lambda tick: 3, tables, lambda tick: 1 if tick > 50 else 0) is False
    # Without the cut, the same round stalls.
    assert _walk(105, lambda tick: 3, _corridor(stages=2), lambda tick: 1 if tick > 50 else 0) is True


def test_a_stall_before_the_cut_still_flags() -> None:
    tables = _corridor(stall_stages=1, stages=2)
    assert _walk(70, lambda tick: 3, tables) is True
