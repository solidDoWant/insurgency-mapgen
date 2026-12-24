"""The checkpoint rules on maps built in code."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.sim import server_settings, suicide
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.checkpoint import CheckpointRules, capture_speed, counterattack_odds
from mapgen.sim.constants import TICK
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.regions import RegionError, refuse_own_counterattack_chance
from mapgen.sim.settings import OWNER_SERVER, ROUND_SERVER, GameSettings, SettingsError, TrainingWaves, profile
from mapgen.sim.spawnplaces import counterattack_spawn
from tests.sim.support import BACKENDS, checkpoint_rules, new_batch, with_rays_like_nav

ATTACK, DEFEND = 2, 3
# What the server library does, read from its code (`tests/fixtures/engine_golden.json`).
_GOLDEN = json.loads((Path(__file__).parent.parent / "fixtures" / "engine_golden.json").read_text())
READS: dict[str, Any] = {r["name"]: r["expected"] for r in _GOLDEN["static_reads"]}
# What puppets measured in the running game in a checkpoint round: name -> value.
GOLDEN: dict[str, Any] = {
    v["name"].removeprefix("round_rules."): v["expected"]
    for v in _GOLDEN["values"]
    if v["name"].startswith("round_rules.")
}


def _area(i: int) -> SimArea:
    x0 = (i - 1) * 100.0
    corners = ((x0, 0.0, 0.0), (x0 + 100, 0.0, 0.0), (x0 + 100, 100.0, 0.0), (x0, 100.0, 0.0))
    return SimArea(i, (x0 + 50, 50.0, 0.0), 0, corners, None)


def _stage(index: int, kind: str, zone_area: int, attack_spawn: int, defend_spawn: int) -> SimStage:
    centre = (zone_area * 100.0 - 50, 50.0, 0.0)
    return SimStage(
        index,
        SimObjective(kind, centre, (zone_area,)),
        SimZone("a", ATTACK, ((attack_spawn * 100.0 - 50, 50.0, 0.0),), (attack_spawn,)),
        SimZone("d", DEFEND, ((defend_spawn * 100.0 - 50, 50.0, 0.0),), (defend_spawn,)),
    )


def _map(kinds: tuple[str, ...] = ("capture_zone", "capture_zone"), sees_all: bool = False) -> SimMap:
    areas = tuple(_area(i) for i in range(1, 9))
    edges = tuple(SimEdge(s, t, 100.0, 100.0 / 220, "walk") for s in range(1, 9) for t in (s - 1, s + 1) if 1 <= t <= 8)
    ids = [a.id for a in areas]
    sees = {i: [j for j in ids if j != i] for i in ids} if sees_all else {}
    spots = [(3, 1, 8), (5, 2, 7), (6, 1, 8)]
    stages = tuple(_stage(i, kind, *spots[i]) for i, kind in enumerate(kinds))
    return with_rays_like_nav(SimMap("code_map", ATTACK, areas, edges, visibility_matrix(ids, sees), stages))


def _agents(attackers: int = 1, defenders: int = 1, attack_at: int = 3, defend_at: int = 8) -> list[AgentSpec]:
    return [AgentSpec(ATTACK, ((attack_at,),)) for _ in range(attackers)] + [
        AgentSpec(DEFEND, ((defend_at,),)) for _ in range(defenders)
    ]


def _play(
    sim: SimMap,
    agents: list[AgentSpec],
    settings: GameSettings = ROUND_SERVER,
    hooks: tuple[Any, ...] = (),
    *,
    rounds: int = 1,
    limit: float | None = None,
    seed: int = 1,
    backend: str = "jax",
    waves: TrainingWaves | None = None,
) -> tuple[Any, Any]:
    rules = checkpoint_rules(backend, sim, settings, waves)
    batch = new_batch(
        backend,
        sim,
        agents,
        seed=seed,
        rounds=rounds,
        time_limit=limit or rules.time_limit,
        hooks=(*hooks, rules),
        ends_on_arrival=False,
    )
    batch.run()
    return batch, rules


def _kill_at(time: float, agent: int) -> Callable[..., None]:
    def hook(batch: Any, sight: object) -> None:
        if abs(batch.time - time) < TICK / 2:
            batch.alive[:, agent] = False

    return hook


def _wound_at(time: float, agent: int, health: float) -> Callable[..., None]:
    def hook(batch: Any, sight: object) -> None:
        if abs(batch.time - time) < TICK / 2:
            left = np.array(batch.state["health"])
            left[:, agent] = health
            batch.state["health"] = left

    return hook


def _outcome(batch: Any, rules: Any) -> dict[str, object]:
    result: dict[str, object] = rules.document(batch)["rounds"][0]
    return result


@pytest.mark.parametrize(
    ("attackers", "defenders", "speed"),
    [
        *[tuple(row) for row in READS["round.capture_speed"]],
        *[(9, 0, 2.25), (1, 1, 0.0), (0, 0, 0.0)],
    ],
)
def test_the_larger_team_moves_the_progress_of_a_zone(attackers: int, defenders: int, speed: float) -> None:
    assert float(capture_speed(attackers, defenders, True, (0.25, 5, 2.0))) == pytest.approx(speed)


@pytest.mark.parametrize(
    ("defenders", "attackers", "speed"),
    [(1, 0, 2.0), (6, 0, 4.5), (3, 1, 1.0), (5, 4, 0.0), (0, 1, -1.0), (0, 3, -1.5), (1, 3, -1.0)],
)
def test_in_a_counterattack_the_defenders_are_the_capturing_team(defenders: int, attackers: int, speed: float) -> None:
    assert float(capture_speed(defenders, attackers, False, (0.25, 5, 2.0))) == pytest.approx(speed)


@pytest.mark.parametrize(("attackers", "seconds"), [(1, 30.0), (6, 13.4)])
@pytest.mark.parametrize("backend", BACKENDS)
def test_more_attackers_take_an_empty_zone_faster(backend: str, attackers: int, seconds: float) -> None:
    batch, rules = _play(_map(("capture_zone",)), _agents(attackers), backend=backend)
    result = _outcome(batch, rules)
    assert result["outcome"] == "attackers_win"
    assert result["ended_at"] == pytest.approx(seconds, abs=TICK)


@pytest.mark.parametrize(("name", "attackers"), [("solo", 1), ("five", 5), ("six", 6)])
def test_a_capture_takes_as_long_as_the_game_measured(name: str, attackers: int) -> None:
    # The measurement logged the progress every 0.1 s, from the first log line after the entry.
    speed = float(capture_speed(attackers, 0, True, (0.25, 5, 2.0)))
    assert ROUND_SERVER.capture_time / speed == pytest.approx(GOLDEN[f"{name}.captured"], abs=0.2)


def test_a_full_zone_is_taken_when_the_last_defender_in_it_dies() -> None:
    # Three attackers against one defender: full after 30 s, but the defender still stands in it.
    batch, rules = _play(_map(("capture_zone",)), _agents(3, 1, defend_at=3), hooks=(_kill_at(40.0, 3),), limit=60.0)
    assert _outcome(batch, rules)["ended_at"] == pytest.approx(40.0, abs=TICK)
    batch, rules = _play(_map(("capture_zone",)), _agents(3, 1, defend_at=3), limit=29.5)
    assert 0.97 < float(batch.state["objective_progress"][0]) < 1.0


def test_five_attackers_against_four_defenders_make_no_progress() -> None:
    batch, rules = _play(_map(("capture_zone",)), _agents(5, 4, defend_at=3), limit=60.0)
    assert _outcome(batch, rules)["outcome"] == "time_limit"
    assert float(batch.state["objective_progress"][0]) == 0.0


def test_a_defender_alone_in_the_zone_pushes_the_progress_back() -> None:
    # 15 s of capture, 5 s of a defender alone (10 s of it are lost), then 25 s more.
    hooks = (_place_attacker(15.0, 2), _place_defender(15.0, 3), _place_defender(20.0, 8), _place_attacker(20.0, 3))
    batch, rules = _play(_map(("capture_zone",)), _agents(1, 1), hooks=hooks, limit=60.0)
    assert _outcome(batch, rules)["ended_at"] == pytest.approx(45.0, abs=3 * TICK)


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_capture_progress_holds_while_no_attacker_is_in_the_zone(backend: str) -> None:
    def leave_and_return(batch: Any, sight: object) -> None:
        # At 20 s the only attacker steps out of the zone for 5 s.
        if abs(batch.time - 20.0) < TICK / 2:
            batch.place(np.array([[True, False]]), np.array([[2, 0]]))
        if abs(batch.time - 25.0) < TICK / 2:
            batch.place(np.array([[True, False]]), np.array([[3, 0]]))

    batch, rules = _play(_map(("capture_zone",)), _agents(1), hooks=(leave_and_return,), backend=backend)
    # 20 s of progress are kept, so the remaining 10 s run after the return: 5 s + 30 s would mean it was lost.
    assert _outcome(batch, rules)["ended_at"] == pytest.approx(35.0, abs=2 * TICK)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_cache_stage_completes_when_the_cache_is_destroyed(backend: str) -> None:
    settings = replace(ROUND_SERVER, cache_destroy_time=8.0)
    batch, rules = _play(_map(("cache",)), _agents(1, 1, defend_at=3), settings, backend=backend)
    result = _outcome(batch, rules)
    assert result["outcome"] == "attackers_win"
    assert result["ended_at"] == pytest.approx(8.0, abs=TICK)


def test_a_cache_stage_does_not_complete_while_no_attacker_is_at_the_cache() -> None:
    batch, rules = _play(_map(("cache",)), _agents(1, 1, attack_at=1), limit=60.0)
    result = _outcome(batch, rules)
    assert result["stages_done"] == [None]
    assert result["outcome"] == "time_limit"


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_attacker_in_the_stand_in_area_of_a_cache_destroys_it(backend: str) -> None:
    sim = _map(("cache",))
    stood_in = replace(sim, stages=(replace(sim.stages[0], stand_in_area=1),))
    settings = replace(ROUND_SERVER, cache_destroy_time=8.0)
    batch, rules = _play(stood_in, _agents(1, 1, attack_at=1), settings, backend=backend)
    result = _outcome(batch, rules)
    assert result["outcome"] == "attackers_win"
    assert result["ended_at"] == pytest.approx(8.0, abs=TICK)


@pytest.mark.parametrize("backend", BACKENDS)
def test_stages_advance_and_waves_respawn_at_the_new_spawn(backend: str) -> None:
    # Two attackers take stage 0 at 24 s. Attacker 0 dies at 40 s, which calls a wave:
    # it must appear in stage 1's spawn (area 2), not stage 0's (area 1).
    waves = TrainingWaves(wave_dpr_attackers_finale=0.5)
    batch, rules = _play(_map(), _agents(2, 1), hooks=(_kill_at(40.0, 0),), limit=45.0, backend=backend, waves=waves)
    result = _outcome(batch, rules)
    assert result["stages_done"][0] == pytest.approx(24.0, abs=TICK)  # ty: ignore[not-subscriptable]
    assert result["stage"] == 1
    assert batch.alive[0, 0]
    assert batch.area_ids[0, 0] == 2


def test_the_first_wave_goes_to_the_first_stage_spawn() -> None:
    waves = TrainingWaves(wave_dpr_attackers=0.5)
    batch, rules = _play(_map(), _agents(2, 1, attack_at=2), hooks=(_kill_at(1.0, 0),), limit=2.0, waves=waves)
    assert batch.area_ids[0, 0] == 1
    assert batch.alive[0, 0]
    assert rules.document(batch)["rounds"][0]["waves"] == [{"time": pytest.approx(1.0), "team": "attackers"}]


@pytest.mark.parametrize("backend", BACKENDS)
def test_attacker_waves_stop_when_the_configured_count_is_used(backend: str) -> None:
    waves = TrainingWaves(wave_dpr_attackers=0.5, wave_count_attackers=1)
    hooks = (_kill_at(1.0, 0), _kill_at(2.0, 0))
    batch, rules = _play(_map(), _agents(2, 1, attack_at=2), hooks=hooks, limit=3.0, backend=backend, waves=waves)
    assert len(_outcome(batch, rules)["waves"]) == 1  # ty: ignore[invalid-argument-type]
    assert not batch.alive[0, 0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_defenders_win_when_the_last_attacker_dies_before_the_capture(backend: str) -> None:
    batch, rules = _play(_map(), _agents(1, 1, attack_at=2), hooks=(_kill_at(5.0, 0),), backend=backend)
    result = _outcome(batch, rules)
    assert result["outcome"] == "defenders_win"
    assert result["ended_at"] == pytest.approx(5.0, abs=TICK)


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_last_attacker_dying_with_a_wave_left_does_not_end_the_round(backend: str) -> None:
    waves = TrainingWaves(wave_count_attackers=1, wave_dpr_attackers=0.5)
    batch, rules = _play(
        _map(), _agents(1, 1, attack_at=2), hooks=(_kill_at(5.0, 0),), limit=10.0, backend=backend, waves=waves
    )
    assert _outcome(batch, rules)["outcome"] == "time_limit"
    assert batch.alive[0, 0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_dead_defenders_do_not_end_the_round(backend: str) -> None:
    batch, rules = _play(_map(), _agents(1, 1, attack_at=2), hooks=(_kill_at(5.0, 1),), limit=10.0, backend=backend)
    assert _outcome(batch, rules)["outcome"] == "time_limit"
    assert not batch.alive[0, 1]


def test_a_wave_waits_for_the_dead_ratio() -> None:
    waves = TrainingWaves(wave_dpr_attackers=0.6)
    batch, rules = _play(_map(), _agents(2, 1, attack_at=2), hooks=(_kill_at(1.0, 0),), limit=3.0, waves=waves)
    assert _outcome(batch, rules)["waves"] == []
    assert not batch.alive[0, 0]


def test_the_last_stage_uses_the_finale_ratio() -> None:
    waves = TrainingWaves(wave_dpr_attackers=0.9, wave_dpr_attackers_finale=0.4, wave_count_attackers=3)
    batch, rules = _play(
        _map(("capture_zone",)), _agents(2, 1, attack_at=2), hooks=(_kill_at(1.0, 0),), limit=3.0, waves=waves
    )
    assert len(_outcome(batch, rules)["waves"]) == 1  # ty: ignore[invalid-argument-type]


def test_defender_waves_are_limited_for_each_stage() -> None:
    waves = TrainingWaves(wave_dpr_defenders=0.5, wave_count_defenders_per_obj=1)
    hooks = (_kill_at(1.0, 1), _kill_at(2.0, 1))
    batch, rules = _play(_map(), _agents(1, 2, attack_at=1), hooks=hooks, limit=3.0, waves=waves)
    assert [w["team"] for w in _outcome(batch, rules)["waves"]] == ["defenders"]  # ty: ignore[not-iterable]


def test_the_defenders_get_the_waves_of_the_next_stage_when_a_stage_is_taken() -> None:
    # The zone falls at 30 s. The defender's death at 1 s uses the first stage's only wave, the one at 32 s the next's.
    waves = TrainingWaves(wave_dpr_defenders=0.5, wave_count_defenders_per_obj=1)
    hooks = (_kill_at(1.0, 1), _kill_at(32.0, 1))
    batch, rules = _play(_map(), _agents(1, 2), hooks=hooks, limit=33.0, waves=waves)
    called: Any = _outcome(batch, rules)["waves"]
    assert [w["team"] for w in called] == ["defenders", "defenders"]


def test_the_dead_stay_dead_while_no_point_is_taken() -> None:
    # Six attackers wait outside the zone and two die: a minute later nobody has brought them back.
    hooks = (_kill_at(1.0, 0), _kill_at(1.0, 1))
    batch, rules = _play(_map(), _agents(6, 6, attack_at=2), hooks=hooks, limit=61.0)
    assert batch.alive[0].tolist() == [False] * 2 + [True] * 10
    assert int(batch.state["respawns"].sum()) == GOLDEN["respawn.spawns_before_capture"]
    assert _outcome(batch, rules)["waves"] == []


def _taken_with_two_dead(settings: GameSettings, limit: float, kinds: tuple[str, ...] = ("capture_zone",) * 2) -> Any:
    """Two attackers and two defenders, one of each dead at 5 s (agents 1 and 3); agent 0 takes the first stage."""
    hooks = (_kill_at(5.0, 1), _kill_at(5.0, 3))
    batch, _ = _play(_map(kinds), _agents(2, 2), settings, hooks=hooks, limit=limit)
    return batch


@pytest.mark.parametrize(("kind", "taken"), [("capture_zone", 29.0), ("cache", 5.0)])
def test_a_capture_brings_back_the_dead_of_both_teams_at_the_next_spawns(kind: str, taken: float) -> None:
    # Two attackers capture until 5 s (6.25 s of progress), then one does: the zone falls at 28.8 s.
    kinds = (kind, "capture_zone")
    before = _taken_with_two_dead(ROUND_SERVER, taken - 0.5 if kind == "capture_zone" else taken, kinds)
    if kind == "capture_zone":
        assert before.alive[0].tolist() == [True, False, True, False]
    after = _taken_with_two_dead(ROUND_SERVER, taken + 0.5, kinds)
    assert after.alive[0].tolist() == [True] * 4
    # The next stage's spawns are areas 2 and 7. The living stand where they stood, in areas 3 and 8.
    assert after.area_ids[0].tolist() == [3, 2, 8, 7]
    assert after.state["respawns"][0].tolist() == [0, 1, 0, 1]
    assert int(after.state["respawns"].sum()) == GOLDEN["respawn.spawns_at_capture"]
    assert after.state["health"][0].tolist() == [100.0] * 4


def test_the_dead_wait_for_the_end_of_a_counterattack() -> None:
    settings = _counter(counterattack_delay=12.0, counterattack_duration=32.0)
    # Captured at 28.8 s; the counterattack ends 32 s later. Its wave brings back a defender, not the attacker.
    during = _taken_with_two_dead(settings, 60.0)
    assert during.alive[0].tolist() == [True, False, True, True]
    after = _taken_with_two_dead(settings, 61.5)
    assert after.alive[0].tolist() == [True] * 4
    # The defenders' spawns moved on when the counterattack started, the attackers' at its end.
    assert after.area_ids[0].tolist() == [3, 2, 8, 7]


def test_an_attack_team_that_dies_out_as_a_counterattack_ends_loses() -> None:
    settings = _counter(counterattack_delay=12.0, counterattack_duration=32.0)
    batch, rules = _play(_map(), _agents(1, 1), settings, limit=80.0)
    taken: Any = _outcome(batch, rules)["stages_done"]
    # The attacker dies in the very tick in which the counterattack ends and the stage moves on.
    end = taken[0] + 32.0
    batch, rules = _play(_map(), _agents(1, 1), settings, hooks=(_kill_at(end, 0),), limit=80.0)
    result = _outcome(batch, rules)
    assert result["stage"] == 1
    assert result["ended_at"] == pytest.approx(end)
    assert result["outcome"] == "defenders_win"


def test_the_last_capture_brings_nobody_back() -> None:
    batch = _taken_with_two_dead(ROUND_SERVER, 40.0, ("capture_zone",))
    assert bool(batch.round_over[0])
    assert batch.alive[0].tolist() == [True, False, True, False]


@pytest.mark.parametrize(
    ("health", "healed"), [*[(float(h), v) for h, v in READS["round.capture_heal"].items()], (100.0, 100.0)]
)
@pytest.mark.parametrize("settings", ["plain", "counterattack"])
def test_a_capture_gives_living_attackers_half_of_their_missing_health(
    settings: str, health: float, healed: float
) -> None:
    rules = ROUND_SERVER if settings == "plain" else _counter()
    hooks = (_wound_at(10.0, 0, health), _wound_at(10.0, 1, health))
    before, _ = _play(_map(), _agents(1, 1), rules, hooks=hooks, limit=29.5)
    assert before.state["health"][0].tolist() == [health, health]
    after, _ = _play(_map(), _agents(1, 1), rules, hooks=hooks, limit=30.5)
    # The defender lost the point: it gets nothing.
    assert after.state["health"][0].tolist() == [healed, health]


def _counter(**changes: object) -> GameSettings:
    return replace(ROUND_SERVER, counterattack_disable=False, counterattack_always=True, **changes)


@pytest.mark.parametrize("backend", BACKENDS)
def test_counterattacks_are_off_in_the_default_profile(backend: str) -> None:
    batch, rules = _play(_map(), _agents(1, 1), limit=40.0, backend=backend)
    result = _outcome(batch, rules)
    assert result["stage"] == 1
    assert result["stages_done"][0] == pytest.approx(30.0, abs=TICK)  # ty: ignore[not-subscriptable]


def _after_the_capture(
    kinds: int, *killed: float, until: float, players: tuple[int, int] = (1, 1), **changes: Any
) -> Any:
    """The batch and result `until` seconds after a capture that starts a counterattack on the first of `kinds` zones.
    Every defender dies `killed` seconds after the capture."""
    sim, agents = _map(("capture_zone",) * kinds), _agents(*players)
    batch, rules = _play(sim, agents, _counter(**changes), limit=31.0)
    taken: Any = _outcome(batch, rules)["stages_done"]
    defenders = range(players[0], sum(players))
    hooks = tuple(_kill_at(taken[0] + t, d) for t in killed for d in defenders)
    batch, rules = _play(sim, agents, _counter(**changes), hooks=hooks, limit=taken[0] + until)
    return batch, _outcome(batch, rules)


def test_a_held_ordinary_zone_ends_its_counterattack_at_the_read_time() -> None:
    end = READS["round.counterattack.ordinary"]["end"]
    assert _after_the_capture(2, until=end - 0.2)[1]["stage"] == 0
    assert _after_the_capture(2, until=end + 0.2)[1]["stage"] == 1


def test_a_counterattack_ends_early_when_its_wave_is_dead() -> None:
    times = READS["round.counterattack.ordinary"]
    (wave,), early = times["waves"], times["early_end"]
    assert not _after_the_capture(2, 5.0, until=wave - 0.2)[0].alive[0, 1]
    assert _after_the_capture(2, 5.0, until=wave + 0.2)[0].alive[0, 1]
    assert _after_the_capture(2, 5.0, wave + 3.0, until=early - 0.2)[1]["stage"] == 0
    batch, result = _after_the_capture(2, 5.0, wave + 3.0, until=early + 0.2)
    assert result["stage"] == 1
    assert batch.alive[0].tolist() == [True, True]


def test_the_last_counterattack_has_two_waves_and_ends_early_after_both() -> None:
    times = READS["round.counterattack.last_point"]
    first, second = times["waves"]
    assert not _after_the_capture(1, 5.0, until=first - 0.2)[0].alive[0, 1]
    assert _after_the_capture(1, 5.0, until=first + 0.2)[0].alive[0, 1]
    assert not _after_the_capture(1, 5.0, 30.0, until=second - 0.2)[0].alive[0, 1]
    assert _after_the_capture(1, 5.0, 30.0, until=second + 0.2)[0].alive[0, 1]
    for killed, end in (((5.0, 30.0, second + 1.0), times["early_end"]), ((), times["end"])):
        _, result = _after_the_capture(1, *killed, until=130.0)
        assert result["outcome"] == "attackers_win"
        assert result["ended_at"] - result["stages_done"][0] == pytest.approx(end, abs=TICK)


def test_a_wave_is_smaller_when_attackers_are_dead_and_never_larger_than_the_dead() -> None:
    def alive_after_the_wave(dead_attackers: int, dead_defenders: int) -> int:
        dead = (*range(1, 1 + dead_attackers), *range(4, 4 + dead_defenders))
        # Four attackers take the zone at 17.2 s, so the wave comes at 29.2 s.
        hooks = tuple(_kill_at(20.0, a) for a in dead)
        batch, _ = _play(_map(), _agents(4, 10), _counter(), hooks=hooks, limit=31.0)
        assert batch.alive[0, :4].sum() == 4 - dead_attackers
        return int(batch.alive[0, 4:].sum())

    size = READS["round.counterattack.wave_size"]
    # Of a team of 10: all of it with every attacker alive, 5.875 of it with one of four alive.
    assert alive_after_the_wave(0, 10) == 10
    assert alive_after_the_wave(3, 10) == int(10 * (size["base"] + size["per_share_of_attackers_alive"] / 4)) == 5
    assert alive_after_the_wave(3, 2) == 10


def test_a_wave_of_a_team_of_two_brings_back_one_with_most_attackers_dead() -> None:
    # Two defenders and one of eight attackers: 1.04 of them. One defender: 0.52, which the game rounds down to 0.
    rules = _play(_map(), _agents(8, 2), _counter(), limit=1.0)[1]
    assert int(rules._wave_size(1, 1)) == 1
    assert int(rules._wave_size(1, 2)) == 1


def test_the_waves_of_a_counterattack_come_from_the_next_spawns_and_on_the_last_point_from_two_stages_before() -> None:
    def stages(count: int) -> list[SimStage]:
        return [_stage(i, "capture_zone", 3, 1, i + 1) for i in range(count)]

    def areas(count: int) -> list[int]:
        zones = [counterattack_spawn(stages(count), i) for i in range(count)]
        return [zone.nav_areas[0] - 1 for zone in zones if zone is not None]

    assert areas(5) == [1, 2, 3, 4, 2]
    assert areas(4) == [1, 2, 3, 1]
    assert areas(3) == [1, 2, 0]
    # A stage without a zone of the defenders leaves the one before it on.
    bare = stages(5)
    bare[2] = replace(bare[2], defender_spawn=None)
    zones = [counterattack_spawn(bare, i) for i in (1, 4)]
    assert [zone.nav_areas[0] - 1 for zone in zones if zone is not None] == [1, 1]


def test_dead_attackers_come_back_at_the_start_of_the_last_counterattack() -> None:
    batch = _taken_with_two_dead(_counter(), 30.0, ("capture_zone",))
    assert batch.alive[0].tolist() == [True, True, True, False]
    assert batch.area_ids[0, 1] == 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_defenders_can_retake_the_zone_from_the_first_second(backend: str) -> None:
    # The attacker leaves the zone 1 s after the capture and the defender walks in: twice as fast as 30 s.
    hooks = (_place_attacker(31.0, 1), _place_defender(31.0, 3))
    batch, rules = _play(_map(), _agents(1, 1), _counter(), hooks=hooks, limit=200.0, backend=backend)
    result = _outcome(batch, rules)
    assert result["outcome"] == "defenders_win"
    assert result["ended_at"] == pytest.approx(31.0 + 15.0, abs=2 * TICK)


@pytest.mark.parametrize(
    ("alive", "attackers", "chance"),
    [*[tuple(row) for row in READS["round.counterattack.chance"]], (2, 6, 2 / 7), (2, 2, 1.0)],
)
def test_the_chance_of_a_counterattack_falls_with_the_dead_attackers(alive: int, attackers: int, chance: float) -> None:
    assert counterattack_odds(alive, attackers, 6) == pytest.approx(chance)
    # A lobby as large as the team changes nothing; a smaller team is what the game counts.
    assert counterattack_odds(alive, attackers, attackers) == counterattack_odds(alive, attackers, 14)


def test_the_draw_counts_the_team_up_to_the_lobby_size() -> None:
    assert [counterattack_odds(n, 8, 14) for n in (2, 6, 8)] == pytest.approx([0.2, 0.6, 0.8])
    assert [counterattack_odds(n, 8, 6) for n in (2, 6, 8)] == pytest.approx([2 / 7, 6 / 7, 1.0])
    assert counterattack_odds(3, 4, 1) == counterattack_odds(1, 1, 14)
    assert ROUND_SERVER.lobby_size == 6
    assert OWNER_SERVER.lobby_size == int(server_settings.load().number("mp_coop_lobbysize", 6))


def _interval(successes: int, tries: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson interval of a share, 95% by default."""
    share, scale = successes / tries, 1 + z * z / tries
    middle = (share + z * z / (2 * tries)) / scale
    half = z / scale * (share * (1 - share) / tries + z * z / (4 * tries * tries)) ** 0.5
    return middle - half, middle + half


# The captures that the running game drew, by the attackers alive and in the team.
@pytest.mark.parametrize(
    ("case", "alive", "attackers"),
    [
        ("team6_alive1", 1, 6),
        ("team6_alive2", 2, 6),
        ("team6_alive6", 6, 6),
        ("team6_alive6_last", 6, 6),
        ("team1_alive1", 1, 1),
    ],
)
def test_the_chance_of_a_counterattack_is_the_share_that_the_game_drew(case: str, alive: int, attackers: int) -> None:
    captures, counters = (GOLDEN[f"counterattack.{case}.{key}"] for key in ("captures", "counterattacks"))
    chance = counterattack_odds(alive, attackers, 6)  # the fixture server ran a lobby of 6
    if chance == 0.0:
        assert counters == 0 < captures
    else:
        low, high = _interval(counters, captures)
        assert low <= chance <= high


def test_a_cache_never_started_a_counterattack_in_the_game() -> None:
    assert GOLDEN["counterattack.team6_alive6_cache.counterattacks"] == 0
    assert GOLDEN["counterattack.team6_alive6_cache.captures"] >= 15


def test_a_capture_draws_the_counterattack_from_the_attackers_alive() -> None:
    def share(dead: int, **changes: Any) -> float:
        settings = replace(_counter(**changes), counterattack_always=False)
        hooks = tuple(_kill_at(1.0, a) for a in range(dead))
        batch, _ = _play(_map(), _agents(6, 1), settings, hooks=hooks, rounds=400, limit=31.0)
        assert (np.asarray(batch.state["stages_done"]) == 1).all()
        return float(np.asarray(batch.state["counterattack"]).mean())

    # Four standard deviations of 400 draws are 0.07 and 0.1.
    assert share(0) == pytest.approx(6 / 7, abs=0.07)
    assert share(3) == pytest.approx(3 / 7, abs=0.1)
    assert share(5) == 0.0
    assert share(5, counterattack_chance=1.0) == 1.0


def _place_attacker(time: float, area: int) -> Callable[..., None]:
    def hook(batch: Any, sight: object) -> None:
        if abs(batch.time - time) < TICK / 2:
            batch.place(np.array([[True, False]]), np.array([[area, 0]]))

    return hook


def _place_defender(time: float, area: int) -> Callable[..., None]:
    def hook(batch: Any, sight: object) -> None:
        if abs(batch.time - time) < TICK / 2:
            batch.place(np.array([[False, True]]), np.array([[0, area]]))

    return hook


def test_a_cache_has_no_counterattack() -> None:
    batch, rules = _play(_map(("cache",)), _agents(1, 1), _counter(), limit=200.0)
    assert _outcome(batch, rules)["ended_at"] == pytest.approx(5.0, abs=TICK)


def test_the_chance_of_a_counterattack_follows_the_setting_when_not_always() -> None:
    settings = replace(_counter(counterattack_chance=0.0), counterattack_always=False)
    batch, rules = _play(_map(("capture_zone",)), _agents(1, 1), settings, limit=200.0)
    assert _outcome(batch, rules)["ended_at"] == pytest.approx(30.0, abs=TICK)


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_round_ends_at_the_time_limit(backend: str) -> None:
    batch, rules = _play(_map(), _agents(1, 1, attack_at=1), limit=30.0, backend=backend)
    result = _outcome(batch, rules)
    assert result["outcome"] == "time_limit"
    assert result["ended_at"] == pytest.approx(30.0, abs=TICK)


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_round_ends_at_the_round_time_of_the_settings_profile(backend: str) -> None:
    settings = replace(ROUND_SERVER, round_time=45.0)
    runs = [_play(_map(), _agents(1, 1, attack_at=1), settings, backend=backend) for _ in range(2)]
    results = [_outcome(batch, rules) for batch, rules in runs]
    assert results[0]["outcome"] == "time_limit"
    assert results[0]["ended_at"] == pytest.approx(45.0, abs=TICK)
    assert json.dumps(results[0], sort_keys=True) == json.dumps(results[1], sort_keys=True)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_capture_just_before_the_clock_runs_out_gives_the_next_objective_a_full_clock(backend: str) -> None:
    # One attacker captures stage 0 in 30 s with 1 s left; stage 1 then needs a walk that never happens.
    settings = replace(ROUND_SERVER, round_time=31.0)
    batch, rules = _play(_map(), _agents(1, 1), settings, limit=200.0, backend=backend)
    result = _outcome(batch, rules)
    assert result["stages_done"][0] == pytest.approx(30.0, abs=TICK)  # ty: ignore[not-subscriptable]
    assert result["outcome"] == "time_limit"
    assert result["ended_at"] == pytest.approx(30.0 + 31.0 * READS["round.clock.next_objective"], abs=TICK)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_counterattack_runs_on_its_own_clock_and_the_next_objective_gets_a_full_one(backend: str) -> None:
    # The counterattack outlasts the round time, so only its own clock lets it finish.
    settings = _counter(
        round_time=31.0, counterattack_delay=12.0, counterattack_duration=40.0, counterattack_clock_extra=10.0
    )
    batch, rules = _play(_map(), _agents(1, 1), settings, limit=300.0, backend=backend)
    result = _outcome(batch, rules)
    assert result["stage"] == 1
    assert result["outcome"] == "time_limit"
    assert result["ended_at"] == pytest.approx(30.0 + 40.0 + 31.0, abs=2 * TICK)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_counterattack_ends_on_time_when_its_clock_runs_out_first(backend: str) -> None:
    # A negative extra makes the clock run out 5 s before the counterattack's duration would end it.
    settings = _counter(counterattack_delay=12.0, counterattack_duration=40.0, counterattack_clock_extra=-5.0)
    batch, rules = _play(_map(), _agents(1, 1), settings, limit=300.0, backend=backend)
    result = _outcome(batch, rules)
    assert result["stage"] == 0
    assert result["outcome"] == "time_limit"
    assert result["ended_at"] == pytest.approx(30.0 + 40.0 - 5.0, abs=2 * TICK)


def test_the_batch_limit_fits_a_full_clock_and_a_counterattack_for_each_objective() -> None:
    assert CheckpointRules(_map(), ROUND_SERVER).time_limit == 2 * 900.0
    settings = _counter(counterattack_delay_finale=20.0, counterattack_duration_finale=120.0)
    assert CheckpointRules(_map(), settings).time_limit == 2 * (900.0 + 120.0 + 10.0)


def test_the_default_round_time_is_the_round_server_value() -> None:
    assert ROUND_SERVER.round_time == 900.0
    assert profile("round-server") is ROUND_SERVER
    assert profile("owner-server").counterattack_disable is False
    with pytest.raises(SettingsError):
        profile("nope")


def test_bm2_respawn_puts_defenders_at_spawn_points_near_the_objective() -> None:
    settings = replace(OWNER_SERVER, counterattack_disable=True, bm2_respawn=True)
    waves = TrainingWaves(wave_dpr_defenders=0.5)
    # The stage 0 objective is in area 3; spawn points of any team within 400 units: attacker spawn (area 1, 200 away).
    batch, _ = _play(_map(), _agents(1, 2, attack_at=1), settings, hooks=(_kill_at(1.0, 1),), limit=2.0, waves=waves)
    assert batch.alive[0, 1]
    assert batch.area_ids[0, 1] in {1, 2, 4, 5, 6, 7}  # never the far defender spawn in area 8
    assert batch.area_ids[0, 1] != 8


def test_without_bm2_respawn_defenders_appear_in_the_defender_spawn_zone() -> None:
    waves = TrainingWaves(wave_dpr_defenders=0.5)
    batch, _ = _play(_map(), _agents(1, 2, attack_at=1), hooks=(_kill_at(1.0, 1),), limit=2.0, waves=waves)
    assert batch.alive[0, 1]
    assert batch.area_ids[0, 1] == 8


def test_rule_results_are_the_same_bytes_on_every_run() -> None:
    def run() -> bytes:
        sim = _map(sees_all=True)
        agents = _agents(3, 3, attack_at=3, defend_at=4)
        engagement = JaxEngagement(["rifle"] * 6)
        batch, rules = _play(
            sim,
            agents,
            hooks=(engagement,),
            rounds=6,
            limit=60.0,
            seed=5,
            waves=TrainingWaves(wave_dpr_attackers=0.3),
        )
        data: bytes = rules.document_bytes(batch)
        return data

    first = run()
    assert first == run()
    assert json.loads(first)["schema"] == {"name": "sim_checkpoint", "version": 1}


def test_a_map_that_sets_its_own_chance_of_a_counterattack_is_refused(tmp_path: Path) -> None:
    script = """
    "cpsetup.txt" { "checkpoint" {
        "AttackingTeam" "security"
        "controlpoint" "cp1"
        "controlpoint" "cachepoint_h"
        "settings" { "counterattack_chance" { "%s" "1.0" } }
    } }
    """
    bsp = tmp_path / "toy.bsp"
    bsp.with_suffix(".txt").write_text(script % "CacHepoint_H")
    with pytest.raises(RegionError, match="counterattack_chance"):
        refuse_own_counterattack_chance(bsp)
    # The game looks the chance up under the control point's name: a number finds nothing, as in verticality_coop.
    bsp.with_suffix(".txt").write_text(script % "7")
    refuse_own_counterattack_chance(bsp)


def _press(at: dict[int, float]) -> Callable[..., None]:
    """Each agent of `at` gives the command to kill itself at that time."""

    def hook(batch: Any, sight: object) -> None:
        for agent, time in at.items():
            if abs(batch.time - time) < TICK / 2:
                asks = np.array(batch.state["suicide_order"])
                asks[:, agent] = True
                batch.state["suicide_order"] = asks

    return hook


@pytest.mark.parametrize(
    ("before", "stage", "counterattack", "alive"),
    [
        ({}, 0, True, [True, True]),  # both live: the game always starts the counterattack for two of two
        # One is left at the capture: never a counterattack. The next stage begins and the dead player is back.
        ({0: 1.0}, 1, False, [True, True]),
        ({0: 1.0, 1: 0.5}, 0, False, [False, False]),  # nobody is left before the capture: the round is lost
    ],
)
def test_players_that_kill_themselves_before_a_capture_spare_the_team_the_counterattack(
    before: dict[int, float], stage: int, counterattack: bool, alive: list[bool]
) -> None:
    settings = replace(ROUND_SERVER, counterattack_disable=False, counterattack_always=False)
    sim, agents = _map(), _agents(2, 1)
    taken: Any = _outcome(*_play(sim, agents, settings, limit=40.0))["stages_done"]
    assert taken  # the capture comes, with or without one player for its last second
    press = _press({agent: taken[0] - early for agent, early in before.items()})
    batch, _ = _play(sim, agents, settings, hooks=(press,), limit=taken[0] + 2.0)
    assert int(np.asarray(batch.state["stage"])[0]) == stage
    assert bool(np.asarray(batch.state["counterattack"])[0]) is counterattack
    assert batch.alive[0, :2].tolist() == alive
    # Only the team that died out ended its round before the capture; the others play on to the end of the test.
    ended = float(np.asarray(batch.state["ended_tick"])[0]) * TICK
    assert (ended < taken[0]) is not any(alive)


def test_the_command_to_die_works_once_in_five_seconds_and_a_press_is_used_up() -> None:
    alive, not_before = np.array([True, True, True, False]), np.array([0, 50, 51, 0])
    dies, again = suicide.step(np, np.full(4, True), alive, not_before, 50, wait=50)
    assert dies.tolist() == [True, True, False, False]
    assert again.tolist() == [100, 100, 51, 0]
    batch, _ = _play(_map(), _agents(2, 1), hooks=(_press({0: 1.0}),), limit=3.0)
    assert not batch.alive[0, 0]
    assert not np.asarray(batch.state["suicide_order"]).any()
