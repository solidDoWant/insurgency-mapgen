"""The curriculum feature switches, and exams that run with their stage's switches, on maps built in code."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.features import CurriculumStage, Exam, Features, FeaturesError
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.play import play_rounds
from mapgen.sim.settings import ROUND_SERVER, GameSettings
from mapgen.sim.workload import Scenario, objective_scenario
from tests.sim.jax_support import corridor_map
from tests.sim.support import checkpoint_rules, new_batch, with_rays_like_nav

ATTACK, DEFEND = 2, 3


def _area(i: int) -> SimArea:
    x0 = (i - 1) * 100.0
    corners = ((x0, 0.0, 0.0), (x0 + 100, 0.0, 0.0), (x0 + 100, 100.0, 0.0), (x0, 100.0, 0.0))
    return SimArea(i, (x0 + 50, 50.0, 0.0), 0, corners, None)


def _stage(index: int, kind: str, zone_area: int) -> SimStage:
    return SimStage(
        index,
        SimObjective(kind, (zone_area * 100.0 - 50, 50.0, 0.0), (zone_area,)),
        SimZone("a", ATTACK, ((50.0, 50.0, 0.0),), (1,)),
        SimZone("d", DEFEND, ((750.0, 50.0, 0.0),), (8,)),
    )


def _map(kinds: tuple[str, ...]) -> SimMap:
    """Eight areas in a row; stage i's objective is in area 3 + i."""
    areas = tuple(_area(i) for i in range(1, 9))
    edges = tuple(SimEdge(s, t, 100.0, 100.0 / 220, "walk") for s in range(1, 9) for t in (s - 1, s + 1) if 1 <= t <= 8)
    ids = [a.id for a in areas]
    stages = tuple(_stage(i, kind, 3 + i) for i, kind in enumerate(kinds))
    return with_rays_like_nav(SimMap("code_map", ATTACK, areas, edges, visibility_matrix(ids, {}), stages))


def _run(sim: SimMap, agents: list[AgentSpec], settings: GameSettings, limit: float, *hooks: Any) -> dict[str, Any]:
    rules = checkpoint_rules("jax", sim, settings)
    batch = new_batch(
        "jax", sim, agents, seed=1, rounds=1, time_limit=limit, hooks=(*hooks, rules), ends_on_arrival=False
    )
    batch.run()
    result: dict[str, Any] = rules.document(batch)["rounds"][0]
    return {**result, "alive": batch.alive[0].tolist()}


class _KillAt:
    """A hook that kills one agent at one game time."""

    def __init__(self, time: float, agent: int) -> None:
        self.at, self.agent = round(time / TICK), agent

    def trace_key(self) -> tuple[int, int]:
        return (self.at, self.agent)

    def setup(self, batch: Any) -> dict[str, Any]:
        return {}

    def tick(self, batch: Any, core: Any, own: Any, *, sight: Any, key: Any, tick: Any) -> tuple[Any, Any]:
        now = tick == self.at
        alive = core["alive"].at[self.agent].set(core["alive"][self.agent] & ~now)
        health = core["health"].at[self.agent].set(jnp.where(now, 0.0, core["health"][self.agent]))
        return {**core, "alive": alive, "health": health}, own


def _kill_at(time: float, agent: int) -> _KillAt:
    return _KillAt(time, agent)


def test_with_respawns_off_no_wave_is_called() -> None:
    # One attacker of two and the defender die; the other attacker takes the first zone at 30 s. The default brings
    # the dead back then, with the switch off nobody comes back.
    sim = _map(("capture_zone", "capture_zone"))
    agents = [AgentSpec(ATTACK, ((3,),)), AgentSpec(ATTACK, ((2,),)), AgentSpec(DEFEND, ((8,),))]
    kills = (_kill_at(1.0, 1), _kill_at(1.5, 2))
    on = _run(sim, agents, Features().game_settings(ROUND_SERVER), 31.0, *kills)
    assert (on["stage"], on["waves"], on["alive"]) == (1, [], [True, True, True])
    off = _run(sim, agents, Features(respawns=False).game_settings(ROUND_SERVER), 31.0, *kills)
    assert (off["stage"], off["waves"], off["alive"]) == (1, [], [True, False, False])


def test_training_waves_need_the_respawns_switch() -> None:
    with pytest.raises(FeaturesError):
        Features(respawns=False, training_waves=True)


def _counterattacks() -> GameSettings:
    return replace(ROUND_SERVER, counterattack_disable=False, counterattack_always=True)


def test_with_counterattacks_off_a_capture_moves_on_at_once() -> None:
    sim = _map(("capture_zone", "capture_zone"))
    agents = [AgentSpec(ATTACK, ((3,),)), AgentSpec(DEFEND, ((8,),))]
    # The settings ask for a counterattack after each capture: stage 0 is taken at 30 s and the round waits.
    on = _run(sim, agents, Features().game_settings(_counterattacks()), 40.0)
    assert on["stages_done"][0] == pytest.approx(30.0, abs=TICK)
    assert on["stage"] == 0
    off = _run(sim, agents, Features(counterattacks=False).game_settings(_counterattacks()), 40.0)
    assert off["stages_done"][0] == pytest.approx(30.0, abs=TICK)
    assert off["stage"] == 1


def test_with_no_objectives_nothing_is_taken() -> None:
    sim = _map(("capture_zone", "cache"))
    played = Features(objectives="none").play_map(sim)
    assert [s.objective for s in played.stages] == [None, None]
    agents = [AgentSpec(ATTACK, ((3,),)), AgentSpec(DEFEND, ((8,),))]
    result = _run(played, agents, ROUND_SERVER, 40.0)
    assert result["stages_done"] == [None, None]
    assert result["outcome"] == "time_limit"


def test_with_cache_objectives_only_the_caches_are_played() -> None:
    sim = _map(("capture_zone", "cache", "capture_zone"))
    played = Features(objectives="cache").play_map(sim)
    assert [s.objective.kind for s in played.stages if s.objective] == ["cache"]
    assert [s.index for s in played.stages] == [0]
    # The attacker stands in the cache's area: it destroys the cache in the cache time and wins.
    agents = [AgentSpec(ATTACK, ((4,),)), AgentSpec(DEFEND, ((8,),))]
    result = _run(played, agents, ROUND_SERVER, 40.0)
    assert result["outcome"] == "attackers_win"
    assert result["ended_at"] == pytest.approx(ROUND_SERVER.cache_destroy_time, abs=TICK)


def test_with_capture_objectives_only_the_capture_zones_are_played() -> None:
    sim = _map(("cache", "capture_zone", "cache", "capture_zone"))
    played = Features(objectives="capture").play_map(sim)
    assert [s.objective.kind for s in played.stages if s.objective] == ["capture_zone", "capture_zone"]
    assert [s.index for s in played.stages] == [0, 1]
    assert [s.objective_areas for s in played.stages] == [(4,), (6,)]


def test_an_objective_kind_the_map_does_not_have_is_refused() -> None:
    with pytest.raises(FeaturesError):
        Features(objectives="cache").play_map(_map(("capture_zone",)))


def test_an_unknown_objective_switch_is_refused() -> None:
    with pytest.raises(FeaturesError):
        Features(objectives="flag")


def _scenario() -> Scenario:
    return objective_scenario(corridor_map(), 3, 2, time_limit=30.0)


def test_with_teammates_off_each_team_has_one_agent_in_the_run() -> None:
    scenario = Features(teammates=False).apply(_scenario())
    assert sorted(scenario.teams) == [ATTACK, DEFEND]
    results = play_rounds(scenario, seed=5, rounds=2, first_round=0)
    assert results.stage_done.shape == (2, 3)
    assert len(scenario.spawns) == len(scenario.weapons) == 2


def _bytes(scenario: Scenario) -> bytes:
    results = play_rounds(scenario, seed=5, rounds=2, first_round=0)
    return results.outcome.tobytes() + results.ended_at.tobytes() + results.stage_done.tobytes()


def test_the_default_switches_leave_the_played_bytes_unchanged() -> None:
    scenario = _scenario()
    assert _bytes(Features().apply(scenario)) == _bytes(scenario)


def test_a_stage_exam_runs_with_the_stage_switches() -> None:
    stage = CurriculumStage("one-v-one rooms", Features(respawns=False, teammates=False, objectives="none"))
    exam = Exam(stage)
    assert exam.features == stage.features
    trained, examined = stage.scenario(_scenario()), exam.scenario(_scenario())
    assert examined.teams == trained.teams == (ATTACK, DEFEND)
    assert examined.settings == trained.settings
    assert not examined.settings.capture_respawns
    assert [s.objective for s in examined.sim_map.stages] == [s.objective for s in trained.sim_map.stages]
    assert all(s.objective is None for s in examined.sim_map.stages)
    assert np.array_equal(examined.sim_map.ray_visibility, trained.sim_map.ray_visibility)  # type: ignore[arg-type]
