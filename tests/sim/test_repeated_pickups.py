"""The repeated-pickup count of the exam: pickup orders at a spot where the same bot's pickup just ended `not found`,
and the stage tables that play drops."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from mapgen.sim.curriculum import LEVEL1, LEVEL1_RESPAWNS
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.level0order import PICKUP_NONE, PICKUP_NOT_FOUND
from mapgen.sim.level1env import LEARNER_TEAM, Level1Config, Level1Env
from mapgen.sim.level1exam import scripted_benchmark
from mapgen.sim.level1items import RepeatedPickups
from mapgen.sim.level1pickup import NO_DROPS, repeated_pickups
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.test_drops_engine import _kill_learner_1_and_step, _level1_env
from tests.sim.test_level1_pickup_head import ITEM, _decide, _env, _seen_by_all
from tests.sim.test_level1env import _region_map, _tables
from tests.sim.test_level1trainer import _sim
from tests.sim.test_level1trainer import _tables as _trainer_tables
from tests.sim.test_level1utility import CONTRACT
from tests.sim.test_level2env import _sim as _level2_sim

KEY = (0, 0, 0)
SPOT = (100.0, 0.0, 0.0)


def _tracker() -> RepeatedPickups:
    return RepeatedPickups(radius=50.0, window=30.0)


def test_an_order_at_the_spot_of_a_not_found_within_the_window_is_repeated() -> None:
    t = _tracker()
    t.order(KEY, (0, 1), SPOT, 0.0)
    t.not_found(KEY, SPOT, 2.0)
    t.order(KEY, (0, 2), (130.0, 0.0, 0.0), 10.0)
    assert (t.orders, t.repeated) == (2, 1)


@pytest.mark.parametrize(("gap", "counted"), [(50.0, 1), (50.5, 0)])
def test_the_radius_edge_is_inclusive(gap: float, counted: int) -> None:
    t = _tracker()
    t.not_found(KEY, SPOT, 0.0)
    t.order(KEY, (0, 1), (SPOT[0] + gap, 0.0, 0.0), 1.0)
    assert t.repeated == counted


@pytest.mark.parametrize(("later", "counted"), [(32.0, 1), (32.5, 0)])
def test_the_window_edge_is_thirty_seconds_after_the_not_found(later: float, counted: int) -> None:
    t = _tracker()
    t.not_found(KEY, SPOT, 2.0)
    t.order(KEY, (0, 1), SPOT, later)
    assert t.repeated == counted


def test_a_sighting_near_the_spot_ends_it() -> None:
    t = _tracker()
    t.not_found(KEY, SPOT, 0.0)
    t.saw(KEY, [(500.0, 0.0, 0.0)])
    t.saw(KEY, [(120.0, 0.0, 0.0)])
    t.order(KEY, (0, 1), SPOT, 1.0)
    assert t.repeated == 0


def test_another_bots_not_found_does_not_count_and_a_held_order_is_counted_once() -> None:
    t = _tracker()
    t.not_found((0, 0, 1), SPOT, 0.0)
    for now in (1.0, 2.0, 3.0):
        t.order(KEY, (0, 1), SPOT, now)
    assert (t.orders, t.repeated) == (1, 0)


def test_the_env_counts_the_orders_and_the_not_found_spots_of_its_bots() -> None:
    env = _env(contract=True)
    _decide(env, _seen_by_all(env), pickup=1)
    count = np.asarray(env.pickup_orders()[0]).size
    assert env.repeated_pickups.orders == count
    status = np.full(env.pickup_orders()[0].shape, PICKUP_NONE, np.int32)
    status[0, 0] = PICKUP_NOT_FOUND
    env.report_pickup_status(status)
    # The slot is gone, so the bot has no item to order again at the spot; the others' orders are unchanged.
    _decide(env, _seen_by_all(env), pickup=1)
    assert env.repeated_pickups.repeated == 1
    assert env.repeated_pickups.orders == count + 1


def test_a_sighting_of_the_item_before_the_next_order_makes_it_no_repeat() -> None:
    env = _env(contract=True)
    obs = _seen_by_all(env)
    _decide(env, obs, pickup=1)
    status = np.full(env.pickup_orders()[0].shape, PICKUP_NONE, np.int32)
    status[0, 0] = PICKUP_NOT_FOUND
    env.report_pickup_status(status)
    env.repeated_pickups.saw((LEARNER_TEAM, 0, 0), [ITEM])
    _decide(env, _seen_by_all(env), pickup=1)
    assert env.repeated_pickups.repeated == 0


def test_the_respawn_stage_and_every_level_2_stage_turn_drops_on_and_the_others_off() -> None:
    assert LEVEL1_RESPAWNS.stage.features.drops
    assert [s.stage.features.drops for s in LEVEL1[:2]] == [False, False]
    assert all(s.features.drops for s in LEVEL2_STAGES)


def _plays_drops(contract: bool) -> bool:

    config = Level1Config(
        stage=LEVEL1_RESPAWNS.stage,
        learners=2,
        opponents_count=2,
        rounds=1,
        episode_seconds=2.0,
        contract=contract,
        area_rows=6 if contract else 0,
    )
    env = Level1Env(_region_map(), replace(config), 3, explosive_tables=_tables())
    return bool(env._engagement.drops)


def test_the_respawn_stage_plays_drops_only_with_the_contract() -> None:
    assert _plays_drops(True)
    assert not _plays_drops(False)


def test_a_dropped_item_in_a_smoke_or_flash_blocked_sight_is_not_seen(monkeypatch: pytest.MonkeyPatch) -> None:

    env = _level1_env(drops=True)
    env.step()
    monkeypatch.setattr(
        Level1Env,
        "_sees_points",
        lambda self, players, points, area: np.zeros(
            (*np.asarray(self.batch.state["alive"])[:, players].shape, np.asarray(points).shape[1]), bool
        ),
    )
    _kill_learner_1_and_step(env)
    assert not np.asarray(env.observation().item_known).any()


def _report(stage: object) -> dict[str, object]:

    config = replace(CONTRACT, stage=stage)  # type: ignore[arg-type]
    return repeated_pickups(
        scripted_benchmark,
        [_sim()],
        config,
        settings=ROUND_SERVER,
        games=2,
        seed=11,
        tables_for=lambda _m: _trainer_tables(),
    )


def test_the_exam_reports_the_pickup_orders_and_the_repeated_ones_only_for_a_stage_with_drops() -> None:

    on = _report(LEVEL1_RESPAWNS.stage)
    assert on == {"orders": 0, "repeated": 0}  # the scripted stand-in gives no pickup order
    assert json.dumps(on) == json.dumps(_report(LEVEL1_RESPAWNS.stage))
    assert _report(LEVEL1[1].stage) == {"not_measured": NO_DROPS}


def test_a_level_2_stage_plays_drops_only_with_the_contract_and_guns() -> None:
    def _drops_of(env: Level2Env) -> bool:
        return any(isinstance(h, JaxEngagement) and h.drops for h in env.batch.hooks)

    def plays(*, contract: bool = False, guns: bool = False) -> bool:
        config = Level2Config(stage=LEVEL2_STAGES[1], attackers=2, defenders=2, rounds=1, contract=contract, guns=guns)
        return _drops_of(Level2Env(_level2_sim(), config, 1))

    assert plays(contract=True, guns=True)
    assert not plays(contract=True)
    assert not plays(guns=True)
