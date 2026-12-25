"""Consolidated micro-tests: misc."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import types
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.model.navgraph import JUMP_HEIGHT
from mapgen.sim import grenadeenv, level0env, nvml, play, trainer
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.jaxscripted import pick_weighted
from mapgen.sim.level1env import Level1Config, Level1Env
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env, scripted_commander
from mapgen.sim.screen import load_sim_map
from mapgen.sim.workload import objective_scenario
from tests.sim import level0_shared
from tests.sim.jax_support import corridor_map
from tests.sim.test_level1env import _goto, _region_map, _tables

# --- test_nvml ---


class FakeNvml(types.SimpleNamespace):
    def __init__(self) -> None:
        super().__init__(inits=0, shutdowns=0)
        self.nvmlInit = self._init
        self.nvmlShutdown = self._shutdown
        self.nvmlDeviceGetHandleByIndex = lambda i: i
        self.nvmlDeviceGetMemoryInfo = lambda _h: types.SimpleNamespace(used=3 * 2**20, total=10 * 2**20)
        self.nvmlDeviceGetUtilizationRates = lambda _h: types.SimpleNamespace(gpu=42)

    def _init(self) -> None:
        self.inits += 1

    def _shutdown(self) -> None:
        self.shutdowns += 1


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeNvml:
    module = FakeNvml()
    monkeypatch.setitem(sys.modules, "pynvml", module)
    monkeypatch.setitem(nvml._STATE, "module", None)
    monkeypatch.setitem(nvml._STATE, "failed", False)
    return module


def _forbid_processes(monkeypatch: pytest.MonkeyPatch) -> None:

    def refuse(*_a: Any, **_k: Any) -> None:
        raise AssertionError("a subprocess was started")

    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)


def test_many_reads_share_one_session(fake: FakeNvml) -> None:
    readings = [nvml.read_gpu(0) for _ in range(5)]
    assert readings[0] == nvml.GpuReading(3, 10, 42)
    assert fake.inits == 1
    nvml.close()
    assert fake.shutdowns == 1


def test_a_failed_init_is_not_retried(fake: FakeNvml, monkeypatch: pytest.MonkeyPatch) -> None:

    def broken() -> None:
        fake.inits += 1
        raise RuntimeError("no driver")

    monkeypatch.setattr(fake, "nvmlInit", broken)
    assert nvml.read_gpu(0) is None
    assert nvml.read_gpu(0) is None
    assert fake.inits == 1


def test_device_usage_starts_no_process(fake: FakeNvml, monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid_processes(monkeypatch)

    class Device:
        platform = "gpu"
        id = 0

        def memory_stats(self) -> dict[str, int]:
            return {"peak_bytes_in_use": 7}

    monkeypatch.setattr(jax, "devices", lambda: [Device()])
    assert trainer.device_usage() == {"device_memory_peak_bytes": 7, "device_use_percent": 42.0}


# --- test_played_values ---

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"

PLAYED = {
    "level 0": "a318498424d01d0e",
    "level 1": "48169263fdf6bb5d",
    "level 2": "398797d67de9c255",
    "play": "5bed71de64504cad",
}


def _value(arrays: Iterable[Any]) -> str:
    """A short digest of `arrays`. Floats count to 3 decimals, so the last bits of a compile do not."""
    digest = hashlib.sha256()
    for array in map(np.asarray, arrays):
        digest.update((np.round(array.astype(np.float64), 3) + 0.0 if array.dtype.kind == "f" else array).tobytes())
    return digest.hexdigest()[:16]


def _level0() -> str:
    """64 episodes with a gun, orders and a target that takes damage and fires back."""
    config = level0env.Level0Config(
        batch=64,
        episode_seconds=3.0,
        map_seeds=2,
        guns="full",
        orders=True,
        falling=True,
        target_health=True,
        target_fires=True,
    )
    played = level0_shared.play(5, config, level0env.scripted_policy)
    seen, info = (played.observations, played.info)
    return _value([seen.position, seen.yaw, seen.pitch, info.shots, info.hit, info.damage, info.taken, info.reached])


def _of_batch(env: Level1Env | Level2Env) -> str:
    """Where everyone stands and looks, their health, who lives and how many rounds each has loaded."""
    state = env.batch.state
    return _value([env.batch.positions, *(state[name] for name in ("view", "health", "alive", "ammo_estimate"))])


def _level1() -> str:
    """Fifteen seconds of two against two with drops: the opponents shoot, the learners go to the farthest area."""
    config = Level1Config(
        stage=LEVEL1[2].stage,
        learners=2,
        opponents_count=2,
        rounds=8,
        episode_seconds=15.0,
        contract=True,
        area_rows=6,
        opponents="shooting",
    )
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables())
    target = max(area.id for area in env.sim_map.areas)
    env.play(lambda _: _goto(env, target), seconds=15.0)
    return _of_batch(env)


def _level2() -> str:
    """Twenty seconds of three against three on the fixture map, led by the scripted commander."""
    env = Level2Env(load_sim_map(BSP), Level2Config(stage=LEVEL2_STAGES[1], attackers=3, defenders=3, rounds=4), 5)
    env.play(scripted_commander(env.sim_map), seconds=20.0)
    return _of_batch(env)


def _play() -> str:
    """Four whole rounds of two against two in the corridor, one of them tick by tick."""
    scenario = objective_scenario(corridor_map(), 2, 2, time_limit=60.0)
    _, arrays, records = play.play(scenario, seed=5, rounds=4, record=[0])
    ends = [arrays[name] for name in ("outcome", "ended_at", "stage_done", "alive_at_end", "positions_at_end")]
    return _value([*ends, *(records[0][name] for name in ("positions", "aim", "alive"))])


@pytest.mark.skipif(
    os.environ.get("PLAYED_VALUES") != "1",
    reason=(
        "says only that the play changed, not that it is wrong: whoever tracks the played values on master runs it "
        "with PLAYED_VALUES=1"
    ),
)
@pytest.mark.parametrize(
    ("name", "played"), [("level 0", _level0), ("level 1", _level1), ("level 2", _level2), ("play", _play)]
)
def test_what_is_played_is_what_was_played_before(name: str, played: Callable[[], str]) -> None:
    value = played()
    assert value == PLAYED[name], (
        f"What {name} plays has changed. This is no fault by itself. Find the change that did it and the rule it "
        f'names, then pin the new value in PLAYED: "{name}": "{value}",'
    )


# --- test_tolerance_facts ---


def test_vertical_gap_is_the_highest_ledge_a_player_clears() -> None:
    assert level0env.VERTICAL_GAP == JUMP_HEIGHT == 48.0


def test_reach_radius_is_the_use_range_the_engine_measured() -> None:
    assert 64.0 <= level0env.REACH_RADIUS < 96.0
    assert level0env.REACH_RADIUS == 64.0


def test_success_radius_is_where_a_frag_still_deals_full_health() -> None:
    assert grenadeenv.SUCCESS_RADIUS == 750.0 * (1.0 - 100.0 / 160.0)


# --- test_weighted_pick ---


def test_a_weighted_pick_follows_the_weights_and_never_picks_a_zero_weight() -> None:
    weights = jnp.asarray([0.5, 0.0, 0.3, 0.2], jnp.float32)
    picks = np.asarray(pick_weighted(jax.random.key(3), weights, 40000))
    shares = np.bincount(picks, minlength=4) / picks.size
    assert shares[1] == 0.0
    np.testing.assert_allclose(shares, [0.5, 0.0, 0.3, 0.2], atol=0.015)


def test_weights_that_do_not_sum_to_one_are_scaled() -> None:
    picks = np.asarray(pick_weighted(jax.random.key(4), jnp.asarray([2.0, 6.0], jnp.float32), 40000))
    np.testing.assert_allclose(np.bincount(picks, minlength=2) / picks.size, [0.25, 0.75], atol=0.015)
