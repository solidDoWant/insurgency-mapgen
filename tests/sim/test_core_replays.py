"""Replays of the exam episodes of a core run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.report import player
from mapgen.sim import core_replays
from mapgen.sim.core import exams, train_runner
from mapgen.sim.core.checkpoint import load_core_policy
from mapgen.sim.core.train_runner import CoreTrainConfig, train_level0_core


def _lane(ticks: int, end: int) -> tuple[dict[str, Any], dict[str, Any]]:
    agents = 2
    state = {
        "pos": np.zeros((agents, 3), np.float32),
        "vel": np.zeros((agents, 3), np.float32),
        "yaw": np.zeros(agents, np.float32),
        "pitch": np.zeros(agents, np.float32),
        "stance": np.zeros(agents, np.int8),
        "health": np.full(agents, 100.0, np.float32),
        "alive": np.ones(agents, bool),
        "weapon": np.zeros(agents, np.int32),
        "clip": np.full(agents, 30, np.int16),
        "reserve": np.full(agents, 90, np.int16),
        "stage": np.int16(0),
        "progress": np.float32(0.0),
        "outcome": np.int8(0),
    }
    frames = {k: np.repeat(np.asarray(v)[None], ticks, axis=0) for k, v in state.items()}
    frames["kills"] = np.zeros((ticks, agents), np.int32)
    frames["deaths"] = np.zeros((ticks, agents), np.int32)
    frames["damage"] = np.zeros((ticks, agents), np.float32)
    frames["captured"] = np.zeros(ticks, bool)
    frames["reward"] = np.zeros(ticks, np.float32)
    frames["outcome"][end:] = 2
    first = state | {"team": np.array([2, 3], np.int8), "active": np.ones(agents, bool)}
    return first, frames


def test_the_player_data_takes_every_player_and_leaves_old_replays_alone() -> None:
    one = {"team": 2, "model": True, "track": [[0, 0, 5], [1, 0, 5]], "yaw": [0, 90], "pitch": [0, 0],
           "stance": [0, 1], "alive": [1, 0], "shot": [0, 1]}  # fmt: skip
    block = {"attacking_team": 2, "outcome": "time ran out", "objectives": [[1, 2, 3, 4]], "stage": [0, 0],
             "progress": [0.0, 0.5], "list": [one]}  # fmt: skip

    found = player._players([block], 0, 2)

    assert found is not None
    assert found["list"][0]["track"] == [[0.0, 0.0, 5.0], [1.0, 0.0, 5.0]]
    assert player._players(None, 0, 2) is None
    assert player._players([block], 0, 3) is None  # not as long as the episode
    assert player._players([block | {"list": [one | {"alive": [1]}]}], 0, 2) is None


def test_an_episode_ends_with_the_round_is_thinned_and_lies_in_world_coordinates() -> None:
    first, frames = _lane(ticks=20, end=10)
    frames["clip"][4:, 1] = 29  # one round fired at tick 5
    frames["deaths"][4, 0] = 1
    frames["alive"][4:, 0] = False

    one = core_replays.episode(first, frames, (1000.0, -500.0), max_frames=7)

    assert (one["stride"], one["picked"]) == (3, [0, 3, 6, 9, 11])
    assert one["track"][0, 0].tolist() == [1000.0, -500.0, 0.0]
    assert one["shot"][:, 1].tolist() == [0, 0, 1, 0, 0]
    assert one["alive"][:, 0].tolist() == [1, 1, 0, 0, 0]
    assert one["outcome"] == "defenders won"
    assert {"type": "death", "tick": 2, "bot": 0} in one["events"]


def test_a_replay_is_the_episode_the_exam_counts(tmp_path: Path) -> None:
    """Same model, map and seed: each recorded lane ends, dies and scores as the exam counts it."""
    config = CoreTrainConfig(
        iterations=1, batch_size=2, horizon=4, hidden_dim=16, num_minibatches=2, num_epochs=1,
        num_agents=4, num_rays=16, seed=5,
    )  # fmt: skip
    trained = train_level0_core(None, tmp_path / "l0", config)
    assert trained.checkpoint_path is not None
    policy = load_core_policy(trained.checkpoint_path)
    spec = train_runner._resolve_map_specs(None, enable_rays=True, num_agents=4, num_rays=16)[0]
    lanes, ticks, seed = 4, 400, 11

    exam = exams.evaluate_policy_on_map(
        spec, policy, cfg=exams.CoreExamConfig(episodes_per_map=lanes, max_ticks=ticks, seed=seed)
    )
    first, frames = jax.device_get(
        core_replays._rollout(
            jax.random.PRNGKey(seed),
            spec.tables,
            (policy.params, policy.obs_norm),
            None,
            config=spec.config,
            rules=spec.rules,
            episodes=lanes,
            keep=lanes,
            max_ticks=ticks,
            policy_meta=exams._extract_policy_meta(policy),
            lower_meta=None,
        )
    )
    played = [
        core_replays.episode(
            {k: np.asarray(v[i]) for k, v in first.items()},
            {k: np.asarray(v[:, i]) for k, v in frames.items()},
            (0.0, 0.0),
        )
        for i in range(lanes)
    ]

    attackers = spec.rules.attacking_team
    won = [e["outcome"] == ("attackers won" if e["teams"][0] == attackers else "defenders won") for e in played]
    deaths = [
        sum(ev["type"] == "death" and e["teams"][ev["bot"]] == attackers for ev in e["events"])
        / max(sum(t == attackers for t in e["teams"]), 1)
        for e in played
    ]
    assert exam.win_rate == pytest.approx(np.mean(won))
    assert exam.deaths_per_episode == pytest.approx(np.mean(deaths))
    assert exam.mean_reward == pytest.approx(np.mean([e["reward"] for e in played]), abs=1e-4)
