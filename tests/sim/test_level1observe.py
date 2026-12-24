"""The compiled observation (`mapgen.sim.level1observe`) against the one that the host assembles
(`Level1Env.observation`), by bytes, at every reading of the plays of a training step."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import explosives, level1observe, level1trainer
from mapgen.sim.level1env import LEARNER_TEAM, Level1Env
from mapgen.sim.level1run import settings_of, stage_mappings
from mapgen.sim.level1trainer import Level1TrainConfig
from mapgen.sim.trainer import read_config
from tests.sim.support import load_world
from tests.sim.test_final_configs import BSP, MESH, TRAINER


def _differences(name: str, want: Any, got: Any) -> Counter[str]:
    """The entries of `got` that are not `want`, byte for byte, each with what differs."""
    found: Counter[str] = Counter()
    wanted, have = (dict(jax.tree_util.tree_flatten_with_path(t)[0]) for t in (want, got))
    for path in wanted.keys() | have.keys():
        entry = name + jax.tree_util.keystr(path)
        if path not in wanted or path not in have:
            found[f"{entry} only in {'the reference' if path in wanted else 'the compiled one'}"] += 1
            continue
        a, b = np.asarray(wanted[path]), np.asarray(have[path])
        if a.dtype != b.dtype or a.shape != b.shape:
            found[f"{entry} {a.dtype}{a.shape} against {b.dtype}{b.shape}"] += 1
        elif a.tobytes() != b.tobytes():
            found[f"{entry} values"] += 1
    return found


def test_the_compiled_observation_is_the_assembled_one(monkeypatch: pytest.MonkeyPatch) -> None:
    level1, _ = settings_of(stage_mappings(read_config(TRAINER / "level1.yaml").level1)[-1])
    small = replace(level1, learners=2, opponents_count=2, rounds=2, episode_seconds=6.0)
    sim = load_world(BSP)
    tables = explosives.build_tables(sim, MESH)
    assembled = Level1Env.observation
    found: Counter[str] = Counter()
    readings = [0]
    planted: Counter[str] = Counter()
    features: set[str] = set()

    def both(env: Level1Env, team: int = LEARNER_TEAM) -> Any:
        before = env.remembers
        want = assembled(env, team)
        left = env.remembers
        env.remembers = before
        got = level1observe.observation(env, team)
        found.update(_differences("observation", want, got))
        found.update(_differences("memory", left, env.remembers))
        fixed = level1observe.fixed_of(env, team)
        features.update(name for name, value in fixed._asdict().items() if value is not None and value is not False)
        if readings[0] == 10:
            # A comparison that cannot fail says nothing: the same reading one second later has to differ.
            live = level1observe.live_of(env, fixed)
            later = live._replace(tick=live.tick + 64, time=live.time + 1.0)
            moved, _ = level1observe.assemble(fixed, level1observe.maps_of(env, fixed), later)
            planted.update(_differences("observation", want, moved))
        env.remembers = left
        readings[0] += 1
        return want

    monkeypatch.setattr(Level1Env, "observation", both)
    config = Level1TrainConfig(iterations=1, episodes_per_iteration=2, ppo_epochs=1)
    level1trainer.train([sim], small, config, tables_for=lambda _: tables)
    assert readings[0] > 40
    assert planted["observation.time values"] == 1, planted
    print(f"{readings[0]} readings; on: {sorted(features)}")
    assert not found, f"of {readings[0]} readings: " + "; ".join(f"{k} x{n}" for k, n in sorted(found.items()))
