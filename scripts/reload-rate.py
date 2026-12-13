"""Measure how often a checkpoint reloads under the full gun, against the scripted shooter.

Usage: reload-rate.py CONFIG_YAML CHECKPOINT [BATCH]

Plays the move-and-shoot stage's own episodes (full gun, part clips at the start) with the greedy policy of the
checkpoint and with the scripted controller, and prints, per episode: reload requests, tactical reloads (a reload
begun with rounds in the clip), rounds fired, seconds of bad gun timing and the hit rate in sight.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np

from mapgen.sim import level0env
from mapgen.sim.level0env import scripted_policy
from mapgen.sim.shootstage import MoveAndShootEnvironment
from mapgen.sim.trainer import TrainConfig, _State, level0_checkpoint


def _report(name: str, played: level0env.Rollout, dt: float) -> None:
    info, batch = played.info, played.rewards.shape[1]
    asked = np.asarray(played.actions.reload)
    seen = np.asarray(info.counted) & np.asarray(info.in_sight)
    print(
        f"{name}: reload_requests/episode={asked.sum() / batch:.2f}"
        f" tactical_reloads/episode={(np.asarray(info.bad_reload) > 0).sum() / batch:.2f}"
        f" rounds/episode={np.asarray(info.shots).sum() / batch:.1f}"
        f" bad_reload_seconds={np.asarray(info.bad_reload).sum() / batch:.3f}"
        f" hit_rate_in_sight={(np.asarray(info.hit) & seen).sum() / max(seen.sum(), 1):.4f}"
    )


def main() -> None:
    config = TrainConfig.model_validate_json(
        __import__("json").dumps(__import__("ruamel.yaml", fromlist=["YAML"]).YAML(typ="safe").load(Path(sys.argv[1])))
    )
    batch = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    env = MoveAndShootEnvironment(config)
    params = env.trainer.params_from_bytes(level0_checkpoint(Path(sys.argv[2]).read_bytes()))
    state = _State(params, env.trainer.ppo_optimizer.init(params), 0)
    cfg = replace(env.train_config, batch=batch, holdout=False)
    key = jax.random.key(config.exam_seed)
    _report("policy", level0env.rollout(key, cfg, env._policy(state)), cfg.dt)
    _report("scripted", level0env.rollout(key, cfg, scripted_policy), cfg.dt)


main()
