"""Measures how a checkpoint's fire in the aim exam is counted: per episode and per episode kind, the rounds
fired, the rounds fired in sight, the rounds with the view inside the target's hit box at the end of the step
(`aimexam.fire_offsets` at most 1, what `fire_on_target` counts), the rounds the simulator scored as hits, the
rounds whose view was inside the hit box at the start of the step, and the exam's `hit_rate` and `fire_on_target`.

Usage: aim-fire-measure.py CONFIG_YAML CHECKPOINT [--seed N] [--episodes N] > measure.json
Run it through `scripts/agents/run-capped.sh uv run --locked python scripts/sim/aim-fire-measure.py ...` on the
machine that holds the checkpoint. CONFIG_YAML is the run's `config.yaml`; CHECKPOINT is a stage checkpoint file.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import aimexam
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.level0env import scripted_policy
from mapgen.sim.trainer import TrainConfig, level0_checkpoint, read_yaml_mapping


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--scripted", action="store_true", help="play the scripted bot instead (a check of this tool)")
    args = parser.parse_args()
    config = TrainConfig(**read_yaml_mapping(args.config))
    env = AimEnvironment(config)
    trainer = env.trainer
    params = None if args.scripted else trainer.params_from_bytes(level0_checkpoint(args.checkpoint.read_bytes()))

    def policy(obs: Any, key: Any) -> Any:
        return scripted_policy(obs, key) if params is None else trainer._intent(params, obs)

    out: dict[str, Any] = {"seed": args.seed, "kinds": {}}
    for kind in aimexam.KINDS:
        cfg = replace(env.train_config, batch=args.episodes, holdout=False)
        kinds = jnp.full(args.episodes, aimexam.KINDS.index(kind), jnp.int32)
        played, trace = aimexam.rollout_with_views(jax.random.key(args.seed), cfg, policy, kinds)
        info = played.info
        counted = np.asarray(info.counted)
        in_sight = np.asarray(info.in_sight)
        fired = np.asarray(info.fired) > 0
        chosen = np.asarray(trace.fire)[:-1] & in_sight[:-1] & counted[:-1]
        hit = np.asarray(info.hit)
        episodes = []
        for e in range(args.episodes):
            episodes.append(
                {
                    "rounds_fired": int(fired[:, e].sum()),
                    "rounds_in_sight_counted": int((fired & in_sight & counted)[:, e].sum()),
                    "attempts_in_fire_on_target": int(chosen[:, e].sum()),
                    "attempts_with_offset_at_most_1": int(
                        (aimexam.fire_offsets(jax.tree.map(lambda a, e=e: a[:, e : e + 1], trace)) <= 1.0).sum()
                    ),
                    "sim_hits": int((hit & counted)[:, e].sum()),
                    "counted_steps": int(counted[:, e].sum()),
                }
            )
        on_target = aimexam.fire_on_target(trace)
        out["kinds"][kind] = {
            "hit_rate": float((hit & counted).sum() / max(counted.sum(), 1)),
            "fire_on_target": None if on_target is None else float(on_target),
            "episodes": episodes,
        }
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
