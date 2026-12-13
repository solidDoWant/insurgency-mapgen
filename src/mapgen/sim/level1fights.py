"""How long level-1 fights last: the p90 time from first contact to the end of the engagement.

The discount of the level-1 trainer is sized from this number (`mapgen.sim.level1trainer.discount_for`), so a kill
is still worth something when the fight it shortens has many seconds left to run.

A round's fight starts at the first decision step at which a living bot sees a living enemy. It ends at the last step
at which that is still so or a bot died, whichever is later. A round with no contact has no fight and is counted
apart. The play is scripted against scripted over seeded setups, so the same inputs give the same bytes.

Run it with `./scripts/agents/run-capped.sh uv run --locked python -m mapgen.sim.level1fights BSP...`.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import numpy as np

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, level1exam
from mapgen.sim.curriculum import LEVEL1_1V1, LEVEL1_MANY_V_MANY
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Config, Level1Env, Level1Episode
from mapgen.sim.level1exam import PolicyFactory, Task
from mapgen.sim.level1observations import Recorder, Recording
from mapgen.sim.map import SimMap
from mapgen.sim.regionmap import region_sim_map
from mapgen.sim.regions import STOCK_MAPS, sample_regions, shared_sources
from mapgen.sim.screen import load_sim_map

SCHEMA_NAME: Final = "level1_fight_lengths"
SCHEMA_VERSION: Final = 1
PERCENTILE: Final = 90.0


def fight_seconds(rec: Recording) -> float | None:
    """The seconds from first contact to the end of the engagement in one round; None when nobody saw an enemy."""
    contact = rec.sight.any(axis=(1, 2))
    died = np.zeros(len(contact), np.bool_)
    died[1:] = (rec.alive[:-1] & ~rec.alive[1:]).any(axis=1)
    if not contact.any():
        return None
    first = int(np.argmax(contact))
    active = np.flatnonzero((contact | died) & (np.arange(len(contact)) >= first))
    return float((int(active[-1]) - first) * rec.step_seconds)


def percentile(values: Sequence[float], q: float = PERCENTILE) -> float:
    """The `q`-th percentile by linear interpolation (numpy), 0 for no values."""
    return float(np.percentile(np.asarray(values, np.float64), q)) if values else 0.0


def measure(
    regions: Sequence[SimMap],
    config: Level1Config,
    *,
    groups: int,
    seed: int = level1exam.EXAM_SEED,
    tables_for: level1exam.TablesFor = level1exam._no_tables,
) -> dict[str, Any]:
    """The fight lengths of scripted-against-scripted rounds on `regions`: `groups` setups, each over every round of
    the environment, at mid skill."""
    scripted: PolicyFactory = level1exam.scripted_benchmark
    lengths: list[float] = []
    no_contact = rounds = 0
    for group in range(groups):
        sim_map, tasks, group_seed = level1exam.group_inputs(regions, config, group, seed)
        learners, opponents = config.team_sizes()
        knobs = (
            *level1exam.skill_knobs("mid", learners, group_seed),
            *level1exam.skill_knobs("mid", opponents, group_seed + 1),
        )
        env = Level1Env(
            sim_map,
            replace(config, opponents="goals"),
            group_seed,
            episode=Level1Episode(knobs, config.settings),
            explosive_tables=tables_for(sim_map),
        )
        own, enemy = scripted(env, tasks[0]), scripted(env, tasks[1])
        recorder = Recorder(env, LEARNER_TEAM, tasks[0].kind, tasks[0].area)
        while not env.done:
            env.step(own(env.observation()), enemy(env.observation(OPPONENT_TEAM)))
            recorder.step()
        for rec in recorder.recordings():
            rounds += 1
            seconds = fight_seconds(rec)
            if seconds is None:
                no_contact += 1
            else:
                lengths.append(seconds)
    ordered = sorted(lengths)
    return {
        "schema_name": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "rounds": rounds,
        "rounds_without_contact": no_contact,
        "fights": len(ordered),
        "median_seconds": percentile(ordered, 50.0),
        "p90_seconds": percentile(ordered),
        "max_seconds": ordered[-1] if ordered else 0.0,
        "episode_seconds": config.episode_seconds,
        "seconds": ordered,
    }


_NO_MESH: Final = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))


def _tables(sim_map: SimMap) -> ExplosiveTables:
    return explosives.build_tables(sim_map, _NO_MESH)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure level-1 fight lengths on scripted-against-scripted rounds.")
    parser.add_argument("bsp", nargs="*", type=Path, help="compiled maps to play on")
    parser.add_argument("--corpus", type=Path, help="play on regions sampled from the training maps of this corpus")
    parser.add_argument("--maps", nargs="+", help="the corpus maps to sample from (default: the stock maps)")
    parser.add_argument("--regions", type=int, default=8, help="regions to sample with --corpus")
    parser.add_argument("--many", action="store_true", help="play the many-v-many stage instead of one v one")
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    stage = LEVEL1_MANY_V_MANY.stage if args.many else LEVEL1_1V1.stage
    config = Level1Config(stage=stage, rounds=args.rounds, episode_seconds=args.seconds)
    if args.corpus is not None:
        sources = shared_sources(args.corpus, args.maps or STOCK_MAPS)
        sampled = sample_regions(sources, args.regions, level1exam.EXAM_SEED, holdout=False)
        pairs = [(region_sim_map(sources[r.map_name].sim, r), sources[r.map_name]) for r in sampled]
        meshes = {id(sim): source.mesh for sim, source in pairs}
        regions = [sim for sim, _ in pairs]

        def tables_for(sim: SimMap) -> ExplosiveTables:
            return explosives.build_tables(sim, meshes[id(sim)] or _NO_MESH)

    elif args.bsp:
        regions, tables_for = [load_sim_map(p) for p in args.bsp], _tables
    else:
        parser.error("give maps or --corpus")
    document = measure(regions, config, groups=args.groups, tables_for=tables_for)
    data = dumps(document)
    if args.out is None:
        sys.stdout.buffer.write(data)
    else:
        args.out.write_bytes(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
