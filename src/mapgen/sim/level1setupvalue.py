"""How much of a setup's built-in advantage the level-1 critic's value at step 0 explains.

A setup is a region, the starts, the goals and the seed (`level1exam.group_inputs`). It may favour the first seat
or the second. The exam plays each setup twice with the two policies swapping seats, so the advantage cancels in the
score. This module keeps what the exam throws away: for the learner of a checkpoint it records the critic's value at
the first decision step of each game and the game's result, then asks whether the value tells the two games of a pair
apart the way the result does.

For a pair, `value` is the learner's mean value over its live bots and rounds at step 0, in the game where it has
the first seat minus the same in the game where it has the second, over two. `result` is the learner's score in the
first-seat game minus its score in the second-seat game, over two. Both are positive when the setup favours the
first seat. A critic that reads the setup's advantage gives a `value` that follows `result`: the report gives the
Pearson correlation `r` and `r_squared` of the two over the pairs of a group (all pairs, each region, each kit).
A group with fewer than 3 pairs, or with no spread in either series, has `null` for both. The value head reads only
the bot's own observation; nothing here changes the network.

Every seed is fixed, so the same checkpoint and inputs give the same bytes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import jax.numpy as jnp
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim.level1areanet import AreaNet
from mapgen.sim.level1env import Level1Config, Level1Env, Level1Episode, Observation
from mapgen.sim.level1exam import (
    EXAM_SEED,
    ExamError,
    PolicyFactory,
    TablesFor,
    Task,
    _no_tables,
    group_inputs,
    play_group,
    skill_knobs,
)
from mapgen.sim.level1learned import flat_input
from mapgen.sim.level1policy import Level1Policy

SCHEMA_NAME: Final = "level1_setup_value"
SCHEMA_VERSION: Final = 1
MIN_PAIRS: Final = 3  # fewer pairs than this give no correlation
DIGITS: Final = 6

Kit = tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class Pair:
    """The two games of one setup: what the learner's critic said at step 0 and how the game ended."""

    region: str
    kit: Kit
    goals: tuple[str, str]
    value_first: float  # the learner has the first seat
    value_second: float  # the learner has the second seat
    score_first: float
    score_second: float

    @property
    def value(self) -> float:
        return (self.value_first - self.value_second) / 2.0

    @property
    def result(self) -> float:
        return (self.score_first - self.score_second) / 2.0


def step_zero_value(net: AreaNet, params: Any, obs: Observation) -> float:
    """The mean value of the live learners over the rounds of `obs`; 0 when none is alive."""
    _, value, *_ = net.apply(params, obs.area_features, obs.area_mask, flat_input(obs))
    alive = np.asarray(obs.alive, dtype=bool)
    values = np.asarray(jnp.asarray(value), dtype=np.float64)
    return float(values[alive].mean()) if alive.any() else 0.0


def _watching(factory: PolicyFactory, seen: list[float], net: AreaNet, params: Any) -> PolicyFactory:
    """`factory`, but its policy writes the critic's value of its first observation to `seen`."""

    def make(env: Level1Env, task: Task) -> Level1Policy:
        inner = factory(env, task)

        def play(obs: Observation) -> Any:
            if not seen:
                seen.append(step_zero_value(net, params, obs))
            return inner(obs)

        return play

    return make


def play_pairs(  # noqa: PLR0917
    regions: Sequence[Any],
    config: Level1Config,
    learner: PolicyFactory,
    other: PolicyFactory,
    net: AreaNet,
    params: Any,
    *,
    kit: Kit,
    setups: int,
    seed: int,
    skill: str = "mid",
    tables_for: TablesFor = _no_tables,
) -> list[Pair]:
    """`setups` seat-swapped pairs of the learner against `other` with every bot in `kit`."""
    config = replace(config, kit=kit)
    learners, opponents = config.team_sizes()
    pairs = []
    for group in range(setups):
        sim_map, tasks, group_seed = group_inputs(regions, config, group, seed)
        values: dict[bool, list[float]] = {}
        scores: dict[bool, float] = {}
        for swapped in (False, True):
            mine = skill_knobs(skill, opponents if swapped else learners, group_seed)
            theirs = skill_knobs("mid", learners if swapped else opponents, group_seed + 1)
            knobs = (*theirs, *mine) if swapped else (*mine, *theirs)
            seen: list[float] = []
            score, _, _ = play_group(
                sim_map,
                config,
                _watching(learner, seen, net, params),
                other,
                tasks,
                Level1Episode(knobs, config.settings),
                group_seed,
                tables_for(sim_map),
                swapped=swapped,
            )
            values[swapped], scores[swapped] = seen, float(np.mean(score))
        if not values[False] or not values[True]:
            raise ExamError("the learner's policy was never asked for a decision")
        pairs.append(
            Pair(
                sim_map.map_name,
                kit,
                (tasks[0].kind, tasks[1].kind),
                values[False][0],
                values[True][0],
                scores[False],
                scores[True],
            )
        )
    return pairs


def correlation(values: Sequence[float], results: Sequence[float]) -> tuple[float | None, float | None]:
    """Pearson `r` and `r` squared; `None` for both with too few pairs or no spread."""
    if len(values) < MIN_PAIRS:
        return None, None
    a, b = np.asarray(values, np.float64), np.asarray(results, np.float64)
    if np.ptp(a) < 1e-12 or np.ptp(b) < 1e-12:
        return None, None
    r = float(np.corrcoef(a, b)[0, 1])
    if not math.isfinite(r):
        return None, None
    return round(r, DIGITS), round(r * r, DIGITS)


def summarise(pairs: Sequence[Pair]) -> dict[str, Any]:
    r, r_squared = correlation([p.value for p in pairs], [p.result for p in pairs])
    n = len(pairs)
    return {
        "pairs": n,
        "mean_value": round(float(np.mean([(p.value_first + p.value_second) / 2 for p in pairs])), DIGITS),
        "mean_value_difference": round(float(np.mean([p.value for p in pairs])), DIGITS),
        "mean_result": round(float(np.mean([p.result for p in pairs])), DIGITS),
        "mean_abs_result": round(float(np.mean([abs(p.result) for p in pairs])), DIGITS),
        "r": r,
        "r_squared": r_squared,
    }


def kit_name(kit: Kit) -> str:
    return ",".join(f"{name}={count}" for name, count in kit)


def report(
    pairs: Sequence[Pair], *, seed: int, setups: int, checkpoint: str, config: Level1Config, skill: str
) -> dict[str, Any]:
    """The JSON document: the summary of all pairs, of each region and of each kit pair (both seats hold the kit)."""
    if not pairs:
        raise ExamError("there are no pairs to report")
    regions = sorted({p.region for p in pairs})
    kits = sorted({kit_name(p.kit) for p in pairs})
    return {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "checkpoint": checkpoint,
        "stage": config.stage.name,
        "seed": seed,
        "setups_per_kit": setups,
        "rounds": config.rounds,
        "seconds": config.episode_seconds,
        "skill": skill,
        "all": summarise(pairs),
        "by_region": {r: summarise([p for p in pairs if p.region == r]) for r in regions},
        "by_kit_pair": {k: summarise([p for p in pairs if kit_name(p.kit) == k]) for k in kits},
        "by_region_and_kit_pair": {
            f"{r} | {k}": summarise([p for p in pairs if p.region == r and kit_name(p.kit) == k])
            for r in regions
            for k in kits
            if any(p.region == r and kit_name(p.kit) == k for p in pairs)
        },
        "pairs": [
            {
                "region": p.region,
                "kit_pair": kit_name(p.kit),
                "goals": list(p.goals),
                "value_first_seat": round(p.value_first, DIGITS),
                "value_second_seat": round(p.value_second, DIGITS),
                "score_first_seat": p.score_first,
                "score_second_seat": p.score_second,
            }
            for p in pairs
        ],
    }


def measure(
    regions: Sequence[Any],
    config: Level1Config,
    params: Any,
    *,
    net: AreaNet | None = None,
    kits: Sequence[Kit] | None = None,
    setups: int = 24,
    seed: int = EXAM_SEED,
    skill: str = "mid",
    checkpoint: str = "checkpoint",
    benchmark: PolicyFactory | None = None,
    tables_for: TablesFor = _no_tables,
) -> dict[str, Any]:
    """Play `setups` seeded seat-swapped pairs for each kit with the checkpoint `params` against the benchmark and
    report how well the step-0 value follows the setup's advantage."""
    from mapgen.sim.level1exam import scripted_benchmark  # noqa: PLC0415
    from mapgen.sim.level1trainer import policy_factory  # noqa: PLC0415

    if not regions:
        raise ExamError("the measurement needs at least one region")
    if setups < 1:
        raise ExamError("setups must be at least 1")
    net = net or AreaNet(urgency=config.urgency)
    kits = list(kits) if kits else [config.kit]
    factory = policy_factory(params, net)
    pairs: list[Pair] = []
    for kit in kits:
        pairs += play_pairs(
            regions,
            config,
            factory,
            benchmark or scripted_benchmark,
            net,
            params,
            kit=kit,
            setups=setups,
            seed=seed,
            skill=skill,
            tables_for=tables_for,
        )
    return report(pairs, seed=seed, setups=setups, checkpoint=checkpoint, config=config, skill=skill)


def parse_kit(text: str) -> Kit:
    """`frag=1,smoke=1` as a kit."""
    try:
        kit = tuple((name, int(count)) for name, _, count in (part.partition("=") for part in text.split(",")))
    except ValueError as error:
        raise ExamError(f"a kit is NAME=COUNT,NAME=COUNT, not {text!r}") from error
    if not text or any(not name or count < 0 for name, count in kit):
        raise ExamError(f"a kit is NAME=COUNT,NAME=COUNT, not {text!r}")
    return kit


def measure_run(
    run_dir: Path,
    *,
    checkpoint: str | None = None,
    setups: int = 24,
    kits: Sequence[Kit] | None = None,
    holdout: bool = True,
    skill: str = "mid",
) -> dict[str, Any]:
    """Measure a checkpoint of the level-1 run folder `run_dir` (the last `level1-N` when `checkpoint` is None) on
    the regions that its `config.yaml` names: hold-out maps by default, or the training maps."""
    from mapgen.sim.level1run import explosive_tables_for, settings_of, training_regions, training_sources  # noqa: PLC0415
    from mapgen.sim.level1trainer import CHECKPOINT_DIR, CHECKPOINT_SUFFIX, load_params  # noqa: PLC0415
    from mapgen.sim.regionmap import region_sim_map  # noqa: PLC0415
    from mapgen.sim.regions import sample_regions  # noqa: PLC0415
    from mapgen.sim.trainer import read_config  # noqa: PLC0415

    folder = run_dir / CHECKPOINT_DIR
    if checkpoint is None:
        found = sorted(folder.glob(f"level1-*{CHECKPOINT_SUFFIX}"))
        if not found:
            raise ExamError(f"{folder} holds no level1-N checkpoint")
        checkpoint = found[-1].name.removesuffix(CHECKPOINT_SUFFIX)
    path = folder / f"{checkpoint}{CHECKPOINT_SUFFIX}"
    if not path.is_file():
        raise ExamError(f"no checkpoint {path}")
    settings = read_config(run_dir / "config.yaml")
    level1, trainer = settings_of(settings.level1)
    if holdout:
        sources = training_sources(settings)
        drawn = sample_regions(sources, settings.region_count, trainer.seed, holdout=True)
        regions = [(region_sim_map(sources[r.map_name].sim, r), sources[r.map_name]) for r in drawn]
    else:
        regions = training_regions(settings, trainer.seed)
    if not regions:
        raise ExamError("the maps of the run give no region")
    return measure(
        [sim for sim, _ in regions],
        level1,
        load_params(path),
        kits=kits,
        setups=setups,
        skill=skill,
        checkpoint=checkpoint,
        tables_for=explosive_tables_for(level1, regions),
    )


def report_bytes(document: Mapping[str, Any]) -> bytes:
    return dumps(document)


__all__ = [
    "SCHEMA_NAME",
    "SCHEMA_VERSION",
    "Pair",
    "correlation",
    "measure",
    "measure_run",
    "parse_kit",
    "report",
    "report_bytes",
    "step_zero_value",
]
