"""How much of a setup's built-in advantage the level-1 critic's value at step 0 explains.

A setup is a region, the starts, the goals and the seed (`setup_inputs`). It may favour the first seat
or the second. The exam plays each setup twice with the two policies swapping seats, so the advantage cancels in the
score. This module keeps what the exam throws away: for the learner of a checkpoint it records the critic's value at
the first decision step of each game and the game's result, then asks whether the value tells the two games of a pair
apart the way the result does.

For a pair, `value` is the learner's mean value over its live bots and rounds at step 0, in the game where it has
the first seat minus the same in the game where it has the second, over two. `result` is the learner's score in the
first-seat game minus its score in the second-seat game, over two. Both are positive when the setup favours the
first seat. A critic that reads the setup's advantage gives a `value` that follows `result`: the report gives the
Pearson correlation `r` and `r_squared` of the two over the pairs of a group (all pairs, each region, each goal
pair, and each kit when there are several), and over all pairs after the mean of each goal pair is taken out of
both series (`within_goals`).
The critic sees its own goal and the goal pairs differ in difficulty, so every region plays every goal pair in turn
(`setup_inputs`), and the goal breakdown and `within_goals` show what is left when the goal alone is taken out.

Each seat of a setup is played `replicates` times. The replicates keep the setup's starts and change only what
happens during the rounds (`Level1Env` `play_seed`), so the spread between them is game noise and the variance split
reports the setup's share of the rest. Start advantage belongs to the setup.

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
    GOALS,
    ExamError,
    PolicyFactory,
    TablesFor,
    Task,
    _no_tables,
    _simulate,
    group_inputs,
    skill_knobs,
)
from mapgen.sim.level1learned import critic_input, network_input
from mapgen.sim.level1policy import Level1Policy

SCHEMA_NAME: Final = "level1_setup_value"
SCHEMA_VERSION: Final = 1
MIN_PAIRS: Final = 3  # fewer pairs than this give no correlation
DEFAULT_SETUPS_PER_REGION: Final = 6
DEFAULT_REPLICATES: Final = 2
DEFAULT_REGIONS: Final = 8
DIGITS: Final = 6
REPLICATE_STRIDE: Final = 7919  # added to a setup's game seed for the play seed of each replicate after the first
SEED_LIMIT: Final = 2**31 - 1
BOOTSTRAPS: Final = 1000
BOOTSTRAP_SEED: Final = 17

Kit = tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class Pair:
    """The games of one setup: what the learner's critic said at step 0 and how each game ended.

    Each seat is played once for each replicate (the same setup, starts and knobs; only the play seed changes)."""

    region: str
    kit: Kit
    goals: tuple[str, str]
    values_first: tuple[float, ...]  # the learner has the first seat
    values_second: tuple[float, ...]  # the learner has the second seat
    scores_first: tuple[float, ...]
    scores_second: tuple[float, ...]

    @property
    def value(self) -> float:
        return (float(np.mean(self.values_first)) - float(np.mean(self.values_second))) / 2.0

    @property
    def results(self) -> tuple[float, ...]:
        """The result of each replicate: the first seat's score minus the second seat's, over two."""
        return tuple((f - s) / 2.0 for f, s in zip(self.scores_first, self.scores_second, strict=True))

    @property
    def result(self) -> float:
        return float(np.mean(self.results))

    @property
    def goal_name(self) -> str:
        return f"{self.goals[0]} vs {self.goals[1]}"


def step_zero_value(net: AreaNet, params: Any, obs: Observation) -> float:
    """The mean value of the live learners over the rounds of `obs`; 0 when none is alive."""
    _, value, *_ = net.apply(params, obs.area_features, obs.area_mask, network_input(obs), critic_input(obs))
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


def setup_inputs(
    regions: Sequence[Any], config: Level1Config, group: int, seed: int
) -> tuple[Any, tuple[Task, Task], int]:
    """Setup `group`: region `group` modulo the region count, and the goal order `group` divided by the region
    count, modulo the goal orders, so each region plays every goal order in turn. The area, the urgency and the seed
    are those of `level1exam.group_inputs`."""
    sim_map, tasks, game_seed = group_inputs(regions, config, group, seed)
    if tasks[0].cache:
        return sim_map, tasks, game_seed
    first, second = GOALS[(group // len(regions)) % len(GOALS)]
    return sim_map, (replace(tasks[0], kind=first), replace(tasks[1], kind=second)), game_seed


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
    replicates: int = 1,
    skill: str = "mid",
    tables_for: TablesFor = _no_tables,
) -> list[Pair]:
    """`setups` setups of the learner against `other` with every bot in `kit`; setup `g` is on region `g` modulo the
    number of regions. Each setup is played with the seats both ways, `replicates` times with the same starts and a
    different play seed."""
    # Every bot has this one kit, so no life draws another. The network keeps its inputs.
    config = replace(config, kit=kit, drawn_kits=False, kit_budget=None, stock_team=None)
    learners, opponents = config.team_sizes()
    pairs = []
    for group in range(setups):
        sim_map, tasks, group_seed = setup_inputs(regions, config, group, seed)
        values: dict[bool, list[float]] = {False: [], True: []}
        scores: dict[bool, list[float]] = {False: [], True: []}
        for swapped in (False, True):
            mine = skill_knobs(skill, opponents if swapped else learners, group_seed)
            theirs = skill_knobs("mid", learners if swapped else opponents, group_seed + 1)
            knobs = (*theirs, *mine) if swapped else (*mine, *theirs)
            for replicate in range(replicates):
                seen: list[float] = []
                outcome = _simulate(
                    sim_map,
                    config,
                    _watching(learner, seen, net, params),
                    other,
                    tasks,
                    Level1Episode(knobs, config.settings),
                    group_seed,
                    tables_for(sim_map),
                    None,
                    swapped,
                    play_seed=None if replicate == 0 else (group_seed + replicate * REPLICATE_STRIDE) % SEED_LIMIT,
                )
                score = outcome.scores()[0]
                score = 1.0 - score if swapped else score
                if not seen:
                    raise ExamError("the learner's policy was never asked for a decision")
                values[swapped].append(seen[0])
                scores[swapped].append(float(np.mean(score)))
        pairs.append(
            Pair(
                sim_map.map_name,
                kit,
                (tasks[0].kind, tasks[1].kind),
                tuple(values[False]),
                tuple(values[True]),
                tuple(scores[False]),
                tuple(scores[True]),
            )
        )
    return pairs


def correlation(
    values: Sequence[float] | np.ndarray[Any, Any], results: Sequence[float] | np.ndarray[Any, Any]
) -> tuple[float | None, float | None]:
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


def _bootstrap(pairs: Sequence[Pair], seed: int) -> dict[str, list[float | None]]:
    """The 95% percentile interval of `r` and `r` squared over resamples of the setups (null with too few)."""
    values = np.asarray([p.value for p in pairs], np.float64)
    results = np.asarray([p.result for p in pairs], np.float64)
    rng = np.random.default_rng(np.random.SeedSequence([seed, BOOTSTRAP_SEED, len(pairs)]))
    rs = []
    for _ in range(BOOTSTRAPS):
        pick = rng.integers(0, len(pairs), len(pairs))
        r, _ = correlation(values[pick], results[pick])
        if r is not None:
            rs.append(r)
    if len(rs) < BOOTSTRAPS // 2:
        return {"r_interval": [None, None], "r_squared_interval": [None, None]}
    r_low, r_high = np.percentile(rs, [2.5, 97.5])
    squares = np.asarray(rs) ** 2
    q_low, q_high = np.percentile(squares, [2.5, 97.5])
    return {
        "r_interval": [round(float(r_low), DIGITS), round(float(r_high), DIGITS)],
        "r_squared_interval": [round(float(q_low), DIGITS), round(float(q_high), DIGITS)],
    }


def variance_split(pairs: Sequence[Pair]) -> dict[str, Any]:
    """Splits the variance of the replicate results into the setups' and the game noise (one-way analysis of
    variance over setups; replicates of a setup share its starts, so only the play differs). `noise` is the mean
    variance of a setup's replicates; `setup` is the variance of the setup means minus the noise left in them (at
    least 0). `setup_share` is `setup / (setup + noise)`. It is null with fewer than two replicates or fewer than
    two setups."""
    k = min(len(p.results) for p in pairs)
    if k < 2 or len(pairs) < 2:
        return {"replicates": k, "noise": None, "setup": None, "setup_share": None, "reliability": None}
    results = np.asarray([p.results[:k] for p in pairs], np.float64)
    noise = float(results.var(axis=1, ddof=1).mean())
    means = results.mean(axis=1)
    total_of_means = float(means.var(ddof=1))
    setup = max(total_of_means - noise / k, 0.0)
    total = setup + noise
    return {
        "replicates": k,
        "noise": round(noise, DIGITS),
        "setup": round(setup, DIGITS),
        "setup_share": round(setup / total, DIGITS) if total > 1e-12 else None,
        # The share of the variance of the setup means that is setup and not noise.
        "reliability": round(setup / total_of_means, DIGITS) if total_of_means > 1e-12 else None,
    }


def summarise(pairs: Sequence[Pair], seed: int = 0) -> dict[str, Any]:
    r, r_squared = correlation([p.value for p in pairs], [p.result for p in pairs])
    split = variance_split(pairs)
    # r squared is of the mean result, whose variance holds game noise; dividing by the reliability asks how much of
    # the setup part alone the value follows (capped at 1).
    reliability = split["reliability"]
    of_setup = None if r_squared is None or not reliability else round(min(r_squared / reliability, 1.0), DIGITS)
    return {
        "pairs": len(pairs),
        "mean_value": round(
            float(np.mean([(np.mean(p.values_first) + np.mean(p.values_second)) / 2 for p in pairs])), DIGITS
        ),
        "mean_value_difference": round(float(np.mean([p.value for p in pairs])), DIGITS),
        "mean_result": round(float(np.mean([p.result for p in pairs])), DIGITS),
        "mean_abs_result": round(float(np.mean([abs(p.result) for p in pairs])), DIGITS),
        "r": r,
        "r_squared": r_squared,
        "r_squared_of_setup_variance": of_setup,
        **(
            _bootstrap(pairs, seed)
            if r is not None
            else {"r_interval": [None, None], "r_squared_interval": [None, None]}
        ),
        "variance": split,
    }


def within_goals(pairs: Sequence[Pair]) -> dict[str, Any]:
    """`r` and `r` squared over all pairs after the mean of each goal pair is taken out of the value and the result."""
    values, results = [], []
    for goal in sorted({p.goal_name for p in pairs}):
        group = [p for p in pairs if p.goal_name == goal]
        v_mean = float(np.mean([p.value for p in group]))
        r_mean = float(np.mean([p.result for p in group]))
        values += [p.value - v_mean for p in group]
        results += [p.result - r_mean for p in group]
    r, r_squared = correlation(values, results)
    return {"pairs": len(pairs), "r": r, "r_squared": r_squared}


def kit_name(kit: Kit) -> str:
    return ",".join(f"{name}={count}" for name, count in kit)


def report(
    pairs: Sequence[Pair],
    *,
    seed: int,
    setups_per_region: int,
    replicates: int,
    checkpoint: str,
    config: Level1Config,
    skill: str,
) -> dict[str, Any]:
    """The JSON document: the summary of all pairs, of each region, of each goal pair (the seats' goals, which the
    critic sees) and, with more than one kit, of each kit (both seats hold the kit)."""
    if not pairs:
        raise ExamError("there are no pairs to report")
    regions = sorted({p.region for p in pairs})
    goals = sorted({p.goal_name for p in pairs})
    kits = sorted({kit_name(p.kit) for p in pairs})
    document: dict[str, Any] = {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "checkpoint": checkpoint,
        "stage": config.stage.name,
        "seed": seed,
        "setups_per_region": setups_per_region,
        "replicates": replicates,
        "rounds": config.rounds,
        "seconds": config.episode_seconds,
        "skill": skill,
        "all": summarise(pairs, seed),
        "by_region": {r: summarise([p for p in pairs if p.region == r], seed) for r in regions},
        "within_goals": within_goals(pairs),
        "by_goals": {g: summarise([p for p in pairs if p.goal_name == g], seed) for g in goals},
        "pairs": [
            {
                "region": p.region,
                "kit": kit_name(p.kit),
                "goals": list(p.goals),
                "values_first_seat": [round(v, DIGITS) for v in p.values_first],
                "values_second_seat": [round(v, DIGITS) for v in p.values_second],
                "scores_first_seat": list(p.scores_first),
                "scores_second_seat": list(p.scores_second),
            }
            for p in pairs
        ],
    }
    if len(kits) > 1:
        document["by_kit"] = {k: summarise([p for p in pairs if kit_name(p.kit) == k], seed) for k in kits}
    return document


def measure(
    regions: Sequence[Any],
    config: Level1Config,
    params: Any,
    *,
    net: AreaNet | None = None,
    kits: Sequence[Kit] | None = None,
    setups_per_region: int = DEFAULT_SETUPS_PER_REGION,
    replicates: int = DEFAULT_REPLICATES,
    seed: int = EXAM_SEED,
    skill: str = "mid",
    checkpoint: str = "checkpoint",
    benchmark: PolicyFactory | None = None,
    tables_for: TablesFor = _no_tables,
) -> dict[str, Any]:
    """Play `setups_per_region` seeded setups on each region, with the seats both ways and `replicates` games for
    each seat, for each kit, with the checkpoint `params` against the benchmark, and report how well the step-0 value
    follows the setup's advantage. Each region gets at least `MIN_PAIRS` setups, so each has a correlation."""
    from mapgen.sim.level1exam import scripted_benchmark  # noqa: PLC0415
    from mapgen.sim.level1trainer import policy_factory  # noqa: PLC0415

    if not regions:
        raise ExamError("the measurement needs at least one region")
    if setups_per_region < MIN_PAIRS:
        raise ExamError(f"setups_per_region must be at least {MIN_PAIRS}, or a region has no correlation")
    if replicates < 1:
        raise ExamError("replicates must be at least 1")
    net = net or AreaNet(urgency=config.urgency, guns=config.sees_guns, critic_width=config.critic_width())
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
            setups=setups_per_region * len(regions),
            seed=seed,
            replicates=replicates,
            skill=skill,
            tables_for=tables_for,
        )
    return report(
        pairs,
        seed=seed,
        setups_per_region=setups_per_region,
        replicates=replicates,
        checkpoint=checkpoint,
        config=config,
        skill=skill,
    )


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
    region_count: int = DEFAULT_REGIONS,
    setups_per_region: int = DEFAULT_SETUPS_PER_REGION,
    replicates: int = DEFAULT_REPLICATES,
    kits: Sequence[Kit] | None = None,
    holdout: bool = False,
    skill: str = "mid",
) -> dict[str, Any]:
    """Measure a checkpoint of the level-1 run folder `run_dir` (the last `level1-N` when `checkpoint` is None) on
    the first `region_count` regions that its `config.yaml` names. The default is the training regions, which the
    level-1 exam plays too; `holdout` plays the hold-out maps instead."""
    from mapgen.sim.level0tables import region_world  # noqa: PLC0415
    from mapgen.sim.level1run import explosive_tables_for, settings_of, training_regions, training_sources  # noqa: PLC0415
    from mapgen.sim.level1trainer import CHECKPOINT_DIR, CHECKPOINT_SUFFIX, load_params  # noqa: PLC0415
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
        regions = [(region_world(r, sources[r.map_name]), sources[r.map_name]) for r in drawn]
    else:
        regions = training_regions(settings, trainer.seed)
    if not regions or region_count < 1:
        raise ExamError("the run gives no region, or region_count is below 1")
    regions = regions[:region_count]
    return measure(
        [sim for sim, _ in regions],
        level1,
        load_params(path),
        kits=kits,
        setups_per_region=setups_per_region,
        replicates=replicates,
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
