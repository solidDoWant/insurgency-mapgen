"""Adversarial co-evolution of the scripted policies, on the CPU.

Two populations, attackers and defenders, evolve against each other. A genome is a vector of the level-2
(team commander, `ScriptedParams`) and level-1 (skills, `SkillParams`) parameters of one side, each inside its
bounds (`bounds`). The human-likeness limits (`mapgen.sim.limits`) are never part of a genome: the skills and
motor control cut every request to them, whatever the genome says. The simulator's calibrated parameters (the
engagement model, the game settings) are fixed for the whole run.

Each generation scores one population at a time. A genome plays simulated rounds, through the layered policies
(`mapgen.sim.layered`), on every map against a sample of opponents: about `HALL_SHARE` of them are champions from
the other side's *hall of fame* (so a population cannot cycle by forgetting an old strategy), the rest are members
of the other side's current population. scipy's `differential_evolution` makes one generation of the search
(`maxiter=1`, started from the current population). The best genome of each population joins the hall of fame
every generation.

A *MAP-Elites archive* keeps the best genome of each style cell. Attackers are binned by route spread, aggression
and group size; defenders by hold radius, rotation time and the health at which they fall back. Every axis has
three bins; the edges are in `STYLE_EDGES`.

The score of a match is the attackers' share of the objectives taken, with a small term for the survivors; the
defenders' score is one minus it. Every random choice has a seed derived from the run seed, so the same seed, maps
and settings give the same JSON bytes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy.optimize import differential_evolution

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.checkpoint import CheckpointRules
from mapgen.sim.core import AgentSpec, Batch
from mapgen.sim.drive import PolicyDriver
from mapgen.sim.layered import LayeredAttackerFactory, LayeredDefenderFactory
from mapgen.sim.map import SimMap, SimMapError, build_sim_map, read_sim_map
from mapgen.sim.routes import ScriptedParams
from mapgen.sim.settings import ROUND_SERVER
from mapgen.sim.skill_params import BOUNDS as SKILL_BOUNDS
from mapgen.sim.skill_params import SkillParams

SCHEMA_VERSION: Final = 1
ATTACK: Final = 2
DEFEND: Final = 3
SIDES: Final = {ATTACK: "attackers", DEFEND: "defenders"}
# The share of a genome's opponents drawn from the other side's hall of fame.
HALL_SHARE: Final = 0.2
HALL_SIZE: Final = 20
# The weight of the survivors in the score; the rest is the share of objectives taken.
SURVIVOR_WEIGHT: Final = 0.3
# Differential evolution needs at least this many members.
MIN_POPULATION: Final = 5

# Level-2 parameters in a genome: name -> (lowest, highest). `group_size` is rounded when a genome is decoded.
ATTACK_LEVEL2: Final[dict[str, tuple[float, float]]] = {
    "spread": (0.0, 1.0),
    "aggression": (0.0, 1.0),
    "group_size": (1.0, 6.0),
    "spacing_seconds": (0.5, 6.0),
    "calm_seconds": (1.0, 10.0),
}
DEFEND_LEVEL2: Final[dict[str, tuple[float, float]]] = {
    "hold_radius": (200.0, 1000.0),
    "rotate_seconds": (5.0, 60.0),
}
LEVEL2: Final = {ATTACK: ATTACK_LEVEL2, DEFEND: DEFEND_LEVEL2}
# The three style axes of each side, and the two edges between its three bins (low, mid, high).
STYLE_AXES: Final = {
    ATTACK: ("spread", "aggression", "group_size"),
    DEFEND: ("hold_radius", "rotate_seconds", "fall_back_health"),
}
STYLE_EDGES: Final[dict[str, tuple[float, float]]] = {
    "spread": (0.33, 0.67),
    "aggression": (0.33, 0.67),
    "group_size": (2.5, 4.5),
    "hold_radius": (467.0, 733.0),
    "rotate_seconds": (23.0, 41.0),
    "fall_back_health": (33.0, 67.0),
}
BIN_NAMES: Final = ("low", "mid", "high")

Vector = npt.NDArray[np.float64]
Genes = Sequence[float] | Vector


class EvolveError(ValueError):
    """The settings or the maps cannot be evolved on."""


def names(side: int) -> tuple[str, ...]:
    """The parameters of a side's genome, in vector order: level 2, then level 1."""
    return (*LEVEL2[side], *(f.name for f in fields(SkillParams)))


def bounds(side: int) -> list[tuple[float, float]]:
    return [{**LEVEL2[side], **SKILL_BOUNDS}[n] for n in names(side)]


def default_vector(side: int) -> Vector:
    defaults = {**vars(ScriptedParams()), **vars(SkillParams())}
    return np.array([defaults[n] for n in names(side)], dtype=np.float64)


def genome_vector(side: int, genome: Mapping[str, float]) -> Vector:
    """The vector of a genome given by parameter name; every name must be present and inside its bounds."""
    expected = names(side)
    if set(genome) != set(expected):
        raise EvolveError(f"a {SIDES[side]} genome has exactly the parameters {', '.join(expected)}")
    vector = np.array([genome[n] for n in expected], dtype=np.float64)
    if not np.all(np.isfinite(vector)):
        raise EvolveError("a genome parameter is not a finite number")
    for n, value, (low, high) in zip(expected, vector, bounds(side), strict=True):
        if not low <= value <= high:
            raise EvolveError(f"{n} is {value}, outside {low} to {high}")
    return vector


def clip(side: int, vector: Genes) -> Vector:
    lows, highs = zip(*bounds(side), strict=True)
    clipped: Vector = np.clip(np.asarray(vector, dtype=np.float64), lows, highs)
    return clipped


def decode(side: int, vector: Genes) -> tuple[ScriptedParams, SkillParams]:
    """The commander and skill parameters of a genome, cut to the bounds."""
    values = dict(zip(names(side), (float(v) for v in clip(side, vector)), strict=True))
    skill_values = {f.name: values[f.name] for f in fields(SkillParams)}
    level2 = {n: values[n] for n in LEVEL2[side]}
    if "group_size" in level2:
        level2["group_size"] = round(level2["group_size"])
    return ScriptedParams(**level2), SkillParams(**skill_values).clamped()  # type: ignore[arg-type]


def style(side: int, vector: Genes) -> tuple[str, str, str]:
    """The style cell of a genome: the bin name of each of its side's three style axes."""
    values = dict(zip(names(side), (float(v) for v in clip(side, vector)), strict=True))
    out = []
    for axis in STYLE_AXES[side]:
        low, high = STYLE_EDGES[axis]
        v = values[axis]
        out.append(BIN_NAMES[0 if v < low else 1 if v < high else 2])
    return out[0], out[1], out[2]


def cell_key(side: int, vector: Genes) -> str:
    return ",".join(f"{a}={b}" for a, b in zip(STYLE_AXES[side], style(side, vector), strict=True))


@dataclass(frozen=True)
class EvolveMap:
    """A map to play on, with the collision mesh its sight rays use."""

    name: str
    sim_map: SimMap
    mesh: CollisionMesh


@dataclass(frozen=True)
class EvolveSettings:
    seed: int = 1
    population: int = 8
    generations: int = 4
    # Opponents each genome plays on each map in a generation.
    opponents: int = 5
    # Simulated rounds in one match.
    rounds: int = 2
    # Agents on each side.
    side_size: int = 6
    time_limit: float = ROUND_SERVER.round_time


def _derive(*parts: int) -> int:
    return int(np.random.SeedSequence(list(parts)).generate_state(1)[0])


def play_match(item: EvolveMap, attackers: Genes, defenders: Genes, settings: EvolveSettings, seed: int) -> float:
    """The attackers' score in simulated rounds of the first stage's spawns on one map."""
    sim = item.sim_map
    stage = sim.stages[0]
    if stage.attacker_spawn is None or stage.defender_spawn is None:
        raise EvolveError(f"{item.name}: the first stage has no spawn zones")
    n = settings.side_size
    a_areas, d_areas = stage.attacker_spawn.nav_areas, stage.defender_spawn.nav_areas
    agents = [AgentSpec(ATTACK, ((a_areas[i % len(a_areas)],),)) for i in range(n)] + [
        AgentSpec(DEFEND, ((d_areas[i % len(d_areas)],),)) for i in range(n)
    ]
    a_params, a_skills = decode(ATTACK, attackers)
    d_params, d_skills = decode(DEFEND, defenders)
    rules = CheckpointRules(sim)
    driver = PolicyDriver(
        sim,
        {ATTACK: LayeredAttackerFactory(a_params, a_skills), DEFEND: LayeredDefenderFactory(d_params, d_skills)},
        rules,
    )
    batch = Batch(
        sim,
        agents,
        seed=seed,
        rounds=settings.rounds,
        time_limit=settings.time_limit,
        hooks=(driver, rules),
        ends_on_arrival=False,
        mesh=item.mesh,
    )
    batch.run()
    taken = (~np.isnan(rules.stage_done)).sum(axis=1) / len(sim.stages)
    alive = batch.alive.astype(np.float64)
    survivors = 0.5 + 0.5 * (alive[:, :n].mean(axis=1) - alive[:, n:].mean(axis=1))
    return float(((1 - SURVIVOR_WEIGHT) * taken + SURVIVOR_WEIGHT * survivors).mean())


def _score(
    maps: Sequence[EvolveMap],
    side: int,
    vector: Genes,
    opponents: Sequence[Vector],
    settings: EvolveSettings,
    *,
    seed: int,
) -> float:
    """The mean score of one genome of `side` over every map and opponent; higher is better."""
    total, count = 0.0, 0
    for m, item in enumerate(maps):
        for o, opponent in enumerate(opponents):
            match_seed = _derive(seed, m, o)
            if side == ATTACK:
                total += play_match(item, vector, opponent, settings, match_seed)
            else:
                total += 1.0 - play_match(item, opponent, vector, settings, match_seed)
            count += 1
    return total / count


def _initial(side: int, settings: EvolveSettings) -> Vector:
    rng = np.random.default_rng(_derive(settings.seed, side, 0))
    lows, highs = (np.array(x) for x in zip(*bounds(side), strict=True))
    members: Vector = lows + rng.random((settings.population, len(lows))) * (highs - lows)
    members[0] = clip(side, default_vector(side))
    return members


def _sample(rng: np.random.Generator, current: Vector, hall: Sequence[Vector], count: int) -> list[Vector]:
    """`count` opponents: a fixed share from the hall of fame (when it has champions), the rest from the population."""
    from_hall = min(count, max(1, round(count * HALL_SHARE))) if hall else 0
    picked = [hall[int(i)] for i in rng.integers(len(hall), size=from_hall)] if from_hall else []
    picked += [current[int(i)] for i in rng.integers(len(current), size=count - from_hall)]
    return picked


def _entry(generation: int, side: int, vector: Genes, fitness: float) -> dict[str, object]:
    return {
        "generation": generation,
        "side": SIDES[side],
        "fitness": fitness,
        "cell": cell_key(side, vector),
        "genome": {n: float(v) for n, v in zip(names(side), clip(side, vector), strict=True)},
    }


Progress = Callable[[int, int], None]


def evolve(
    maps: Sequence[EvolveMap], settings: EvolveSettings, progress: Progress | None = None
) -> dict[str, dict[str, object]]:
    """Run the co-evolution; the result holds the `archive`, `hall_of_fame` and `summary` documents."""
    if not maps:
        raise EvolveError("co-evolution needs at least one map")
    if settings.population < MIN_POPULATION:
        raise EvolveError(f"the population must have at least {MIN_POPULATION} genomes")
    if min(settings.generations, settings.opponents, settings.rounds, settings.side_size) < 1:
        raise EvolveError("generations, opponents, rounds and side size must each be at least 1")
    population = {s: _initial(s, settings) for s in SIDES}
    hall: dict[int, list[dict[str, object]]] = {s: [] for s in SIDES}
    hall_vectors: dict[int, list[Vector]] = {s: [] for s in SIDES}
    archive: dict[int, dict[str, dict[str, object]]] = {s: {} for s in SIDES}
    history: list[dict[str, object]] = []
    for generation in range(1, settings.generations + 1):
        record: dict[str, object] = {"generation": generation}
        for side in SIDES:
            other = DEFEND if side == ATTACK else ATTACK
            rng = np.random.default_rng(_derive(settings.seed, side, generation, 1))
            opponents = _sample(rng, population[other], hall_vectors[other], settings.opponents)
            round_seed = _derive(settings.seed, side, generation, 2)

            def objective(
                x: Vector, side: int = side, opponents: list[Vector] = opponents, round_seed: int = round_seed
            ) -> float:
                return -_score(maps, side, x, opponents, settings, seed=round_seed)

            result = differential_evolution(
                objective,
                bounds(side),
                init=population[side],
                maxiter=1,
                polish=False,
                seed=_derive(settings.seed, side, generation, 3),
                updating="immediate",
                workers=1,
            )
            population[side] = np.array(result.population)
            fitness = -np.array(result.population_energies)
            for vector, value in zip(population[side], fitness, strict=True):
                key = cell_key(side, vector)
                held = archive[side].get(key)
                if held is None or float(value) > float(held["fitness"]):  # type: ignore[arg-type]
                    archive[side][key] = _entry(generation, side, vector, float(value))
            best = int(np.argmax(fitness))
            champion = population[side][best]
            hall[side].append(_entry(generation, side, champion, float(fitness[best])))
            hall_vectors[side].append(champion.copy())
            del hall[side][:-HALL_SIZE], hall_vectors[side][:-HALL_SIZE]
            record[SIDES[side]] = float(fitness[best])
        history.append(record)
        if progress is not None:
            progress(generation, settings.generations)
    return {
        "archive": {
            "schema": {"name": "sim-evolve-archive", "version": SCHEMA_VERSION},
            "cells": {SIDES[s]: [archive[s][k] for k in sorted(archive[s])] for s in SIDES},
        },
        "hall_of_fame": {
            "schema": {"name": "sim-evolve-hall-of-fame", "version": SCHEMA_VERSION},
            "champions": {SIDES[s]: hall[s] for s in SIDES},
        },
        "summary": {
            "schema": {"name": "sim-evolve-summary", "version": SCHEMA_VERSION},
            "settings": {
                "seed": settings.seed,
                "population": settings.population,
                "generations": settings.generations,
                "opponents": settings.opponents,
                "rounds": settings.rounds,
                "side_size": settings.side_size,
                "time_limit": settings.time_limit,
                "hall_share": HALL_SHARE,
                "hall_size": HALL_SIZE,
            },
            "maps": sorted(m.name for m in maps),
            "style_edges": {k: list(v) for k, v in sorted(STYLE_EDGES.items())},
            "history": history,
            "archive_cells": {SIDES[s]: len(archive[s]) for s in SIDES},
        },
    }


def write_documents(documents: dict[str, dict[str, object]], out_dir: Path) -> list[Path]:
    """Write `archive.json`, `hall-of-fame.json` and `summary.json` through the shared writer."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for key, name in (("archive", "archive.json"), ("hall_of_fame", "hall-of-fame.json"), ("summary", "summary.json")):
        path = out_dir / name
        path.write_bytes(dumps(documents[key]))
        paths.append(path)
    return paths


def load_maps(cache: Path, corpus: Path, stock: Sequence[str], generated: Sequence[Path]) -> list[EvolveMap]:
    """The stock maps in the sim cache (all of them when `stock` is empty) and the generated BSPs, with ray sight."""
    names = list(stock) or sorted(p.name.removesuffix(".simmap.json") for p in cache.glob("*.simmap.json"))
    loaded: list[EvolveMap] = []
    try:
        for name in names:
            sim = read_sim_map(cache / f"{name}.simmap.json", corpus / name / f"{name}.bsp")
            loaded.append(with_rays(sim))
        for bsp in generated:
            loaded.append(with_rays(build_sim_map(bsp)))
    except (SimMapError, OSError, ValueError, KeyError) as error:
        raise EvolveError(str(error)) from error
    return loaded


def with_rays(sim: SimMap) -> EvolveMap:
    mesh = sim.collision_mesh()
    return EvolveMap(sim.map_name, sim if sim.ray_visibility is not None else sim.with_ray_visibility(mesh), mesh)
