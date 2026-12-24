"""Play rounds with the scripted JAX policies and record some of them for `mapgen.sim.render` to draw.

`play` runs the batch on the JAX core (`jax.default_backend()` picks the device) and returns the
aggregate summary, the per-round arrays and the records of the rounds in its record mask. The
records are kept on the device inside the batch's own jitted loop, so a round recorded is the same
round as in the results. `record_arrays` packs one record as compact arrays (float16 positions,
facing quantised to 16 bits, small integers for the rest) and `write_npz` writes them with fixed
zip timestamps, so the same inputs give the same bytes (`mapgen.sim.record`). `mapgen.sim.render` draws
the video from a record file alone.

Every bot moves through the motor under the scripted level 0 (`mapgen.sim.level0hook.Level0Hook`), as in the
environments of levels 1 and 2. With a collision mesh (`with_mesh`) the bots move against its walls and floors,
see through its open space only and lose health in a fall. The recorded facing is the yaw of the bot's view.
"""

from __future__ import annotations

import secrets
import sys
import time
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.bench import summary_block
from mapgen.sim.borderledges import without_border_ledges
from mapgen.sim.checkpoint import OUTCOMES
from mapgen.sim.constants import TICK
from mapgen.sim.hullfield import PAD, build_field, mesh_triangles
from mapgen.sim.hullroutes import with_hull_links
from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules, JaxEngagement, JaxPolicies
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.kits import attacker_weapons, defender_weapons, kit_guns
from mapgen.sim.level0hook import Level0Hook, latency_steps
from mapgen.sim.level0order import ORDER_LATENCY
from mapgen.sim.map import SimMap
from mapgen.sim.record import ANGLE_STEPS, RECORD_SCHEMA, RECORD_VERSION, record_path, write_npz
from mapgen.sim.regions import MESH_SUFFIX, area_bounds, read_mesh, refuse_stale_export
from mapgen.sim.sanity import (
    DEFAULT_RECORD_FLAGGED_MAX,
    DEFAULT_SANITY,
    JaxSanity,
    RoundFlags,
    SanitySettings,
    flags_block,
)
from mapgen.sim.spawnplaces import spawning
from mapgen.sim.workload import RoundResults, Scenario, WorkloadError, summarize

SUMMARY_SCHEMA: Final = "sim_play"
SCHEMA_VERSION: Final = 6
PHASES: Final = ("simulate", "compile", "run", "summarise", "record", "render")
# Seeds `run` takes, and draws when none is given: below 2**32. With 64-bit types off, as this project
# runs JAX, `jax.random.PRNGKey` keeps only the low 32 bits of a wider seed, so two wider seeds could
# give the same rounds.
SEED_BITS: Final = 32


def draw_seed() -> int:
    """A seed from the operating system's entropy, in the range `run` takes."""
    return secrets.randbits(SEED_BITS)


def check_seed(seed: int) -> None:
    """Refuse a seed outside 0 to 2**SEED_BITS - 1."""
    if not 0 <= seed < 2**SEED_BITS:
        raise WorkloadError(f"the seed must be from 0 to {2**SEED_BITS - 1}, not {seed}")


def played_mesh(sim: SimMap, map_path: Path, bsp: Path | None, *, allow_stale: bool = False) -> CollisionMesh | None:
    """The collision mesh the bots of the map file `map_path` move against: from the BSP `bsp` when given (with its
    static props), else the mesh that
    `mapgen sim export-regions` saved beside the map file, else None.
    An export that other code wrote is refused, unless `allow_stale`."""
    if bsp is not None:
        return sim.collision_mesh(player_clip=True)
    saved = map_path.with_name(f"{sim.map_name}{MESH_SUFFIX}")
    if not saved.is_file():
        return None
    if not allow_stale:
        refuse_stale_export(map_path.parent, [sim.map_name])
    return read_mesh(saved)


def with_mesh(scenario: Scenario, mesh: CollisionMesh, cache: Path | None = None) -> Scenario:
    """`scenario` played on `mesh`: with the hull field of the whole map, and its routes without the links the
    player's hull cannot pass (kept in the folder `cache`, `mapgen.sim.hullroutes.with_hull_links`)."""
    sim = scenario.sim_map
    bounds = np.array([area_bounds(area) for area in sim.areas], np.float64)
    heights = [corner[2] for area in sim.areas for corner in area.corners]
    box = np.concatenate([bounds[:, :2].min(axis=0) - PAD, bounds[:, 2:].max(axis=0) + PAD])
    span = (min(heights) - PAD * 4, max(heights) + PAD * 4)
    field = build_field(mesh_triangles(mesh), box, span)
    linked = without_border_ledges(with_hull_links(sim, mesh, cache), mesh, cache)
    return replace(scenario, sim_map=linked, hull_field=field)


class _Play:
    """The batch of a scenario with its hooks, built once for each batch."""

    def __init__(
        self, scenario: Scenario, *, seed: int, rounds: int, first_round: int, sanity: SanitySettings = DEFAULT_SANITY
    ) -> None:
        sim = scenario.sim_map
        attackers = int(sim.attacking_team or 0)
        others = sorted({t for t in scenario.teams if t != attackers})
        if not others:
            raise WorkloadError("the scenario needs defenders")
        defenders = others[0]
        agents = self._agents(scenario)
        self.attackers = attackers
        self.policies: JaxPolicies = scripted_policies(sim, attackers=attackers, defenders=defenders)
        self.rules = JaxCheckpointRules(sim, scenario.settings)
        self.sanity = JaxSanity(sanity)
        field = scenario.hull_field
        self.motor = Level0Hook(
            self.policies,
            attackers,
            None,
            (),
            scripted_teams=(attackers, defenders),
            latency=latency_steps(ORDER_LATENCY, TICK),
            knobs=scenario.agent_knobs(),
            field=field,
        )
        self.batch = JaxBatch(
            sim,
            agents,
            seed=seed,
            rounds=rounds,
            first_round=first_round,
            time_limit=scenario.time_limit,
            hooks=(self.motor, self._engagement(scenario), self.rules, self.sanity),
            ends_on_arrival=False,
            # As in level 2: with a mesh the eye line in it is the wall test, without one the map's ray matrix is.
            hull_field=field,
            coarse_sight=field is None,
        )

    @staticmethod
    def _agents(scenario: Scenario) -> list[AgentSpec]:
        """The agents at the spawn points of the first stage; one whose spawn is outside its zone starts there."""
        first = scenario.sim_map.stages[0]
        zones = {z.team: z for z in (first.attacker_spawn, first.defender_spawn) if z is not None}
        inside = {t: iter(spawning(scenario.sim_map, z, t, scenario.teams.count(t))) for t, z in zones.items()}
        return [
            next(inside[t]) if t in zones and s in zones[t].nav_areas else AgentSpec(t, ((s,),))
            for t, s in zip(scenario.teams, scenario.spawns, strict=True)
        ]

    @staticmethod
    def _engagement(scenario: Scenario) -> JaxEngagement:
        """The engagement model, with each agent's own reaction time from its level-0 knobs and the gun of its slot in
        the engine baselines (`mapgen.sim.kits`)."""
        reactions = [k.reaction_time for k in scenario.agent_knobs()] if scenario.level0 else None
        attacks = scenario.attackers
        weapons = np.empty(len(attacks), dtype=object)
        weapons[attacks] = attacker_weapons(int(attacks.sum()))
        weapons[~attacks] = defender_weapons(int((~attacks).sum()))
        return JaxEngagement(
            scenario.weapons,
            scenario.params,
            reactions=reactions,
            guns=kit_guns(list(weapons)),
            waited=scenario.settings.preround_time,
        )

    def results(self) -> Rounds:
        """The finished batch as arrays, one row for each round."""
        batch = self.batch
        ruled = batch.hook_state[batch.hooks.index(self.rules)]
        ended_ticks = batch.state["ended_tick"].astype(np.int64)
        done_ticks = ruled["stage_done"].astype(np.int64)
        return Rounds(
            outcome=ruled["outcome"].astype(np.int64),
            ended_at=np.where(ended_ticks < 0, np.nan, ended_ticks * TICK),
            stage_done=np.where(done_ticks < 0, np.nan, done_ticks * TICK),
            alive_at_end=np.asarray(batch.alive, dtype=np.bool_),
            positions_at_end=np.asarray(batch.positions[:, :, :2], dtype=np.float32),
            flags=RoundFlags.of(batch.hook_state[batch.hooks.index(self.sanity)]),
        )


@dataclass(frozen=True)
class Rounds:
    """What each round of a batch ended with. Times are game seconds, NaN when it did not happen."""

    outcome: npt.NDArray[np.int64]  # index into `mapgen.sim.checkpoint.OUTCOMES`
    ended_at: npt.NDArray[np.float64]
    stage_done: npt.NDArray[np.float64]  # R x S
    alive_at_end: npt.NDArray[np.bool_]  # R x A
    positions_at_end: npt.NDArray[np.float32]  # R x A x 2
    flags: RoundFlags

    def results(self) -> RoundResults:
        return RoundResults(self.outcome, self.ended_at, self.stage_done, self.flags)


def play_rounds(scenario: Scenario, *, seed: int, rounds: int, first_round: int) -> RoundResults:
    """Play `rounds` rounds from round `first_round` as one batch, as `play` does; return their results."""
    _check(scenario, rounds)
    run = _Play(scenario, seed=seed, rounds=rounds, first_round=first_round)
    run.batch.run()
    return run.results().results()


def _check(scenario: Scenario, rounds: int) -> None:
    if rounds < 1:
        raise WorkloadError("rounds must be at least 1")
    if scenario.sim_map.ray_visibility is None:
        raise WorkloadError("the simulator map has no ray matrix; pass --bsp once to compute it")


def play(
    scenario: Scenario,
    *,
    seed: int,
    rounds: int,
    record: Sequence[int] = (),
    timings: dict[str, float] | None = None,
    sanity: SanitySettings = DEFAULT_SANITY,
    record_flagged_max: int = 0,
) -> tuple[dict[str, Any], dict[str, np.ndarray[Any, Any]], dict[int, dict[str, np.ndarray[Any, Any]]]]:
    """Play `rounds` rounds as one batch; return the summary, the per-round arrays and the records.

    `record` names the rounds to record; they are recorded inside the batch's own run, and the
    third value maps each of them to its `record_arrays`. When `timings` is given, it gets the
    seconds of the `simulate` and `summarise` phases, and `simulate` split into `compile` (tracing
    and compiling the batch loop, 0 when a loop kept from an earlier batch is used) and `run`.

    The summary carries the level-0 knobs of every agent (`level0`, in agent order) and the sanity flags of
    the rounds (`mapgen.sim.sanity`). The first
    `record_flagged_max` flagged rounds, by round index, are recorded too. The flags are known only
    when the batch ends, so those rounds are played again with the record mask set; a round does not
    depend on the batch, so the second run gives the same results.

    The arrays are `outcome`, `ended_at`, `stage_done`, `alive_at_end`, `positions_at_end` and `team`.
    """
    _check(scenario, rounds)
    chosen = sorted(set(record))
    if chosen and (chosen[0] < 0 or chosen[-1] >= rounds):
        raise WorkloadError(f"the recorded rounds must be from 0 to {rounds - 1}")
    run = _Play(scenario, seed=seed, rounds=rounds, first_round=0, sanity=sanity)
    mask = np.zeros(rounds, dtype=bool)
    mask[chosen] = True
    start = time.perf_counter()
    frames = run.batch.run(record=mask, probe=_probe(run), probe_key=_probe_key(run))
    results = run.results()
    compiled = run.batch.compile_seconds
    extra = [int(r) for r in results.flags.flagged()[: max(record_flagged_max, 0)] if int(r) not in chosen]
    if extra:
        chosen = sorted({*chosen, *extra})
        del run, frames  # free the first batch's device buffers before the second is built
        run = _Play(scenario, seed=seed, rounds=rounds, first_round=0, sanity=sanity)
        mask[chosen] = True
        frames = run.batch.run(record=mask, probe=_probe(run), probe_key=_probe_key(run))
        results = run.results()
        compiled += run.batch.compile_seconds
    simulated = time.perf_counter()
    summary = summarize(results.results())
    attackers_won = int((results.outcome == OUTCOMES.index("attackers_win")).sum())
    document = {
        "schema": {"name": SUMMARY_SCHEMA, "version": SCHEMA_VERSION},
        "map": scenario.sim_map.map_name,
        "seed": seed,
        "time_limit": scenario.time_limit,
        "rounds": rounds,
        "level0": [knobs.as_dict() for knobs in scenario.agent_knobs()],
        "summary": {**summary_block(summary), "attackers_win_rate": attackers_won / rounds},
        "flags": flags_block(results.flags, sanity),
        # Friendly kills by cause; the simulator's explosives come with their own cause.
        "friendly_kills": {"weapon": int(results.flags.friendly.sum())},
        "outcomes": {name: int((results.outcome == i).sum()) for i, name in enumerate(OUTCOMES)},
    }
    arrays = {
        "outcome": results.outcome,
        "ended_at": results.ended_at,
        "stage_done": results.stage_done,
        "alive_at_end": results.alive_at_end,
        "positions_at_end": results.positions_at_end,
        "team": np.asarray(run.batch.team, dtype=np.int64),
        "flags": results.flags.flags,
    }
    records = {}
    if frames is not None:
        ended = run.batch.state["ended_tick"]
        for column, r in enumerate(chosen):
            one = {name: value[: int(ended[r]) + 1, column] for name, value in frames.items()}
            records[r] = record_arrays(scenario, run, one, seed=seed, round_index=r, results=results)
    if timings is not None:
        timings["simulate"] = simulated - start
        timings["compile"] = compiled
        timings["run"] = simulated - start - compiled
        timings["summarise"] = time.perf_counter() - simulated
    return document, arrays, records


def _probe_key(run: _Play) -> Hashable:
    """What `_probe(run)` reads as Python values: the rules hook's index and each team's players."""
    players = tuple((team, tuple(int(p) for p in ids)) for team, ids in sorted(run.policies._players.items()))
    return ("play", run.batch.hooks.index(run.rules), len(run.batch.agents), players)


def _probe(run: _Play) -> Any:
    """What a recorded round keeps after each tick: stage, capture progress, alive, positions, yaw, fire target."""
    stage_hook = run.batch.hooks.index(run.rules)
    count = len(run.batch.agents)

    def orders(own: dict[str, Any], name: str, fill: int) -> Any:
        out = jnp.full(count, fill, dtype=jnp.int32)
        for team, players in run.policies._players.items():
            out = out.at[jnp.asarray(players)].set(own[f"{name}.{team}"].astype(jnp.int32))
        return out

    def probe(core: dict[str, Any], own: list[dict[str, Any]]) -> dict[str, Any]:
        alive = core["alive"]
        fire = orders(own[0], "fire", 0)
        aim = orders(own[0], "aim_agent", -1)
        return {
            "stage": own[stage_hook]["stage"],
            "progress": own[stage_hook]["progress"],
            "alive": alive,
            "positions": core["positions"][:, :2],
            "yaw": core["view"][:, 0],
            "aim": jnp.where((fire != 0) & alive, aim, -1),
        }

    return probe


def record_arrays(
    scenario: Scenario,
    run: _Play,
    frames: dict[str, np.ndarray[Any, Any]],
    *,
    seed: int,
    round_index: int,
    results: Rounds,
) -> dict[str, np.ndarray[Any, Any]]:
    """One recorded round as compact arrays, first axis ticks (entry 0 is the state before the first tick)."""
    count = len(run.batch.agents)
    if count > np.iinfo(np.int8).max:
        raise WorkloadError(f"a record holds at most {np.iinfo(np.int8).max} agents")
    positions = frames["positions"].astype(np.float32)
    aim = frames["aim"].astype(np.int8)
    # A bot has no view before its first tick: it starts with that tick's.
    yaw = frames["yaw"].astype(np.float64)
    angle = np.mod(np.where(np.isnan(yaw), yaw[min(1, len(yaw) - 1)], yaw), 360.0)
    quantised = np.mod(np.round(angle * (ANGLE_STEPS / 360.0)), ANGLE_STEPS).astype(np.uint16)
    done = run.batch.hook_state[run.batch.hooks.index(run.rules)]["stage_done"][round_index]
    return {
        "schema": np.asarray(RECORD_SCHEMA),
        "version": np.asarray(RECORD_VERSION, dtype=np.int16),
        "map": np.asarray(scenario.sim_map.map_name),
        "seed": np.asarray(seed, dtype=np.int64),
        "round": np.asarray(round_index, dtype=np.int32),
        "tick_seconds": np.asarray(TICK, dtype=np.float32),
        "team": np.asarray(run.batch.team, dtype=np.int8),
        "attacking_team": np.asarray(run.attackers, dtype=np.int8),
        "outcome": np.asarray(results.outcome[round_index], dtype=np.int8),
        "ended_tick": np.asarray(run.batch.state["ended_tick"][round_index], dtype=np.int32),
        "stage_done_tick": np.asarray(done, dtype=np.int32),
        "stage": frames["stage"].astype(np.int8),
        "progress": frames["progress"].astype(np.float16),
        "alive": frames["alive"].astype(np.bool_),
        "positions": positions.astype(np.float16),
        "facing": quantised,
        "aim": aim,
        "flags": results.flags.flags[round_index].astype(np.bool_),
    }


def parse_rounds(text: str, total: int) -> list[int]:
    """The rounds named by `--record-rounds`: a comma list of round indexes, each below `total`."""
    try:
        rounds = sorted({int(part) for part in text.split(",") if part.strip()})
    except ValueError as error:
        raise WorkloadError(f"--record-rounds is a comma list of round numbers, not {text!r}") from error
    if not rounds or rounds[0] < 0 or rounds[-1] >= total:
        raise WorkloadError(f"--record-rounds must name rounds from 0 to {total - 1}")
    return rounds


def run(
    scenario: Scenario,
    *,
    seed: int,
    rounds: int,
    rounds_file: Path | None = None,
    record_rounds: str | None = None,
    record_base: Path | None = None,
    replay: Path | None = None,
    size: int = 768,
    step: int = 5,
    sanity: SanitySettings = DEFAULT_SANITY,
    record_flagged_max: int = DEFAULT_RECORD_FLAGGED_MAX,
) -> bytes:
    """Play the batch, recording the rounds of `record_rounds` in it. Returns the summary JSON bytes.

    `rounds_file` gets the per-round arrays as an `.npz`. Each recorded round is written to
    `record_path(record_base, round)`. With `replay`, the recorded rounds (round 0 when none are
    named) are drawn from their record files, one after the other, by `mapgen.sim.render` in a worker process.
    The first `record_flagged_max` flagged rounds are recorded as well when there is a place to write
    them, and are not drawn.
    """
    from mapgen.sim.render import RenderJob, check_video_suffix, render_jobs  # noqa: PLC0415

    check_seed(seed)
    if replay is not None:
        check_video_suffix(replay)
    if record_rounds is None and replay is not None:
        record_rounds = "0"
    chosen = [] if record_rounds is None else parse_rounds(record_rounds, rounds)
    if chosen and record_base is None:
        raise WorkloadError("recorded rounds need a folder and a file name to be written to")
    timings: dict[str, float] = {}
    summary, arrays, records = play(
        scenario,
        seed=seed,
        rounds=rounds,
        record=chosen,
        timings=timings,
        sanity=sanity,
        record_flagged_max=record_flagged_max if record_base is not None else 0,
    )
    if rounds_file is not None:
        summary = {**summary, "rounds_file": rounds_file.name}
        write_npz(rounds_file, arrays)
    if record_base is not None and records:
        start = time.perf_counter()
        recorded = sorted(records)
        paths = {r: record_path(record_base, r) for r in recorded}
        for r, path in paths.items():
            write_npz(path, records[r])
        summary = {**summary, "record_files": [paths[r].name for r in recorded]}
        timings["record"] = time.perf_counter() - start
        if replay is not None:
            start = time.perf_counter()
            render_jobs([RenderJob([paths[r] for r in chosen], replay)], scenario.sim_map, size=size, step=step)
            timings["render"] = time.perf_counter() - start
    print(timing_line(timings, seed), file=sys.stderr, flush=True)
    return dumps(summary)


def timing_line(timings: dict[str, float], seed: int) -> str:
    """One line for stderr: the seed, the device JAX runs on and the seconds of each phase that ran."""
    import jax  # noqa: PLC0415

    phases = ", ".join(f"{name} {timings[name]:.1f} s" for name in PHASES if name in timings)
    return f"play: seed {seed}; device {jax.default_backend()}; {phases}"
