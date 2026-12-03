"""Play rounds with the scripted JAX policies, record some of them and draw an animated top-down replay.

`play` runs the batch on the JAX core (`jax.default_backend()` picks the device) and returns the
aggregate summary, the per-round arrays and the records of the rounds in its record mask. The
records are kept on the device inside the batch's own jitted loop, so a round recorded is the same
round as in the results. `record_arrays` packs one record as compact arrays (float16 positions,
facing quantised to 16 bits, small integers for the rest) and `write_npz` writes them with fixed
zip timestamps, so the same inputs give the same bytes. `draw_frames` and `write_replay` draw the
video from a record file alone (`read_record`).

Agents have no facing in the simulator. The recorded facing is the direction to the agent's aim
target when it has one, else its last movement, else its last facing; the cone is a drawing aid.
"""

from __future__ import annotations

import math
import sys
import time
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw

from mapgen.analyze.output import dumps
from mapgen.sim.bench import summary_block
from mapgen.sim.checkpoint import OUTCOMES
from mapgen.sim.core import TICK, AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules, JaxEngagement, JaxPolicies
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.map import SimMap
from mapgen.sim.workload import RoundResults, Scenario, WorkloadError, summarize

SUMMARY_SCHEMA: Final = "sim_play"
RECORD_SCHEMA: Final = "sim_record"
SCHEMA_VERSION: Final = 2
RECORD_VERSION: Final = 3
ANGLE_STEPS: Final = 1 << 16  # facing in [0, 360) degrees, quantised to a uint16
ZIP_TIME: Final = (1980, 1, 1, 0, 0, 0)  # the earliest zip time, so the bytes do not depend on the clock
MIN_SIZE: Final = 64
MAX_SIZE: Final = 4096
CONE_HALF_ANGLE: Final = 30.0
CONE_RANGE: Final = 600.0  # game units
BACKGROUND: Final = (24, 26, 30)
AREA_FILL: Final = (52, 56, 64)
AREA_EDGE: Final = (78, 84, 94)
TEAM_COLOURS: Final = ((235, 120, 60), (70, 150, 235))  # attackers, defenders
DEAD_COLOUR: Final = (150, 150, 150)
OBJECTIVE_COLOURS: Final = ((240, 200, 60), (90, 200, 120))  # active, taken
VIDEO_SUFFIXES: Final = (".mp4", ".gif")
FPS: Final = 10
PHASES: Final = ("simulate", "summarise", "record", "render")
DEATH_MARK_TICKS: Final = 30  # a cross stays where an agent died for 3 game seconds
LEGEND_BAND: Final = 38  # pixels under the map


class _Play:
    """The batch of a scenario with its hooks, built once for each batch."""

    def __init__(self, scenario: Scenario, *, seed: int, rounds: int, first_round: int) -> None:
        sim = scenario.sim_map
        attackers = int(sim.attacking_team or 0)
        others = sorted({t for t in scenario.teams if t != attackers})
        if not others:
            raise WorkloadError("the scenario needs defenders")
        defenders = others[0]
        agents = [AgentSpec(t, ((s,),)) for t, s in zip(scenario.teams, scenario.spawns, strict=True)]
        self.attackers = attackers
        self.policies: JaxPolicies = scripted_policies(sim, attackers=attackers, defenders=defenders)
        self.rules = JaxCheckpointRules(sim, scenario.settings)
        self.batch = JaxBatch(
            sim,
            agents,
            seed=seed,
            rounds=rounds,
            first_round=first_round,
            time_limit=scenario.time_limit,
            hooks=(self.policies, JaxEngagement(scenario.weapons, scenario.params), self.rules),
            ends_on_arrival=False,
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
        )


@dataclass(frozen=True)
class Rounds:
    """What each round of a batch ended with. Times are game seconds, NaN when it did not happen."""

    outcome: npt.NDArray[np.int64]  # index into `mapgen.sim.checkpoint.OUTCOMES`
    ended_at: npt.NDArray[np.float64]
    stage_done: npt.NDArray[np.float64]  # R x S
    alive_at_end: npt.NDArray[np.bool_]  # R x A
    positions_at_end: npt.NDArray[np.float32]  # R x A x 2

    def results(self) -> RoundResults:
        return RoundResults(self.outcome, self.ended_at, self.stage_done)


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
) -> tuple[dict[str, Any], dict[str, np.ndarray[Any, Any]], dict[int, dict[str, np.ndarray[Any, Any]]]]:
    """Play `rounds` rounds as one batch; return the summary, the per-round arrays and the records.

    `record` names the rounds to record; they are recorded inside the batch's own run, and the
    third value maps each of them to its `record_arrays`. When `timings` is given, it gets the
    seconds of the `simulate` and `summarise` phases.

    The arrays are `outcome`, `ended_at`, `stage_done`, `alive_at_end`, `positions_at_end` and `team`.
    """
    _check(scenario, rounds)
    chosen = sorted(set(record))
    if chosen and (chosen[0] < 0 or chosen[-1] >= rounds):
        raise WorkloadError(f"the recorded rounds must be from 0 to {rounds - 1}")
    run = _Play(scenario, seed=seed, rounds=rounds, first_round=0)
    mask = np.zeros(rounds, dtype=bool)
    mask[chosen] = True
    start = time.perf_counter()
    frames = run.batch.run(record=mask, probe=_probe(run))
    simulated = time.perf_counter()
    results = run.results()
    summary = summarize(results.results())
    attackers_won = int((results.outcome == OUTCOMES.index("attackers_win")).sum())
    document = {
        "schema": {"name": SUMMARY_SCHEMA, "version": SCHEMA_VERSION},
        "map": scenario.sim_map.map_name,
        "seed": seed,
        "time_limit": scenario.time_limit,
        "rounds": rounds,
        "summary": {**summary_block(summary), "attackers_win_rate": attackers_won / rounds},
        "outcomes": {name: int((results.outcome == i).sum()) for i, name in enumerate(OUTCOMES)},
    }
    arrays = {
        "outcome": results.outcome,
        "ended_at": results.ended_at,
        "stage_done": results.stage_done,
        "alive_at_end": results.alive_at_end,
        "positions_at_end": results.positions_at_end,
        "team": np.asarray(run.batch.team, dtype=np.int64),
    }
    records = {}
    if frames is not None:
        ended = run.batch.state["ended_tick"]
        for column, r in enumerate(chosen):
            one = {name: value[: int(ended[r]) + 1, column] for name, value in frames.items()}
            records[r] = record_arrays(scenario, run, one, seed=seed, round_index=r, results=results)
    if timings is not None:
        timings["simulate"] = simulated - start
        timings["summarise"] = time.perf_counter() - simulated
    return document, arrays, records


def _probe(run: _Play) -> Any:
    """What a recorded round keeps after each tick: stage, capture progress, alive, positions, fire target."""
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
            "aim": jnp.where((fire != 0) & alive, aim, -1),
        }

    return probe


def facings(positions: npt.NDArray[np.floating[Any]], aim: npt.NDArray[np.integer[Any]]) -> npt.NDArray[np.float64]:
    """The facing in degrees of each agent at each tick (T x A), from the positions (T x A x 2) and aim targets.

    Towards the aim target when there is one, else along the last movement, else the last facing (0 at first).
    """
    ticks, count = aim.shape
    xy = positions.astype(np.float64)
    target = np.take_along_axis(xy, np.maximum(aim, 0)[:, :, None], axis=1) - xy
    moved = np.diff(xy, axis=0, prepend=xy[:1])
    delta = np.where((aim >= 0)[:, :, None], target, moved)
    turns = (delta[:, :, 0] != 0) | (delta[:, :, 1] != 0)
    angle = np.degrees(np.arctan2(delta[:, :, 1], delta[:, :, 0]))
    last = np.maximum.accumulate(np.where(turns, np.arange(ticks)[:, None], -1), axis=0)
    return np.where(last >= 0, angle[np.maximum(last, 0), np.arange(count)[None, :]], 0.0)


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
    angle = np.mod(facings(positions, aim), 360.0)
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
    }


def write_npz(path: Path, arrays: dict[str, np.ndarray[Any, Any]]) -> None:
    """Write `arrays` as an `.npz` that `numpy.load` reads, with the same bytes for the same arrays.

    `numpy.savez` stamps each member with the clock; this writes the members in name order with a fixed time.
    """
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(arrays):
            info = zipfile.ZipInfo(f"{name}.npy", date_time=ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            with archive.open(info, "w", force_zip64=True) as member:
                np.lib.format.write_array(member, np.asarray(arrays[name]), allow_pickle=False)


def read_record(path: Path) -> dict[str, np.ndarray[Any, Any]]:
    """A record file's arrays, checked for the schema name and version."""
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {name: loaded[name] for name in loaded.files}
    if "schema" not in arrays or str(arrays["schema"]) != RECORD_SCHEMA:
        raise WorkloadError(f"{path} is not a {RECORD_SCHEMA} file")
    if "version" not in arrays or int(arrays["version"]) != RECORD_VERSION:
        raise WorkloadError(f"{path} is not version {RECORD_VERSION} of {RECORD_SCHEMA}")
    return arrays


def record_path(base: Path, round_index: int) -> Path:
    """The record file of a round: `BASE.round-N.npz` beside the run's other output."""
    return base.with_name(f"{base.name}.round-{round_index}.npz")


@dataclass(frozen=True)
class View:
    """Where the map's areas fall in the picture.

    The picture is `width` pixels wide. The map keeps its aspect ratio and fills the width (or, for a
    tall map, the `size` height limit), centred. Under the map is a band for the legend, so the
    height follows the map. Both sizes are even for the MP4 encoder.
    """

    scale: float
    min_x: float
    max_y: float
    pad: float
    left: float
    width: int
    height: int
    band: int

    @classmethod
    def of(cls, sim_map: SimMap, size: int) -> View:
        xs = [c[0] for a in sim_map.areas for c in a.corners]
        ys = [c[1] for a in sim_map.areas for c in a.corners]
        pad = size * 0.04
        band = LEGEND_BAND
        dx, dy = max(max(xs) - min(xs), 1.0), max(max(ys) - min(ys), 1.0)
        scale = min((size - 2 * pad) / dx, max(size - 2 * pad - band, 1.0) / dy)
        width = size - size % 2
        height = math.ceil(2 * pad + dy * scale + band)
        height += height % 2
        left = (width - dx * scale) / 2
        return cls(scale, min(xs), max(ys), pad, left, width, height, band)

    def point(self, x: float, y: float) -> tuple[float, float]:
        return self.left + (x - self.min_x) * self.scale, self.pad + (self.max_y - y) * self.scale


def _legend(draw: ImageDraw.ImageDraw, view: View) -> None:
    """Colour keys in the band under the map: teams, the death cross and the objective circles."""
    top = view.height - view.band
    text = (230, 230, 230)
    draw.rectangle((0, top, view.width, view.height), fill=BACKGROUND)  # hides the cones that reach into it
    x, y = view.pad, top + 4
    for i, (colour, label) in enumerate(
        ((TEAM_COLOURS[0], "attackers"), (TEAM_COLOURS[1], "defenders"), (DEAD_COLOUR, "death"))
    ):
        cx, cy = x + 5, y + 6
        if i < 2:
            draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill=colour)
        else:
            draw.line((cx - 4, cy - 4, cx + 4, cy + 4), fill=colour, width=2)
            draw.line((cx - 4, cy + 4, cx + 4, cy - 4), fill=colour, width=2)
        draw.text((x + 14, y), label, fill=text)
        x += 14 + 6 * len(label) + 12
    x, y = view.pad, top + 20
    for colour, label in ((OBJECTIVE_COLOURS[0], "objective (active)"), (OBJECTIVE_COLOURS[1], "objective (taken)")):
        draw.ellipse((x + 1, y + 2, x + 9, y + 10), outline=colour, width=2)
        draw.text((x + 14, y), label, fill=text)
        x += 14 + 6 * len(label) + 12


def _base(sim_map: SimMap, view: View) -> Image.Image:
    image = Image.new("RGB", (view.width, view.height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    for area in sim_map.areas:
        polygon = [view.point(c[0], c[1]) for c in area.corners]
        draw.polygon(polygon, fill=AREA_FILL, outline=AREA_EDGE)
    return image


def draw_frames(sim_map: SimMap, record: dict[str, Any], *, size: int, step: int) -> list[Image.Image]:
    """One picture for every `step` ticks of a record (the first tick, then each `step`th, and the last)."""
    if not MIN_SIZE <= size <= MAX_SIZE:
        raise WorkloadError(f"the picture size must be between {MIN_SIZE} and {MAX_SIZE}")
    if step < 1:
        raise WorkloadError("the frame step must be at least 1 tick")
    view = View.of(sim_map, size)
    base = _base(sim_map, view)
    positions = record["positions"].astype(np.float64)
    alive, aim, stages = record["alive"], record["aim"], record["stage"]
    progress = record["progress"].astype(np.float64)
    facing = record["facing"].astype(np.float64) * (360.0 / ANGLE_STEPS)
    teams = record["team"].tolist()
    attacking = int(record["attacking_team"])
    died = np.zeros_like(alive)
    died[1:] = alive[:-1] & ~alive[1:]
    ticks = len(alive)
    chosen = sorted({*range(0, ticks, step), ticks - 1})
    frames = []
    for i in chosen:
        stage = int(stages[i])
        image = base.copy()
        draw = ImageDraw.Draw(image, "RGBA")
        for s, objective_stage in enumerate(sim_map.stages):
            if objective_stage.objective is None or s < stage - 1:
                continue
            x, y = view.point(objective_stage.objective.position[0], objective_stage.objective.position[1])
            colour = OBJECTIVE_COLOURS[0 if s >= stage else 1]
            r = 14 * size / 512
            draw.ellipse((x - r, y - r, x + r, y + r), outline=colour, width=max(1, size // 256))
            if s == stage:
                draw.pieslice(
                    (x - r, y - r, x + r, y + r), -90, -90 + 360 * min(1.0, float(progress[i])), fill=(*colour, 160)
                )
        recent = died[max(0, i - DEATH_MARK_TICKS + 1) : i + 1].any(axis=0)
        for a, team in enumerate(teams):
            colour = TEAM_COLOURS[0 if team == attacking else 1]
            x, y = view.point(*positions[i, a])
            if alive[i, a]:
                reach = CONE_RANGE * view.scale
                angle = -facing[i, a]
                draw.pieslice(
                    (x - reach, y - reach, x + reach, y + reach),
                    angle - CONE_HALF_ANGLE,
                    angle + CONE_HALF_ANGLE,
                    fill=(*colour, 50),
                )
                if aim[i, a] >= 0:
                    tx, ty = view.point(*positions[i, int(aim[i, a])])
                    draw.line((x, y, tx, ty), fill=(255, 255, 255, 220), width=max(1, size // 256))
                r = 5 * size / 512
                draw.ellipse((x - r, y - r, x + r, y + r), fill=colour)
            elif recent[a]:
                r = 7 * size / 512
                draw.line((x - r, y - r, x + r, y + r), fill=DEAD_COLOUR, width=max(2, size // 200))
                draw.line((x - r, y + r, x + r, y - r), fill=DEAD_COLOUR, width=max(2, size // 200))
        _legend(ImageDraw.Draw(image), view)
        seconds = i * float(record["tick_seconds"])
        draw.text(
            (view.pad, 4),
            f"round {int(record['round'])}  {seconds:6.1f} s  stage {stage + 1}  "
            f"alive {int(alive[i].sum())}/{len(teams)}",
            fill=(230, 230, 230, 255),
        )
        frames.append(image)
    return frames


def write_replay(frames: Sequence[Image.Image], path: Path) -> None:
    """Write the pictures as a GIF (Pillow) or an MP4 (imageio with its bundled ffmpeg), by the file suffix."""
    suffix = path.suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raise WorkloadError(f"the replay file must end in one of {list(VIDEO_SUFFIXES)}")
    if not frames:
        raise WorkloadError("there is nothing to draw")
    if suffix == ".gif":
        frames[0].save(path, save_all=True, append_images=list(frames[1:]), duration=1000 // FPS, loop=0)
        return
    import imageio.v2 as imageio  # noqa: PLC0415

    # MP4 sizes must be even; the pictures are cropped by at most one pixel.
    width, height = frames[0].size
    with imageio.get_writer(str(path), fps=FPS, codec="libx264", macro_block_size=2) as writer:
        for frame in frames:
            writer.append_data(  # type: ignore[attr-defined]
                np.asarray(frame.crop((0, 0, width - width % 2, height - height % 2)))
            )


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
) -> bytes:
    """Play the batch, recording the rounds of `record_rounds` in it. Returns the summary JSON bytes.

    `rounds_file` gets the per-round arrays as an `.npz`. Each recorded round is written to
    `record_path(record_base, round)`. With `replay`, the recorded rounds (round 0 when none are
    named) are drawn from their record files, one after the other.
    """
    if replay is not None and replay.suffix.lower() not in VIDEO_SUFFIXES:
        raise WorkloadError(f"the replay file must end in one of {list(VIDEO_SUFFIXES)}")
    if record_rounds is None and replay is not None:
        record_rounds = "0"
    chosen = [] if record_rounds is None else parse_rounds(record_rounds, rounds)
    if chosen and record_base is None:
        raise WorkloadError("recorded rounds need a folder and a file name to be written to")
    timings: dict[str, float] = {}
    summary, arrays, records = play(scenario, seed=seed, rounds=rounds, record=chosen, timings=timings)
    if rounds_file is not None:
        summary = {**summary, "rounds_file": rounds_file.name}
        write_npz(rounds_file, arrays)
    if record_base is not None and records:
        start = time.perf_counter()
        paths = [record_path(record_base, r) for r in chosen]
        for r, path in zip(chosen, paths, strict=True):
            write_npz(path, records[r])
        summary = {**summary, "record_files": [path.name for path in paths]}
        timings["record"] = time.perf_counter() - start
        if replay is not None:
            start = time.perf_counter()
            frames = [
                f for path in paths for f in draw_frames(scenario.sim_map, read_record(path), size=size, step=step)
            ]
            write_replay(frames, replay)
            timings["render"] = time.perf_counter() - start
    print(timing_line(timings), file=sys.stderr, flush=True)
    return dumps(summary)


def timing_line(timings: dict[str, float]) -> str:
    """One line for stderr: the device JAX runs on and the seconds of each phase that ran."""
    import jax  # noqa: PLC0415

    phases = ", ".join(f"{name} {timings[name]:.1f} s" for name in PHASES if name in timings)
    return f"play: device {jax.default_backend()}; {phases}"
