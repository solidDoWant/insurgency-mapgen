"""Play rounds with the scripted JAX policies and draw an animated top-down replay of some of them.

`play` runs the batch on the JAX core (`jax.default_backend()` picks the device) and returns the
round summary. `record_round` plays one round again, tick by tick, with recording on: the same
seed and round index give the same round, so the batch is not slowed down. The record is plain
JSON (`sim_record`); `draw_frames` and `write_replay` draw the video from it alone.

Agents have no facing in the simulator. The drawn facing is the direction to the agent's aim
target when it has one, else its last movement, else its last facing; the cone is a drawing aid.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from PIL import Image, ImageDraw

from mapgen.analyze.output import dumps
from mapgen.sim.core import TICK, AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules, JaxEngagement, JaxPolicies
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.map import SimMap
from mapgen.sim.workload import Scenario, WorkloadError

SUMMARY_SCHEMA: Final = "sim_play"
RECORD_SCHEMA: Final = "sim_record"
SCHEMA_VERSION: Final = 1
POSITION_DIGITS: Final = 1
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

    def orders(self, name: str, fill: int) -> np.ndarray[Any, Any]:
        """The last order `name` of each agent of round 0 (`fill` for agents with none), from the policy hook."""
        own = self.batch.hook_state[0]
        out = np.full(len(self.batch.agents), fill, dtype=np.int64)
        for team, players in self.policies._players.items():
            out[players] = own[f"{name}.{team}"][0]
        return out

    def summary_rounds(self) -> list[dict[str, Any]]:
        played = self.batch.document()["rounds"]
        ruled = self.rules.document(self.batch)["rounds"]
        assert isinstance(played, list)
        assert isinstance(ruled, list)
        rounds = []
        for r, (a, b) in enumerate(zip(played, ruled, strict=True)):
            rounds.append(
                {
                    "round": b["round"],
                    "outcome": b["outcome"],
                    "ended_at": b["ended_at"],
                    "stages_done": b["stages_done"],
                    "alive_at_end": [bool(x) for x in self.batch.alive[r]],
                    "positions_at_end": [
                        [round(float(v), POSITION_DIGITS) for v in p[:2]] for p in self.batch.positions[r]
                    ],
                    "agents": [{"agent": x["agent"], "team": x["team"]} for x in a["agents"]],
                }
            )
        return rounds


def _check(scenario: Scenario, rounds: int) -> None:
    if rounds < 1:
        raise WorkloadError("rounds must be at least 1")
    if scenario.sim_map.ray_visibility is None:
        raise WorkloadError("the simulator map has no ray matrix; pass --bsp once to compute it")


def play(scenario: Scenario, *, seed: int, rounds: int) -> dict[str, Any]:
    """Play `rounds` rounds as one batch and return the summary document."""
    _check(scenario, rounds)
    run = _Play(scenario, seed=seed, rounds=rounds, first_round=0)
    run.batch.run()
    return {
        "schema": {"name": SUMMARY_SCHEMA, "version": SCHEMA_VERSION},
        "map": scenario.sim_map.map_name,
        "seed": seed,
        "time_limit": scenario.time_limit,
        "rounds": run.summary_rounds(),
    }


def record_round(scenario: Scenario, *, seed: int, round_index: int) -> dict[str, Any]:
    """Play round `round_index` of `seed` again, one tick at a time, and return its per-tick record."""
    _check(scenario, 1)
    if round_index < 0:
        raise WorkloadError("a round index is not negative")
    run = _Play(scenario, seed=seed, rounds=1, first_round=round_index)
    batch = run.batch
    stage_hook = batch.hooks.index(run.rules)

    def frame() -> dict[str, Any]:
        fire = run.orders("fire", 0)
        aim = run.orders("aim_agent", -1)
        alive = batch.alive[0]
        return {
            "tick": batch.tick,
            "stage": int(batch.hook_state[stage_hook]["stage"][0]),
            "progress": round(float(batch.hook_state[stage_hook]["progress"][0]), 3),
            "alive": [bool(x) for x in alive],
            "positions": [[round(float(v), POSITION_DIGITS) for v in p[:2]] for p in batch.positions[0]],
            "aim": [int(a) if f and live else -1 for a, f, live in zip(aim, fire, alive, strict=True)],
        }

    ticks = [frame()]
    while not batch.finished:
        batch.step()
        ticks.append(frame())
    deaths = [
        {"tick": b["tick"], "agent": a}
        for prev, b in itertools.pairwise(ticks)
        for a, (was, now) in enumerate(zip(prev["alive"], b["alive"], strict=True))
        if was and not now
    ]
    summary = run.summary_rounds()[0]
    return {
        "schema": {"name": RECORD_SCHEMA, "version": SCHEMA_VERSION},
        "map": scenario.sim_map.map_name,
        "seed": seed,
        "round": round_index,
        "tick_seconds": TICK,
        "teams": [int(t) for t in batch.team],
        "attacking_team": run.attackers,
        "outcome": summary["outcome"],
        "ended_at": summary["ended_at"],
        "stages_done": summary["stages_done"],
        "alive_at_end": summary["alive_at_end"],
        "positions_at_end": summary["positions_at_end"],
        "deaths": deaths,
        "ticks": ticks,
    }


def record_bytes(records: Sequence[dict[str, Any]]) -> bytes:
    return dumps({"schema": {"name": RECORD_SCHEMA + "s", "version": SCHEMA_VERSION}, "records": list(records)})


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


def _facings(record: dict[str, Any]) -> list[list[float]]:
    """The drawn facing, in degrees, of each agent at each tick."""
    ticks = record["ticks"]
    facing = [0.0] * len(record["teams"])
    out = []
    previous = ticks[0]["positions"]
    for t in ticks:
        for a, pos in enumerate(t["positions"]):
            target = t["aim"][a]
            if target >= 0:
                dx, dy = t["positions"][target][0] - pos[0], t["positions"][target][1] - pos[1]
            else:
                dx, dy = pos[0] - previous[a][0], pos[1] - previous[a][1]
            if dx or dy:
                facing[a] = math.degrees(math.atan2(dy, dx))
        previous = t["positions"]
        out.append(list(facing))
    return out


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
    facings = _facings(record)
    ticks = record["ticks"]
    chosen = sorted({*range(0, len(ticks), step), len(ticks) - 1})
    marks = {d["agent"]: d["tick"] for d in record["deaths"]}
    frames = []
    for i in chosen:
        t = ticks[i]
        image = base.copy()
        draw = ImageDraw.Draw(image, "RGBA")
        for s, stage in enumerate(sim_map.stages):
            if stage.objective is None or s < t["stage"] - 1:
                continue
            x, y = view.point(stage.objective.position[0], stage.objective.position[1])
            colour = OBJECTIVE_COLOURS[0 if s >= t["stage"] else 1]
            r = 14 * size / 512
            draw.ellipse((x - r, y - r, x + r, y + r), outline=colour, width=max(1, size // 256))
            if s == t["stage"]:
                draw.pieslice(
                    (x - r, y - r, x + r, y + r), -90, -90 + 360 * min(1.0, t["progress"]), fill=(*colour, 160)
                )
        for a, team in enumerate(record["teams"]):
            colour = TEAM_COLOURS[0 if team == record["attacking_team"] else 1]
            x, y = view.point(*t["positions"][a])
            if t["alive"][a]:
                reach = CONE_RANGE * view.scale
                angle = -facings[i][a]
                draw.pieslice(
                    (x - reach, y - reach, x + reach, y + reach),
                    angle - CONE_HALF_ANGLE,
                    angle + CONE_HALF_ANGLE,
                    fill=(*colour, 50),
                )
                if t["aim"][a] >= 0:
                    tx, ty = view.point(*t["positions"][t["aim"][a]])
                    draw.line((x, y, tx, ty), fill=(255, 255, 255, 220), width=max(1, size // 256))
                r = 5 * size / 512
                draw.ellipse((x - r, y - r, x + r, y + r), fill=colour)
            elif a in marks and ticks[i]["tick"] - marks[a] < 30:
                r = 7 * size / 512
                draw.line((x - r, y - r, x + r, y + r), fill=DEAD_COLOUR, width=max(2, size // 200))
                draw.line((x - r, y + r, x + r, y - r), fill=DEAD_COLOUR, width=max(2, size // 200))
        _legend(ImageDraw.Draw(image), view)
        seconds = t["tick"] * record["tick_seconds"]
        draw.text(
            (view.pad, 4),
            f"round {record['round']}  {seconds:6.1f} s  stage {t['stage'] + 1}  alive "
            f"{sum(t['alive'])}/{len(t['alive'])}",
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
    """The rounds named by `--replay-rounds`: a comma list of round indexes, each below `total`."""
    try:
        rounds = sorted({int(part) for part in text.split(",") if part.strip()})
    except ValueError as error:
        raise WorkloadError(f"--replay-rounds is a comma list of round numbers, not {text!r}") from error
    if not rounds or rounds[0] < 0 or rounds[-1] >= total:
        raise WorkloadError(f"--replay-rounds must name rounds from 0 to {total - 1}")
    return rounds


def run(
    scenario: Scenario,
    *,
    seed: int,
    rounds: int,
    replay: Path | None = None,
    replay_rounds: str = "0",
    record: Path | None = None,
    size: int = 768,
    step: int = 5,
) -> bytes:
    """Play the batch, then replay the chosen rounds with recording on. Returns the summary JSON bytes.

    The replay and the record files are written when asked for. A replay file holds the chosen
    rounds one after the other.
    """
    if replay is not None and replay.suffix.lower() not in VIDEO_SUFFIXES:
        raise WorkloadError(f"the replay file must end in one of {list(VIDEO_SUFFIXES)}")
    chosen = parse_rounds(replay_rounds, rounds) if replay is not None or record is not None else []
    summary = play(scenario, seed=seed, rounds=rounds)
    if chosen:
        records = [record_round(scenario, seed=seed, round_index=r) for r in chosen]
        if record is not None:
            record.write_bytes(record_bytes(records))
        if replay is not None:
            frames = [f for item in records for f in draw_frames(scenario.sim_map, item, size=size, step=step)]
            write_replay(frames, replay)
    return dumps(summary)
