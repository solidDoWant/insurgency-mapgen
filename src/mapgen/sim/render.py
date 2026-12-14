"""Draw recorded rounds as a top-down video: `mapgen sim render`.

A record file (`mapgen.sim.record`) and the simulator map of the run give one picture for every
`step` ticks. The picture is drawn on the CPU with Pillow. The static parts (the nav areas and the
legend) are drawn once; each frame copies that base and draws only what moves. Frames are produced
one at a time and streamed to the encoder, so a long round never sits in memory as a list of pictures.
Positions and the per-frame counts are computed as arrays before the frame loop.

Several records can be rendered at once: each record file goes to its own video, in its own process.
"""

from __future__ import annotations

import math
import multiprocessing
import os
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from PIL import Image, ImageDraw

from mapgen.sim.map import SimMap
from mapgen.sim.record import ANGLE_STEPS, read_record
from mapgen.sim.sanity import flag_names
from mapgen.sim.workload import WorkloadError
from mapgen.workerpool import kill_workers_on_failure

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
DEATH_MARK_TICKS: Final = 30  # a cross stays where an agent died for 3 game seconds
LEGEND_BAND: Final = 38  # pixels under the map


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

    def points(self, xy: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """`point` for the last axis of an array of coordinates, with the same arithmetic."""
        out = np.empty(xy.shape, dtype=np.float64)
        out[..., 0] = self.left + (xy[..., 0] - self.min_x) * self.scale
        out[..., 1] = self.pad + (self.max_y - xy[..., 1]) * self.scale
        return out


def check_video_suffix(path: Path) -> None:
    if path.suffix.lower() not in VIDEO_SUFFIXES:
        raise WorkloadError(f"the replay file must end in one of {list(VIDEO_SUFFIXES)}")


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


def _base(sim_map: SimMap, view: View) -> tuple[Image.Image, Image.Image]:
    """The nav areas, and the legend band that is pasted over the bottom of every frame."""
    image = Image.new("RGB", (view.width, view.height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    for area in sim_map.areas:
        polygon = [view.point(c[0], c[1]) for c in area.corners]
        draw.polygon(polygon, fill=AREA_FILL, outline=AREA_EDGE)
    legend = image.copy()
    _legend(ImageDraw.Draw(legend), view)
    return image, legend.crop((0, view.height - view.band, view.width, view.height))


def frame_ticks(ticks: int, step: int) -> list[int]:
    """The ticks that get a picture: the first, each `step`th, and the last."""
    return sorted({*range(0, ticks, step), ticks - 1})


def _recent_deaths(alive: np.ndarray[Any, Any], chosen: list[int]) -> np.ndarray[Any, Any]:
    """For each chosen tick and agent: did it die within the last `DEATH_MARK_TICKS` ticks (this one included)?"""
    died = np.zeros(alive.shape, dtype=np.int32)
    died[1:] = alive[:-1] & ~alive[1:]
    total = np.concatenate([np.zeros((1, alive.shape[1]), dtype=np.int32), np.cumsum(died, axis=0, dtype=np.int32)])
    ticks = np.asarray(chosen)
    return np.asarray((total[ticks + 1] - total[np.maximum(ticks - DEATH_MARK_TICKS + 1, 0)]) > 0)


def _draw_objectives(
    draw: ImageDraw.ImageDraw,
    objectives: list[tuple[int, float, float]],
    stage: int,
    progress: float,
    *,
    radius: float,
    line_width: int,
) -> None:
    """The active stage's objective (with its progress pie) and the one just taken."""
    for s, x, y in objectives:
        if s < stage - 1:
            continue
        colour = OBJECTIVE_COLOURS[0 if s >= stage else 1]
        box = (x - radius, y - radius, x + radius, y + radius)
        draw.ellipse(box, outline=colour, width=line_width)
        if s == stage:
            draw.pieslice(box, -90, -90 + 360 * min(1.0, progress), fill=(*colour, 160))


def iter_frames(sim_map: SimMap, record: dict[str, Any], *, size: int, step: int) -> Iterator[Image.Image]:
    """One picture for every `step` ticks of a record (the first tick, then each `step`th, and the last)."""
    if not MIN_SIZE <= size <= MAX_SIZE:
        raise WorkloadError(f"the picture size must be between {MIN_SIZE} and {MAX_SIZE}")
    if step < 1:
        raise WorkloadError("the frame step must be at least 1 tick")
    view = View.of(sim_map, size)
    base, legend_band = _base(sim_map, view)
    alive, aim, stages = record["alive"], record["aim"], record["stage"]
    ticks, agents = alive.shape
    chosen = frame_ticks(ticks, step)
    positions = view.points(record["positions"].astype(np.float64))
    recent = _recent_deaths(alive, chosen)
    living = alive.sum(axis=1)
    facing = (record["facing"].astype(np.float64) * (360.0 / ANGLE_STEPS))[chosen]
    progress = record["progress"].astype(np.float64)
    colours = [TEAM_COLOURS[0 if team == int(record["attacking_team"]) else 1] for team in record["team"].tolist()]
    objectives = [
        (s, *view.point(o.objective.position[0], o.objective.position[1]))
        for s, o in enumerate(sim_map.stages)
        if o.objective is not None
    ]
    reach = CONE_RANGE * view.scale
    line_width = max(1, size // 256)
    cross_width = max(2, size // 200)
    objective_radius, agent_radius, cross_radius = 14 * size / 512, 5 * size / 512, 7 * size / 512
    tick_seconds = float(record["tick_seconds"])
    round_number = int(record["round"])
    flags_text = ",".join(flag_names(record["flags"])) or "none"
    for n, i in enumerate(chosen):
        stage = int(stages[i])
        image = base.copy()
        draw = ImageDraw.Draw(image, "RGBA")
        _draw_objectives(draw, objectives, stage, float(progress[i]), radius=objective_radius, line_width=line_width)
        here = positions[i].tolist()
        angles = (-facing[n]).tolist()
        for a in range(agents):
            x, y = here[a]
            if alive[i, a]:
                angle = angles[a]
                draw.pieslice(
                    (x - reach, y - reach, x + reach, y + reach),
                    angle - CONE_HALF_ANGLE,
                    angle + CONE_HALF_ANGLE,
                    fill=(*colours[a], 50),
                )
                if aim[i, a] >= 0:
                    tx, ty = here[int(aim[i, a])]
                    draw.line((x, y, tx, ty), fill=(255, 255, 255, 220), width=line_width)
                r = agent_radius
                draw.ellipse((x - r, y - r, x + r, y + r), fill=colours[a])
            elif recent[n, a]:
                r = cross_radius
                draw.line((x - r, y - r, x + r, y + r), fill=DEAD_COLOUR, width=cross_width)
                draw.line((x - r, y + r, x + r, y - r), fill=DEAD_COLOUR, width=cross_width)
        image.paste(legend_band, (0, view.height - view.band))
        draw.text(
            (view.pad, 4),
            f"round {round_number}  {i * tick_seconds:6.1f} s  stage {stage + 1}  "
            f"alive {int(living[i])}/{agents}  flags: {flags_text}",
            fill=(230, 230, 230, 255),
        )
        yield image


def write_video(frames: Iterator[Image.Image], path: Path) -> int:
    """Write the pictures as a GIF (Pillow) or an MP4 (imageio with its bundled ffmpeg), by the file suffix.

    An MP4 is streamed to the encoder frame by frame. A GIF keeps its frames until it is saved.
    Returns the number of frames written.
    """
    check_video_suffix(path)
    first = next(frames, None)
    if first is None:
        raise WorkloadError("there is nothing to draw")
    if path.suffix.lower() == ".gif":
        rest = list(frames)
        first.save(path, save_all=True, append_images=rest, duration=1000 // FPS, loop=0)
        return 1 + len(rest)
    import imageio.v2 as imageio  # noqa: PLC0415

    # MP4 sizes must be even; the pictures are cropped by at most one pixel.
    width, height = first.size
    box = (0, 0, width - width % 2, height - height % 2)
    count = 0
    with imageio.get_writer(str(path), fps=FPS, codec="libx264", macro_block_size=2) as writer:
        for frame in (first, *frames):
            writer.append_data(np.asarray(frame.crop(box)))  # type: ignore[attr-defined]
            count += 1
    return count


@dataclass(frozen=True)
class RenderJob:
    """Record files drawn one after the other into one video."""

    records: Sequence[Path]
    video: Path


def _chain(sim_map: SimMap, records: Sequence[Path], size: int, step: int) -> Iterator[Image.Image]:
    for path in records:
        yield from iter_frames(sim_map, read_record(path), size=size, step=step)


def _render_one(job: RenderJob, sim_map: SimMap, size: int, step: int) -> int:
    return write_video(_chain(sim_map, job.records, size, step), job.video)


def render_jobs(jobs: Sequence[RenderJob], sim_map: SimMap, *, size: int, step: int, workers: int = 1) -> list[int]:
    """Render each job in a worker process (at most `workers` at a time); the frame count of each job, in order.

    The workers are spawned, not forked, because the parent may already hold JAX threads. A failure in a
    worker is raised here.
    """
    context = multiprocessing.get_context("spawn")
    with kill_workers_on_failure(
        ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs))), mp_context=context)
    ) as pool:
        futures = [pool.submit(_render_one, job, sim_map, size, step) for job in jobs]
        return [future.result() for future in futures]


def default_workers() -> int:
    return os.cpu_count() or 1
