"""The per-frame renderer as it drew before the static layers were cached: the pixel reference for the tests."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from mapgen.sim.map import SimMap
from mapgen.sim.record import ANGLE_STEPS
from mapgen.sim.render import (
    AREA_EDGE,
    AREA_FILL,
    BACKGROUND,
    CONE_HALF_ANGLE,
    CONE_RANGE,
    DEAD_COLOUR,
    DEATH_MARK_TICKS,
    MAX_SIZE,
    MIN_SIZE,
    OBJECTIVE_COLOURS,
    TEAM_COLOURS,
    View,
)
from mapgen.sim.workload import WorkloadError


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
            f"alive {int(alive[i].sum())}/{len(teams)}  flags: "
            + (
                ",".join(
                    n for n, on in zip(("stall", "idle", "camping", "impossible"), record["flags"], strict=True) if on
                )
                or "none"
            ),
            fill=(230, 230, 230, 255),
        )
        frames.append(image)
    return frames
