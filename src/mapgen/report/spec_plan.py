"""Plan pictures drawn from a map spec: one top-down PNG per stage, with no build or nav mesh needed.

Each picture shows the rooms and yards (rooms filled, yards outlined only), the openings in their
walls, the cover, the stage's capture zone or cache, both teams' spawn zones and the ring points.
Output is byte-identical for the same spec: the size is fixed, the font is the one Pillow bundles,
the drawing order is fixed and the PNG carries no metadata.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from PIL import Image, ImageDraw, ImageFont

from mapgen.spec.lint import shared_wall
from mapgen.spec.model import Box, Spec
from mapgen.spec.ring import objective_point, spawn_rings

SIZE: Final = 1200
MARGIN: Final = 50
BACKGROUND: Final = (24, 26, 30)
ROOM_FILL: Final = (52, 58, 70)
WALL_COLOR: Final = (200, 200, 205)
OPENING_COLOR: Final = (90, 200, 255)
COVER_COLOR: Final = (150, 110, 70)
OBJECTIVE_COLOR: Final = (255, 60, 60)
ATTACKER_COLOR: Final = (60, 220, 90)
DEFENDER_COLOR: Final = (255, 140, 40)
RING_COLOR: Final = (255, 255, 255)
TEXT_COLOR: Final = (240, 240, 240)


def _bounds(spec: Spec) -> tuple[float, float, float, float]:
    boxes = [a.box for a in spec.areas]
    if not boxes:
        return 0.0, 0.0, 1.0, 1.0
    return (
        float(min(b.min[0] for b in boxes)),
        float(min(b.min[1] for b in boxes)),
        float(max(b.max[0] for b in boxes)),
        float(max(b.max[1] for b in boxes)),
    )


def render_spec_plan(spec: Spec, stage_index: int) -> Image.Image:
    """The picture of the stage at `stage_index` (0-based) of the spec."""
    stage = spec.stages[stage_index]
    x0, y0, x1, y1 = _bounds(spec)
    scale = (SIZE - 2 * MARGIN) / max(x1 - x0, y1 - y0, 1.0)

    def point(x: float, y: float) -> tuple[float, float]:
        return MARGIN + (x - x0) * scale, SIZE - MARGIN - (y - y0) * scale

    def rect(box: Box) -> tuple[float, float, float, float]:
        left, bottom = point(box.min[0], box.min[1])
        right, top = point(box.max[0], box.max[1])
        return left, top, right, bottom

    image = Image.new("RGB", (SIZE, SIZE), BACKGROUND)
    draw = ImageDraw.Draw(image, "RGBA")
    font = ImageFont.load_default(18)
    by_id = {a.id: a for a in spec.areas}
    for area in sorted(spec.areas, key=lambda a: (a.min[2], a.id)):
        fill = ROOM_FILL if area.kind == "room" else None
        draw.rectangle(rect(area.box), fill=fill, outline=WALL_COLOR, width=2)
        left, top, _, _ = rect(area.box)
        draw.text((left + 4, top + 4), area.id, fill=TEXT_COLOR, font=font)
    for opening in sorted(spec.openings, key=lambda o: o.id):
        first = by_id.get(opening.between[0])
        second = by_id.get(opening.between[1])
        if first is None or second is None:
            continue
        wall = shared_wall(first.box, second.box)
        if wall is None:
            continue
        along = (wall.start + opening.offset, wall.start + opening.offset + opening.width)
        n = wall.normal
        ends = sorted((first.min[n], first.box.max[n], second.min[n], second.box.max[n]))
        edge = (ends[1] + ends[2]) / 2
        a, b = (along[0], edge), (along[1], edge)
        if wall.along == 0:
            p, q = point(a[0], a[1]), point(b[0], b[1])
        else:
            p, q = point(a[1], a[0]), point(b[1], b[0])
        draw.line((p, q), fill=OPENING_COLOR, width=6)
    for cover in sorted(spec.cover, key=lambda c: c.id):
        draw.rectangle(rect(cover.box), fill=COVER_COLOR)
    for spawn, color, name in (
        (stage.attackers, ATTACKER_COLOR, "attackers"),
        (stage.defenders, DEFENDER_COLOR, "defenders"),
    ):
        if spawn is not None:
            draw.rectangle(rect(spawn.zone), fill=(*color, 70), outline=color, width=3)
            left, top, _, _ = rect(spawn.zone)
            draw.text((left + 4, top + 4), name, fill=color, font=font)
    goal = stage.objective
    if goal is not None and goal.kind == "capture" and goal.zone is not None:
        draw.rectangle(rect(goal.zone), fill=(*OBJECTIVE_COLOR, 70), outline=OBJECTIVE_COLOR, width=3)
    centre = objective_point(stage)
    if centre is not None:
        cx, cy = point(centre[0], centre[1])
        draw.ellipse((cx - 9, cy - 9, cx + 9, cy + 9), outline=OBJECTIVE_COLOR, width=4)
        for ring in spawn_rings(spec).get(stage.id, []):
            rx, ry = point(ring[0], ring[1])
            draw.ellipse((rx - 5, ry - 5, rx + 5, ry + 5), fill=RING_COLOR)
    draw.text((10, 10), f"{spec.map.name} stage {stage_index + 1}: {stage.id}", fill=TEXT_COLOR, font=font)
    return image


def write_spec_plans(spec: Spec, out: Path, prefix: str = "") -> list[Path]:
    """Writes `<prefix>plan-stage-<n>.png` (n from 1) for every stage into `out` and returns the paths."""
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index in range(len(spec.stages)):
        target = out / f"{prefix}plan-stage-{index + 1}.png"
        render_spec_plan(spec, index).save(target, format="PNG", compress_level=6)
        paths.append(target)
    return paths


__all__ = ["render_spec_plan", "write_spec_plans"]
