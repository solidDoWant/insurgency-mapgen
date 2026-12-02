"""Plan views: top-down PNG pictures of a map, one per checkpoint stage.

Every picture shows the nav areas shaded by height (higher areas are drawn on
top of lower ones, so floors of a multi-level map stay apart), the stage's
objective and spawn zones outlined and labelled, and any extra layers given.
The picture is drawn from the `objectives` analyzer results and the nav mesh;
nothing is computed separately.

Output is byte-identical for the same inputs: the size is fixed, the font is
the one Pillow bundles, and the drawing order is sorted.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from PIL import Image, ImageDraw, ImageFont

from mapgen.model.nav import NavMesh

IMAGE_SIZE: Final = 1600
MARGIN: Final = 60
BACKGROUND: Final = (24, 26, 30)
LOW_COLOR: Final = (40, 90, 170)
HIGH_COLOR: Final = (235, 215, 90)
OUTLINE: Final = (10, 12, 14)
OBJECTIVE_COLOR: Final = (255, 60, 60)
ATTACKER_COLOR: Final = (60, 220, 90)
DEFENDER_COLOR: Final = (255, 140, 40)
OTHER_STAGE_COLOR: Final = (130, 130, 130)
TEXT_COLOR: Final = (240, 240, 240)
FONT_SIZE: Final = 18
HEAT_CELL: Final = 64
HEAT_COLOR: Final = (255, 90, 0)
HEAT_ALPHA: Final = 200

# Bot-log event kinds and how each is drawn: (color, shape).
EVENT_STYLES: Final[Mapping[str, tuple[tuple[int, int, int], str]]] = {
    "kill": ((90, 255, 120), "circle"),
    "death": ((255, 70, 200), "cross"),
    "stuck": ((255, 255, 255), "square"),
}


class PlanError(ValueError):
    """The inputs of a plan view are not usable."""


@dataclass(frozen=True)
class Event:
    """One bot-log point."""

    kind: str
    position: tuple[float, float]
    stage: int | None


@dataclass(frozen=True)
class HeatCell:
    """Movement in one `HEAT_CELL`-unit cell, 0 to 1 of the busiest cell; `i` and `j` are cell indexes."""

    i: int
    j: int
    heat: float


@dataclass(frozen=True)
class Polyline:
    """An extra line layer (a route, say) in world coordinates, drawn on every picture."""

    label: str
    points: tuple[tuple[float, float], ...]
    color: tuple[int, int, int] = (0, 220, 255)


def read_events(path: Path) -> list[Event]:
    """Bot-log points from a JSON file: `{"events": [{"kind", "position": [x, y, z], "stage"}]}`.

    `kind` is one of kill, death, stuck; `stage` is the stage index or null."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        rows = document["events"]
        events = []
        for row in rows:
            kind = row["kind"]
            x, y = float(row["position"][0]), float(row["position"][1])
            stage = row.get("stage")
            if kind not in EVENT_STYLES or not (stage is None or isinstance(stage, int)):
                raise ValueError(f"bad event {row!r}")
            events.append(Event(kind, (x, y), stage))
    except (OSError, OverflowError, ValueError, KeyError, TypeError, IndexError) as error:
        raise PlanError(f"{path}: not a bot-log events file ({error})") from error
    return events


# Far beyond any map (cells are a few hundred units); keeps later float conversion safe.
MAX_HEAT_CELL_INDEX = 10**9


def read_heat(path: Path) -> list[HeatCell]:
    """Movement-heat cells from the events file: `{"heat": [{"cell": [i, j], "heat": 0..1}]}`; none when absent."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        cells = []
        for row in document.get("heat", []):
            i, j = int(row["cell"][0]), int(row["cell"][1])
            if abs(i) > MAX_HEAT_CELL_INDEX or abs(j) > MAX_HEAT_CELL_INDEX:
                raise ValueError(f"heat cell out of range {row!r}")
            value = float(row["heat"])
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"bad heat {row!r}")
            cells.append(HeatCell(i, j, value))
    except (OSError, OverflowError, ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
        raise PlanError(f"{path}: not a bot-log events file ({error})") from error
    return cells


class _View:
    """World (x, y in Hammer units, y up) to pixels."""

    def __init__(self, low: tuple[float, float], high: tuple[float, float]) -> None:
        span = max(high[0] - low[0], high[1] - low[1], 1.0)
        self.scale = (IMAGE_SIZE - 2 * MARGIN) / span
        self.low = low
        self.height = (high[1] - low[1]) * self.scale

    def point(self, x: float, y: float) -> tuple[float, float]:
        return (MARGIN + (x - self.low[0]) * self.scale, MARGIN + self.height - (y - self.low[1]) * self.scale)


def _lerp(t: float) -> tuple[int, int, int]:
    return (
        round(LOW_COLOR[0] + (HIGH_COLOR[0] - LOW_COLOR[0]) * t),
        round(LOW_COLOR[1] + (HIGH_COLOR[1] - LOW_COLOR[1]) * t),
        round(LOW_COLOR[2] + (HIGH_COLOR[2] - LOW_COLOR[2]) * t),
    )


def _bounds_rect(view: _View, bounds: Mapping[str, Sequence[float]]) -> tuple[float, float, float, float]:
    x0, y0 = view.point(bounds["mins"][0], bounds["maxs"][1])
    x1, y1 = view.point(bounds["maxs"][0], bounds["mins"][1])
    return (x0, y0, x1, y1)


def _label(
    draw: ImageDraw.ImageDraw,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    xy: tuple[float, float],
    text: str,
    fill: tuple[int, int, int],
) -> None:
    left, top, right, bottom = draw.textbbox(xy, text, font=font)
    draw.rectangle((left - 2, top - 2, right + 2, bottom + 2), fill=OUTLINE)
    draw.text(xy, text, font=font, fill=fill)


def _marker(draw: ImageDraw.ImageDraw, shape: str, center: tuple[float, float], color: tuple[int, int, int]) -> None:
    x, y = center
    r = 6
    if shape == "circle":
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=OUTLINE)
    elif shape == "square":
        draw.rectangle((x - r, y - r, x + r, y + r), fill=color, outline=OUTLINE)
    else:
        draw.line((x - r, y - r, x + r, y + r), fill=color, width=3)
        draw.line((x - r, y + r, x + r, y - r), fill=color, width=3)


def _zone(
    draw: ImageDraw.ImageDraw,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    view: _View,
    zone: Mapping[str, object] | None,
    *,
    title: str,
    color: tuple[int, int, int],
) -> None:
    if zone is None:
        return
    entities = zone["entities"]
    assert isinstance(entities, list)
    for entity in entities:
        if entity["bounds"] is not None:
            rect = _bounds_rect(view, entity["bounds"])
            draw.rectangle(rect, outline=color, width=3)
            _label(draw, font, (rect[0] + 4, rect[1] + 4), f"{title} {zone['name']}", color)
    points = zone["spawn_points"]
    assert isinstance(points, list)
    for p in points:
        x, y = view.point(p[0], p[1])
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color, outline=OUTLINE)


def render_plan(
    mesh: NavMesh,
    objectives: Mapping[str, object],
    stage: int,
    *,
    title: str = "",
    events: Iterable[Event] = (),
    lines: Iterable[Polyline] = (),
    heat: Iterable[HeatCell] = (),
) -> Image.Image:
    """The plan view of one stage, from the `objectives` results.

    Events for another stage are left out; events with no stage are drawn on every picture."""
    stages = objectives["stages"]
    assert isinstance(stages, list)
    if not mesh.areas:
        raise PlanError("the nav mesh has no areas")
    xs = [c[0] for a in mesh.areas for c in a.corners]
    ys = [c[1] for a in mesh.areas for c in a.corners]
    view = _View((min(xs), min(ys)), (max(xs), max(ys)))
    image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), BACKGROUND)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(FONT_SIZE)

    heights = {a.id: sum(c[2] for c in a.corners) / 4 for a in mesh.areas}
    z_low, z_high = min(heights.values()), max(heights.values())
    z_span = z_high - z_low
    for area in sorted(mesh.areas, key=lambda a: (heights[a.id], a.id)):
        t = 0.0 if z_span == 0 else (heights[area.id] - z_low) / z_span
        polygon = [view.point(c[0], c[1]) for c in area.corners]
        draw.polygon(polygon, fill=_lerp(t), outline=OUTLINE)

    for other in stages:
        if other["stage"] != stage and other["objective"] is not None:
            x, y = view.point(other["objective"]["position"][0], other["objective"]["position"][1])
            draw.ellipse((x - 8, y - 8, x + 8, y + 8), outline=OTHER_STAGE_COLOR, width=3)
            _label(
                draw,
                font,
                (x + 10, y - 10),
                f"{other['objective']['control_point']} (stage {other['stage']})",
                OTHER_STAGE_COLOR,
            )

    current = next((s for s in stages if s["stage"] == stage), None)
    if current is None:
        raise PlanError(f"no stage {stage}")
    _zone(draw, font, view, current["attacker_spawn"], title="attackers", color=ATTACKER_COLOR)
    _zone(draw, font, view, current["defender_spawn"], title="defenders", color=DEFENDER_COLOR)
    objective = current["objective"]
    if objective is not None:
        if objective["footprint"] is not None:
            draw.rectangle(_bounds_rect(view, objective["footprint"]), outline=OBJECTIVE_COLOR, width=3)
        x, y = view.point(objective["position"][0], objective["position"][1])
        draw.ellipse((x - 9, y - 9, x + 9, y + 9), outline=OBJECTIVE_COLOR, width=4)
        _label(draw, font, (x + 12, y - 28), f"{objective['kind']} {objective['control_point']}", OBJECTIVE_COLOR)

    cells = sorted(heat, key=lambda c: (c.i, c.j))
    if cells:
        layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        layer_draw = ImageDraw.Draw(layer)
        for cell in cells:
            x0, y0 = view.point(cell.i * HEAT_CELL, cell.j * HEAT_CELL)
            x1, y1 = view.point((cell.i + 1) * HEAT_CELL, (cell.j + 1) * HEAT_CELL)
            layer_draw.rectangle((x0, y1, x1, y0), fill=(*HEAT_COLOR, round(HEAT_ALPHA * cell.heat)))
        image = Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB")
        draw = ImageDraw.Draw(image)

    for line in sorted(lines, key=lambda item: item.label):
        draw.line([view.point(x, y) for x, y in line.points], fill=line.color, width=3)
    for event in sorted(events, key=lambda e: (e.kind, e.position)):
        if event.stage is None or event.stage == stage:
            color, shape = EVENT_STYLES[event.kind]
            _marker(draw, shape, view.point(*event.position), color)

    _label(draw, font, (10, 10), f"{title} stage {stage}".strip(), TEXT_COLOR)
    _legend(draw, font, z_low, z_high)
    return image


def _legend(
    draw: ImageDraw.ImageDraw, font: ImageFont.FreeTypeFont | ImageFont.ImageFont, z_low: float, z_high: float
) -> None:
    top = IMAGE_SIZE - 40
    for i in range(200):
        draw.line((10 + i, top, 10 + i, top + 12), fill=_lerp(i / 199))
    _label(draw, font, (10, top - 24), f"height {z_low:.0f} to {z_high:.0f} units", TEXT_COLOR)


def write_plans(
    mesh: NavMesh,
    objectives: Mapping[str, object],
    out: Path,
    *,
    title: str = "",
    events: Sequence[Event] = (),
    lines: Sequence[Polyline] = (),
    heat: Sequence[HeatCell] = (),
) -> list[Path]:
    """Writes `stage-<n>.png` for every stage into `out` and returns the paths."""
    stages = objectives["stages"]
    assert isinstance(stages, list)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for entry in stages:
        target = out / f"stage-{entry['stage']}.png"
        render_plan(mesh, objectives, entry["stage"], title=title, events=events, lines=lines, heat=heat).save(
            target, format="PNG", compress_level=6
        )
        paths.append(target)
    return paths
