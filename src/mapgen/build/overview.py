"""The in-game overview (radar) of a generated map: a top-down picture and its description file.

The game reads `resource/overviews/<map>.txt` and the texture `materials/overviews/<map>.vtf`
(with its `.vmt`). `pos_x` and `pos_y` are the world coordinates of the image's top-left corner
and `scale` is world units per pixel, so a world point (x, y) lands on pixel
((x - pos_x) / scale, (pos_y - y) / scale). The picture is drawn from the published values, so
the mapping is exact. Files are byte-identical for the same layout: fixed size, no timestamps.
"""

from __future__ import annotations

import io
import math
from typing import Final

from PIL import Image, ImageDraw
from srctools.vtf import VTF, ImageFormats, VTFFlags

from mapgen.build.layout import Layout

IMAGE_SIZE: Final = 1024
MARGIN_PIXELS: Final = 32
BACKGROUND: Final = (20, 22, 26)
LOW_COLOR: Final = (40, 90, 170)
HIGH_COLOR: Final = (235, 215, 90)
OUTLINE: Final = (10, 12, 14)


def _lerp(t: float) -> tuple[int, int, int]:
    return (
        round(LOW_COLOR[0] + (HIGH_COLOR[0] - LOW_COLOR[0]) * t),
        round(LOW_COLOR[1] + (HIGH_COLOR[1] - LOW_COLOR[1]) * t),
        round(LOW_COLOR[2] + (HIGH_COLOR[2] - LOW_COLOR[2]) * t),
    )


class Overview:
    """The mapping from world units to image pixels, and the picture drawn with it."""

    def __init__(self, layout: Layout) -> None:
        lows = [a.min for a in layout.areas]
        highs = [a.box.max for a in layout.areas]
        x0, x1 = min(p[0] for p in lows), max(p[0] for p in highs)
        y0, y1 = min(p[1] for p in lows), max(p[1] for p in highs)
        span = max(x1 - x0, y1 - y0, 1)
        # Two decimals, rounded up, so the whole map fits inside the margins.
        self.scale = math.ceil(span / (IMAGE_SIZE - 2 * MARGIN_PIXELS) * 100) / 100
        self.pos_x = round((x0 + x1) / 2 - IMAGE_SIZE * self.scale / 2)
        self.pos_y = round((y0 + y1) / 2 + IMAGE_SIZE * self.scale / 2)
        self.layout = layout

    def pixel(self, x: float, y: float) -> tuple[float, float]:
        return ((x - self.pos_x) / self.scale, (self.pos_y - y) / self.scale)

    def image(self) -> Image.Image:
        image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), BACKGROUND)
        draw = ImageDraw.Draw(image)
        areas = sorted(self.layout.areas, key=lambda a: (a.min[2], a.id))
        z_low = min(a.min[2] for a in areas)
        z_span = max(a.min[2] for a in areas) - z_low
        for area in areas:
            t = 0.0 if z_span == 0 else (area.min[2] - z_low) / z_span
            left, top = self.pixel(area.min[0], area.box.max[1])
            right, bottom = self.pixel(area.box.max[0], area.min[1])
            draw.rectangle((left, top, right, bottom), fill=_lerp(t), outline=OUTLINE)
        return image

    def description(self, map_name: str) -> str:
        return (
            f'"{map_name}"\n{{\n'
            f"\tmaterial\toverviews/{map_name}\n"
            f"\tpos_x\t\t{self.pos_x}\n"
            f"\tpos_y\t\t{self.pos_y}\n"
            f"\tscale\t\t{self.scale:.2f}\n"
            "\trotate\t\t0\n"
            "\tzoom\t\t1\n"
            "}\n"
        )

    def texture(self) -> bytes:
        """The picture as a VTF (RGB888, no mipmaps)."""
        vtf = VTF(
            IMAGE_SIZE, IMAGE_SIZE, fmt=ImageFormats.RGB888, version=(7, 2), flags=VTFFlags.NO_MIP | VTFFlags.NO_LOD
        )
        vtf.get().copy_from(self.image().tobytes(), ImageFormats.RGB888)
        buffer = io.BytesIO()
        vtf.save(buffer)
        return buffer.getvalue()


def material(map_name: str) -> str:
    lines = [
        '"UnlitGeneric"',
        "{",
        f'\t"$basetexture" "overviews/{map_name}"',
        '\t"$vertexcolor" 1',
        '\t"$vertexalpha" 1',
        '\t"$no_fullbright" 1',
        '\t"$ignorez" 1',
        "}",
    ]
    return "\n".join(lines) + "\n"


def overview_files(layout: Layout, map_name: str) -> tuple[tuple[str, bytes], ...]:
    """(path, bytes) of the overview files, paths relative to the game folder, sorted."""
    view = Overview(layout)
    files = {
        f"resource/overviews/{map_name}.txt": view.description(map_name).encode(),
        f"materials/overviews/{map_name}.vmt": material(map_name).encode(),
        f"materials/overviews/{map_name}.vtf": view.texture(),
    }
    return tuple(sorted(files.items()))
