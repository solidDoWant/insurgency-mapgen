"""Write the three VMFs that test the compile step: clean, leaking and failing.

The maps are made with this project's VMF writer from a small spec of this project's own.
The operator compiles them (see the admin docs) and commits the real compile logs, which the
fake compile runner in CI replays. Run it from anywhere:

    uv run python tests/fixtures/src/build_compile_faults.py

It writes `<name>.vmf` next to itself. The same script gives byte-identical files.

The spec has one stage, so the map has spawns and an objective: point entities inside the
sealed space, which vbsp needs to flood the map and trace a leak.

- compile_clean: the writer's own output, sealed by the hull.
- compile_leak: no hull, and the west wall of the yard is missing, so the yard is open.
- compile_fail: the clean map plus enough small tetrahedra inside the yard to put the world
  500 brushes over `MAX_MAP_BRUSHES` (8192). That limit is fixed in the Source map format. The
  entity limit is no safe target: this game compiled 5,001 entities without an error.
"""

import sys
from dataclasses import replace
from pathlib import Path

from mapgen.build.layout import HULL_KIND, Layout, Slab, make_layout
from mapgen.build.vmf import build_map
from mapgen.spec import Spec, parse_spec

YARD = "yard"
WALL = 16
MAX_MAP_BRUSHES = 8192
EXTRA_BRUSHES = MAX_MAP_BRUSHES + 500
FIRST_EXTRA_ID = 100000

SPEC = {
    "mapspec": 1,
    "map": {"name": "clean", "sky_height": 512, "light": {"pitch": -60, "yaw": 45, "brightness": 200}},
    "areas": [
        {"id": YARD, "kind": "yard", "min": [0, 0, 0], "size": [512, 512, 256]},
        {"id": "hall", "kind": "room", "min": [528, 0, 0], "size": [256, 512, 192]},
    ],
    "stages": [
        {
            "id": "stage",
            "objective": {"kind": "capture", "zone": {"min": [48, 160, 0], "size": [192, 192, 128]}},
            "attackers": {"area": YARD, "zone": {"min": [256, 16, 0], "size": [192, 192, 128]}, "points": 4},
            "defenders": {"area": "hall", "zone": {"min": [560, 160, 0], "size": [192, 192, 128]}, "points": 4},
        }
    ],
    "openings": [{"id": "door", "between": [YARD, "hall"], "kind": "door", "offset": 64, "width": 96, "height": 128}],
}


def spec(name: str) -> Spec:
    parsed, findings = parse_spec({**SPEC, "map": {**SPEC["map"], "name": name}})  # type: ignore[dict-item]
    assert parsed is not None, findings
    return parsed


def west_yard_wall(layout: Layout) -> Slab:
    """The slab that closes the yard on its west side, above the floor."""
    walls = [s for s in layout.slabs if s.spec_id == YARD and s.kind == "solid" and s.hi[0] - s.lo[0] == WALL]
    return min(walls, key=lambda s: (s.lo[0], s.lo[1], s.lo[2]))


def leaking() -> str:
    layout = make_layout(spec("leak"))
    gone = west_yard_wall(layout)
    slabs = tuple(s for s in layout.slabs if s.kind != HULL_KIND and s != gone)
    return build_map(spec("leak"), replace(layout, slabs=slabs)).vmf


def _tetrahedron(ident: int, x: int, y: int, z: int) -> str:
    """One small solid as VMF text, written compactly to keep the file small.

    Each plane lists its three points clockwise as seen from outside, as vbsp reads them.
    """
    corners = [(x, y, z), (x + 8, y, z), (x, y + 8, z), (x, y, z + 8)]
    center = tuple(sum(c[i] for c in corners) / 4 for i in range(3))
    sides = []
    for n, omit in enumerate(range(4)):
        a, b, c = [p for i, p in enumerate(corners) if i != omit]
        u = [b[i] - a[i] for i in range(3)]
        v = [c[i] - a[i] for i in range(3)]
        cross = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        if sum(cross[i] * (a[i] - center[i]) for i in range(3)) > 0:
            b, c = c, b  # counter-clockwise seen from outside; swap to clockwise
        plane = " ".join(f"({p[0]} {p[1]} {p[2]})" for p in (a, b, c))
        sides.append(
            f'\t\tside\n\t\t{{\n\t\t\t"id" "{ident * 4 + n}"\n\t\t\t"plane" "{plane}"\n'
            f'\t\t\t"material" "TOOLS/TOOLSNODRAW"\n\t\t\t"uaxis" "[1 0 0 0] 0.25"\n'
            f'\t\t\t"vaxis" "[0 -1 0 0] 0.25"\n\t\t}}\n'
        )
    return f'\tsolid\n\t{{\n\t\t"id" "{ident}"\n' + "".join(sides) + "\t}\n"


def failing() -> str:
    """The clean map plus more world brushes than `MAX_MAP_BRUSHES` allows, all inside the yard."""
    text = build_map(spec("fail")).vmf
    marker = "\tsolid\n"
    at = text.index(marker)
    extra = "".join(
        _tetrahedron(FIRST_EXTRA_ID + i, 16 + i % 28 * 16, 16 + i // 28 % 28 * 16, 16 + i // 784 * 16)
        for i in range(EXTRA_BRUSHES)
    )
    return text[:at] + extra + text[at:]


def main(out: Path) -> None:
    files = {
        "compile_clean": build_map(spec("clean")).vmf,
        "compile_leak": leaking(),
        "compile_fail": failing(),
    }
    for name, text in files.items():
        (out / f"{name}.vmf").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
