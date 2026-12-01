"""Write the three VMFs that test the compile step: clean, leaking and failing.

The maps are made with this project's VMF writer from a small spec of this project's own.
The operator compiles them (see the admin docs) and commits the real compile logs, which the
fake compile runner in CI replays. Run it from anywhere:

    uv run python tests/fixtures/src/build_compile_faults.py

It writes `<name>.vmf` next to itself. The same script gives byte-identical files.

- compile_clean: the writer's own output, sealed by the hull.
- compile_leak: no hull, and the west wall of the yard is missing, so the yard is open.
- compile_fail: the clean map plus more point entities than the map format can hold, which
  the compiler rejects with a `MAX_MAP_ENTITIES` error.
"""

import sys
from dataclasses import replace
from pathlib import Path

from mapgen.build.layout import HULL_KIND, Layout, Slab, make_layout
from mapgen.build.vmf import build_map
from mapgen.spec import Spec, parse_spec

YARD = "yard"
WALL = 16
EXTRA_ENTITIES = 5000

SPEC = {
    "mapspec": 1,
    "map": {"name": "clean", "sky_height": 512, "light": {"pitch": -60, "yaw": 45, "brightness": 200}},
    "areas": [
        {"id": YARD, "kind": "yard", "min": [0, 0, 0], "size": [512, 512, 256]},
        {"id": "hall", "kind": "room", "min": [528, 0, 0], "size": [256, 512, 192]},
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


def failing() -> str:
    text = build_map(spec("fail")).vmf
    blocks = "".join(
        f'entity\n{{\n\t"id" "{100000 + i}"\n\t"classname" "info_target"\n\t"origin" "{16 + i % 100} 16 16"\n}}\n'
        for i in range(EXTRA_ENTITIES)
    )
    return text + blocks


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
