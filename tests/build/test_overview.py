"""The overview files written beside a generated map."""

import io
from pathlib import Path

from srctools import Keyvalues
from srctools.vtf import VTF

from mapgen.build.submit import write_local_files
from mapgen.build.vmf import build_map
from mapgen.spec import Spec, parse_spec
from mapgen.spec.lint import lint_data, load_yaml

FIRST = Path(__file__).parents[2] / "specs" / "examples" / "first.yaml"


def _first() -> Spec:
    data = load_yaml(FIRST.read_text(encoding="utf-8"))
    assert lint_data(data) == []
    spec, findings = parse_spec(data)
    assert spec is not None, findings
    return spec


def test_build_writes_the_description_and_the_radar_texture(tmp_path: Path) -> None:
    built = build_map(_first())
    write_local_files(built, tmp_path)
    assert (tmp_path / "resource" / "overviews" / f"{built.name}.txt").is_file()
    assert (tmp_path / "materials" / "overviews" / f"{built.name}.vmt").is_file()
    vtf = VTF.read(io.BytesIO((tmp_path / "materials" / "overviews" / f"{built.name}.vtf").read_bytes()))
    assert (vtf.width, vtf.height) == (1024, 1024)


def test_position_and_scale_map_world_coordinates_onto_the_picture(tmp_path: Path) -> None:
    spec = _first()
    built = build_map(spec)
    write_local_files(built, tmp_path)
    text = (tmp_path / "resource" / "overviews" / f"{built.name}.txt").read_text()
    block = Keyvalues.parse(text).find_block(built.name)
    pos_x, pos_y, scale = float(block["pos_x"]), float(block["pos_y"]), float(block["scale"])
    assert block["material"] == f"overviews/{built.name}"
    # Each corner of the map's outer box lands inside the picture, with a margin.
    xs = [a.min[0] for a in spec.areas] + [a.min[0] + a.size[0] for a in spec.areas]
    ys = [a.min[1] for a in spec.areas] + [a.min[1] + a.size[1] for a in spec.areas]
    for x in (min(xs), max(xs)):
        assert 0 < (x - pos_x) / scale < 1024
    for y in (min(ys), max(ys)):
        assert 0 < (pos_y - y) / scale < 1024
    # The map's far corners are farther apart than half the picture: the scale is not tiny.
    assert (max(xs) - min(xs)) / scale > 400 or (max(ys) - min(ys)) / scale > 400
    # A point at the picture's centre is the map's centre, to within the rounding of pos.
    assert abs(pos_x + 512 * scale - (min(xs) + max(xs)) / 2) <= 1
    assert abs(pos_y - 512 * scale - (min(ys) + max(ys)) / 2) <= 1


def test_overview_bytes_are_the_same_on_every_build() -> None:
    assert build_map(_first()).overview == build_map(_first()).overview
