"""Plan views drawn from the checkpoint fixture and from meshes built in code."""

import dataclasses
import json
import math
import shutil
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from PIL import Image

from mapgen.analyze import registered, write
from mapgen.cli import main
from mapgen.model.nav import VISIBLE_AREA_DTYPE, NavArea, NavMesh, load_nav, write_nav
from mapgen.report.plan import (
    BACKGROUND,
    EVENT_STYLES,
    HIGH_COLOR,
    LOW_COLOR,
    Event,
    PlanError,
    read_events,
    render_plan,
    write_plans,
)

FIXTURES = Path(__file__).parents[1] / "fixtures"
MAP = "fixture_checkpoint"


def area(area_id: int, x: float, y: float, z: float) -> NavArea:
    return NavArea(
        id=area_id, attributes=0, north_west=(x, y, z), south_east=(x + 100, y + 100, z), north_east_z=z,
        south_west_z=z, connections=((), (), (), ()), hiding_spots=(), encounter_paths=(), place_index=0,
        ladders_up=(), ladders_down=(), earliest_occupy_times=(0.0, 0.0), light_intensity=(0.0, 0.0, 0.0, 0.0),
        visible_areas=np.zeros(0, dtype=VISIBLE_AREA_DTYPE), inherit_visibility_from=0, insurgency_area_data=0,
    )  # fmt: skip


def objectives(tmp_path: Path) -> dict[str, object]:
    target = write(registered()["objectives"], FIXTURES, MAP, tmp_path)
    results: dict[str, object] = json.loads(target.read_bytes())["results"]
    return results


def colors(image: Image.Image) -> set[tuple[int, int, int]]:
    found = image.convert("RGB").getcolors(maxcolors=1 << 24) or []
    return {cast(tuple[int, int, int], color) for _, color in found}


def test_one_png_per_stage_with_areas_and_objective_outline(tmp_path: Path) -> None:
    results = objectives(tmp_path)
    mesh = load_nav(FIXTURES / MAP / f"{MAP}.nav")
    paths = write_plans(mesh, results, tmp_path / "plan", title=MAP)
    assert [p.name for p in paths] == ["stage-0.png", "stage-1.png"]
    first, second = (Image.open(p).convert("RGB") for p in paths)
    assert first.size == second.size == (1600, 1600)
    assert first.tobytes() != second.tobytes()
    # The mesh spans x -750..750 and y -250..250 at 1480/1500 pixels per unit; cp1 sits at the origin
    # with a footprint reaching x = 64.
    assert first.getpixel((807, 307)) == (255, 60, 60)  # the ring round the objective
    assert first.getpixel((863, 307)) == (255, 60, 60)  # the footprint outline
    assert second.getpixel((807, 307)) != (255, 60, 60)
    assert (60, 220, 90) in colors(first)  # attacker spawn zone
    assert (255, 140, 40) in colors(first)  # defender spawn zone
    assert BACKGROUND in colors(first)


def test_events_are_added_as_a_layer_and_only_for_their_stage(tmp_path: Path) -> None:
    results = objectives(tmp_path)
    mesh = load_nav(FIXTURES / MAP / f"{MAP}.nav")
    kill = EVENT_STYLES["kill"][0]
    plain = render_plan(mesh, results, 0)
    assert kill not in colors(plain)
    events = [Event("kill", (0.0, 0.0), 0), Event("death", (0.0, 0.0), 1)]
    with_events = render_plan(mesh, results, 0, events=events)
    assert kill in colors(with_events)
    assert EVENT_STYLES["death"][0] not in colors(with_events)


def test_events_file_is_read_and_a_bad_one_is_refused(tmp_path: Path) -> None:
    good = tmp_path / "log.json"
    good.write_text(json.dumps({"events": [{"kind": "stuck", "position": [1, 2, 3], "stage": None}]}))
    assert read_events(good) == [Event("stuck", (1.0, 2.0), None)]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"events": [{"kind": "wave", "position": [1, 2, 3]}]}))
    with pytest.raises(PlanError):
        read_events(bad)


def test_plan_is_byte_identical_across_runs(tmp_path: Path) -> None:
    results = objectives(tmp_path)
    mesh = load_nav(FIXTURES / MAP / f"{MAP}.nav")
    events = [Event("kill", (0.0, 0.0), None), Event("stuck", (100.0, 0.0), None)]
    one = write_plans(mesh, results, tmp_path / "a", events=events)
    two = write_plans(mesh, results, tmp_path / "b", events=events)
    assert [p.read_bytes() for p in one] == [p.read_bytes() for p in two]


def test_floors_at_different_heights_get_different_shades(tmp_path: Path) -> None:
    results = objectives(tmp_path)
    low, high = area(1, 0, 0, 0), area(2, 0, 0, 300)  # same footprint, one above the other
    stacked = render_plan(NavMesh(16, 4, 0, True, (), False, (low, high), ()), results, 0).convert("RGB")
    assert stacked.getpixel((800, 800)) == HIGH_COLOR  # the higher floor covers the lower one
    side_by_side = render_plan(NavMesh(16, 4, 0, True, (), False, (low, area(2, 200, 0, 300)), ()), results, 0)
    side_by_side = side_by_side.convert("RGB")
    assert side_by_side.getpixel((133, 306)) == LOW_COLOR
    assert side_by_side.getpixel((1293, 306)) == HIGH_COLOR


def test_plan_command_writes_a_png_per_stage_and_lists_unknown_maps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = tmp_path / "corpus"
    shutil.copytree(FIXTURES / MAP, corpus / MAP)
    files = {f.name: {"size": f.stat().st_size, "sha256": "0" * 64} for f in (corpus / MAP).iterdir()}
    (corpus / "MANIFEST.json").write_text(json.dumps({"maps": {MAP: files}}))
    out = tmp_path / "out"
    code = main(["plan", MAP, "--corpus", str(corpus), "--out", str(out)])
    assert code == 0
    assert sorted(p.name for p in (out / MAP).iterdir()) == ["stage-0.png", "stage-1.png"]
    assert main(["plan", "nope_map", "--corpus", str(corpus), "--out", str(out)]) == 2
    assert MAP in capsys.readouterr().err


@pytest.mark.parametrize("fault", ["nan", "huge", "dangling"])
@pytest.mark.parametrize("command", ["plan", "analyze"])
def test_commands_refuse_a_crafted_nav_with_one_error_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str, fault: str
) -> None:
    corpus = tmp_path / "corpus"
    shutil.copytree(FIXTURES / MAP, corpus / MAP)
    files = {f.name: {"size": f.stat().st_size, "sha256": "0" * 64} for f in (corpus / MAP).iterdir()}
    (corpus / "MANIFEST.json").write_text(json.dumps({"maps": {MAP: files}}))
    mesh = load_nav(corpus / MAP / f"{MAP}.nav")
    first = mesh.areas[0]
    bad = {
        "nan": dataclasses.replace(first, north_west=(math.nan, first.north_west[1], first.north_west[2])),
        "huge": dataclasses.replace(first, south_east=(3e38, 3e38, first.south_east[2])),
        "dangling": dataclasses.replace(first, connections=((999999,), *first.connections[1:])),
    }[fault]
    nav = tmp_path / "crafted.nav"
    nav.write_bytes(write_nav(dataclasses.replace(mesh, areas=(bad, *mesh.areas[1:]))))
    argv = [command, *(["all"] if command == "analyze" else []), MAP]
    code = main([*argv, "--corpus", str(corpus), "--nav", str(nav), "--out", str(tmp_path / "out")])
    lines = capsys.readouterr().err.strip().splitlines()
    assert code == 1
    assert len(lines) == 1
    assert lines[0].startswith("mapgen: ")
    assert "crafted.nav" in lines[0]
    assert f"area {first.id}" in lines[0]
