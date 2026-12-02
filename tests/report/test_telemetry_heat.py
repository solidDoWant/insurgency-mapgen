"""Telemetry files in the bot-log ingest, and movement heat in plan views."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mapgen.analyze import registered, write
from mapgen.analyze.output import dumps
from mapgen.model.botlog import BotLogError, movement_heat, read_log, read_telemetry
from mapgen.model.nav import load_nav
from mapgen.report.plan import HeatCell, PlanError, read_heat, render_plan

FIXTURES = Path(__file__).parents[1] / "fixtures"
MAP = "fixture_checkpoint"
LOG = (
    'L 11/30/2026 - 11:45:01: "BOT A<2><BOT><#Team_Insurgent>" killed "BOT B<3><BOT><#Team_Security>" '
    'with "akm<9>" at (1.0, 2.0, 3.0)\n'
)


def sample(x: float, y: float) -> str:
    return json.dumps({"area": None, "t": 5.0, "team": 2, "uid": 3, "x": x, "y": y, "z": 0}, sort_keys=True)


def write_file(path: Path, lines: list[str]) -> Path:
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return path


def test_telemetry_lines_give_positions_and_bad_lines_are_counted(tmp_path: Path) -> None:
    first = write_file(tmp_path / "telemetry-1.jsonl", [sample(10, 20), "not json", '{"x": "a", "y": 1}', '{"x": 1}'])
    second = write_file(tmp_path / "telemetry-2.jsonl", [sample(-5, 7), '{"x": 1e999, "y": 1}', "[1, 2]"])
    points, skipped = read_telemetry([first, second])
    assert points == [(10.0, 20.0), (-5.0, 7.0)]
    assert skipped == 5


def test_missing_telemetry_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(BotLogError):
        read_telemetry([tmp_path / "none.jsonl"])


def test_heat_uses_64_unit_cells_and_is_normalized_to_the_busiest() -> None:
    points = [(1.0, 1.0)] * 4 + [(63.9, 63.9)] * 0 + [(64.0, 1.0)] * 2 + [(-1.0, 130.0)]
    cells = movement_heat(points)
    assert cells == [
        {"cell": [-1, 2], "heat": 0.25},
        {"cell": [0, 0], "heat": 1.0},
        {"cell": [1, 0], "heat": 0.5},
    ]


def test_heat_agrees_with_numpy_histogram2d_on_the_same_grid() -> None:
    rng = np.random.default_rng(3)
    points = [(float(x), float(y)) for x, y in rng.uniform(-300, 300, size=(200, 2))]
    cells = movement_heat(points)
    edges = np.arange(-5, 6) * 64
    counts, _, _ = np.histogram2d([p[0] for p in points], [p[1] for p in points], bins=[edges, edges])
    for entry in cells:
        i, j = entry["cell"]
        assert entry["heat"] == pytest.approx(counts[i + 5, j + 5] / counts.max(), abs=1e-4)
    assert len(cells) == int((counts > 0).sum())


def test_no_samples_give_no_heat() -> None:
    assert movement_heat([]) == []


def test_log_with_telemetry_holds_heat_and_is_byte_identical(tmp_path: Path) -> None:
    log = tmp_path / "server.log"
    log.write_text(LOG, encoding="utf-8")
    telemetry = write_file(tmp_path / "telemetry-1.jsonl", [sample(10, 20), sample(12, 22), "junk"])
    a = dumps(read_log(log, {1: (0.0, 0.0)}, [telemetry]))
    b = dumps(read_log(log, {1: (0.0, 0.0)}, [telemetry]))
    assert a == b
    document = json.loads(a)
    assert document["heat"] == [{"cell": [0, 0], "heat": 1.0}]
    assert document["skipped_telemetry_lines"] == 1
    assert len(document["kills"]) == 1


def test_log_without_telemetry_has_no_heat_key(tmp_path: Path) -> None:
    log = tmp_path / "server.log"
    log.write_text(LOG, encoding="utf-8")
    assert "heat" not in read_log(log, {1: (0.0, 0.0)})


def plan(tmp_path: Path, heat: list[HeatCell]) -> Image.Image:
    results = json.loads(write(registered()["objectives"], FIXTURES, MAP, tmp_path).read_bytes())["results"]
    mesh = load_nav(FIXTURES / MAP / f"{MAP}.nav")
    return render_plan(mesh, results, 0, heat=heat)


def test_heat_changes_pixels_only_under_its_cell_and_scales_with_value(tmp_path: Path) -> None:
    mesh = load_nav(FIXTURES / MAP / f"{MAP}.nav")
    corner = mesh.areas[0].corners[0]
    cell = (int(corner[0] // 64), int(corner[1] // 64))
    plain = plan(tmp_path, [])
    low = plan(tmp_path, [HeatCell(*cell, 0.25)])
    high = plan(tmp_path, [HeatCell(*cell, 1.0)])
    assert plain.tobytes() != low.tobytes() != high.tobytes()
    changed_low = np.any(np.asarray(plain) != np.asarray(low), axis=2)
    changed_high = np.any(np.asarray(plain) != np.asarray(high), axis=2)
    assert changed_low.any()
    assert (changed_low & ~changed_high).sum() == 0
    delta_low = np.abs(np.asarray(low, dtype=int) - np.asarray(plain, dtype=int)).sum()
    delta_high = np.abs(np.asarray(high, dtype=int) - np.asarray(plain, dtype=int)).sum()
    assert delta_high > delta_low
    assert changed_high.sum() < changed_high.size // 4


def test_heat_plan_is_byte_identical_across_runs(tmp_path: Path) -> None:
    cells = [HeatCell(0, 0, 0.5), HeatCell(1, 0, 1.0)]
    assert plan(tmp_path, cells).tobytes() == plan(tmp_path, list(reversed(cells))).tobytes()


def test_heat_is_read_from_the_events_file_and_a_bad_one_is_refused(tmp_path: Path) -> None:
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"events": [], "heat": [{"cell": [1, -2], "heat": 0.5}]}), encoding="utf-8")
    assert read_heat(good) == [HeatCell(1, -2, 0.5)]
    absent = tmp_path / "absent.json"
    absent.write_text(json.dumps({"events": []}), encoding="utf-8")
    assert read_heat(absent) == []
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"events": [], "heat": [{"cell": [1, 2], "heat": 7}]}), encoding="utf-8")
    with pytest.raises(PlanError):
        read_heat(bad)


@pytest.mark.parametrize("cell", ["[1e999, 0]", "[0, -1e999]", "[1000000001, 0]", "[0, 100000000000000000000000]"])
def test_heat_cell_that_is_infinite_or_out_of_range_is_refused(tmp_path: Path, cell: str) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text('{"heat": [{"cell": ' + cell + ', "heat": 1}]}', encoding="utf-8")
    with pytest.raises(PlanError):
        read_heat(bad)


def test_heat_cell_at_the_index_limit_is_accepted(tmp_path: Path) -> None:
    good = tmp_path / "good.json"
    good.write_text('{"heat": [{"cell": [1000000000, -1000000000], "heat": 1}]}', encoding="utf-8")
    assert read_heat(good) == [HeatCell(10**9, -(10**9), 1.0)]


def test_far_apart_points_use_memory_per_point_not_per_area() -> None:
    resource = pytest.importorskip("resource")
    _soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    points = [(-1_000_000.0, -1_000_000.0), (1_000_000.0, 1_000_000.0)]
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            used = int(Path("/proc/self/statm").read_text().split()[0]) * os.sysconf("SC_PAGE_SIZE") + 2 * 1024**3
            resource.setrlimit(resource.RLIMIT_AS, (used, hard))

            cells = movement_heat(points)
            code = 0 if [c["cell"] for c in cells] == [[-15625, -15625], [15625, 15625]] else 2
        except BaseException:
            code = 3
        os._exit(code)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
