"""The nav comparison and the bot idle measurement, on data built in code."""

import dataclasses
import json

import pytest

from mapgen.build import idle, navcompare
from mapgen.build.telemetry import Sample
from mapgen.cli import main
from mapgen.model.nav import HidingSpot, NavMesh, write_nav
from tests.model.test_navgraph import area, mesh

SPOT = HidingSpot(id=1, position=(0.0, 0.0, 0.0), flags=0x01, insurgency_data=7)


def rich_mesh() -> NavMesh:
    a = dataclasses.replace(area(1, 0.0, east=(2,)), hiding_spots=(SPOT,), place_index=1, attributes=0x0040)
    b = dataclasses.replace(area(2, 100.0, west=(1,)), insurgency_area_data=64)
    return dataclasses.replace(mesh([a, b]), places=("Yard",))


def test_comparison_lists_each_difference_between_two_navs() -> None:
    result = navcompare.compare(mesh([area(1, 0.0)]), rich_mesh())
    diff = result["differences"]
    assert diff["area_count"] == {"ours": 1, "stock": 2}
    assert diff["hiding_spot_count"] == {"ours": 0, "stock": 1}
    assert diff["hiding_spot_flags"] == {"ours": {}, "stock": {"in_cover": 1}}
    assert diff["place_names"] == {"ours": [], "stock": ["Yard"]}
    assert diff["named_area_count"] == {"ours": 0, "stock": 1}
    assert diff["area_attributes"]["stock"] == {"walk": 1}
    assert diff["insurgency_area_data"] == {"ours": {"0": 1}, "stock": {"0": 1, "64": 1}}
    assert "encounter_path_count" not in diff
    assert "version" not in diff


def test_identical_navs_have_no_differences() -> None:
    assert navcompare.compare(rich_mesh(), rich_mesh())["differences"] == {}


def test_comparison_json_is_the_same_on_every_run() -> None:
    assert navcompare.compare_json(mesh([area(1, 0.0)]), rich_mesh()) == navcompare.compare_json(
        mesh([area(1, 0.0)]), rich_mesh()
    )
    assert json.loads(navcompare.compare_json(rich_mesh(), rich_mesh()))["schema_version"] == navcompare.SCHEMA_VERSION


def test_command_prints_the_comparison(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:  # type: ignore[no-untyped-def]
    ours, stock = tmp_path / "a.nav", tmp_path / "b.nav"
    ours.write_bytes(write_nav(mesh([area(1, 0.0)])))
    stock.write_bytes(write_nav(rich_mesh()))
    assert main(["nav-compare", str(ours), str(stock)]) == 0
    assert json.loads(capsys.readouterr().out)["differences"]["area_count"] == {"ours": 1, "stock": 2}


def walk(uid: int, start: float, move_at: float | None, end: float) -> list[Sample]:
    """Samples every 10 s from `start` to `end`; the bot steps 100 units at `move_at`."""
    rows = []
    t = start
    while t <= end:
        x = 100.0 if move_at is not None and t >= move_at else 0.0
        rows.append(Sample(uid, 2, x, 0.0, 0.0, t))
        t += 10.0
    return rows


def test_idle_measure_gives_time_to_first_move_and_idle_fraction() -> None:
    samples = (
        walk(1, 5.0, 15.0, 100.0)  # moves after 10 s
        + walk(2, 5.0, 45.0, 100.0)  # moves after 40 s: idle
        + walk(3, 5.0, None, 100.0)  # never moves: idle
        + walk(4, 5.0, 25.0, 100.0)  # moves after 20 s
    )
    result = idle.measure(samples)
    assert [b["time_to_first_move"] for b in result["bots"]] == [10.0, 40.0, None, 20.0]
    assert [b["state"] for b in result["bots"]] == ["moving", "idle", "idle", "moving"]
    assert (result["judged_bots"], result["idle_bots"], result["idle_fraction"]) == (4, 2, 0.5)


def test_idle_boundary_is_more_than_thirty_seconds() -> None:
    exactly = idle.measure(walk(1, 0.0, 30.0, 60.0))["bots"][0]
    over = idle.measure(walk(1, 0.0, 40.0, 60.0))["bots"][0]
    assert (exactly["time_to_first_move"], exactly["state"]) == (30.0, "moving")
    assert (over["time_to_first_move"], over["state"]) == (40.0, "idle")


def test_a_bot_seen_for_less_than_the_limit_and_not_moved_is_not_judged() -> None:
    result = idle.measure(walk(1, 0.0, None, 30.0) + walk(2, 0.0, 10.0, 60.0))
    assert [b["state"] for b in result["bots"]] == ["unknown", "moving"]
    assert result["idle_fraction"] == 0.0


def test_a_step_shorter_than_the_move_distance_is_not_a_move() -> None:
    rows = [Sample(1, 2, 0.0, 0.0, 0.0, 0.0), Sample(1, 2, 63.9, 0.0, 0.0, 10.0), Sample(1, 2, 64.0, 0.0, 0.0, 20.0)]
    assert idle.measure(rows)["bots"][0]["time_to_first_move"] == 20.0


def test_no_samples_give_no_fraction() -> None:
    assert idle.measure([])["idle_fraction"] is None


def test_command_reads_position_lines_from_a_log(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:  # type: ignore[no-untyped-def]
    log = tmp_path / "round.log"
    log.write_text(
        "\n".join(
            f"L 01/02/2030 - 10:00:00: mapgen_telemetry pos uid=7 team=2 x={x} y=0 z=0 t={t:.2f}"
            for t, x in [(1.0, 0), (20.0, 0), (50.0, 0)]
        )
        + "\n"
    )
    assert main(["bot-idle", str(log)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["idle_bots"] == 1
    assert out["bots"][0]["bot"] == 7


def test_hiding_spots_are_counted_within_the_radius_of_each_point() -> None:
    near = HidingSpot(id=1, position=(100.0, 0.0, 0.0), flags=1, insurgency_data=0)
    far = HidingSpot(id=2, position=(1501.0, 0.0, 0.0), flags=1, insurgency_data=0)
    on_edge = HidingSpot(id=3, position=(1500.0, 0.0, 0.0), flags=1, insurgency_data=0)
    ours = mesh([dataclasses.replace(area(1, 0.0), hiding_spots=(near, far, on_edge))])
    result = navcompare.compare(ours, rich_mesh(), points=[(0.0, 0.0, 0.0), (10000.0, 0.0, 0.0)])
    assert result["ours"]["hiding_spots_near_points"] == [2, 0]
    assert result["stock"]["hiding_spots_near_points"] == [1, 0]
    assert "hiding_spots_near_points" not in navcompare.compare(ours, rich_mesh())["ours"]


def test_command_counts_hiding_spots_around_points(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:  # type: ignore[no-untyped-def]
    ours, stock = tmp_path / "a.nav", tmp_path / "b.nav"
    ours.write_bytes(write_nav(mesh([area(1, 0.0)])))
    stock.write_bytes(write_nav(rich_mesh()))
    assert main(["nav-compare", str(ours), str(stock), "--point", "0,0,0", "--radius", "50"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ours"]["hiding_spots_near_points"] == [0]
    assert out["stock"]["hiding_spots_near_points"] == [1]


def test_area_side_max_is_the_longest_side_of_any_area() -> None:
    wide = dataclasses.replace(area(2, 100.0), south_east=(500.0, 100.0, 0.0))
    assert navcompare.describe(mesh([area(1, 0.0), wide]))["area_side_max"] == 400.0
