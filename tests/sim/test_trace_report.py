"""The trace report: human and bot behaviour measured from synthetic traces."""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from mapgen.cli import main
from mapgen.sim.trace import convert_trace
from mapgen.sim.tracereport import Collected, collect, overlap, trace_files, write_report

FIXTURE = Path(__file__).parents[1] / "fixtures" / "human_trace" / "round_v2.json.gz"


def folder_with(tmp_path: Path, name: str = "traces", rounds: int = 1) -> Path:
    folder = tmp_path / name
    folder.mkdir()
    for i in range(rounds):
        shutil.copy(FIXTURE, folder / f"r{i}.trace.json.gz")
    return folder


def report(tmp_path: Path, rounds: int = 1) -> dict[str, Any]:
    return write_report(folder_with(tmp_path, rounds=rounds), {}, tmp_path / "out")


def test_human_metrics_follow_the_fixture_paths(tmp_path: Path) -> None:
    human = report(tmp_path)["maps"]["fixture_checkpoint"]["groups"]["human"]
    m = human["metrics"]
    assert (human["rounds"], human["players"]) == (1, 2)
    # One life of 12 s ends in death; the other player is alive from 15 s to the end.
    assert m["life_seconds"]["median"] == 12.0
    assert m["life_seconds"]["samples"] == 1
    assert m["alive_share"]["value"] == pytest.approx((12 + 5) / 40)
    # The first player is in the zone 1 to 6.5 s and 7 s to the death at 12 s.
    assert m["zone_share"]["value"] == pytest.approx(10.5 / 17)
    # Two shots by people, one kill by a person (the other kill has no attacker).
    assert m["shots_per_kill"]["value"] == 2.0
    assert m["kill_distance"]["median"] == pytest.approx(210.0)
    assert m["speed"]["median"] is not None


def test_bots_are_a_group_beside_the_humans(tmp_path: Path) -> None:
    groups = report(tmp_path)["maps"]["fixture_checkpoint"]["groups"]
    bots = groups["bots"]["metrics"]
    assert groups["bots"]["players"] == 1
    assert bots["life_seconds"]["median"] == 8.5
    assert bots["kill_distance"]["samples"] == 0


def test_the_standing_player_holds_and_the_runner_does_not(tmp_path: Path) -> None:
    hold = report(tmp_path)["maps"]["fixture_checkpoint"]["groups"]["human"]["metrics"]["hold_share"]
    assert hold["samples"] == 193 + 81
    assert hold["value"] == pytest.approx(81 / (193 + 81), abs=1e-6)


def test_bands_cover_the_value_and_samples_are_counted(tmp_path: Path) -> None:
    metrics = report(tmp_path, rounds=3)["maps"]["fixture_checkpoint"]["groups"]["human"]["metrics"]
    low, high = metrics["sprint_share"]["band"]
    assert low <= metrics["sprint_share"]["value"] <= high
    assert metrics["life_seconds"]["samples"] == 3


def test_the_report_is_the_same_bytes_twice(tmp_path: Path) -> None:
    # Rounds of different lengths, so the bootstrap draws change the bands.
    folder = tmp_path / "varied"
    folder.mkdir()
    for i in range(6):
        doc = json.loads(gzip.decompress(FIXTURE.read_bytes()))
        doc["round_seconds"] = 20.0 + 15 * i
        (folder / f"r{i}.trace.json").write_text(json.dumps(doc))
    write_report(folder, {}, tmp_path / "a")
    write_report(folder, {}, tmp_path / "b")
    for name in ("trace-report.json", "trace-report.html"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    assert json.loads((tmp_path / "a" / "trace-report.json").read_text())["version"] == 1


def test_a_parquet_copy_is_used_instead_of_the_json(tmp_path: Path) -> None:
    folder = folder_with(tmp_path)
    convert_trace(FIXTURE, folder / "r0")
    (folder / "r0.trace.json.gz").write_bytes(b"not a trace")  # would be skipped if it were read
    found = Collected()
    collect(folder, {False: "human", True: "bots"}, found)
    assert found.skipped == []
    assert len(found.maps["fixture_checkpoint"]["human"].rounds) == 1


def test_a_broken_trace_is_skipped_and_named(tmp_path: Path) -> None:
    folder = folder_with(tmp_path)
    (folder / "bad.trace.json").write_text("{}")
    result = write_report(folder, {}, tmp_path / "out")
    assert len(result["skipped"]) == 1  # ty: ignore[invalid-argument-type]
    assert result["skipped"][0].startswith("bad.trace.json")  # ty: ignore[not-subscriptable]


def test_a_compared_folder_is_a_group_and_its_occupancy_overlap_is_reported(tmp_path: Path) -> None:
    result = write_report(folder_with(tmp_path), {"sim": folder_with(tmp_path, "sim")}, tmp_path / "out")
    entry = result["maps"]["fixture_checkpoint"]  # ty: ignore[not-subscriptable]
    assert set(entry["groups"]) == {"bots", "human", "sim"}
    assert entry["groups"]["sim"]["players"] == 3
    assert 0.0 < entry["occupancy_overlap_with_human"]["sim"] <= 1.0


def test_overlap_is_one_for_the_same_cells_and_zero_for_none_shared() -> None:
    assert overlap([[0, 0, 3], [1, 0, 1]], [[0, 0, 6], [1, 0, 2]]) == 1.0
    assert overlap([[0, 0, 1]], [[5, 5, 1]]) == 0.0
    assert overlap([], [[5, 5, 1]]) is None


def test_the_report_names_what_it_does_not_measure(tmp_path: Path) -> None:
    assert "first_sight_to_first_shot" in report(tmp_path)["not_measured"]


def test_the_report_holds_no_player_id(tmp_path: Path) -> None:
    report(tmp_path)
    text = (tmp_path / "out" / "trace-report.json").read_text() + (tmp_path / "out" / "trace-report.html").read_text()
    ids = [p["id"] for p in json.loads(gzip.decompress(FIXTURE.read_bytes()))["players"]]
    assert ids
    assert not any(i in text for i in ids)


def test_the_command_writes_the_report_and_refuses_a_reserved_label(tmp_path: Path) -> None:
    folder = folder_with(tmp_path)
    assert main(["trace", "report", str(folder), "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "trace-report.html").is_file()
    assert main(["trace", "report", str(folder), "--out", str(tmp_path / "o2"), "--compare", f"human={folder}"]) == 2


def human_stats(doc: dict[str, Any], tmp_path: Path, label: str = "round") -> dict[str, Any]:
    folder = tmp_path / label
    folder.mkdir()
    (folder / "r.trace.json").write_text(json.dumps(doc))
    result = write_report(folder, {}, tmp_path / f"{label}-out")
    assert result["skipped"] == []
    return result["maps"]["fixture_checkpoint"]["groups"]["human"]["metrics"]  # ty: ignore[not-subscriptable]


def fixture_document() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(gzip.decompress(FIXTURE.read_bytes()))
    return loaded


def test_zone_time_stops_at_death_and_a_later_life_counts_again(tmp_path: Path) -> None:
    doc = fixture_document()
    player = doc["players"][0]
    second = json.loads(json.dumps(doc["players"][2]["lives"][0]))
    second["start"], second["end"], second["died"], second["mags"] = 13.0, 18.0, False, []
    player["lives"].append(second)
    events = doc["events"]
    events.extend(
        [
            {"t": 14.0, "type": "zone_enter", "player": player["id"], "stage": 0},
            {"t": 16.5, "type": "zone_leave", "player": player["id"], "stage": 0},
        ]
    )
    events.sort(key=lambda e: e["t"])
    zone = human_stats(doc, tmp_path)["zone_share"]
    # The first player: 1 to 6.5 s and 7 to the death at 12 s, then 14 to 16.5 s in the second life;
    # alive 12 + 5 s, and the second player 5 s.
    assert zone["value"] == pytest.approx((5.5 + 5.0 + 2.5) / 22, abs=1e-6)
    assert zone["value"] <= 1.0


def test_a_death_in_the_zone_then_a_respawn_inside_it_starts_a_new_interval(tmp_path: Path) -> None:
    doc = fixture_document()
    player = doc["players"][0]
    second = json.loads(json.dumps(doc["players"][2]["lives"][0]))
    second["start"], second["end"], second["died"], second["mags"] = 13.0, 18.0, False, []
    player["lives"].append(second)
    doc["events"].append({"t": 14.0, "type": "zone_enter", "player": player["id"], "stage": 0})
    doc["events"].sort(key=lambda e: e["t"])
    zone = human_stats(doc, tmp_path)["zone_share"]
    # 1 to 6.5 s, 7 to the death at 12 s, and 14 to the end of the second life at 18 s.
    assert zone["value"] == pytest.approx((5.5 + 5.0 + 4.0) / 22, abs=1e-6)


def test_a_slow_sampled_group_weighs_each_player_by_seconds_not_samples(tmp_path: Path) -> None:
    folder = folder_with(tmp_path)
    result = write_report(folder, {"mixed": folder}, tmp_path / "out")
    hold = result["maps"]["fixture_checkpoint"]["groups"]["mixed"]["metrics"]["hold_share"]  # ty: ignore[not-subscriptable]
    # 16 Hz players: 193 and 81 samples; the 8 Hz bot: 69 samples. Only the standing player holds.
    assert hold["value"] == pytest.approx((81 / 16) / (193 / 16 + 69 / 8 + 81 / 16), abs=1e-6)
    occupancy = result["maps"]["fixture_checkpoint"]["groups"]["mixed"]["occupancy"]  # ty: ignore[not-subscriptable]
    assert sum(c for _, _, c in occupancy) == pytest.approx(193 / 16 + 69 / 8 + 81 / 16, abs=1e-3)


def test_figures_start_at_the_end_of_the_freeze(tmp_path: Path) -> None:
    doc = fixture_document()
    for event in doc["events"]:
        if event["type"] == "round_start":
            event["t"] = 1.0
    doc["events"].sort(key=lambda e: e["t"])
    metrics = human_stats(doc, tmp_path)
    assert metrics["life_seconds"]["median"] == 11.0
    assert metrics["hold_share"]["samples"] == 177 + 81


def test_a_player_killing_themselves_is_not_an_engagement(tmp_path: Path) -> None:
    doc = fixture_document()
    first = doc["players"][0]["id"]
    for event in doc["events"]:
        if event["type"] == "kill" and event.get("attacker") is None:
            event["attacker"] = first
            event["victim"] = first
    metrics = human_stats(doc, tmp_path)
    assert metrics["shots_per_kill"]["samples"] == 1
    assert metrics["kill_distance"]["samples"] == 1


def test_rounds_in_nested_folders_are_all_read_in_a_fixed_order(tmp_path: Path) -> None:
    folder = tmp_path / "bucket"
    for sub in ("b/2024", "a", "a/x"):
        (folder / sub).mkdir(parents=True)
        shutil.copy(FIXTURE, folder / sub / "same.trace.json.gz")
    shutil.copy(FIXTURE, folder / "top.trace.json.gz")
    convert_trace(FIXTURE, folder / "a" / "x" / "same")
    expected = [
        folder / "a" / "same.trace.json.gz",
        folder / "a" / "x" / "same.samples.parquet",
        folder / "b" / "2024" / "same.trace.json.gz",
        folder / "top.trace.json.gz",
    ]
    assert trace_files(folder) == expected
    found = Collected()
    collect(folder, {False: "human", True: "bots"}, found)
    assert len(found.maps["fixture_checkpoint"]["human"].rounds) == 4


def test_a_symlink_out_of_the_folder_is_not_followed(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    shutil.copy(FIXTURE, outside / "o.trace.json.gz")
    folder = folder_with(tmp_path)
    (folder / "link").symlink_to(outside, target_is_directory=True)
    (folder / "file.trace.json.gz").symlink_to(outside / "o.trace.json.gz")
    assert trace_files(folder) == [folder / "r0.trace.json.gz"]


def varied_folder(tmp_path: Path, rounds: int) -> Path:
    folder = tmp_path / "varied"
    folder.mkdir()
    for i in range(rounds):
        doc = json.loads(gzip.decompress(FIXTURE.read_bytes()))
        doc["round_seconds"] = 20.0 + 7 * i
        (folder / f"r{i:03}.trace.json").write_text(json.dumps(doc))
    return folder


def test_the_report_is_the_same_bytes_for_any_number_of_jobs(tmp_path: Path) -> None:
    folder = varied_folder(tmp_path, 9)
    (folder / "bad.trace.json").write_text("{}")
    write_report(folder, {}, tmp_path / "one", jobs=1)
    write_report(folder, {}, tmp_path / "four", jobs=4)
    for name in ("trace-report.json", "trace-report.html"):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "four" / name).read_bytes()


def test_a_round_keeps_no_cells_once_it_is_merged(tmp_path: Path) -> None:
    found = Collected()
    collect(varied_folder(tmp_path, 5), {False: "human", True: "bots"}, found)
    totals = found.maps["fixture_checkpoint"]["human"]
    assert len(totals.rounds) == 5
    assert all(not r.cells for r in totals.rounds)
    assert len(totals.cells) > 0


def test_the_jobs_option_must_be_positive(tmp_path: Path) -> None:
    folder = folder_with(tmp_path)
    assert main(["trace", "report", str(folder), "--out", str(tmp_path / "o"), "--jobs", "0"]) == 2
