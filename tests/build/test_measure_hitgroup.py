"""The hit-group lines of an engine measurement run turn into the hitgroup section of the measurement
document and into the per-stance hit-group map file the sim loads."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.build.measure import MeasureError, read_measurements
from mapgen.build.measure import to_json as measure_json
from mapgen.build.measure_hitgroup import HitGroupError, hit_group_map, main, to_json

PREFIX = "L 12/08/2026 - 09:00:00: mapgen_puppet measure"


def line(**changes: str) -> str:
    fields = {
        "map": "m",
        "uid": "2",
        "stance": "0",
        "view": "front",
        "weapon": "weapon_m4a1",
        "yaw": "0.0",
        "z": "64.0",
        "from": "-4.0",
        "step": "2.0",
        "cells": "..11.",
        **changes,
    }
    return f"{PREFIX} hitgroup " + " ".join(f"{key}={value}" for key, value in fields.items())


# A standing front view of three rows and a prone side view of one row, logged out of order.
LINES = [
    line(z="64.0", cells=".111."),
    line(z="40.0", cells="42235"),
    line(z="62.0", cells="..1.."),
    line(stance="2", view="side", z="4.0", **{"from": "-6.0"}, cells="6.32211"),
]


def section(lines: list[str]) -> list[dict[str, object]]:
    rows = read_measurements(lines, {})["hitgroup"]
    assert isinstance(rows, list)
    return rows


def test_hit_group_lines_read_as_one_grid_per_stance_and_view_sorted_by_height() -> None:
    assert section(LINES) == [
        {
            "stance": 0,
            "view": "front",
            "weapon": "weapon_m4a1",
            "yaw": 0.0,
            "step": 2.0,
            "rows": [
                {"z": 40.0, "from": -4.0, "cells": "42235"},
                {"z": 62.0, "from": -4.0, "cells": "..1.."},
                {"z": 64.0, "from": -4.0, "cells": ".111."},
            ],
            # Each hit cell stands for a step by step square: 4 square units.
            "area": {"chest": 8.0, "head": 16.0, "leftarm": 4.0, "rightarm": 4.0, "stomach": 4.0},
        },
        {
            "stance": 2,
            "view": "side",
            "weapon": "weapon_m4a1",
            "yaw": 0.0,
            "step": 2.0,
            "rows": [{"z": 4.0, "from": -6.0, "cells": "6.32211"}],
            "area": {"chest": 8.0, "head": 8.0, "leftleg": 4.0, "stomach": 4.0},
        },
    ]


def test_the_first_line_of_a_height_counts_when_a_stance_and_view_repeat_it() -> None:
    (row,) = section([line(cells="11111"), line(cells="22222")])
    assert row["rows"] == [{"z": 64.0, "from": -4.0, "cells": "11111"}]


def test_the_map_file_keys_the_grids_by_stance_name_and_view_and_carries_its_schema_version() -> None:
    document = hit_group_map(section(LINES))
    assert document["schema_version"] == 1
    assert document["miss"] == "."
    assert document["groups"] == {
        "0": "generic",
        "1": "head",
        "2": "chest",
        "3": "stomach",
        "4": "leftarm",
        "5": "rightarm",
        "6": "leftleg",
        "7": "rightleg",
        "10": "gear",
    }
    stances = document["stances"]
    assert isinstance(stances, dict)
    assert sorted(stances) == ["prone", "stand"]
    assert stances["prone"]["side"]["rows"] == [{"z": 4.0, "from": -6.0, "cells": "6.32211"}]
    assert stances["stand"]["front"]["area"]["head"] == 16.0


def test_the_map_file_is_byte_identical_whatever_the_order_of_the_lines(tmp_path: Path) -> None:
    first = to_json(hit_group_map(section(LINES)))
    again = to_json(hit_group_map(section(list(reversed(LINES)))))
    assert first == again
    measure = tmp_path / "measure.json"
    measure.write_text(measure_json(read_measurements(LINES, {})), encoding="utf-8")
    outs = [tmp_path / "a.json", tmp_path / "b.json"]
    for out in outs:
        assert main([str(measure), "--out", str(out)]) == 0
    assert outs[0].read_bytes() == outs[1].read_bytes() == first.encode()


def test_the_map_command_fails_on_a_document_without_hit_group_rows(tmp_path: Path) -> None:
    measure = tmp_path / "measure.json"
    measure.write_text(json.dumps({"hitgroup": []}), encoding="utf-8")
    out = tmp_path / "map.json"
    assert main([str(measure), "--out", str(out)]) == 1
    assert not out.exists()


def test_a_row_of_the_most_cells_reads_and_one_more_cell_is_rejected() -> None:
    (row,) = section([line(cells="." * 64, **{"from": "-63.0"}, step="1.0")])
    assert row["area"] == {}
    with pytest.raises(MeasureError, match="cells"):
        section([line(cells="." * 65, **{"from": "-64.0"}, step="1.0")])


@pytest.mark.parametrize(
    "changes",
    [
        {"stance": "3"},
        {"view": "top"},
        {"cells": "11g"},
        {"cells": ""},
        {"step": "0.0"},
        {"step": "16.5"},
        {"z": "nan"},
        {"z": "257.0"},
        {"yaw": "361.0"},
        {"weapon": "a/b"},
        # The row's last cell would sit 260 units from the origin.
        {"from": "254.0", "cells": "....", "step": "2.0"},
    ],
)
def test_a_malformed_hit_group_line_stops_the_read(changes: dict[str, str]) -> None:
    with pytest.raises(MeasureError):
        section([line(**changes)])


def test_a_stance_and_view_with_two_steps_stops_the_read() -> None:
    with pytest.raises(MeasureError, match="steps"):
        section([line(z="2.0", step="2.0"), line(z="4.0", step="1.0")])


def test_a_hit_group_line_with_an_unknown_field_stops_the_read() -> None:
    with pytest.raises(MeasureError):
        read_measurements([line() + " depth=3.0"], {})


def test_the_map_rejects_a_section_row_without_its_grid() -> None:
    with pytest.raises(HitGroupError):
        hit_group_map([{"stance": 0, "view": "front"}])
    with pytest.raises(HitGroupError):
        hit_group_map([{"stance": 0, "view": "front", "weapon": "w", "yaw": 0.0, "step": 2.0, "rows": [{"z": 1.0}]}])
