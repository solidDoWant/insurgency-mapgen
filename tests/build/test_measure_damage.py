"""The damage lines of an engine measurement run turn into the damage rows of the document."""

from __future__ import annotations

import pytest

from mapgen.build.measure import MeasureError, read_measurements, to_json

PREFIX = "L 12/06/2026 - 10:00:00: mapgen_puppet measure damage"


def damage(**changes: str) -> str:
    fields = {
        "map": "m",
        "uid": "2",
        "weapon": "weapon_rifle_a",
        "ammo": "ball",
        "armour": "none",
        "hitgroup": "chest",
        "traced": "chest",
        "distance": "300",
        "lost": "30",
        **changes,
    }
    return f"{PREFIX} " + " ".join(f"{key}={value}" for key, value in fields.items())


def rows(*lines: str) -> list[dict[str, object]]:
    return read_measurements(list(lines), {})["damage"]  # ty: ignore[invalid-explicit-return]


def test_a_row_gives_the_median_loss_of_its_tries() -> None:
    (row,) = rows(damage(lost="30"), damage(lost="34"), damage(lost="50"))
    assert row == {
        "weapon": "weapon_rifle_a",
        "ammo": "ball",
        "armour": "none",
        "hitgroup": "chest",
        "distance": 300.0,
        "tries": 3,
        "mismatches": 0,
        "lost": 34.0,
    }


def test_a_bullet_that_traced_another_group_is_reported_and_not_counted() -> None:
    (row,) = rows(damage(lost="30"), damage(traced="head", lost="90"))
    assert (row["tries"], row["mismatches"], row["lost"]) == (1, 1, 30.0)


def test_a_row_with_only_mismatches_has_no_loss() -> None:
    (row,) = rows(damage(traced="leftarm", lost="12"))
    assert (row["tries"], row["mismatches"], row["lost"]) == (0, 1, None)


def test_rows_split_by_ammo_armour_group_and_distance_and_are_sorted() -> None:
    found = rows(
        damage(distance="3000"),
        damage(armour="vest"),
        damage(ammo="ap"),
        damage(hitgroup="head", traced="head"),
        damage(),
    )
    keys = [(r["ammo"], r["armour"], r["hitgroup"], r["distance"]) for r in found]
    assert keys == sorted(keys)
    assert len(keys) == 5


def test_no_damage_lines_give_no_rows() -> None:
    assert rows() == []


def test_output_is_identical_over_two_reads() -> None:
    lines = [damage(lost="31"), damage(armour="vest", lost="20"), damage(traced="head")]
    first = to_json(read_measurements(lines, {}))
    assert first == to_json(read_measurements(list(reversed(lines)), {}))


@pytest.mark.parametrize(
    "bad",
    [
        {"hitgroup": "elbow"},
        {"traced": "elbow"},
        {"lost": "-1"},
        {"lost": "nan"},
        {"distance": "inf"},
        {"armour": "a b"},
    ],
)
def test_a_malformed_damage_line_is_rejected(bad: dict[str, str]) -> None:
    with pytest.raises(MeasureError):
        rows(damage(**bad))


def shot(**changes: str) -> str:
    fields = {
        "map": "m",
        "uid": "2",
        "weapon": "weapon_shotgun_a",
        "ammo": "buck",
        "armour": "none",
        "hitgroup": "chest",
        "distance": "1400",
        "shot": "1",
        "result": "hit",
        "pellets": "4",
        "lost": "60",
        **changes,
    }
    return f"{PREFIX}_shot " + " ".join(f"{key}={value}" for key, value in fields.items())


def test_shots_count_hits_misses_and_the_pellets_of_each_shot_by_distance() -> None:
    lines = [
        shot(pellets="6", lost="80"),
        shot(shot="2", result="miss", pellets="0", lost="0"),
        shot(shot="3", pellets="2", lost="20"),
        shot(distance="1600", result="miss", pellets="3", lost="0"),
    ]
    rows = read_measurements(lines, {})["damage_shots"]
    assert rows == [
        {
            "weapon": "weapon_shotgun_a",
            "ammo": "buck",
            "armour": "none",
            "hitgroup": "chest",
            "distance": 1400.0,
            "shots": 3,
            "hits": 2,
            "misses": 1,
            "pellets": [0, 2, 6],
            "lost": 20.0,
        },
        {
            "weapon": "weapon_shotgun_a",
            "ammo": "buck",
            "armour": "none",
            "hitgroup": "chest",
            "distance": 1600.0,
            "shots": 1,
            "hits": 0,
            "misses": 1,
            "pellets": [3],
            "lost": 0.0,
        },
    ]
    assert to_json(read_measurements(lines, {})) == to_json(read_measurements(list(reversed(lines)), {}))


def test_a_run_without_shot_lines_has_no_shot_section() -> None:
    assert "damage_shots" not in read_measurements([damage()], {})


@pytest.mark.parametrize(
    "bad",
    [
        {"result": "graze"},
        {"pellets": "1.5"},
        {"pellets": "1001"},
        {"lost": "-1"},
        {"hitgroup": "elbow"},
        {"shot": "x"},
    ],
)
def test_a_malformed_shot_line_is_rejected(bad: dict[str, str]) -> None:
    with pytest.raises(MeasureError):
        read_measurements([shot(**bad)], {})


def wall_shot(**changes: str) -> str:
    fields = {
        "map": "m",
        "uid": "2",
        "weapon": "weapon_ak74",
        "ammo": "545x39",
        "armour": "none",
        "hitgroup": "chest",
        "traced": "chest",
        "distance": "200",
        "wall": "4",
        "thickness": "4.03",
        "gap": "26.10",
        "shot": "1",
        "result": "hit",
        "pellets": "1",
        "lost": "42",
        **changes,
    }
    return f"{PREFIX}_wall " + " ".join(f"{key}={value}" for key, value in fields.items())


def wall_rows(*lines: str) -> list[dict[str, object]]:
    return read_measurements(list(lines), {})["damage_walls"]  # ty: ignore[invalid-explicit-return]


STOPPED = {"traced": "none", "result": "miss", "pellets": "0", "lost": "0"}
OPEN = {"wall": "0", "thickness": "0.00", "gap": "0.00"}


def test_the_wall_rows_give_the_loss_and_the_measured_thickness_of_the_open_and_each_wall() -> None:
    lines = [
        wall_shot(**OPEN, lost="60"),
        wall_shot(**OPEN, shot="2", lost="62"),
        wall_shot(lost="42"),
        wall_shot(shot="2", lost="44", thickness="4.05"),
        wall_shot(wall="12", thickness="12.09", **STOPPED),
        wall_shot(wall="12", thickness="12.09", shot="2", **STOPPED),
    ]
    document = read_measurements(lines, {})
    row = {
        "weapon": "weapon_ak74",
        "ammo": "545x39",
        "armour": "none",
        "hitgroup": "chest",
        "distance": 200.0,
        "shots": 2,
        "mismatches": 0,
    }
    assert document["damage_walls"] == [
        {**row, "wall": 0, "thickness": 0.0, "gap": None, "hits": 2, "misses": 0, "pellets": [1, 1], "lost": 61.0},
        {**row, "wall": 4, "thickness": 4.04, "gap": 26.1, "hits": 2, "misses": 0, "pellets": [1, 1], "lost": 43.0},
        {**row, "wall": 12, "thickness": 12.09, "gap": 26.1, "hits": 0, "misses": 2, "pellets": [0, 0], "lost": 0.0},
    ]
    # A bullet at a wall says nothing about the damage in the open.
    assert document["damage"] == []
    assert "damage_shots" not in document
    assert to_json(document) == to_json(read_measurements(list(reversed(lines)), {}))


def test_a_wall_bullet_that_hit_another_group_is_reported_and_its_loss_is_not_counted() -> None:
    lines = [wall_shot(lost="42"), wall_shot(shot="2", traced="leftarm", lost="20")]
    (row,) = wall_rows(*lines)
    assert (row["shots"], row["hits"], row["misses"], row["mismatches"], row["lost"]) == (2, 2, 0, 1, 42.0)
    (stray,) = wall_rows(lines[1])
    assert (stray["mismatches"], stray["lost"]) == (1, None)


def side_shot(**changes: str) -> str:
    fields = {
        "map": "m",
        "uid": "2",
        "weapon": "weapon_ak74",
        "ammo": "545x39",
        "armour": "none",
        "hitgroup": "leftleg",
        "traced": "leftleg",
        "distance": "200",
        "turned": "90.0",
        "shot": "1",
        "result": "hit",
        "pellets": "1",
        "lost": "20",
        **changes,
    }
    return f"{PREFIX}_side " + " ".join(f"{key}={value}" for key, value in fields.items())


def test_the_side_row_gives_the_hits_on_a_prone_target_seen_from_its_side() -> None:
    lines = [
        side_shot(),
        side_shot(shot="2", lost="24", turned="89.0"),
        side_shot(shot="3", traced="rightleg", lost="50"),
        side_shot(shot="4", **STOPPED),
    ]
    document = read_measurements(lines, {})
    assert document["damage_sides"] == [
        {
            "weapon": "weapon_ak74",
            "ammo": "545x39",
            "armour": "none",
            "hitgroup": "leftleg",
            "distance": 200.0,
            "turned": 90.0,
            "shots": 4,
            "hits": 3,
            "misses": 1,
            "mismatches": 1,
            "pellets": [0, 1, 1, 1],
            "lost": 20.0,
        }
    ]
    assert document["damage"] == []
    assert "damage_walls" not in document
    assert to_json(document) == to_json(read_measurements(list(reversed(lines)), {}))
    assert "damage_sides" not in read_measurements([damage(), wall_shot()], {})


@pytest.mark.parametrize("bad", [{"turned": "181"}, {"turned": "nan"}, {"traced": "elbow"}, {"result": "graze"}])
def test_a_malformed_side_line_is_rejected(bad: dict[str, str]) -> None:
    with pytest.raises(MeasureError):
        read_measurements([side_shot(**bad)], {})


def test_a_run_without_wall_lines_has_no_wall_section() -> None:
    assert "damage_walls" not in read_measurements([damage(), shot()], {})


@pytest.mark.parametrize(
    "bad",
    [
        {"wall": "4.5"},
        {"wall": "-4"},
        {"thickness": "nan"},
        {"gap": "-1"},
        {"traced": "elbow"},
        {"result": "graze"},
        {"lost": "10001"},
    ],
)
def test_a_malformed_wall_line_is_rejected(bad: dict[str, str]) -> None:
    with pytest.raises(MeasureError):
        read_measurements([wall_shot(**bad)], {})
