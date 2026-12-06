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
    return read_measurements(list(lines), {})["damage"]  # type: ignore[return-value]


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
