"""The item file: the tables of one theater, read together or not at all."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from mapgen.analyze.output import dumps
from mapgen.sim import items

SIM = Path(items.__file__).parent


def _copy(tmp_path: Path) -> Path:
    for name in (*items.PARTS, items.MEASUREMENTS, items.ITEMS_FILE.name):
        shutil.copy(SIM / name, tmp_path / name)
    return tmp_path


def test_the_committed_tables_are_the_ones_of_the_item_file() -> None:
    items.verify()


@pytest.mark.parametrize("name", [*items.PARTS, items.MEASUREMENTS])
def test_a_table_that_changed_alone_is_refused_by_its_name(tmp_path: Path, name: str) -> None:
    directory = _copy(tmp_path)
    (directory / name).write_bytes((directory / name).read_bytes() + b" ")
    with pytest.raises(items.ItemsError, match=name):
        items.verify(directory)


def test_the_item_file_holds_the_theater_and_a_hash_of_each_table(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    (directory / items.ITEMS_FILE.name).write_bytes(dumps(items.document("x.theater", "0" * 64, directory)))
    doc = items.manifest(directory / items.ITEMS_FILE.name)
    assert doc["theater"] == {"file": "x.theater", "merged_sha256": "0" * 64}
    assert set(doc["parts"]) == set(items.PARTS)
    assert items.changed(directory) == []


def test_check_says_that_the_item_file_is_older_than_the_theater(tmp_path: Path) -> None:
    theater = tmp_path / "other.theater"
    theater.write_text('"theater"\n{\n\t"core"\n\t{\n\t}\n}\n', encoding="utf-8")
    assert [line for line in items.check(theater) if "the theater differs" in line]
