from pathlib import Path

import pytest

from mapgen import atomic


def test_write_replaces_content_and_leaves_no_temporary(tmp_path: Path) -> None:
    target = tmp_path / "out.bin"
    atomic.write_bytes_atomic(target, b"old")
    atomic.write_bytes_atomic(target, b"new")
    assert target.read_bytes() == b"new"
    assert [p.name for p in tmp_path.iterdir()] == ["out.bin"]


def test_text_is_written_as_utf8(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    atomic.write_text_atomic(target, "café\n")
    assert target.read_bytes() == b"caf\xc3\xa9\n"


def test_failed_rename_keeps_old_file_and_removes_temporary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "out.bin"
    target.write_bytes(b"old")

    def boom(self: Path, other: object) -> Path:
        raise OSError("no rename")

    monkeypatch.setattr(Path, "replace", boom)
    with pytest.raises(OSError, match="no rename"):
        atomic.write_bytes_atomic(target, b"new")
    assert target.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["out.bin"]
