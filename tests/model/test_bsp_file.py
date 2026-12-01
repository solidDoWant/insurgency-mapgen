"""open_bsp refuses compressed lumps that decompress to more than they should."""

from pathlib import Path

import pytest
from srctools.bsp import BSP_LUMPS

from mapgen.model import bsp_file
from mapgen.model.bsp_file import BspFormatError, open_bsp
from tests.bsp_bombs import lzma_bomb_bsp, short_game_lump_bomb_bsp

FIXTURE = Path(__file__).parent.parent / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"


def _write(tmp_path: Path, data: bytes) -> Path:
    path = tmp_path / "bomb.bsp"
    path.write_bytes(data)
    return path


def test_lump_decompressing_past_its_header_size_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path, lzma_bomb_bsp(FIXTURE.read_bytes(), claimed_size=100, real_size=1 << 20))
    with pytest.raises(BspFormatError, match=r"bomb\.bsp: lump 55"):
        open_bsp(path)


def test_lump_claiming_more_than_the_limit_is_refused(tmp_path: Path) -> None:
    claimed = bsp_file.MAX_LUMP_BYTES + 1
    path = _write(tmp_path, lzma_bomb_bsp(FIXTURE.read_bytes(), claimed_size=claimed, real_size=100))
    with pytest.raises(BspFormatError, match=r"bomb\.bsp: lump 55"):
        open_bsp(path)


def test_lump_decompressing_to_exactly_its_header_size_is_read(tmp_path: Path) -> None:
    path = _write(tmp_path, lzma_bomb_bsp(FIXTURE.read_bytes(), claimed_size=1000, real_size=1000))
    assert len(open_bsp(path).lumps[BSP_LUMPS(55)].data) == 1000


def test_lump_decompressing_one_byte_past_its_header_size_is_read(tmp_path: Path) -> None:
    path = _write(tmp_path, lzma_bomb_bsp(FIXTURE.read_bytes(), claimed_size=1000, real_size=1001))
    assert len(open_bsp(path).lumps[BSP_LUMPS(55)].data) == 1000


def test_lump_decompressing_two_bytes_past_its_header_size_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path, lzma_bomb_bsp(FIXTURE.read_bytes(), claimed_size=1000, real_size=1002))
    with pytest.raises(BspFormatError):
        open_bsp(path)


def test_game_lump_short_in_its_directory_is_checked_over_the_bytes_srctools_reads(tmp_path: Path) -> None:
    path = _write(tmp_path, short_game_lump_bomb_bsp(FIXTURE.read_bytes(), claimed_size=100, real_size=1 << 20))
    with pytest.raises(BspFormatError, match=r"bomb\.bsp: game lump 'zzzz'"):
        open_bsp(path)
