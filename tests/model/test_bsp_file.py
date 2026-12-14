"""open_bsp refuses compressed lumps that decompress to more than they should."""

from pathlib import Path

import pytest
from srctools.bsp import BSP, BSP_LUMPS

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


def _bsp_with_entity_lump(tmp_path: Path, entity_text: bytes) -> Path:
    bsp = BSP(FIXTURE)
    bsp.lumps[BSP_LUMPS.ENTITIES].data = entity_text
    out = tmp_path / "esc.bsp"
    bsp.save(str(out))
    return out


def test_esc_separated_output_with_four_fields_is_read(tmp_path: Path) -> None:
    value = "tonemap_global\x1bSetAutoExposureMin\x1b1 0\x1b-1"
    text = b'{\n"classname" "worldspawn"\n}\n{\n"classname" "logic_auto"\n"OnMapSpawn" "' + value.encode() + b'"\n}\n'
    bsp = open_bsp(_bsp_with_entity_lump(tmp_path, text))
    (auto,) = bsp.ents.by_class["logic_auto"]
    (out,) = auto.outputs
    assert (out.target, out.input, out.params, out.times) == ("tonemap_global", "SetAutoExposureMin", "1 0", -1)


def test_esc_separated_output_with_five_fields_is_read(tmp_path: Path) -> None:
    text = b'{\n"classname" "worldspawn"\n}\n{\n"classname" "logic_auto"\n"OnMapSpawn" "a\x1bb\x1bc\x1b2.5\x1b1"\n}\n'
    (out,) = open_bsp(_bsp_with_entity_lump(tmp_path, text)).ents.by_class["logic_auto"].pop().outputs
    assert (out.target, out.input, out.params, out.delay, out.times) == ("a", "b", "c", 2.5, 1)
