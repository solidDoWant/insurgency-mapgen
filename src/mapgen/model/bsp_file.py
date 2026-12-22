"""Open a BSP without trusting its compressed lumps.

srctools decompresses every LZMA lump whole, with no size limit, before it
trims the result to the size in the lump header, so a few hundred kilobytes
can ask for gigabytes. `open_bsp` first decompresses each compressed lump in
bounded steps and refuses the file when a lump holds more than its header
says or more than `MAX_LUMP_BYTES`. Peak memory is then about twice
`MAX_LUMP_BYTES` plus the file, whatever the file claims.
"""

import lzma
import struct
from pathlib import Path

from srctools import Keyvalues
from srctools.bsp import BSP
from srctools.vmf import OUTPUT_SEP, Output

MAX_LUMP_BYTES = 128 * 1024 * 1024
_HEADER = struct.Struct("<4sIIbI")  # signature, decompressed size, compressed size, properties, dictionary size
_LUMP_TABLE = 8
_LUMP_ENTRY = struct.Struct("<iiii")  # offset, length, version, decompressed size (when compressed)
_LUMP_COUNT = 64
_GAME_LUMPS = 35
_GAME_ENTRY = struct.Struct("<4sHHii")  # id, flags, version, offset, length
_GAME_COMPRESSED = 1
_MIN_DICT = 1 << 12


class BspFormatError(ValueError):
    """A BSP lump that is not safe to decompress."""


def _check_lump(data: bytes, offset: int, length: int, label: str, path: Path) -> None:
    if offset < 0 or length < 0 or offset + length > len(data):
        raise BspFormatError(f"{path.name}: {label} lies outside the file")
    if data[offset : offset + 4] != b"LZMA":
        return
    if length < _HEADER.size:
        raise BspFormatError(f"{path.name}: {label} has a truncated LZMA header")
    _, size, _, props, dict_size = _HEADER.unpack_from(data, offset)
    if size > MAX_LUMP_BYTES:
        raise BspFormatError(f"{path.name}: {label} claims {size} bytes, more than the {MAX_LUMP_BYTES} limit")
    if props >= 9 * 5 * 5:
        raise BspFormatError(f"{path.name}: {label} has incorrect LZMA properties")
    filt = {
        "id": lzma.FILTER_LZMA1,
        "dict_size": max(dict_size, _MIN_DICT),
        "lc": props % 9,
        "lp": (props // 9) % 5,
        "pb": props // 45,
    }
    stream = memoryview(data)[offset + _HEADER.size : offset + length]
    try:
        out = lzma.LZMADecompressor(lzma.FORMAT_RAW, None, filters=[filt]).decompress(stream, size + 2)
    except lzma.LZMAError as error:
        raise BspFormatError(f"{path.name}: {label} is not valid LZMA data: {error}") from error
    # Source files may carry one extra byte; more than that is a bomb.
    if len(out) > size + 1:
        raise BspFormatError(f"{path.name}: {label} decompresses to more than the {size} bytes its header says")


def check_bsp_lumps(data: bytes, path: Path) -> None:
    """Raise BspFormatError when a compressed lump of `data` is oversized."""
    if len(data) < _LUMP_TABLE + _LUMP_COUNT * _LUMP_ENTRY.size:
        return  # srctools reports the short file
    for index in range(_LUMP_COUNT):
        offset, length, _, _ = _LUMP_ENTRY.unpack_from(data, _LUMP_TABLE + index * _LUMP_ENTRY.size)
        if length == 0:
            continue
        _check_lump(data, offset, length, f"lump {index}", path)
        if index == _GAME_LUMPS:
            _check_game_lumps(data, offset, length, path)


def _check_game_lumps(data: bytes, offset: int, length: int, path: Path) -> None:
    if length < 4 or offset + 4 > len(data):
        return
    (count,) = struct.unpack_from("<i", data, offset)
    if not 0 <= count <= (length - 4) // _GAME_ENTRY.size:
        return
    # srctools sizes a compressed game lump from the next lump's offset (the last one runs to the
    # end of the game lump), not from the directory length; check the bytes it will decompress.
    entries = []
    for i in range(count):
        ident, flags, _, g_offset, _ = _GAME_ENTRY.unpack_from(data, offset + 4 + i * _GAME_ENTRY.size)
        if ident != b"\x00\x00\x00\x00":
            entries.append((ident, flags, g_offset))
    for i, (ident, flags, g_offset) in enumerate(entries):
        if not flags & _GAME_COMPRESSED:
            continue
        next_offset = entries[i + 1][2] - 1 if i + 1 < len(entries) else offset + length
        g_length = next_offset - g_offset
        if g_length < 0 or g_offset + g_length > len(data):
            g_length = len(data) - g_offset  # srctools reads to the end of the file
        _check_lump(data, g_offset, g_length, f"game lump {ident[::-1].decode('latin-1')!r}", path)


def open_bsp(path: Path) -> BSP:
    """`BSP(path)`, after refusing compressed lumps that decompress to too much."""
    check_bsp_lumps(path.read_bytes(), path)
    return BSP(path)


_ESC_OUTPUT_SHORT_FIELDS = 4
_strict_output_parse = Output.parse


def _parse_output(prop: Keyvalues) -> Output:
    """`Output.parse`, also taking an ESC-separated output of 4 fields.

    Some newer maps write `target ESC input ESC parameter ESC times`, with no delay field. srctools
    refuses it. The delay is 0 for such an output.
    """
    fields = prop.value.split(OUTPUT_SEP)
    if len(fields) == _ESC_OUTPUT_SHORT_FIELDS:
        target, inp, param, times = fields
        prop = Keyvalues(prop.real_name, OUTPUT_SEP.join((target, inp, param, "0", times)))
    return _strict_output_parse(prop)


# srctools reads outputs while it loads the entity lump, so the change must be in place before `BSP(path)`.
Output.parse = staticmethod(_parse_output)  # ty: ignore[invalid-assignment]
