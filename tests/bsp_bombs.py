"""Build BSPs with a crafted LZMA lump, for tests of the lump size checks."""

import lzma
import struct

LUMP_TABLE = 8
LUMP_ENTRY_SIZE = 16
UNUSED_LUMP = 55
GAME_LUMP = 35
LC, LP, PB, DICT_SIZE = 3, 0, 2, 1 << 16


def lzma_bomb_bsp(bsp: bytes, claimed_size: int, real_size: int) -> bytes:
    """`bsp` plus an LZMA lump whose header says `claimed_size` bytes but whose stream holds `real_size` zeros."""
    filt = {"id": lzma.FILTER_LZMA1, "dict_size": DICT_SIZE, "lc": LC, "lp": LP, "pb": PB, "preset": 0}
    body = lzma.compress(bytes(real_size), format=lzma.FORMAT_RAW, filters=[filt])
    props = (PB * 5 + LP) * 9 + LC
    lump = struct.pack("<4sIIbI", b"LZMA", claimed_size, len(body), props, DICT_SIZE) + body
    data = bytearray(bsp)
    offset = len(data)
    data += lump
    struct.pack_into("<iiii", data, LUMP_TABLE + LUMP_ENTRY_SIZE * UNUSED_LUMP, offset, len(lump), 0, claimed_size)
    return bytes(data)


def short_game_lump_bomb_bsp(bsp: bytes, claimed_size: int, real_size: int) -> bytes:
    """`bsp` plus a compressed game lump whose directory length is only the LZMA header, with a bomb behind it."""
    filt = {"id": lzma.FILTER_LZMA1, "dict_size": DICT_SIZE, "lc": LC, "lp": LP, "pb": PB, "preset": 0}
    body = lzma.compress(bytes(real_size), format=lzma.FORMAT_RAW, filters=[filt])
    props = (PB * 5 + LP) * 9 + LC
    stream = struct.pack("<4sIIbI", b"LZMA", claimed_size, len(body), props, DICT_SIZE) + body
    data = bytearray(bsp)
    stream_offset = len(data)
    data += stream
    directory_offset = len(data)
    directory = struct.pack("<i", 1) + struct.pack("<4sHHii", b"zzzz", 1, 0, stream_offset, 17)
    data += directory
    struct.pack_into("<iiii", data, LUMP_TABLE + LUMP_ENTRY_SIZE * GAME_LUMP, directory_offset, len(directory), 0, 0)
    return bytes(data)
