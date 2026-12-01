"""Build BSPs with a crafted LZMA lump, for tests of the lump size checks."""

import lzma
import struct

LUMP_TABLE = 8
LUMP_ENTRY_SIZE = 16
UNUSED_LUMP = 55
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
