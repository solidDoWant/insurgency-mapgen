# The Insurgency nav file format

For: developers who change `src/mapgen/model/nav.py`.

A nav file (`<map>.nav`) holds the nav mesh that the bots walk on. No maintained library reads this format, so `mapgen.model.nav` is a parser that this project wrote. `read_nav` reads the bytes into a `NavMesh`. `write_nav` writes a `NavMesh` back to bytes. A read followed by a write gives the same bytes. The tests use this round trip to show that the parser skips no data.

## Where the layout comes from

The base layout is version 16 of the Source SDK 2013 format (`nav_file.cpp`). Insurgency adds two fields. We found them when we parsed all 13 corpus navs. With the layout below, each file reads to its last byte, and the round trip gives the same bytes.

The shipped files use two Insurgency sub-versions: 3 (6 maps) and 4 (7 maps). The reader stops with a `NavFormatError` for any other magic number, version or sub-version. The error gives the byte offset where reading stopped. The reader also stops on truncated data, on bytes after the ladder list, and on a flag byte that is not 0 or 1.

## Layout

All numbers are little-endian. `u8`, `u16` and `u32` are unsigned integers of 8, 16 and 32 bits. `f32` is a 32-bit float. `vec3` is three `f32` values (x, y, z).

File:

| Field | Type | Notes |
| --- | --- | --- |
| magic | u32 | `0xFEEDFACE` |
| version | u32 | 16 |
| sub-version | u32 | Insurgency's own: 3 or 4 |
| BSP size | u32 | size of the BSP that the mesh was made for |
| analyzed | u8 | 0 or 1 |
| place count | u16 | then each place: u16 length, then the name with a NUL at the end |
| has unnamed areas | u8 | 0 or 1 |
| area count | u32 | then each area, see below |
| ladder count | u32 | then each ladder, see below |

Area:

| Field | Type | Notes |
| --- | --- | --- |
| id | u32 | |
| attributes | u32 | `AreaAttribute` bits |
| north-west corner | vec3 | |
| south-east corner | vec3 | |
| north-east z, south-west z | f32, f32 | heights of the other two corners |
| connections | 4 × (u32 count, count × u32 area id) | north, east, south, west |
| hiding spot count | u8 | then each spot: u32 id, vec3 position, u8 flags, and from sub-version 4 a u16 that Insurgency adds |
| encounter path count | u32 | then each path: u32 from area, u8 from direction, u32 to area, u8 to direction, u8 spot count, then each spot: u32 hiding spot id, u8 distance along the path (0 to 255) |
| place index | u16 | 1-based index into the places; 0 means no place |
| ladders up, ladders down | 2 × (u32 count, count × u32 ladder id) | |
| earliest occupy times | 2 × f32 | one value for each team |
| light intensity | 4 × f32 | one value for each corner |
| visible area count | u32 | then each: u32 area id, u8 flags |
| inherit visibility from | u32 | area id |
| Insurgency area data | u32 | Insurgency adds this field |

Ladder (60 bytes): u32 id, f32 width, vec3 top, vec3 bottom, f32 length, u32 direction, then five u32 area ids: top forward, top left, top right, top behind, bottom. No corpus nav has ladders, so only the synthetic tests check this layout.

## Fields with an unknown meaning

The parser keeps these fields as raw numbers:

- `NavArea.insurgency_area_data`: on the corpus, the common values are 64, 0, 128, 96 and 160, and some values set bit 14 (16448, 16512). The values look like bit flags.
- `HidingSpot.insurgency_data`: only in sub-version 4. The corpus has 1377 different values. It is `None` in sub-version 3.

If you find the meaning of a field, give it a name in `nav.py` and update this page.
