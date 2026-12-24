"""Builds small studio model files in memory for tests (no game files)."""

from __future__ import annotations

import struct
from collections.abc import Callable, Sequence

HEADER = 344
ANIM = 100
SEQ = 212
EVENT = 80


def build_mdl(
    seqs: Sequence[tuple[str, str, float, int, Sequence[tuple[float, int | str]]]],
    includes: list[str] | None = None,
    version: int = 49,
) -> bytes:
    """A model of sequences `(label, activity, fps, frames, [(cycle, event id or name)])`, one animation each."""
    includes = includes or []
    strings = bytearray()

    def add(s: str) -> int:
        at = len(strings)
        strings.extend(s.encode() + b"\0")
        return at

    n = len(seqs)
    anim_at = HEADER
    seq_at = anim_at + n * ANIM
    inc_at = seq_at + n * SEQ
    ev_at = inc_at + len(includes) * 8
    n_events = sum(len(s[4]) for s in seqs)
    str_at = ev_at + n_events * EVENT
    head = bytearray(HEADER)
    head[0:4] = b"IDST"
    struct.pack_into("<i", head, 4, version)
    struct.pack_into("<iiii", head, 180, n, anim_at, n, seq_at)
    struct.pack_into("<ii", head, 336, len(includes), inc_at)
    anims, descs, events, incs = bytearray(), bytearray(), bytearray(), bytearray()
    names: list[tuple[int, int]] = []
    for i, (seq_label, act, fps, frames, evs) in enumerate(seqs):
        a = bytearray(ANIM)
        struct.pack_into("<f", a, 8, fps)
        struct.pack_into("<i", a, 16, frames)
        anims += a
        names.append((add(seq_label), add(act) if act else 0))
        d = bytearray(SEQ)
        base = seq_at + i * SEQ
        ev_off = ev_at + len(events)
        struct.pack_into("<i", d, 24, len(evs))
        struct.pack_into("<i", d, 28, ev_off - base)
        struct.pack_into("<i", d, 56, 1)
        struct.pack_into("<i", d, 60, base + 150 - base)  # the animation index sits inside the descriptor
        struct.pack_into("<h", d, 150, i)
        for cycle, ident in evs:
            e = bytearray(EVENT)
            struct.pack_into("<fi", e, 0, cycle, 0 if isinstance(ident, str) else ident)
            if isinstance(ident, str):
                struct.pack_into("<i", e, 76, str_at + add(ident) - (ev_at + len(events)))
            events += e
        descs += d
    for i, (lab_at, act_at) in enumerate(names):  # label and activity offsets
        base = seq_at + i * SEQ
        struct.pack_into("<i", descs, i * SEQ + 4, str_at + lab_at - base)
        if act_at:
            struct.pack_into("<i", descs, i * SEQ + 8, str_at + act_at - base)
    for i, inc_name in enumerate(includes):
        base = inc_at + i * 8
        incs += struct.pack("<ii", 0, str_at + add(inc_name) - base)
    return bytes(head + anims + descs + incs + events + strings)


def reader(files: dict[str, bytes]) -> Callable[[str], bytes | None]:
    """A `read` function for `mapgen.sim.mdl_sequences.load` over in-memory files."""

    def read(name: str) -> bytes | None:
        return files.get(name)

    return read
