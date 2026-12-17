"""The model sequence reader: durations, events, includes, and refusing malformed files."""

from __future__ import annotations

import struct

import pytest

from mapgen.sim import mdl_sequences as M
from tests.sim.mdl_builder import build_mdl, reader


def test_sequence_duration_is_frames_minus_one_over_fps() -> None:
    model = M.parse(build_mdl([("reload", "ACT_VM_RELOAD", 30.0, 91, [(0.5, 46)]), ("idle", "", 30.0, 1, [])]))
    assert [(s.label, s.activity) for s in model.sequences] == [("reload", "ACT_VM_RELOAD"), ("idle", "")]
    assert model.sequences[0].duration == pytest.approx(3.0)
    assert model.sequences[0].events == ((0.5, 46),)
    assert model.sequences[1].duration == 0.0


def test_includes_are_followed_depth_first_and_a_missing_one_is_skipped() -> None:
    files = {
        "a.mdl": build_mdl([("x", "ACT_A", 10.0, 11, [])], ["b.mdl", "missing.mdl"]),
        "b.mdl": build_mdl([("y", "ACT_B", 10.0, 21, [])]),
    }
    models = M.load(reader(files), "a.mdl")
    assert [m.path for m in models] == ["a.mdl", "b.mdl"]
    assert models[1].sequences[0].duration == pytest.approx(2.0)


def test_a_missing_top_model_is_an_error() -> None:
    with pytest.raises(M.MdlError, match="no such model"):
        M.load(reader({}), "a.mdl")


def test_an_include_loop_loads_each_model_once() -> None:
    files = {"a.mdl": build_mdl([], ["b.mdl"]), "b.mdl": build_mdl([], ["a.mdl"])}
    assert [m.path for m in M.load(reader(files), "a.mdl")] == ["a.mdl", "b.mdl"]


def test_bad_magic_and_version_are_refused() -> None:
    good = build_mdl([("x", "", 30.0, 2, [])])
    with pytest.raises(M.MdlError, match="not a studio model"):
        M.parse(b"XXXX" + good[4:])
    with pytest.raises(M.MdlError, match="version 43"):
        M.parse(build_mdl([("x", "", 30.0, 2, [])], version=43))


def test_every_truncation_raises_a_clear_error() -> None:
    good = build_mdl([("reload", "ACT_VM_RELOAD", 30.0, 91, [(0.5, 46)])], ["b.mdl"])
    assert M.parse(good).includes == ("b.mdl",)
    for size in range(len(good)):
        with pytest.raises(M.MdlError):
            M.parse(good[:size])


@pytest.mark.parametrize("offset", [180, 188, 336])
def test_a_huge_count_is_refused(offset: int) -> None:
    data = bytearray(build_mdl([("x", "", 30.0, 2, [])]))
    struct.pack_into("<i", data, offset, 2**30)
    with pytest.raises(M.MdlError, match="do not fit"):
        M.parse(bytes(data))


def test_a_sequence_that_names_a_missing_animation_is_refused() -> None:
    data = bytearray(build_mdl([("x", "", 30.0, 2, [])]))
    seq_at = struct.unpack_from("<i", data, 192)[0]
    struct.pack_into("<h", data, seq_at + 150, 5)
    with pytest.raises(M.MdlError, match="uses animation 5"):
        M.parse(bytes(data))
