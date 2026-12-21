"""The burst reader: the spread of the rounds of a held trigger against single shots."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from mapgen.build.aim_burst import SETS, main, read_aim_burst, to_json
from mapgen.build.aim_range import AimRangeError


def _impact(
    distance: float,
    off: tuple[float, float],
    *,
    burst: int | None,
    drawn: tuple[float, float] = (0.0, 0.0),
    tick: int = 100,
) -> list[str]:
    """The log lines of one impact, off the view (yaw, pitch degrees) by ``off``, as the plugin writes them."""
    yaw, pitch = math.radians(off[0]), math.radians(off[1])
    pos = (
        distance * math.cos(pitch) * math.cos(yaw),
        distance * math.cos(pitch) * math.sin(yaw),
        64.0 - distance * math.sin(pitch),
    )
    lines = []
    if burst is not None:
        lines.append(f"mapgen_puppet aim_burst weapon=weapon_m4a1 distance={distance:.0f} shot={burst} tick={tick}")
    lines += [
        "mapgen_puppet aim_range_mode stance=stand speed=0.0 sights=0",
        f"mapgen_puppet aim_range uid=2 weapon=weapon_m4a1 distance={distance:.0f} drawn={drawn[0]:.4f},{drawn[1]:.4f}"
        f" pos={pos[0]:.4f},{pos[1]:.4f},{pos[2]:.4f} eye=0.00,0.00,64.00 view=0.00,0.00 t=1.25",
        f"mapgen_puppet aim_range_tick weapon=weapon_m4a1 distance={distance:.0f} fire_tick={tick} tick={tick}",
    ]
    return lines


def _group(document: dict[str, Any], distance: float) -> dict[str, Any]:
    return next(g for g in document["groups"] if g["distance"] == distance)


def _log() -> list[str]:
    lines: list[str] = []
    # Round 1 is 1 degree off, round 2 is 2, round 3 is 3, rounds 4 to 10 are 4, in two bursts.
    for _ in range(2):
        for shot in range(1, 11):
            lines += _impact(500.0, (min(shot, 4) * 1.0, 0.0), burst=shot)
    # Single shots: drawn offsets of 3 degrees in yaw, with 0.5 degrees of spread beyond them.
    lines += _impact(500.0, (3.5, 0.0), burst=None, drawn=(3.0, 0.0))
    lines += _impact(500.0, (0.0, -0.5), burst=None, drawn=(0.0, -1.0))
    return lines


def test_burst_sets_hold_the_rounds_they_name() -> None:
    group = _group(read_aim_burst(_log()), 500.0)
    assert [group[name]["shots"] for name in ("burst_1", "burst_1_3", "burst_1_10")] == [2, 6, 20]
    assert group["burst_1"]["rms"] == pytest.approx(1.0, abs=1e-3)
    assert group["burst_1"]["radius"] == pytest.approx(1.0, abs=1e-3)
    assert group["burst_1_3"]["radius"] == pytest.approx(3.0, abs=1e-3)
    assert group["burst_1_3"]["rms"] == pytest.approx(math.sqrt((1 + 4 + 9) / 3), abs=1e-3)
    assert group["burst_1_10"]["radius"] == pytest.approx(4.0, abs=1e-3)
    assert group["burst_1_10"]["rms"] == pytest.approx(math.sqrt((1 + 4 + 9 + 7 * 16) / 10), abs=1e-3)


def test_single_shots_count_the_angle_less_the_drawn_offset() -> None:
    single = _group(read_aim_burst(_log()), 500.0)["single"]
    assert single["shots"] == 2
    assert single["radius"] == pytest.approx(0.5, abs=1e-3)
    assert single["rms"] == pytest.approx(0.5, abs=1e-3)


def test_single_shots_in_another_mode_are_left_out() -> None:
    lines = _impact(500.0, (1.0, 0.0), burst=None)
    lines[0] = "mapgen_puppet aim_range_mode stance=crouch speed=0.0 sights=0"
    assert "single" not in _group(read_aim_burst(lines), 500.0)


def test_fire_eye_moves_the_shot() -> None:
    lines = _impact(500.0, (1.0, 0.0), burst=1)
    lines.insert(-1, "mapgen_puppet aim_range_fire eye=0.00,0.00,64.00")
    assert _group(read_aim_burst(lines), 500.0)["burst_1"]["shots"] == 1


def test_every_set_is_written_and_bytes_repeat() -> None:
    first = to_json(read_aim_burst(_log()))
    assert first == to_json(read_aim_burst(_log()))
    assert json.loads(first)["schema_version"] == 1
    assert {name for name, _ in SETS} <= set(_group(json.loads(first), 500.0))


@pytest.mark.parametrize(
    "bad",
    [
        ["mapgen_puppet aim_burst weapon=weapon_m4a1 distance=500 shot=0 tick=1"],
        ["mapgen_puppet aim_burst weapon=weapon_m4a1 distance=500 shot=11 tick=1"],
        ["mapgen_puppet aim_burst weapon=weapon_m4a1 distance=500 shot=1"],
        ["mapgen_puppet aim_burst weapon=weapon_m4a1 distance=500 shot=1 tick=1"],
        [
            "mapgen_puppet aim_burst weapon=weapon_ak47 distance=500 shot=1 tick=1",
            *_impact(500.0, (1.0, 0.0), burst=None),
        ],
    ],
)
def test_malformed_burst_lines_stop_the_read(bad: list[str]) -> None:
    with pytest.raises(AimRangeError):
        read_aim_burst(bad)


def test_command_line_reads_several_logs_into_one_document(tmp_path: Path) -> None:
    burst_log, single_log = tmp_path / "b.log", tmp_path / "s.log"
    burst_log.write_text("\n".join(_impact(500.0, (1.0, 0.0), burst=1)) + "\n", encoding="utf-8")
    single_log.write_text("\n".join(_impact(500.0, (2.0, 0.0), burst=None)) + "\n", encoding="utf-8")
    out = tmp_path / "burst.json"
    assert main([str(burst_log), str(single_log), "--out", str(out)]) == 0
    group = _group(json.loads(out.read_text(encoding="utf-8")), 500.0)
    assert group["burst_1"]["radius"] == pytest.approx(1.0, abs=1e-3)
    assert group["single"]["radius"] == pytest.approx(2.0, abs=1e-3)
