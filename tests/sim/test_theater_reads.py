"""The simulator's weight motion plays the numbers read from the theater (`mapgen.sim.theater_reads`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from mapgen.analyze.output import dumps
from mapgen.build import theater as theater_files
from mapgen.sim import theater_reads, weightmotion

THEATER = Path("/workspace/ref/tug2/theaters/vendor/tug-scripts-3.9/theater_tug_39_default_checkpoint.theater")
READS = theater_reads.load()
CURVES = READS["player"]["curves"]


def _points(name: str) -> list[tuple[float, float]]:
    return [(p["x"], p["y"]) for p in CURVES[name]]


def test_the_heaviest_kit_is_the_theaters_maximum_weight() -> None:
    assert READS["player"]["max_weight"]["value"] == weightmotion.MAX_WEIGHT
    assert READS["player"]["min_weight"]["value"] == weightmotion.ACCELERATION[0][0]


@pytest.mark.parametrize(
    ("curve", "index"),
    [("speed/AccelerationByWeight", 0), ("speed/DecelerationByWeight", 1), ("speed/FrictionByWeight", 2)],
)
def test_weight_motion_curves_match_the_theater_at_every_point(curve: str, index: int) -> None:
    for weight, value in _points(curve):
        assert weightmotion.curves_at(weight)[index] == pytest.approx(value)


def test_every_melee_weapon_has_range_and_damage_with_a_source() -> None:
    melee = {n: w["melee"] for n, w in READS["weapons"].items() if "melee" in w}
    assert {"weapon_kabar", "weapon_gurkha"} <= set(melee)
    for stats in melee.values():
        assert stats["MeleeRange"]["value"] > 0
        assert stats["MeleeDamage"]["value"] > 0
        assert stats["MeleeRange"]["source"].startswith("theater_tug_39_")


def test_every_optic_gives_a_field_of_view_and_the_bipod_a_rule() -> None:
    assert READS["optics"]["optic_acog"]["fov"]["fov_wpn_scope"]["value"] == 14.0
    assert READS["optics"]["optic_scope_7x"]["fov"]["fov_wpn_scope"]["value"] == 10.0
    assert READS["bipod"]["template"]["bipod_height"]["value"] > 0
    assert READS["bipod"]["upgrades"]["underbarrel_bipod"]["allowed"]
    assert [p["x"] for p in READS["player"]["curves"]["focus/FocusTimeStamina"]] == [0.0, 100.0]


@pytest.mark.skipif(not THEATER.exists(), reason="the server theater is not on this machine")
def test_the_committed_reads_are_what_the_theater_gives_twice() -> None:
    first = dumps(theater_reads.document(theater_files.load_path(THEATER)))
    second = dumps(theater_reads.document(theater_files.load_path(THEATER)))
    assert first == second == theater_reads.READS_FILE.read_bytes()
