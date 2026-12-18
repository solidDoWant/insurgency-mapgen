"""The head-on step of the measurement puppet: the plugin source keeps its contract (the puppets walk by the
held-command path with the stuck rule, hold fire, and the step refuses a puppet that players walk through),
and the lane it uses exists in the fixture."""

import re
from pathlib import Path

from srctools import VMF, Keyvalues, Vec

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
FIXTURE = ROOT / "tests" / "fixtures" / "src" / "fixture_measure.vmf"


def _source() -> str:
    return (SOURCEMOD / "mapgen_headon.inc").read_text()


def _function(source: str, name: str) -> str:
    found = re.search(rf"\n[\w ]+ {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", source, re.S)
    assert found is not None, name
    return found.group(1)


def test_the_walkers_take_the_held_move_path_and_hold_fire() -> None:
    walking = _function(_source(), "HeadonWalking")
    assert "g_move[client] = MOVE_POINT;" in walking
    assert "g_fire[client] = false;" in walking
    assert "g_hasIntent[client] = false;" in walking
    drive = (SOURCEMOD / "mapgen_drive.inc").read_text()
    # The walkers skip the measurement command, so the stuck rule of the normal path runs for them.
    assert "bool headon = HeadonWalking(client);" in drive
    assert "if (Measuring() && !fireControl && !headon)" in drive
    assert "GuardStuck(client" in drive


def test_each_walker_goes_to_the_start_of_the_other() -> None:
    walking = _function(_source(), "HeadonWalking")
    assert "g_movePoint[client] = g_headonEnds[security ? 1 : 0];" in walking


def test_the_step_fails_with_no_collision_before_it_walks() -> None:
    run = _function(_source(), "HeadonRunCmd")
    assert run.index("HeadonPassable(security)") < run.index("g_headonState = HEADON_WALK;")
    assert '"no_collision"' in run
    passable = _function(_source(), "HeadonPassable")
    assert "m_CollisionGroup" in passable


def test_the_step_logs_each_tick_and_ends_after_15_seconds() -> None:
    source = _source()
    assert "#define HEADON_SECONDS 15.0" in source
    post = _function(source, "HeadonRunCmdPost")
    assert "mapgen_puppet headon_tick" in post
    assert "now >= HEADON_SECONDS" in post


def test_the_fixture_has_a_flat_lane_of_the_walked_length() -> None:
    lane = float(re.search(r"#define HEADON_LANE ([\d.]+)", _source()).group(1))  # type: ignore[union-attr]
    assert lane >= 600.0
    vmf = VMF.parse(Keyvalues.parse(FIXTURE.read_text(encoding="utf-8")))
    station = next(e for e in vmf.by_class["info_target"] if e["targetname"] == "measure_drop_flat")
    start = Vec.from_str(station["origin"])
    far = start.x + lane
    # No solid brush with the lane's height range crosses the lane, apart from the floor and the ceiling.
    for brush in vmf.brushes:
        low, high = brush.get_bbox()
        crosses_lane = low.y <= start.y <= high.y and low.x < far and high.x > start.x
        assert not (crosses_lane and low.z < 72 and high.z > 8), (low, high)
