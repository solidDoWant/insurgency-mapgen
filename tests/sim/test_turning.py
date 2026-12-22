"""The turn limit of each state comes from the theater values."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from mapgen.sim import turning


def doc(**keys: object) -> dict[str, object]:
    rows = [
        {
            "section": "player",
            "definition": "player_settings",
            "key": f"turning/{k}",
            "stock": {"state": "set", "value": v},
        }
        for k, v in keys.items()
    ]
    return {"rows": rows}


def test_a_state_with_a_fraction_gets_the_cap_times_the_fraction() -> None:
    values = doc(frac_turn_sprint=0.5, frac_turn_lean=0.25, frac_turn_crawl=0.1)
    assert turning.turn_limit("sprint", values, base=180.0) == turning.TurnLimit(90.0, 90.0)
    assert turning.turn_limit("lean", values, base=180.0) == turning.TurnLimit(45.0, 45.0)
    assert turning.turn_limit("crawl", values, base=180.0) == turning.TurnLimit(18.0, 18.0)


@pytest.mark.parametrize("state", ["stand", "crouch", "prone"])
def test_a_state_without_a_theater_fraction_gets_the_cap(state: str) -> None:
    assert turning.turn_limit(
        state, doc(frac_turn_sprint=0.5, frac_turn_lean=0.5, frac_turn_crawl=0.5), base=180.0
    ) == turning.TurnLimit(180.0, 180.0)


def test_a_theater_without_turning_values_gives_the_cap_everywhere() -> None:
    for state in turning.STATE_FRACTION_KEYS:
        assert turning.turn_limit(state, {"rows": []}, base=180.0) == turning.TurnLimit(180.0, 180.0)


def test_the_committed_stock_fractions_scale_the_cap() -> None:
    assert turning.turn_limit("sprint", base=180.0).yaw == pytest.approx(180.0 * 0.85)
    assert turning.turn_limit("lean", base=180.0).pitch == pytest.approx(180.0 * 0.95)
    assert turning.turn_limit("crawl", base=180.0).yaw == pytest.approx(90.0)


def test_the_prone_range_is_exposed_raw() -> None:
    values = doc(prone_yaw_limit_amount=80, prone_yaw_limit_approach=20, frac_turn_prone_limit=0)
    assert turning.prone_limit(values) == turning.ProneLimit(80.0, 20.0, 0.0)
    assert turning.prone_limit({"rows": []}) == turning.ProneLimit(None, None, None)
    assert turning.prone_limit() == turning.ProneLimit(80.0, 20.0, 0.0)


def test_an_unknown_state_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown state"):
        turning.turn_limit("swim", {"rows": []})


def test_an_explicit_base_replaces_the_cap_and_the_fractions_scale_it() -> None:
    values = doc(frac_turn_sprint=0.5, frac_turn_lean=0.25, frac_turn_crawl=0.1)
    assert turning.turn_limit("stand", values, base=580.0) == turning.TurnLimit(580.0, 580.0)
    assert turning.turn_limit("sprint", values, base=580.0) == turning.TurnLimit(290.0, 290.0)
    assert turning.turn_limit("crawl", values, base=580.0).yaw == pytest.approx(58.0)


def _active_base(mode: str | None) -> str:
    env = {k: v for k, v in os.environ.items() if k != "MAPGEN_HUMAN_LIMITS"}
    if mode is not None:
        env["MAPGEN_HUMAN_LIMITS"] = mode
    code = (
        "from mapgen.sim import turning; from mapgen.sim.jaxmotor import view_limit;"
        "print(turning.ACTIVE_BASE_TURN_RATE, float(view_limit(0, False, False, 580.0, 0.1)[0]),"
        "float(view_limit(0, False, True, 580.0, 0.1)[0]))"
    )
    run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    return run.stdout.strip()


@pytest.mark.parametrize("mode", ["turn", "all", None])
def test_the_turn_setting_lets_the_view_turn_up_to_the_measured_rate_per_tick(mode: str) -> None:
    base, stand, sprint = (float(x) for x in _active_base(mode).split())
    assert base == 580.0
    assert stand == pytest.approx(58.0, rel=1e-5)  # above 18 degrees per tick
    assert sprint == pytest.approx(580.0 * 0.85 * 0.1, rel=1e-5)


@pytest.mark.parametrize("mode", ["off", "aim"])
def test_without_the_turn_setting_the_limit_stays_at_the_placeholder_cap(mode: str) -> None:
    base, stand, sprint = (float(x) for x in _active_base(mode).split())
    assert base == 180.0
    assert stand == pytest.approx(18.0, rel=1e-5)
    assert sprint == pytest.approx(180.0 * 0.85 * 0.1, rel=1e-5)
