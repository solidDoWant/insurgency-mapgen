"""The turn limit of each state comes from the theater values."""

from __future__ import annotations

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
    assert turning.turn_limit("sprint", values) == turning.TurnLimit(90.0, 90.0)
    assert turning.turn_limit("lean", values) == turning.TurnLimit(45.0, 45.0)
    assert turning.turn_limit("crawl", values) == turning.TurnLimit(18.0, 18.0)


@pytest.mark.parametrize("state", ["stand", "crouch", "prone"])
def test_a_state_without_a_theater_fraction_gets_the_cap(state: str) -> None:
    assert turning.turn_limit(
        state, doc(frac_turn_sprint=0.5, frac_turn_lean=0.5, frac_turn_crawl=0.5)
    ) == turning.TurnLimit(180.0, 180.0)


def test_a_theater_without_turning_values_gives_the_cap_everywhere() -> None:
    for state in turning.STATE_FRACTION_KEYS:
        assert turning.turn_limit(state, {"rows": []}) == turning.TurnLimit(180.0, 180.0)


def test_the_committed_stock_fractions_scale_the_cap() -> None:
    assert turning.turn_limit("sprint").yaw == pytest.approx(180.0 * 0.85)
    assert turning.turn_limit("lean").pitch == pytest.approx(180.0 * 0.95)
    assert turning.turn_limit("crawl").yaw == pytest.approx(90.0)


def test_the_prone_range_is_exposed_raw() -> None:
    values = doc(prone_yaw_limit_amount=80, prone_yaw_limit_approach=20, frac_turn_prone_limit=0)
    assert turning.prone_limit(values) == turning.ProneLimit(80.0, 20.0, 0.0)
    assert turning.prone_limit({"rows": []}) == turning.ProneLimit(None, None, None)
    assert turning.prone_limit() == turning.ProneLimit(80.0, 20.0, 0.0)


def test_an_unknown_state_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown state"):
        turning.turn_limit("swim", {"rows": []})
