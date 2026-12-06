"""The server-settings range table and its seeded sampler."""

from __future__ import annotations

import dataclasses

import pytest

from mapgen.sim.settings import (
    ROUND_SERVER,
    SETTING_RANGES,
    SETTING_SWITCHES,
    SettingRange,
    SettingsError,
    sample_settings,
    setting_points,
    sweep_settings,
)


@pytest.mark.parametrize("seed", range(40))
def test_every_draw_is_inside_its_range(seed: int) -> None:
    drawn = sample_settings(seed)
    for name, r in SETTING_RANGES.items():
        value = getattr(drawn, name)
        assert r.low <= value <= r.high, name
        assert type(value) is type(getattr(ROUND_SERVER, name)), name
    for name in SETTING_SWITCHES:
        assert isinstance(getattr(drawn, name), bool)


def test_same_seed_gives_the_same_draw() -> None:
    assert sample_settings(7) == sample_settings(7)
    assert sample_settings(7) != sample_settings(8)


def test_draws_cover_both_halves_of_a_range() -> None:
    values = [sample_settings(s).capture_time for s in range(200)]
    r = SETTING_RANGES["capture_time"]
    assert min(values) < r.centre < max(values)
    assert {sample_settings(s).bm2_respawn for s in range(50)} == {True, False}


def test_unmodelled_settings_keep_the_base_value() -> None:
    base = dataclasses.replace(ROUND_SERVER, preround_time=3.0)
    assert sample_settings(1, base).preround_time == 3.0


@pytest.mark.parametrize("name", sorted(SETTING_RANGES))
def test_sweep_points_are_the_ends_and_the_centre(name: str) -> None:
    low, centre, high = sweep_settings(name)
    r = SETTING_RANGES[name]
    assert (getattr(low, name), getattr(centre, name), getattr(high, name)) == (r.low, r.centre, r.high)
    assert setting_points(name) == (r.low, r.centre, r.high)
    assert centre == ROUND_SERVER


def test_unknown_setting_is_refused() -> None:
    with pytest.raises(SettingsError):
        setting_points("nope")


# Ends read from the owner's cfgs, the stock playlists and the server library: (low, high).
SOURCED_ENDS = {
    "counterattack_duration": (40.0, 150.0),
    "counterattack_duration_finale": (120.0, 180.0),
    "speedup_rate": (None, 0.33),
    "capture_time": (15.0, None),
    "wave_dpr_attackers": (0.1, None),
    "wave_count_attackers": (5, None),
    "round_time": (210.0, None),
}


@pytest.mark.parametrize("name", sorted(SOURCED_ENDS))
def test_sourced_ends_match_the_files(name: str) -> None:
    low, high = SOURCED_ENDS[name]
    r = SETTING_RANGES[name]
    if low is not None:
        assert r.low == low
        assert not r.low_from.startswith("estimate")
    if high is not None:
        assert r.high == high
        assert not r.high_from.startswith("estimate")


@pytest.mark.parametrize("name", sorted(SETTING_RANGES))
def test_every_end_names_its_source(name: str) -> None:
    r = SETTING_RANGES[name]
    assert r.low_from.strip()
    assert r.high_from.strip()


def test_a_range_without_a_source_is_refused() -> None:
    with pytest.raises(SettingsError):
        SettingRange(1.0, 2.0, 3.0, "", "estimate")
