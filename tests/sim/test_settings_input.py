"""The server settings as inputs of the models of levels 1 and 2: one table, fixed scales, nothing left out."""

from __future__ import annotations

import dataclasses
import itertools
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import jaxstock, level0env, level0io, level1env, level2env, server_settings, settings
from mapgen.sim.features import Features
from mapgen.sim.settings import (
    NOT_INPUTS,
    OWNER_SERVER,
    ROUND_SERVER,
    SETTING_NAMES,
    SETTING_TABLE,
    STOCK_FIELDS,
    GameSettings,
    SettingRange,
    SettingsError,
    sample_settings,
    setting_inputs,
    setting_values,
)

# The draw itself is tested.
pytestmark = pytest.mark.drawn_server
# The played cvars that set no field of `GameSettings`: each group with the reason why no model reads it.
OTHER_CVARS = {
    "what a stock bot does: the models see it in its play": (
        *server_settings.BOT_CVARS,
        *server_settings._HEARING,
        *server_settings._AIMING,
        *server_settings._DIFFICULTY,
    ),
    # The row of each gun carries what these give (`gunaim.table_of`: widening, whether it sways), and only level 0
    # plays it: it reads how far its gun points beside its view (`gun_off`).
    "where a person's gun points beside the view, which it reads": server_settings._HANDLING,
    "the lives of a plugin's pool": tuple(f"{server_settings._LIVES}{n:02d}" for n in range(1, 21)),
    "the name of the theater, whose items have inputs of their own": (server_settings._THEATER,),
    "the supply points of an exam; the kits they buy are inputs": ("mp_supply_token_base",),
}


def _inputs(played: GameSettings) -> dict[str, float]:
    return dict(zip(SETTING_NAMES, setting_inputs(setting_values(played)), strict=True))


def test_every_played_setting_is_a_row_or_has_a_reason() -> None:
    fields = {f.name for f in dataclasses.fields(GameSettings)}
    # A map's chance takes two rows: whether the map sets one, and which.
    rows = set(SETTING_NAMES) - {"counterattack_map_chance"}
    assert len(SETTING_NAMES) == len(set(SETTING_NAMES))
    assert not rows & NOT_INPUTS.keys()
    assert rows | NOT_INPUTS.keys() == fields
    assert all(NOT_INPUTS.values())


def test_every_played_cvar_sets_a_field_or_has_a_reason() -> None:
    named = {*server_settings.GAME_FIELDS, *server_settings._SWITCHES}
    others = {name for group in OTHER_CVARS.values() for name in group}
    assert named | others >= server_settings.PLAYED


@pytest.mark.parametrize("row", [r for r in SETTING_TABLE if isinstance(r.trained, SettingRange)], ids=lambda r: r.name)
def test_a_value_outside_the_training_range_moves_only_its_own_input(row: settings.SettingRow) -> None:
    before = _inputs(dataclasses.replace(OWNER_SERVER, counterattack_chance=0.0))
    base = dataclasses.replace(OWNER_SERVER, counterattack_chance=0.0)
    after = _inputs(dataclasses.replace(base, **{row.name: row.scale}))
    assert after.pop(row.name) == 1.0
    before.pop(row.name)
    assert after == before


def test_another_owner_server_leaves_the_scales_and_the_layout_as_they_are(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layout = settings.settings_layout()
    monkeypatch.setattr(settings, "OWNER_SERVER", dataclasses.replace(OWNER_SERVER, capture_time=100.0))
    assert settings._around_server("capture_time", 15.0, 60.0, "a", "b").high == 100.0
    assert settings._number_row("capture_time", 120.0).share(30.0) == _inputs(OWNER_SERVER)["capture_time"] == 0.25
    assert settings.settings_layout() == layout


@pytest.mark.parametrize("value", [120.5, -1.0, float("nan")])
def test_a_value_without_room_in_its_scale_is_an_error_with_its_name(value: float) -> None:
    with pytest.raises(SettingsError, match=f"capture_time is {value!r}"):
        _inputs(dataclasses.replace(OWNER_SERVER, capture_time=value))


def test_a_missing_or_unknown_name_is_an_error() -> None:
    values = setting_values(OWNER_SERVER)
    with pytest.raises(SettingsError, match="unknown \\['nope'\\]"):
        setting_inputs({**values, "nope": 1.0})
    with pytest.raises(SettingsError, match="missing \\['round_time'\\]"):
        setting_inputs({n: v for n, v in values.items() if n != "round_time"})


def test_a_drawn_setting_that_differs_between_two_episodes_differs_in_the_input() -> None:
    differed = set()
    drawn = [sample_settings(seed, OWNER_SERVER) for seed in range(30)]
    for one, two in itertools.pairwise(drawn):
        fields = {f.name for f in dataclasses.fields(one) if getattr(one, f.name) != getattr(two, f.name)}
        assert fields <= set(SETTING_NAMES) | set(settings.UNSEEN_DRAWN)
        a, b = _inputs(one), _inputs(two)
        assert {n for n in SETTING_NAMES if a[n] != b[n]} >= fields - set(settings.UNSEEN_DRAWN)
        differed |= fields
    # Training draws every row.
    assert differed == set(SETTING_NAMES) - {"counterattack_map_chance"} | set(settings.UNSEEN_DRAWN)


def test_a_drawn_server_always_has_its_fatal_fall_speed_above_its_safe_one() -> None:
    drawn = [sample_settings(seed, OWNER_SERVER) for seed in range(200)]
    assert min(s.fall_speed_fatal - s.fall_speed_safe for s in drawn) >= settings.LEAST_FALL_SPAN
    assert {s.slow_on_hit for s in drawn} == {0, 1}


def test_level_0_reads_the_servers_values_with_the_scales_of_the_table() -> None:
    values = settings.play_values(dataclasses.replace(OWNER_SERVER, crawl_grace=0.3, slow_on_hit=0))
    read = level0io.server_input(values, (2,)) / jnp.asarray(level0io.SERVER_SCALES, jnp.float32)
    table = _inputs(dataclasses.replace(OWNER_SERVER, crawl_grace=0.3, slow_on_hit=0))
    np.testing.assert_allclose(np.asarray(read), [[table[n] for n in level0io.SERVER_VALUES]] * 2, rtol=1e-6)


def test_level_0s_training_draws_each_episodes_server_and_an_exam_does_not() -> None:
    keys = jax.random.split(jax.random.key(3), 256)
    training = level0env.Level0Config(batch=256, draw_server_values=True)
    drawn = level0env._episode_values(training, keys)
    for name in settings.PlayValues._fields:
        r = settings.SETTING_RANGES[name]
        column = np.asarray(getattr(drawn, name))
        assert column.min() >= r.low - 1e-4, name
        if name != "fall_speed_fatal":
            assert column.max() <= r.high + 1e-4, name
        assert 0.25 < np.mean(np.isclose(column, r.centre)) < 0.9, name
        assert len(np.unique(column)) > 1, name
    assert (np.asarray(drawn.fall_speed_fatal) - np.asarray(drawn.fall_speed_safe)).min() >= settings.LEAST_FALL_SPAN
    own = settings.play_values(OWNER_SERVER)
    for exam in (dataclasses.replace(training, holdout=True), level0env.Level0Config(batch=256)):
        kept = level0env._episode_values(exam, keys)
        for name in settings.PlayValues._fields:
            np.testing.assert_allclose(np.asarray(getattr(kept, name)), getattr(own, name))


def test_a_chance_of_zero_set_by_the_map_is_not_the_games_own_draw() -> None:
    own, none = (_inputs(dataclasses.replace(OWNER_SERVER, counterattack_chance=c)) for c in (0.0, None))
    assert own != none


def test_a_new_row_leaves_the_draws_of_the_others(monkeypatch: pytest.MonkeyPatch) -> None:
    before = sample_settings(5)
    monkeypatch.setattr(settings, "SETTING_TABLE", SETTING_TABLE[:-1])
    after = sample_settings(5)
    last = SETTING_NAMES[-1]
    assert dataclasses.replace(after, **{last: getattr(before, last)}) == before


def test_both_levels_read_the_settings_that_are_played() -> None:
    """A stage without counterattacks says so, whatever the episode drew; level 1 inside level 2 reads level 2's."""
    drawn = dataclasses.replace(sample_settings(3, OWNER_SERVER), counterattack_disable=False)
    features = Features(respawns=True, counterattacks=False)
    config = SimpleNamespace(stage=SimpleNamespace(features=features))
    episode = SimpleNamespace(settings=drawn)
    played = features.game_settings(drawn)
    one: Any = SimpleNamespace(config=config, episode=episode, _outer=None)
    two: Any = SimpleNamespace(settings=played)
    alone = level1env.Level1Env.settings_vector(one)
    np.testing.assert_array_equal(alone, level2env.Level2Env.settings_vector(two))
    assert alone[SETTING_NAMES.index("counterattack_disable")] == 1.0
    one._outer = object()
    inside = level1env.Level1Env.settings_vector(one)
    assert inside[SETTING_NAMES.index("counterattack_disable")] == 0.0


def test_the_stock_bot_fields_default_to_the_games_values() -> None:
    game = jaxstock.stock_params("default").low
    for name in STOCK_FIELDS:
        assert getattr(ROUND_SERVER, name) == pytest.approx(float(getattr(game, name.removeprefix("stock_"))))


def test_half_of_the_episodes_keep_the_games_value() -> None:
    drawn = [sample_settings(seed, OWNER_SERVER) for seed in range(200)]
    for name in STOCK_FIELDS:
        kept = sum(getattr(d, name) == getattr(OWNER_SERVER, name) for d in drawn)
        assert 70 < kept < 130, name


def test_the_stock_bots_of_an_episode_play_the_values_that_the_models_read() -> None:
    played = sample_settings(3, OWNER_SERVER)
    params = level2env.played_stock_params("server", played)
    for name in STOCK_FIELDS:
        for end in params:
            assert float(getattr(end, name.removeprefix("stock_"))) == pytest.approx(getattr(played, name))
    # A recording's own values stay.
    recorded = tuple((n, float(v)) for n, v in jaxstock.stock_params("default").low._asdict().items())
    assert float(level2env.played_stock_params(recorded, played).low.dark_near) == 1200.0
