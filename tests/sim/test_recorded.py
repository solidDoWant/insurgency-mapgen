"""A comparison with a recording plays the recording's settings (`mapgen.sim.recorded`), never the default."""

from __future__ import annotations

import pytest

from mapgen.sim import jaxstock, server_settings
from mapgen.sim.jaxstock import STOCK_CVARS, fit_inputs, stock_params
from mapgen.sim.recorded import HELD, NOT_APPLIED, NOT_RECORDED, RecordedSettingsError, recorded
from mapgen.sim.settings import GameSettings

BLOCKED = "ins_bot_radio_range_blocked_fraction"


def _cvars() -> dict[str, str]:
    """A recording's cvars: each bot setting with a value that no layer of the settings file has."""
    cvars = {name: str(100 + i) for i, name in enumerate(sorted(set(STOCK_CVARS.values())))}
    cvars |= {name: str(3 + i) for i, name in enumerate(sorted(server_settings.GAME_FIELDS)) if name.startswith("mp_")}
    cvars |= {name: str(value) for name, value in HELD.items()}
    return cvars | {BLOCKED: "0.5", "mp_checkpoint_counterattack_disable": "1", "bot_damage": "0.25"}


def test_a_comparison_plays_the_recording_and_not_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    cvars = _cvars()
    got = recorded(cvars)
    expected = {n: float(cvars[c]) for n, c in STOCK_CVARS.items()}
    expected["share_unseen"] *= 0.5
    assert dict(got.stock) == expected
    for name, field in server_settings.GAME_FIELDS.items():
        if name.startswith("mp_"):
            assert getattr(got.game, field) == float(cvars[name])
    # The plugin sets it at each capture: not a setting of the recording.
    assert got.game.counterattack_disable == GameSettings().counterattack_disable

    def played() -> dict[str, float]:
        params = stock_params(got.stock)
        assert all(float(a) == float(b) for a, b in zip(params.low, params.high, strict=True))
        return {n: float(v) for n, v in zip(params.low._fields, params.low, strict=True)}

    before = played()
    assert before == pytest.approx(expected)
    monkeypatch.setattr(jaxstock, "STOCK_SETTINGS", dict.fromkeys(jaxstock.STOCK_SETTINGS, (7.0, 8.0)))
    monkeypatch.setattr(jaxstock, "PLUGIN_SETTINGS", dict.fromkeys(jaxstock.PLUGIN_SETTINGS, 9.0))
    assert played() == before


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"bot_vis_recognizetime_base": None}, "has no bot_vis_recognizetime_base"),
        ({BLOCKED: None}, f"has no {BLOCKED}"),
        ({"mp_cp_capture_time": None}, "has no mp_cp_capture_time"),
        ({"ins_bot_difficulty": "3"}, "the simulator plays 1"),
        ({"ins_bot_max_grenade_range": "600"}, "the simulator plays 900"),
    ],
)
def test_a_setting_that_a_comparison_would_not_apply_stops_it(change: dict[str, str | None], message: str) -> None:
    cvars = {n: v for n, v in (_cvars() | change).items() if v is not None}
    with pytest.raises(RecordedSettingsError, match=message):
        recorded(cvars)


def test_every_bot_setting_of_the_server_is_applied_held_or_named_as_left_open() -> None:
    # A setting that the file learns later and the reader knows nothing of stops the comparison.
    server = server_settings.load().with_plugin().settings
    names = {n for n in (*server_settings.PLAYED, *server_settings.NOT_PLAYED) if n.startswith(("bot_", "ins_bot_"))}
    cvars = _cvars() | {n: server.get(n, "1") for n in names - set(_cvars())}
    assert dict(recorded(cvars).not_applied) == {n: cvars[n] for n in NOT_APPLIED}
    assert len(recorded(cvars).stock) == len(STOCK_CVARS)


def test_a_setting_that_recordings_dont_hold_is_named_as_left_open() -> None:
    cvars = {n: v for n, v in _cvars().items() if n not in NOT_RECORDED}
    got = recorded(cvars)
    assert dict(got.not_applied) == dict.fromkeys(NOT_RECORDED, "not recorded")
    assert got.game.spawn_protect_time == GameSettings().spawn_protect_time
    assert got.game.lobby_size == GameSettings().lobby_size


def test_a_part_of_a_set_of_stock_settings_is_refused() -> None:
    with pytest.raises(ValueError, match="names each one"):
        stock_params((("recognise", 0.8),))


def test_calibration_plays_the_round_servers_settings() -> None:
    params = fit_inputs([1.0, 0.5, 1.0]).defend
    wanted = stock_params("default")
    assert [float(v) for v in (*params.low, *params.high)] == [float(v) for v in (*wanted.low, *wanted.high)]
