"""Level 0 plays a launcher as a gun: one round, the launcher's reload, and a switch time for each draw."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env, level0guns
from mapgen.sim.guns import GUNS
from mapgen.sim.launchers import load_table
from mapgen.sim.level0env import Level0Config, Level0EnvError, reset, scripted_policy, step

NO_ERROR = {
    "reaction_time": (0.0, 0.0),
    "aim_spread": (0.0, 0.0),
    "tracking_lag": (0.0, 0.0),
    "decision_noise": (0.0, 0.0),
}
RPG = "weapon_rpg7"
UNDERBARREL = "weapon_m203_he+underbarrel_m203_he"
STEPS = 120
AT4_AFTER_FIRE = 1.29
GOLDEN = {r["name"]: r for r in json.loads(Path("tests/fixtures/engine_golden.json").read_text())["values"]}


def _config(launcher: str | None = RPG, **extra: Any) -> Level0Config:
    return Level0Config(
        batch=4,
        episode_seconds=STEPS / 10,
        knob_ranges={**NO_ERROR, **extra.pop("knobs", {})},
        guns="full",
        launcher=launcher,
        map_seeds=1,
        **extra,
    )


def _play(
    config: Level0Config, away: set[int] | None = None
) -> tuple[Any, np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """The final state and the rounds fired in each step (steps x episodes) with the trigger held, reload asked (a
    one-round gun reloads only when asked; with the round in it the ask does nothing) and the launcher wanted away at
    the steps of `away`."""
    state, obs = reset(jax.random.key(3), config)
    fired = []
    bad = []
    hits = []
    for k in range(STEPS):
        action = scripted_policy(obs, jax.random.key(k))
        want_out = jnp.full_like(action.fire, k not in (away or set()))
        result = step(
            state, action._replace(fire=jnp.ones_like(action.fire), reload=jnp.ones_like(action.fire), switch=want_out)
        )
        fired.append(np.asarray(result.info.shots))
        bad.append(np.asarray(result.info.bad_reload))
        hits.append(np.asarray(result.info.hit))
        state, obs = result.state, result.observation
    return state, np.stack(fired), np.stack(bad), np.stack(hits)


def _shots(away: set[int] | None = None, launcher: str | None = RPG) -> np.ndarray[Any, Any]:
    return _play(_config(launcher), away)[1]


def _first(shots: np.ndarray[Any, Any], start: int = 0) -> int:
    return int(np.argmax(shots[start:].sum(axis=1) > 0)) + start


def _entry(row: str, name: str) -> float:
    entry = load_table()[row]
    return float(({**entry["interim"], **entry["timing"]})[name]["value"])


def test_the_launcher_gun_takes_its_numbers_from_the_table() -> None:
    gun = level0guns.launcher_gun(UNDERBARREL)
    assert gun.magazine == 1
    assert gun.cycle == _entry(UNDERBARREL, "reload_time")
    assert gun.empty == gun.cycle
    # No clips at spawn and five carried: the round in the gun and four spares.
    assert gun.spares == 4
    assert gun.spread == math.radians(_entry(UNDERBARREL, "spread_angle"))
    assert level0guns.launcher_gun(RPG).spares == 0


def test_an_unknown_launcher_is_refused() -> None:
    with pytest.raises(Level0EnvError, match="unknown launcher"):
        _config("weapon_nothing")
    with pytest.raises(Level0EnvError, match="needs a gun"):
        Level0Config(guns="off", launcher=RPG)


def test_the_first_round_waits_the_switch_time() -> None:
    shots = _shots()
    first = _first(shots)
    # The rifle is put away first, then the launcher comes out.
    holster = GUNS["weapon_m4a1"].holster
    assert holster is not None
    switch = holster + _entry(RPG, "switch_time")
    # The step that ends at `switch` seconds can fire: step k ends at (k + 1) / 10 s.
    assert abs((first + 1) / 10 - switch) <= 0.1 + 1e-6
    assert shots[:first].sum() == 0


def test_a_launcher_fires_one_round_then_waits_its_reload() -> None:
    shots = _shots(launcher=UNDERBARREL)
    first = _first(shots)
    again = _first(shots, first + 1)
    reload = _entry(UNDERBARREL, "reload_time")
    assert shots[first].max() == 1
    assert abs((again - first) / 10 - reload) <= 0.1 + 1e-6


def test_the_rpg_has_one_round() -> None:
    assert _shots().sum(axis=0).max() == 1


def test_switching_away_stops_fire_and_switching_back_charges_the_time(monkeypatch: pytest.MonkeyPatch) -> None:
    # A reload shorter than the switch, so the switch is what the bot waits for after it comes back.
    _with_table(monkeypatch, UNDERBARREL, reload_time=0.3)
    plain = _shots(launcher=UNDERBARREL)
    first = _first(plain)
    away_at = first + 1
    back_at = away_at + 40
    shots = _shots(set(range(away_at, back_at)), launcher=UNDERBARREL)
    switch = _entry(UNDERBARREL, "switch_time")
    assert _first(shots) == first
    # Away: no round between the two switches.
    assert shots[away_at:back_at].sum() == 0
    after = _first(shots, back_at + 1)
    assert abs((after - back_at) / 10 - switch) <= 0.1 + 1e-6


def _switching_steps(config: Level0Config, away_at: int, back_at: int) -> tuple[int, int]:
    """How many steps the bot sees a switch under way after the launcher is asked away at `away_at`, and after it
    is asked back at `back_at` (the launcher is out and settled at both)."""
    state, obs = reset(jax.random.key(3), config)
    putting_away = bringing_out = 0
    for k in range(STEPS):
        action = scripted_policy(obs, jax.random.key(k))
        want_out = jnp.full_like(action.fire, not away_at <= k < back_at)
        result = step(state, action._replace(switch=want_out))
        state, obs = result.state, result.observation
        under_way = bool(np.all(obs.launcher_switching))
        putting_away += under_way and away_at <= k < back_at
        bringing_out += under_way and k >= back_at
    return putting_away, bringing_out


def test_putting_the_launcher_away_takes_its_holster_time_not_its_draw_time(monkeypatch: pytest.MonkeyPatch) -> None:
    # Draw 0.5 s, holster 2.0 s: far enough apart that a one-time model cannot pass.
    _with_table(monkeypatch, UNDERBARREL, switch_time=0.5, switch_out_time=2.0)
    putting_away, bringing_out = _switching_steps(_config(UNDERBARREL), 20, 60)
    assert abs(putting_away - 20) <= 1
    assert abs(bringing_out - 5) <= 1


def _put_away_steps(rifle_draw: float | None, launcher: str = "weapon_at4") -> int:
    gun = dataclasses.replace(GUNS["weapon_m4a1"], draw=rifle_draw)
    putting_away, _ = _switching_steps(_config(launcher, gun=gun), 20, 80)
    return putting_away


@pytest.mark.parametrize("draw", [0.3, 1.5])
def test_putting_the_at4_away_after_a_shot_takes_its_after_fire_holster_plus_the_played_weapons_draw(
    draw: float,
) -> None:
    # The scripted bot has fired the AT4 by the time it is asked away.
    assert abs(_put_away_steps(draw) - (AT4_AFTER_FIRE + draw) * 10) <= 1


def test_a_played_weapon_with_no_draw_time_adds_the_m4a1_draw() -> None:
    assert abs(_put_away_steps(None) - (AT4_AFTER_FIRE + 0.7187) * 10) <= 1


def test_a_measured_put_away_row_does_not_add_the_played_weapons_draw() -> None:
    steps = _put_away_steps(1.5, UNDERBARREL)
    assert abs(steps - 0.889 * 10) <= 1


def test_a_row_with_no_holster_time_uses_its_draw_time(monkeypatch: pytest.MonkeyPatch) -> None:
    table = load_table()
    del table[UNDERBARREL]["timing"]["switch_out_time"]
    monkeypatch.setattr(level0guns, "load_table", lambda: table)
    monkeypatch.setattr(level0env, "_RESETS", {})
    assert level0guns.launcher_values(UNDERBARREL)["switch_out_time"] == _entry(UNDERBARREL, "switch_time")


def _with_table(monkeypatch: pytest.MonkeyPatch, row: str, **edits: Any) -> None:
    table = load_table()
    entry = table[row]
    for name, value in edits.items():
        if name == "spread_angle":
            entry["interim"][name]["value"] = value
        elif name in ("reload_time", "switch_time", "switch_out_time"):
            entry["timing"][name]["value"] = value
        else:
            entry["rounds"][name] = {"value": value}
    monkeypatch.setattr(level0guns, "load_table", lambda: table)
    # The compiled draw read the old table.
    monkeypatch.setattr(level0env, "_RESETS", {})


def test_a_launchers_spread_moves_the_shot(monkeypatch: pytest.MonkeyPatch) -> None:
    exact = _play(_config(RPG))[3].sum()
    assert exact > 0
    _with_table(monkeypatch, RPG, spread_angle=40.0)
    # A cone this wide puts the round off the target.
    assert _play(_config(RPG))[3].sum() < exact


def test_a_launcher_does_not_kick_like_a_rifle() -> None:
    table = reset(jax.random.key(3), _config(RPG))[0].recoil_table
    assert float(jnp.abs(table.vertical).max()) == 0.0
    assert float(jnp.abs(table.lateral).max()) == 0.0
    assert float(jnp.abs(table.aim_punch).max()) == 0.0


def test_a_rocket_leaves_as_wide_as_measured() -> None:
    measured = GOLDEN["rocket_spread.weapon_rpg7.axis_degrees"]
    table = reset(jax.random.key(3), _config(RPG))[0].recoil_table
    # An even disc has half its radius as the root mean square on each axis.
    assert float(jnp.ravel(table.spread)[0]) / 2.0 == pytest.approx(measured["expected"], abs=measured["tolerance"])
    assert level0guns.launcher_values(UNDERBARREL)["spread_angle"] == _entry(UNDERBARREL, "spread_angle")


def test_rounds_are_capped_at_the_clips_a_player_may_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_table(monkeypatch, UNDERBARREL, clips_max=3)
    assert level0guns.launcher_gun(UNDERBARREL).spares == 2
    _with_table(monkeypatch, UNDERBARREL, clips_max=99)
    assert level0guns.launcher_gun(UNDERBARREL).spares == 4


def test_a_launcher_asked_away_stays_away_with_decision_noise() -> None:
    config = _config(UNDERBARREL, knobs={"decision_noise": (0.3, 0.3)})
    state, shots, _, _ = _play(config, away=set(range(40, STEPS)))
    assert not bool(np.asarray(state.gun["out"]).any())
    assert shots[45:].sum() == 0
    # One switch is one wait: the launcher is not drawn again by a repeated switch.
    assert float(np.asarray(state.gun["wait"]).max()) == 0.0


def test_a_launcher_with_no_round_left_or_put_away_is_not_a_dry_gun() -> None:
    spent = _play(_config(RPG))[2]
    assert spent.sum() == 0
    away = _play(_config(UNDERBARREL), away=set(range(0, STEPS)))[2]
    assert away.sum() == 0


def test_no_launcher_leaves_the_state_and_the_intent_as_before() -> None:
    state, obs = reset(jax.random.key(3), _config(None))
    assert "out" not in state.gun
    assert state.history.switch is None
    result = step(state, scripted_policy(obs, jax.random.key(0)))
    assert result.state.history.switch is None


def test_a_launcher_refuses_the_target_health_models() -> None:
    with pytest.raises(Level0EnvError, match="target_health"):
        Level0Config(guns="full", launcher=RPG, target_health=True)


@pytest.mark.parametrize("draw", [0.3, 1.5])
def test_a_mixed_batch_charges_each_launcher_episode_the_played_rifles_draw(draw: float) -> None:
    rifle = dataclasses.replace(GUNS["weapon_m4a1"], draw=draw)
    _, gun, pick, _ = level0guns.mixed(rifle, ("weapon_at4", "weapon_rpg7"), 1.0, jax.random.key(0), 16)
    holsters = {1: 1.000, 2: 0.909}
    assert set(np.asarray(pick).tolist()) == {1, 2}
    for index, seconds in zip(np.asarray(pick), np.asarray(gun["switch_out_seconds"])[:, 0], strict=True):
        assert seconds == pytest.approx(holsters[int(index)] + draw, abs=1e-5)


def test_a_launcher_with_an_unknown_rifle_weapon_is_refused() -> None:
    with pytest.raises(Level0EnvError, match="unknown weapon"):
        _config("weapon_at4", weapon="weapon_nonexistent")


def test_a_launcher_with_a_rifle_gun_that_is_not_measured_is_refused() -> None:
    unmeasured = dataclasses.replace(GUNS["weapon_m4a1"], cycle=None)
    with pytest.raises(Level0EnvError, match="no value for"):
        _config("weapon_at4", gun=unmeasured)


def _away_seconds(fire_first: bool) -> float:
    """Seconds the AT4 takes to go away: five steps hold the trigger (or not), the next step asks for it away."""
    rifle = GUNS["weapon_m4a1"]
    tables, state = level0guns.initial(level0guns.launcher_gun("weapon_at4"), 1)
    drawn = level0guns.with_launcher(state, "weapon_at4", rifle)
    g = {k: v[0] for k, v in drawn.items()}
    g["wait"] = jnp.zeros_like(g["wait"])
    g["switch_left"] = jnp.zeros_like(g["switch_left"])
    for i, (fire, switch) in enumerate([(fire_first, True)] * 5 + [(False, False)]):
        g, _ = level0guns.tick(
            tables,
            g,
            unlimited=jnp.bool_(False),
            firing=jnp.bool_(fire),
            reload=jnp.bool_(False),
            key=jax.random.key(i),
            switch=jnp.bool_(switch),
        )
    return float(g["switch_left"][0])


def test_putting_a_launcher_away_after_firing_takes_the_after_fire_time() -> None:
    cells = load_table()["weapon_at4"]["timing"]
    draw = level0guns.DEFAULT_DRAW
    assert _away_seconds(True) == pytest.approx(cells["switch_out_time_after_fire"]["value"] + draw, abs=1e-5)
    assert _away_seconds(False) == pytest.approx(cells["switch_out_time"]["value"] + draw, abs=1e-5)
