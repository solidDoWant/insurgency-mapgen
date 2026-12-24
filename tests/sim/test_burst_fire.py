"""Fire modes: burst and semi values, gun rules, the order's fire mode and the drawn burst-only gun."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0draw, level0guns, level0loadout, level0weapons, trainer, weapon_stats
from mapgen.sim.constants import TICK
from mapgen.sim.guns import AUTO, BURST, Gun, table_row
from mapgen.sim.jaxmotor import FIRE_AUTO, FIRE_BURST, FIRE_SEMI, FIRE_WEAPON
from mapgen.sim.level0env import Level0Config, reset, scripted_policy, step, with_order

CYCLE = 0.25
DELAY = 0.6
ROUNDS = 3


def _gun(**changes: Any) -> Gun:
    base = Gun(
        cycle=CYCLE,
        magazine=30,
        spares=2,
        chamber=True,
        tactical=2.0,
        empty=3.0,
        burst_rounds=ROUNDS,
        burst_delay=DELAY,
        # The change of the mode has its own tests (`test_fire_mode_change.py`).
        mode_change=0.0,
    )
    return replace(base, **changes)


def _shots(gun: Gun, trigger: list[bool], burst: bool) -> list[int]:
    """The rounds the gun fires in each tick while the trigger follows `trigger`."""
    tables, state = level0guns.initial(gun, 1)
    g = {k: v[0] for k, v in state.items()}
    out = []
    for i, held in enumerate(trigger):
        g, fired = level0guns.tick(
            tables,
            g,
            unlimited=jnp.bool_(False),
            firing=jnp.bool_(held),
            reload=jnp.bool_(False),
            key=jax.random.key(i),
            burst=jnp.bool_(burst),
        )
        out.append(int(fired))
    return out


def test_a_fire_order_that_stays_fires_burst_after_burst() -> None:
    # The rounds leave a fire cycle apart (0, 0.25 and 0.5 s), and the delay runs from the last round, so the second
    # burst starts in the tick that holds 0.5 s plus the delay, not at the next fire cycle.
    shots = _shots(_gun(), [True] * 30, burst=True)
    starts = [i for i, n in enumerate(shots) if n]
    assert starts[:3] == [0, 2, 5]
    assert starts[3] == int((0.5 + DELAY) / TICK + 1e-6)
    assert sum(shots[: starts[3]]) == ROUNDS


def test_the_burst_goes_on_after_the_trigger_is_released() -> None:
    shots = _shots(_gun(), [True, False, False, False, False, False, False, False], burst=True)
    assert sum(shots) == ROUNDS


def test_a_burst_starts_only_with_the_trigger() -> None:
    late = [True] + [False] * 14 + [True] * 15
    assert [i for i, n in enumerate(_shots(_gun(), late, burst=True)) if n][3] == 15


def test_a_gun_in_its_other_mode_fires_every_cycle_while_held() -> None:
    shots = _shots(_gun(), [True] * 30, burst=False)
    # 3 s of fire at a 0.25 s cycle.
    assert sum(shots) == 12


def test_the_request_is_ignored_by_a_gun_with_no_burst_mode() -> None:
    plain = _gun(burst_rounds=0, burst_delay=0.0)
    assert _shots(plain, [True] * 30, burst=True) == _shots(plain, [True] * 30, burst=False)


def test_a_burst_only_gun_fires_bursts_without_the_request() -> None:
    only = _gun(burst_only=True)
    assert _shots(only, [True] * 30, burst=False) == _shots(_gun(), [True] * 30, burst=True)


def test_a_burst_ends_when_the_magazine_runs_dry() -> None:
    shots = _shots(_gun(magazine=2, spares=0), [True] * 10, burst=True)
    assert sum(shots) == 2


def _semi_shots(gun: Gun, trigger: list[bool], semi: bool) -> list[int]:
    tables, state = level0guns.initial(gun, 1)
    g = {k: v[0] for k, v in state.items()}
    out = []
    for i, held in enumerate(trigger):
        g, fired = level0guns.tick(
            tables,
            g,
            unlimited=jnp.bool_(False),
            firing=jnp.bool_(held),
            reload=jnp.bool_(False),
            key=jax.random.key(i),
            semi=jnp.bool_(semi),
        )
        out.append(int(fired))
    return out


def test_a_bot_that_keeps_firing_in_semi_mode_taps_at_the_guns_cycle() -> None:
    gun = _gun(has_semi=True)
    held = sum(_semi_shots(gun, [True] * 30, semi=True))
    assert held > 5
    assert held == sum(_semi_shots(gun, [True] * 30, semi=False))
    # Press, release, press: a second round once the fire cycle's wait of the first has passed (3 ticks of 0.1 s).
    assert sum(_semi_shots(gun, [True, False, True] + [False] * 27, semi=True)) == 2
    pressed_twice = [True] + [False] * 14 + [True] + [False] * 14
    assert sum(_semi_shots(gun, pressed_twice, semi=True)) == 2


def test_the_burst_values_come_from_the_theater_with_the_engine_defaults() -> None:
    doc = weapon_stats.load()
    beretta = table_row(doc, "weapon_beretta93r")
    assert (beretta.burst_rounds, beretta.burst_delay, beretta.burst_only) == (3, 0.1, True)
    # ``bursts`` set to 1 in the theater gives two rounds; ``burst_delay`` set to 0.22 gives that delay.
    ump = table_row(doc, "weapon_ump45")
    assert (ump.burst_rounds, ump.burst_delay, ump.burst_only) == (2, 0.1, False)
    assert table_row(doc, "weapon_m16a4").burst_delay == pytest.approx(0.22)
    g36 = table_row(doc, "weapon_g36c")
    assert (g36.burst_rounds, g36.burst_only) == (3, False)
    # A weapon with no burst mode has no burst, even when the theater sets a burst delay for it.
    hk = table_row(doc, "weapon_hk417")
    assert (hk.burst_rounds, hk.burst_delay) == (0, 0.0)


def test_the_stat_vector_holds_the_burst_values_of_a_burst_weapon_only() -> None:
    doc = weapon_stats.load()
    layout = list(weapon_stats.LAYOUT)
    beretta = weapon_stats.vector(doc, "weapon_beretta93r")
    m4 = weapon_stats.vector(doc, "weapon_m4a1")
    assert beretta[layout.index("cycling_burst")] == 1.0
    assert m4[layout.index("cycling_burst")] == -1.0
    _, lo, hi = weapon_stats.SCALES["cycling_burst_count"]
    assert beretta[layout.index("cycling_burst_count")] == pytest.approx(2 * (3 - lo) / (hi - lo) - 1)
    assert m4[layout.index("cycling_burst_count")] == pytest.approx(-1.0)


def test_the_beretta_is_in_the_draw_and_the_burst_columns_are_played_with_a_drawn_gun() -> None:
    assert "weapon_beretta93r" in level0weapons.pool().weapons
    assert "weapon_beretta93r" not in level0draw.DrawConfig().held_out
    burst = {"cycling_burst", "cycling_burst_count", "cycling_burst_delay"}
    assert burst <= set(level0loadout.played_columns("aim", bursts=True))
    assert not burst & set(level0loadout.played_columns("aim"))
    assert not burst & set(level0loadout.played_columns("off", bursts=True))


def test_the_network_has_no_fire_mode_column_and_the_fire_mode_is_not_a_switch() -> None:
    assert trainer.extra_choices(trainer.TrainConfig()) == 0
    assert trainer.extra_choices(trainer.TrainConfig(lean=True)) == trainer.LEAN_CHOICES
    assert not hasattr(trainer, "FIRE_MODE_CHOICES")
    with pytest.raises(ValueError, match="fire_mode"):
        trainer.TrainConfig.model_validate({"fire_mode": True})
    _, obs = reset(jax.random.key(0), Level0Config(batch=4, episode_seconds=1.0, map_seeds=1))
    wide = jnp.ones((4, trainer.ACTION + trainer.LEAN_CHOICES + trainer.SWITCH_CHOICES), jnp.float32)
    assert trainer.to_intent(obs, wide).fire_mode is None


def test_the_weapons_semi_values_come_from_the_theater_modes() -> None:
    doc = weapon_stats.load()
    only = table_row(doc, "weapon_l1a1")
    assert (only.has_semi, only.semi_only) == (True, True)
    both = table_row(doc, "weapon_m4a1")
    assert (both.has_semi, both.semi_only) == (True, False)
    assert table_row(doc, "weapon_beretta93r").has_semi is False


def _config(**changes: Any) -> Level0Config:
    return Level0Config(
        batch=8,
        episode_seconds=3.0,
        knob_ranges={
            "reaction_time": (0.0, 0.0),
            "aim_spread": (0.0, 0.0),
            "tracking_lag": (0.0, 0.0),
            "decision_noise": (0.0, 0.0),
        },
        guns="full",
        map_seeds=1,
        gun=changes.pop("gun", _gun()),
        orders=True,
        order_stage="aim",
        **changes,
    )


def _fired(config: Level0Config, mode: int, steps: int = 20, trigger: Any = None) -> int:
    """The rounds one episode fires over `steps` steps when its order asks for fire mode `mode`. `trigger(i)` is the
    fire bit of step `i` (held by default)."""
    state, obs = reset(jax.random.key(2), config)
    order = state.order._replace(fire_mode=jnp.full(config.batch, mode, jnp.int32))
    state = with_order(state, order)
    total = 0
    for i in range(steps):
        intents = scripted_policy(obs, jax.random.key(i))
        held = True if trigger is None else trigger(i)
        intents = intents._replace(fire=jnp.full(config.batch, held, jnp.bool_))
        result = step(state, intents)
        state, obs = result.state, result.observation
        total += int(result.state.gun["shots"][0, 0])
    return total


def test_a_burst_order_fires_bursts_and_an_automatic_order_fires_every_cycle() -> None:
    config = _config()
    # In burst mode the delay follows each 3 rounds; otherwise a round leaves every cycle.
    assert 3 <= _fired(config, FIRE_BURST) < _fired(config, FIRE_AUTO)
    # No mode asked: the weapon's own, which for this gun is automatic fire.
    assert _fired(config, FIRE_WEAPON) == _fired(config, FIRE_AUTO)


def test_a_semi_order_fires_at_the_cycle_and_one_round_per_short_press() -> None:
    config = _config(gun=_gun(has_semi=True))
    assert _fired(config, FIRE_SEMI) == _fired(config, FIRE_AUTO)
    # Four presses (fire set in steps 0, 5, 10 and 15 only) give four rounds: each press is a new round.
    assert _fired(config, FIRE_SEMI, trigger=lambda i: i % 5 == 0) == 4
    # A gun with no semi mode ignores the order and fires on in its own mode.
    assert _fired(_config(), FIRE_SEMI) == _fired(_config(), FIRE_AUTO)


def test_holding_fire_on_a_semi_only_gun_fires_at_its_cycle_whatever_the_order_says() -> None:
    config = _config(gun=_gun(has_semi=True, semi_only=True, burst_rounds=0))
    for mode in (FIRE_WEAPON, FIRE_AUTO, FIRE_SEMI):
        assert _fired(config, mode) == _fired(_config(), FIRE_AUTO), mode
    assert _fired(config, FIRE_AUTO, trigger=lambda i: i % 5 == 0) == 4


def _loadout_config(**changes: Any) -> Level0Config:
    return _config(target_health=True, episode_loadout=True, **changes)


def _scaled_value(name: str, value: float) -> float:
    _, lo, hi = weapon_stats.SCALES[name]
    return float(2 * (value - lo) / (hi - lo) - 1)


def test_the_observation_reads_the_burst_columns_only_when_the_weapon_is_drawn() -> None:
    layout = list(weapon_stats.LAYOUT)
    played = ("cycling_burst", "cycling_burst_count", "cycling_burst_delay", "fire_semi", "fire_full")
    _, off = reset(jax.random.key(1), _loadout_config())
    assert not np.any(np.asarray(off.own_weapon)[:, [layout.index(n) for n in played]])
    drawn = _loadout_config(weapon_draw=True)
    assert drawn.plays_bursts
    _, obs = reset(jax.random.key(1), drawn)
    assert np.any(np.asarray(obs.own_weapon)[:, [layout.index(n) for n in played]])


def test_the_observation_has_no_fire_mode_inputs() -> None:
    _, obs = reset(jax.random.key(2), _config())
    assert not hasattr(obs, "fire_burst")
    assert trainer.features(obs).shape[-1] == trainer.feature_count(orders=True) + obs.ray_dist.shape[-1] * 3


def test_a_reload_asked_in_the_middle_of_a_burst_is_refused_and_the_burst_fires_out() -> None:
    tables, state = level0guns.initial(_gun(), 1)
    g = {k: v[0] for k, v in state.items()}
    fired = 0
    # The trigger is held for the first tick only and the reload is asked in the second.
    for i in range(80):
        g, shots = level0guns.tick(
            tables,
            g,
            unlimited=jnp.bool_(False),
            firing=jnp.bool_(i == 0),
            reload=jnp.bool_(i == 1),
            key=jax.random.key(i),
            burst=jnp.bool_(True),
        )
        fired += int(shots)
        if i == 1:
            assert int(g["kind"][0]) == 0
    assert fired == ROUNDS
    assert int(g["clip"][0]) == int(tables.start_rounds[0]) - ROUNDS


def test_the_drawn_gun_table_holds_the_perturbed_burst_values() -> None:
    weapons = level0weapons.pool().weapons
    index = weapons.index("weapon_beretta93r")
    names = level0draw.FACTOR_NAMES
    factors = np.ones(len(names), np.float32)
    factors[names.index("cycling_burst_count")] = 1.5
    factors[names.index("cycling_burst_delay")] = 2.0
    table = level0weapons.episode_guns(index, jnp.asarray(factors))
    # 3 rounds times 1.5 is 4.5, which rounds half to even; 0.1 s times 2.
    assert int(table.burst_rounds[0]) == 4
    # 0.2 s is 12.8 game ticks of 1/64 s, so the gun waits 13.
    assert float(table.burst_delay[0]) == pytest.approx(13 / 64)
    assert int(table.start_mode[0]) == BURST
    plain = level0weapons.episode_guns(index, jnp.ones(len(names), jnp.float32))
    assert int(plain.burst_rounds[0]) == 3
    m4 = level0weapons.episode_guns(weapons.index("weapon_m4a1"), jnp.ones(len(names), jnp.float32))
    assert (int(m4.burst_rounds[0]), int(m4.start_mode[0])) == (0, AUTO)


def test_a_drawn_burst_only_weapon_fires_bursts_in_the_environment() -> None:
    config = _loadout_config(weapon_draw=True)
    state, obs = reset(jax.random.key(4), config)
    index = level0weapons.pool().weapons.index("weapon_beretta93r")
    factors = jnp.ones(len(level0draw.FACTOR_NAMES), jnp.float32)
    one = level0weapons.episode_guns(index, factors)
    table = jax.tree.map(lambda a: jnp.broadcast_to(a[None], (config.batch, *a.shape)), one)
    gun = {
        **state.gun,
        "clip": jnp.broadcast_to(table.magazine, state.gun["clip"].shape).astype(state.gun["clip"].dtype),
        # The weapon the reset drew may still be racking; the replaced gun starts ready.
        "wait": jnp.zeros_like(state.gun["wait"]),
        "fire_mode": table.start_mode,
    }
    state = state._replace(drawn_gun_table=table, gun=gun)
    total = 0
    # One second, in which the magazine of 20 does not run dry.
    for i in range(10):
        intents = scripted_policy(obs, jax.random.key(i))._replace(fire=jnp.ones(config.batch, jnp.bool_))
        result = step(state, intents)
        state, obs = result.state, result.observation
        total += int(result.state.gun["shots"][0, 0])
    # Burst after burst: three rounds, two cycles and the delay.
    period = 2 * float(one.cycle[0]) + float(one.burst_delay[0])
    assert total == pytest.approx(3 * 1.0 / period, abs=3)
    assert total < 1.0 / float(one.cycle[0])


def test_the_plays_bursts_rule_is_shared_by_the_environment_and_the_fingerprint() -> None:
    from mapgen.sim import fingerprint  # noqa: PLC0415

    cases: tuple[tuple[Literal["off", "aim", "full"], bool, bool], ...] = (
        # guns, weapon_draw -> plays bursts
        ("full", True, True),
        ("full", False, False),
        ("aim", True, True),
        ("off", True, False),
    )
    burst = {"cycling_burst", "cycling_burst_count", "cycling_burst_delay"}
    for guns, draw, expected in cases:
        env = Level0Config(batch=2, guns=guns, weapon_draw=draw, target_health=True, episode_loadout=True)
        assert env.plays_bursts is expected, (guns, draw)
        config = trainer.TrainConfig(guns=guns, weapon_draw=draw, episode_loadout=True)
        recorded = fingerprint.level0_fingerprint(config)["layout"]["observation"]["weapon_played_columns"]
        # A run with the draw records the columns of every gun mode: its stages play their own.
        recorded = recorded[guns] if draw else recorded
        assert (burst <= set(recorded)) is expected, (guns, draw)
    # A launcher stage plays no drawn weapon, so the draw alone brings no burst.
    assert level0loadout.plays_bursts("full", weapon_draw=True, launcher=True) is False


def test_the_behaviour_cloning_labels_are_as_wide_as_the_choices() -> None:
    config = _config()
    state, obs = reset(jax.random.key(3), config)
    label = trainer.teacher_actions(state, obs, scripted_policy(obs, jax.random.key(0)))
    assert label.shape[-1] == trainer.ACTION


def test_a_reload_press_with_no_spare_blocks_the_fire_for_half_a_second() -> None:
    tables, state = level0guns.initial(_gun(), 1)
    g = {k: v[0] for k, v in state.items()}
    # One round short of full, no spare magazine, and ready to fire.
    g = {**g, "clip": g["clip"] - 1, "mags": jnp.zeros_like(g["mags"]), "wait": jnp.zeros_like(g["wait"])}

    def press(firing: bool) -> float:
        after, _ = level0guns.tick(
            tables,
            g,
            unlimited=jnp.bool_(False),
            firing=jnp.bool_(firing),
            reload=jnp.bool_(True),
            key=jax.random.key(0),
        )
        assert int(after["kind"][0]) == 0
        return float(after["wait"][0])

    assert press(False) == pytest.approx(0.5)
    # With the trigger held and a round in the gun the game takes no press.
    assert press(True) < 0.5
