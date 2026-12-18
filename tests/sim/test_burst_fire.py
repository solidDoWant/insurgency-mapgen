"""Burst fire: the weapon's burst values, the gun's burst rules, the fire-mode choice and the drawn burst-only gun."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0draw, level0guns, level0loadout, level0weapons, trainer, weapon_stats
from mapgen.sim.constants import TICK
from mapgen.sim.guns import Gun, table_row
from mapgen.sim.level0env import Level0Config, reset, scripted_policy, step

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
            sees=jnp.bool_(True),
            key=jax.random.key(i),
            burst=jnp.bool_(burst),
        )
        out.append(int(fired))
    return out


def test_a_held_trigger_fires_one_burst_and_no_more() -> None:
    shots = _shots(_gun(), [True] * 30, burst=True)
    assert sum(shots) == ROUNDS
    # The rounds leave a fire cycle apart (0, 0.25 and 0.5 s: ticks 0, 2 and 5 of 0.1 s).
    assert [i for i, n in enumerate(shots) if n] == [0, 2, 5]


def test_the_burst_goes_on_after_the_trigger_is_released() -> None:
    shots = _shots(_gun(), [True, False, False, False, False, False, False, False], burst=True)
    assert sum(shots) == ROUNDS


def test_the_next_burst_waits_for_a_release_and_the_burst_delay() -> None:
    # Released at once and held again: the delay runs from the last round (0.5 s), so the second burst starts in the
    # tick that holds 1.1 s, not at the next fire cycle.
    trigger = [True, False] + [True] * 28
    shots = _shots(_gun(), trigger, burst=True)
    starts = [i for i, n in enumerate(shots) if n]
    assert sum(shots) == 2 * ROUNDS
    assert starts[:3] == [0, 2, 5]
    assert starts[3] == int((0.5 + DELAY) / TICK + 1e-6)
    # With the trigger released for the whole delay, the second burst starts when it is held again.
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
    scale = doc["scales"]["cycling_burst_count"]
    assert beretta[layout.index("cycling_burst_count")] == pytest.approx(
        2 * (3 - scale["lo"]) / (scale["hi"] - scale["lo"]) - 1
    )
    assert m4[layout.index("cycling_burst_count")] == pytest.approx(-1.0)


def test_the_beretta_is_in_the_draw_and_the_burst_columns_are_played_with_a_drawn_gun() -> None:
    assert "weapon_beretta93r" in level0weapons.pool().weapons
    assert "weapon_beretta93r" not in level0draw.DrawConfig().held_out
    burst = {"cycling_burst", "cycling_burst_count", "cycling_burst_delay"}
    assert burst <= set(level0loadout.played_columns("aim", bursts=True))
    assert not burst & set(level0loadout.played_columns("aim"))
    assert not burst & set(level0loadout.played_columns("off", bursts=True))


def test_the_network_chooses_the_fire_mode_and_to_intent_reads_it() -> None:
    config = trainer.TrainConfig(crouch=True, fire_mode=True)
    # The launcher's switch column keeps its place before the fire-mode column.
    assert trainer.extra_choices(config) == (
        trainer.LEAN_CHOICES + trainer.CROUCH_CHOICES + trainer.SWITCH_CHOICES + trainer.FIRE_MODE_CHOICES
    )
    assert trainer.extra_choices(trainer.TrainConfig(crouch=True)) == trainer.LEAN_CHOICES + trainer.CROUCH_CHOICES
    with pytest.raises(ValueError, match="fire_mode needs crouch"):
        trainer.TrainConfig(fire_mode=True)
    _, obs = reset(jax.random.key(0), Level0Config(batch=4, episode_seconds=1.0, map_seeds=1))
    width = (
        trainer.ACTION
        + trainer.LEAN_CHOICES
        + trainer.CROUCH_CHOICES
        + trainer.SWITCH_CHOICES
        + trainer.FIRE_MODE_CHOICES
    )
    column = width - 1
    action = jnp.zeros((4, width), jnp.float32).at[:, column].set(jnp.array([0, 1, 0, 1.0]))
    assert np.asarray(trainer.to_intent(obs, action).burst).tolist() == [False, True, False, True]
    assert trainer.to_intent(obs, jnp.ones((4, width - 1), jnp.float32)).burst is None


def test_the_fire_mode_changes_the_fingerprint() -> None:
    from mapgen.sim import fingerprint  # noqa: PLC0415

    plain = fingerprint.level0_fingerprint(
        trainer.TrainConfig(crouch=True, episode_loadout=True, weapon_draw=True, guns="full")
    )
    choosing = fingerprint.level0_fingerprint(
        trainer.TrainConfig(crouch=True, fire_mode=True, episode_loadout=True, weapon_draw=True, guns="full")
    )
    assert plain["layout"]["action_heads"] != choosing["layout"]["action_heads"]
    assert "fire_mode" in choosing["layout"]["action_heads"]
    assert "cycling_burst_delay" in choosing["layout"]["observation"]["weapon_played_columns"]["full"]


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
        gun=_gun(),
        **changes,
    )


def _fired(config: Level0Config, burst: bool, steps: int = 20) -> int:
    """The rounds one episode fires over `steps` steps with the trigger held and the burst choice `burst`."""
    state, obs = reset(jax.random.key(2), config)
    total = 0
    for i in range(steps):
        intents = scripted_policy(obs, jax.random.key(i))
        intents = intents._replace(fire=jnp.ones(config.batch, jnp.bool_))
        if config.fire_mode:
            intents = intents._replace(burst=jnp.full(config.batch, burst))
        result = step(state, intents)
        state, obs = result.state, result.observation
        total += int(result.state.gun["shots"][0, 0])
    return total


def test_the_environment_plays_the_fire_mode_choice() -> None:
    chosen = _config(fire_mode=True)
    # The gun fires 3 rounds a burst; a held trigger fires one burst in burst mode and a round every cycle otherwise.
    assert _fired(chosen, burst=True) == 3
    assert _fired(chosen, burst=False) > 3
    # Without the switch the choice is not there, and the gun fires as before.
    assert _fired(_config(), burst=True) == _fired(chosen, burst=False)


def _loadout_config(**changes: Any) -> Level0Config:
    return _config(target_health=True, episode_loadout=True, **changes)


def _scaled_value(name: str, value: float) -> float:
    scale = weapon_stats.load()["scales"][name]
    return float(2 * (value - scale["lo"]) / (scale["hi"] - scale["lo"]) - 1)


def test_the_observation_reads_the_burst_columns_and_the_offered_modes_only_with_the_fire_mode_choice() -> None:
    layout = list(weapon_stats.LAYOUT)
    played = ("cycling_burst", "cycling_burst_count", "cycling_burst_delay", "fire_semi", "fire_full")
    _, off = reset(jax.random.key(1), _loadout_config())
    assert not np.any(np.asarray(off.own_weapon)[:, [layout.index(n) for n in played]])
    # A weapon with burst, semi and full modes and one with burst and semi: the offered modes tell them apart.
    for weapon, semi, full in (("weapon_mp5", 1.0, 1.0), ("weapon_m16a4", 1.0, -1.0)):
        _, obs = reset(jax.random.key(1), _loadout_config(fire_mode=True, weapon=weapon))
        own = np.asarray(obs.own_weapon)
        assert np.all(own[:, layout.index("fire_semi")] == semi), weapon
        assert np.all(own[:, layout.index("fire_full")] == full), weapon
        assert np.all(
            own[:, layout.index("cycling_burst_count")] == pytest.approx(_scaled_value("cycling_burst_count", ROUNDS))
        )
        assert np.all(
            own[:, layout.index("cycling_burst_delay")] == pytest.approx(_scaled_value("cycling_burst_delay", DELAY))
        )


def test_the_observation_shows_the_mode_asked_and_the_burst_left() -> None:
    config = _config(fire_mode=True)
    state, obs = reset(jax.random.key(2), config)
    assert not np.any(obs.fire_burst)
    assert np.all(np.asarray(obs.burst_left) == 0.0)
    assert _config().fire_mode is False
    assert reset(jax.random.key(2), _config())[1].fire_burst is None
    intents = scripted_policy(obs, jax.random.key(0))._replace(
        fire=jnp.ones(config.batch, jnp.bool_), burst=jnp.ones(config.batch, jnp.bool_)
    )
    seen = []
    for _ in range(12):
        result = step(state, intents)
        state, obs = result.state, result.observation
        seen.append((bool(np.all(obs.fire_burst)), float(np.max(np.asarray(obs.burst_left)))))
    # The ask is shown from the first step; the queue holds the rounds after the first (2 of 3) once it starts, and
    # empties when the burst is over.
    assert all(asked for asked, _ in seen)
    assert seen[0][1] == pytest.approx((ROUNDS - 1) / ROUNDS) or seen[1][1] == pytest.approx((ROUNDS - 1) / ROUNDS)
    assert seen[-1][1] == 0.0
    # The feature count follows the observation.
    assert trainer.features(obs).shape[-1] == trainer.feature_count(fire_mode=True)
    assert trainer.feature_count(fire_mode=True) - trainer.feature_count() == trainer.FIRE_MODE_FEATURES


def test_a_reload_in_the_middle_of_a_burst_drops_the_rounds_left() -> None:
    tables, state = level0guns.initial(_gun(), 1)
    g = {k: v[0] for k, v in state.items()}
    fired = 0
    # The trigger is held for the first tick only, the reload is asked in the second, and the gun then idles for 8 s,
    # long enough for the reload to end: the two queued rounds must not leave afterwards.
    for i in range(80):
        g, shots = level0guns.tick(
            tables,
            g,
            unlimited=jnp.bool_(False),
            firing=jnp.bool_(i == 0),
            reload=jnp.bool_(i == 1),
            sees=jnp.bool_(False),
            key=jax.random.key(i),
            burst=jnp.bool_(True),
        )
        fired += int(shots)
        if i == 0:
            assert int(g["queue"][0]) == ROUNDS - 1
    assert fired == 1
    assert int(g["queue"][0]) == 0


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
    assert float(table.burst_delay[0]) == pytest.approx(0.2)
    assert bool(table.burst_only[0])
    plain = level0weapons.episode_guns(index, jnp.ones(len(names), jnp.float32))
    assert int(plain.burst_rounds[0]) == 3
    m4 = level0weapons.episode_guns(weapons.index("weapon_m4a1"), jnp.ones(len(names), jnp.float32))
    assert (int(m4.burst_rounds[0]), bool(m4.burst_only[0])) == (0, False)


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
    }
    state = state._replace(drawn_gun_table=table, gun=gun)
    total = 0
    for i in range(20):
        intents = scripted_policy(obs, jax.random.key(i))._replace(fire=jnp.ones(config.batch, jnp.bool_))
        result = step(state, intents)
        state, obs = result.state, result.observation
        total += int(result.state.gun["shots"][0, 0])
    assert total == 3


def test_the_plays_bursts_rule_is_shared_by_the_environment_and_the_fingerprint() -> None:
    from mapgen.sim import fingerprint  # noqa: PLC0415

    cases: tuple[tuple[Literal["off", "aim", "full"], bool, bool, bool], ...] = (
        # guns, weapon_draw, fire_mode -> plays bursts
        ("full", True, False, True),
        ("full", False, True, True),
        ("full", True, True, True),
        ("full", False, False, False),
        ("aim", True, False, True),
        ("off", True, True, False),
    )
    burst = {"cycling_burst", "cycling_burst_count", "cycling_burst_delay"}
    for guns, draw, mode, expected in cases:
        env = Level0Config(
            batch=2, guns=guns, weapon_draw=draw, fire_mode=mode, target_health=True, episode_loadout=True
        )
        assert env.plays_bursts is expected, (guns, draw, mode)
        config = trainer.TrainConfig(guns=guns, weapon_draw=draw, fire_mode=mode, crouch=mode, episode_loadout=True)
        recorded = fingerprint.level0_fingerprint(config)["layout"]["observation"]["weapon_played_columns"]
        # A run with the draw or the choice records the columns of every gun mode: its stages play their own.
        recorded = recorded[guns] if draw or mode else recorded
        assert (burst <= set(recorded)) is expected, (guns, draw, mode)
    # A launcher stage plays no drawn weapon, so the draw alone brings no burst; the choice does.
    for draw, mode in ((True, False), (False, False), (True, True)):
        assert level0loadout.plays_bursts("full", weapon_draw=draw, launcher=True, fire_mode=mode) is mode


def test_the_fire_mode_alone_puts_the_burst_columns_in_the_fingerprint() -> None:
    from mapgen.sim import fingerprint  # noqa: PLC0415

    config = trainer.TrainConfig(crouch=True, fire_mode=True, episode_loadout=True, weapon_draw=False, guns="full")
    columns = fingerprint.level0_fingerprint(config)["layout"]["observation"]["weapon_played_columns"]
    assert {"cycling_burst", "fire_semi", "fire_full"} <= set(columns["full"])
    assert "cycling_burst" not in columns["off"]
    without = trainer.TrainConfig(episode_loadout=True, weapon_draw=False, guns="full")
    assert (
        "cycling_burst" not in fingerprint.level0_fingerprint(without)["layout"]["observation"]["weapon_played_columns"]
    )
    assert fingerprint.level0_fingerprint(config)["layout"]["observation"]["fire_mode"] is True


def test_the_behaviour_cloning_labels_are_as_wide_as_the_choices_with_the_burst_bit_clear() -> None:
    config = _config(fire_mode=True)
    state, obs = reset(jax.random.key(3), config)
    intents = scripted_policy(obs, jax.random.key(0))
    label = trainer.teacher_actions(state, obs, intents)
    train = trainer.TrainConfig(crouch=True, fire_mode=True)
    assert label.shape[-1] == trainer.ACTION + trainer.extra_choices(train)
    assert not np.any(np.asarray(label[..., -trainer.FIRE_MODE_CHOICES :]))
    plain_state, plain_obs = reset(jax.random.key(3), _config())
    plain = trainer.teacher_actions(plain_state, plain_obs, scripted_policy(plain_obs, jax.random.key(0)))
    assert plain.shape[-1] == trainer.ACTION
