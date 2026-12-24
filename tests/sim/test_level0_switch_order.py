"""The switch order in level 0's training: a second gun in some episodes, and the inputs a switch changes, as under
level 1."""

from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env, level0guns, level0loadout, level0weapons, shootexam, shootstage, weapon_stats
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxguns import agent_tables, switch_seconds
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.level0draw import FACTOR_NAMES
from mapgen.sim.level0env import Level0Config, Level0EnvError, Level0State
from mapgen.sim.level0exam import exam_config
from mapgen.sim.level0hook import gun_vectors
from mapgen.sim.level1env import LEARNER_TEAM, Level1Env
from mapgen.sim.level1heads import HEAD_SIZES, Choices, orders_from_choices
from mapgen.sim.level1pin import pin_level0, pinned_plug
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_level0hook import _fixture_field
from tests.sim.test_level1env import _config as _env_config
from tests.sim.test_level1env import _goto, _gun_state, _region_map, _tables, stand_in_secondary
from tests.sim.test_level1pinnedlevel0 import CONFIG, _checkpoint

BATCH = 6
ONES = jnp.ones(len(FACTOR_NAMES), jnp.float32)
RIFLE, PISTOL = "weapon_m4a1", "weapon_m9"


def _config(share: float = 1.0, **extra: Any) -> Level0Config:
    options: dict[str, Any] = {"guns": "full", "weapon_draw": True, "orders": True, **extra}
    options.setdefault("sights", options["orders"])
    return Level0Config(
        batch=BATCH,
        episode_seconds=6.0,
        map_seeds=1,
        target_health=True,
        episode_loadout=True,
        order_stage="move-and-shoot",
        switch_share=share,
        **options,
    )


@functools.cache
def _episodes() -> tuple[list[Level0State], list[Any]]:
    """The states and observations of a batch in which every bot carries a second gun, from the reset to the end."""
    state, obs = level0env.reset(jax.random.key(2), _config())
    states, seen = [state], [obs]
    for _ in range(int(np.asarray(state.steps)[0])):
        result = level0env.step(states[-1], idle_intents(BATCH))
        states.append(result.state)
        seen.append(result.observation)
    return states, seen


def _hands(states: list[Level0State]) -> np.ndarray[Any, Any]:
    return np.stack([np.asarray(s.gun["hand"])[:, 0] for s in states])


def test_each_order_puts_the_other_gun_in_hand_at_its_time() -> None:
    states, _ = _episodes()
    hands, times = _hands(states), np.asarray(states[0].switch_times)
    ends = np.asarray(states[0].steps) * TICK
    assert (times[:, 0] < ends / 2).all()
    back = np.isfinite(times[:, 1])
    assert back.any()
    assert not back.all()
    assert (times[back, 1] >= ends[back] / 2 - TICK).all()
    for bot in range(BATCH):
        due = [round(float(t) / TICK) for t in times[bot] if np.isfinite(t)]
        changed = np.flatnonzero(np.diff(hands[:, bot])).tolist()
        assert changed == due


def test_the_learner_reads_the_gun_in_its_hand_from_the_observation_after_the_switch() -> None:
    states, seen = _episodes()
    hands = _hands(states)
    vectors = np.asarray(states[0].guns_vectors)
    assert (np.abs(vectors[:, 0] - vectors[:, 1]).max(axis=1) > 0.05).all()
    tables = states[0].drawn_gun_table
    for step, (state, obs) in enumerate(zip(states, seen, strict=True)):
        hand = hands[step]
        np.testing.assert_array_equal(np.asarray(obs.own_weapon), vectors[np.arange(BATCH), hand])
        np.testing.assert_array_equal(
            np.asarray(state.loadout_ammo), np.asarray(state.guns_ammo)[np.arange(BATCH), hand]
        )
        clip = np.asarray(state.gun["clip"])[:, 0]
        np.testing.assert_allclose(np.asarray(obs.ammo_estimate), clip)
        # Nobody fires, so each gun is full.
        np.testing.assert_array_equal(clip, np.asarray(tables.start_rounds)[np.arange(BATCH), hand])


def test_a_switch_takes_the_holster_and_draw_times_of_the_two_guns() -> None:
    states, seen = _episodes()
    hands = _hands(states)
    for bot in range(BATCH):
        tables = jax.tree.map(lambda leaf, b=bot: leaf[b], states[0].drawn_gun_table)
        step = int(np.flatnonzero(np.diff(hands[:, bot]))[0])
        first, second = (agent_tables(tables, jnp.asarray([k])) for k in (0, 1))
        seconds = float(switch_seconds(first, second, racked=jnp.asarray([False]))[0])
        assert float(np.asarray(seen[step + 1].shot_wait)[bot]) == pytest.approx(seconds - TICK, abs=1e-4)


def test_no_share_leaves_the_state_without_a_second_gun_and_a_part_of_a_share_gives_it_to_some() -> None:
    plain = jax.eval_shape(lambda k: level0env.reset(k, _config(0.0))[0], jax.random.key(0))
    assert plain.switch_times is None
    assert "hand" not in plain.gun
    carried, rows = level0weapons.draw_second(jax.random.key(0), 4000, 0.25)
    assert 0.22 < float(carried.mean()) < 0.28
    names = {level0weapons.catalogue_weapons()[int(r)] for r in np.unique(np.asarray(rows))}
    assert names == set(level0weapons.second_guns())
    pistols = {w for w, row in weapon_stats.load()["weapons"].items() if row["class"] == "pistol"}
    assert names == pistols


def test_in_a_launcher_mix_only_a_bot_without_a_launcher_carries_a_second_gun() -> None:
    mixed = _config(launcher_mix=("weapon_rpg7", "weapon_at4"), launcher_share=0.5)
    state, _ = level0env.reset(jax.random.key(4), mixed)
    armed = np.asarray(state.launcher_kind) > 0
    assert armed.any()
    assert not armed.all()
    assert (np.isfinite(np.asarray(state.switch_times)[:, 0]) == ~armed).all()
    assert (np.asarray(state.gun["list_kit"])[:, 0, 1] >= 0).tolist() == (~armed).tolist()
    level0env.step(state, idle_intents(BATCH))


def test_a_bipod_is_ordered_only_while_the_gun_with_one_is_in_hand() -> None:
    seen = set()
    for state in _episodes()[0]:
        table = state.drawn_recoil_table
        table = table._replace(has_bipod=jnp.zeros_like(table.has_bipod).at[:, 0].set(1))
        order = state.order._replace(bipod=jnp.ones(BATCH, bool))
        asked = state._replace(drawn_recoil_table=table, order=order, order_before=order)
        shown = jax.vmap(level0env.resolved_order, in_axes=(level0env.EPISODE_AXES,))(asked)[0].bipod
        first = np.asarray(state.gun["hand"])[:, 0] == 0
        np.testing.assert_array_equal(np.asarray(shown), first)
        seen |= set(first.tolist())
    assert seen == {True, False}


def test_the_sights_are_ordered_for_a_part_of_the_bots_with_two_guns() -> None:
    sights = np.asarray(_episodes()[0][0].order.sights)
    assert sights.shape == (BATCH,)
    assert set(sights.tolist()) == {True, False}


def test_a_target_that_fires_keeps_its_own_gun_when_the_bot_switches() -> None:
    # What the positional stage trains with.
    config = replace(_config(), order_stage="positional", falling=True, target_fires=True)
    state, _ = level0env.reset(jax.random.key(5), config)
    asked = state._replace(switch_times=jnp.zeros_like(state.switch_times))
    after = level0env.step(asked, idle_intents(BATCH)).state
    assert (np.asarray(state.gun["hand"])[:, 0] == 0).all()
    assert (np.asarray(after.gun["hand"])[:, 0] == 1).all()
    np.testing.assert_array_equal(np.asarray(after.target_gun["kit"]), np.asarray(state.target_gun["kit"]))


def test_an_episode_of_a_stage_without_switches_stacks_with_one_that_orders_them() -> None:
    # A stage that repeats an earlier one mixes the two in one batch.
    def layout(share: float) -> Any:
        def drawn(key: jax.Array) -> Level0State:
            state: Level0State = level0env.reset(key, _config(share))[0]
            return state if share else level0env.with_empty_second_place(state)

        return jax.tree.map(lambda a: (a.shape, a.dtype), jax.eval_shape(drawn, jax.random.key(0)))

    assert layout(0.0) == layout(1.0)


def test_the_measure_counts_the_steps_in_sight_from_the_end_of_the_switch_to_the_kill() -> None:
    # The switch is in step 2 and holds the gun for the inputs 3 and 4; the target dies in step 7.
    hand, waits = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1]), np.array([0.2, 0, 0, 0.2, 0.1, 0, 0.1, 0, 0])
    damage = np.array([50.0, 50, 0, 0, 0, 30, 0, 70, 0])
    info = SimpleNamespace(
        hand=hand[:, None],
        damage=damage[:, None],
        rounds=(damage > 0)[:, None].astype(int),
        killed=(np.arange(9) >= 7)[:, None],
        hit_sight=np.ones((9, 1), bool),
    )
    played = SimpleNamespace(info=info, observations=SimpleNamespace(shot_wait=waits[:, None]), lengths=None)
    assert shootexam.switch_damage(played, 0.1)["switch_damage_per_second"] == pytest.approx(100.0 / 0.3)
    # A gun that fires in each step it can never shows a wait of 0: it counts from its first round.
    played.observations.shot_wait = np.where(hand > 0, 0.1, waits)[:, None]
    assert shootexam.switch_damage(played, 0.1)["switch_damage_per_second"] == pytest.approx(100.0 / 0.3)
    info.hand = np.zeros((9, 1), int)
    assert shootexam.switch_damage(played, 0.1) == {}


def test_move_and_shoot_trains_with_switches_and_no_graded_exam_plays_one() -> None:
    assert shootstage.switch_share(_config(0.0)) == shootstage.SWITCH_SHARE > 0
    assert shootstage.switch_share(_config(0.0, orders=False)) == 0
    assert shootstage.switch_share(_config(0.0, guns="aim")) == 0
    assert exam_config(_config(0.25), "mixed").switch_share == 0


@pytest.mark.parametrize("extra", [{"weapon_draw": False}, {"orders": False}, {"guns": "aim"}])
def test_a_share_needs_a_drawn_full_gun_and_orders(extra: dict[str, Any]) -> None:
    with pytest.raises(Level0EnvError, match="switch_share"):
        _config(0.5, **extra)


def _level_1_guns(orders: dict[int, str], ticks: int, agent: int = 0) -> list[dict[str, Any]]:
    """The gun state of a bot in the engagement of level 1, after each tick, with a reload or a switch ordered at the
    ticks of `orders`. It holds its fire. `agent` 0 attacks, 1 is on the bot team."""
    doc = weapon_stats.load()
    rifle, pistol = (weapon_stats.gun(doc, weapon_stats.configure(doc, w)) for w in (RIFLE, PISTOL))
    engagement = JaxEngagement(["rifle", "rifle"], reactions=[0.1] * 2, guns=[rifle] * 2, secondaries=[pistol] * 2)
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    batch = JaxBatch(
        corridor_map(), agents, seed=3, rounds=1, time_limit=60.0, hooks=(engagement,), ends_on_arrival=False
    )
    batch.state["fire_hold"] = np.ones((1, 2), bool)
    out = []
    for tick in range(ticks):
        for name, order in (("switch_weapon", "switch"), ("reload_request", "reload")):
            asked = np.zeros((1, 2), bool)
            asked[0, agent] = orders.get(tick) == order
            batch.state[name] = asked
        if tick == 1:
            _spend(batch.hook_state[0], "gun_", agent)
        batch.step()
        out.append({k[4:]: np.asarray(v)[0, agent] for k, v in batch.hook_state[0].items() if k.startswith("gun_")})
    return out


def _spend(own: Any, prefix: str, agent: int | None = None) -> None:
    """Take ten rounds out of the gun in the bot's hand, which knows it."""
    for name in ("clip", "estimate"):
        value = np.array(own[prefix + name])
        value[(0,) * value.ndim if agent is None else (0, agent)] -= 10
        own[prefix + name] = value


def _level_0_guns(orders: dict[int, str], ticks: int, deploy: float = 1.0) -> list[dict[str, Any]]:
    """The same for the gun of a level-0 episode that carries the two guns, unperturbed. `deploy` is how many times as
    fast as an attacker it draws (`mapgen.sim.guns.BOT_DRAW_RATE` for the bot team)."""
    first, second = (
        level0weapons.episode_guns(jnp.int32(level0weapons.catalogue_index(w)), ONES) for w in (RIFLE, PISTOL)
    )
    tables, gun = level0weapons.with_second(first, second, level0weapons.gun_start(first), jnp.bool_(True))
    if deploy != 1.0:
        gun = {**gun, "deploy": jnp.full((1,), deploy, jnp.float32)}
    no = jnp.bool_(False)
    out = []
    for tick in range(ticks):
        if tick == 1:
            gun = {k: np.array(v) for k, v in gun.items()}
            _spend(gun, "")
        gun, _ = level0guns.tick(
            tables,
            gun,
            unlimited=no,
            firing=no,
            reload=jnp.bool_(orders.get(tick) == "reload"),
            key=jax.random.key(tick),
            next_gun=jnp.bool_(orders.get(tick) == "switch"),
        )
        out.append({k: np.asarray(v)[0] for k, v in gun.items()})
    return out


def test_a_drawn_switch_plays_as_one_that_level_1_orders() -> None:
    # A switch breaks off the reload of the rifle, a second one takes it back, and then its reload runs to the end.
    orders = {20: "reload", 25: "switch", 45: "switch", 65: "reload"}
    ours, theirs = _level_0_guns(orders, 110), _level_1_guns(orders, 110)
    for tick, (a, b) in enumerate(zip(ours, theirs, strict=True)):
        for name in ("hand", "clip", "estimate", "kind", "reload", "wait", "racked"):
            np.testing.assert_allclose(
                np.float32(a[name]), np.float32(b[name]), atol=1e-4, err_msg=f"{name} at tick {tick}"
            )
        filled = [np.sort(x["mags"][x["mags"] > 0]).tolist() for x in (a, b)]
        assert filled[0] == filled[1], tick
    assert {int(s["hand"]) for s in ours} == {0, 1}
    assert int(ours[-1]["clip"]) > int(ours[19]["clip"])


def test_under_a_trained_level_0_a_switch_order_swaps_the_gun_which_fires_after_the_measured_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The network holds the trigger whatever it reads. It was trained with drawn guns, so it reads its own gun.
    trained = CONFIG.model_copy(update={"episode_loadout": True, "weapon_draw": True, "guns": "full"})
    plugged = pinned_plug(pin_level0(_checkpoint(tmp_path, 0.0, True, trained)))
    assert plugged is not None
    assert plugged.plug.switches.loadout_drawn
    stand_in_secondary(monkeypatch)
    env = Level1Env(
        _region_map(),
        _env_config(1, heads=True, area_rows=6, secondary_gun=True),
        3,
        explosive_tables=_tables(),
        level0=plugged.plug,
        hull_field=_fixture_field(),
    )
    env.play(None, seconds=0.5)
    obs = env.observation()
    shape = np.asarray(obs.alive).shape
    zero = jnp.zeros(shape, jnp.int32)
    calm = Choices(**dict.fromkeys(HEAD_SIZES, zero))._replace(fire=zero + 1)
    learner = int(np.flatnonzero(env.batch.team == LEARNER_TEAM)[0])
    tables = next(h for h in env.batch.hooks if isinstance(h, JaxEngagement))._guns
    assert tables is not None

    def play(choices: Choices) -> dict[str, np.ndarray[Any, Any]]:
        # The network never turns, and a bot fires only at an enemy it sees: they stand straight ahead.
        places = np.asarray(env.batch.state["positions"]).copy()
        yaw = np.radians(np.asarray(env.batch.state["view"])[0, learner, 0])
        ahead = places[0, learner] + 60.0 * np.array([np.cos(yaw), np.sin(yaw), 0.0])
        places[0, env.batch.team != LEARNER_TEAM] = ahead
        env.batch.state["positions"] = places
        env.step(_goto(env, 0)._replace(orders=orders_from_choices(obs, choices, zero)))
        return {k: v[0, learner] for k, v in _gun_state(env).items()}

    # The row that shows the second place of the gun list.
    row = 1 + (jnp.asarray(obs.gun_place) == 1).argmax(axis=-1)
    gun = play(calm._replace(switch=row.astype(jnp.int32)))
    for _ in range(3):
        if gun["hand"] == 1:
            break
        gun = play(calm)
    assert gun["hand"] == 1
    first, second = (agent_tables(tables, jnp.asarray([row])) for row in gun["list_kit"][:2])
    seconds = float(switch_seconds(first, second, racked=jnp.asarray([False]))[0])
    assert float(gun["wait"]) == pytest.approx(seconds - TICK, abs=1e-4)
    full = int(gun["clip"])
    waited = 1
    while int(gun["clip"]) == full and waited < 30:
        gun = play(calm)
        waited += 1
    # The round leaves in the tick in which the switch ends.
    assert waited * TICK == pytest.approx(seconds, abs=1.5 * TICK)


@pytest.mark.parametrize("weapon", [RIFLE, PISTOL])
def test_the_stat_vector_of_a_gun_in_hand_is_the_one_level_1_gives(weapon: str) -> None:
    played = level0loadout.played_columns("full", drawn=True, bursts=True)
    row = jnp.int32(level0weapons.catalogue_index(weapon))
    ours = np.asarray(level0weapons.own_vector(row, ONES, played, level0loadout.ARMOUR_ITEMS))
    theirs = gun_vectors([weapon], "full", True, drawn=True)[0]
    names = np.asarray(list(weapon_stats.LAYOUT))
    # The rack time and the pellets are inputs of a level 0 trained with drawn guns alone.
    assert theirs[names == "rack"] != gun_vectors([weapon], "full", True)[0][names == "rack"]
    different = {str(n): (float(a), float(b)) for n, a, b in zip(names, ours, theirs, strict=True) if abs(a - b) > 1e-3}
    assert not different
