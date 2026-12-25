"""The fire mode of a gun: the mode it starts in, the button that changes it and the time a change takes."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import jaxguns, level0guns, level0order, weapon_stats
from mapgen.sim.constants import TICK
from mapgen.sim.guns import AUTO, BURST, SEMI, Gun, table_row
from mapgen.sim.jaxguns import gun_state, gun_tables, gun_tick
from mapgen.sim.jaxmotor import FIRE_BURST, FIRE_SEMI, FIRE_WEAPON, ORDERED_FIRE_MODES, idle_intents
from mapgen.sim.level0env import Level0Config, reset, step
from mapgen.sim.level1env import Level1Env
from mapgen.sim.level1heads import HEAD_SIZES, Choices, head_masks, orders_from_choices
from tests.sim.test_level0hook import _fixture_field, _plug
from tests.sim.test_level1env import _config, _goto, _region_map, _tables

CHANGE = 0.75
RIFLE = Gun(
    cycle=0.1,
    magazine=30,
    spares=2,
    chamber=False,
    tactical=1.0,
    empty=1.5,
    rack=0.0,
    draw=0.4,
    holster=0.3,
    has_semi=True,
    mode_change=CHANGE,
)
SELECT = replace(RIFLE, burst_rounds=3, burst_delay=0.2)
PLAIN = replace(RIFLE, has_semi=False)
GUNS = (RIFLE, SELECT, PLAIN)
TABLES = gun_tables(GUNS)


@jax.jit
def _tick(g: Any, asks: Any) -> Any:
    """One tick; `asks`: whether it fires, asks for semi, asks for burst, asks for a reload, and has a new life."""
    fire, semi, burst, reload, respawned = asks
    one = jnp.ones(1, bool)
    return gun_tick(
        TABLES,
        g,
        alive=one,
        live=one,
        respawned=respawned[None],
        aiming=fire[None],
        tick=jnp.int32(1),
        target=jnp.zeros(1, jnp.int32),
        key=jax.random.key(0),
        reload_request=reload[None],
        semi=semi[None],
        burst=burst[None],
    )


def _start(gun: Gun, **state: Any) -> dict[str, Any]:
    g = {k: jnp.asarray(v)[0] for k, v in gun_state((gun,), gun_tables((gun,)), 1).items()}
    g["kit"] = jnp.asarray([GUNS.index(gun)])
    g["racked"] = jnp.ones(1, bool)
    return g | {name: jnp.asarray([value]) for name, value in state.items()}


def _play(gun: Gun, asks: str, *, fire: bool = True, reload_at: int = -1, **state: Any) -> list[dict[str, Any]]:
    """The gun after each tick. `asks` names the order of each tick: ``s`` semi, ``b`` burst, ``-`` the gun's own."""
    g, out = _start(gun, **state), []
    for i, ask in enumerate(asks):
        g = _tick(g, jnp.asarray([fire, ask == "s", ask == "b", i == reload_at, False]))
        out.append({k: np.asarray(v)[0] for k, v in g.items()})
    return out


def _column(played: list[dict[str, Any]], name: str) -> list[Any]:
    return [row[name].item() for row in played]


@pytest.mark.parametrize(
    ("weapon", "mode"),
    [("m4a1", AUTO), ("mp5", AUTO), ("m16a4", BURST), ("beretta93r", BURST), ("m9", SEMI), ("m249", AUTO)],
)
def test_a_gun_starts_in_the_highest_mode_it_has(weapon: str, mode: int) -> None:
    assert table_row(weapon_stats.load(), f"weapon_{weapon}").start_mode == mode


def test_the_change_times_are_those_of_the_view_models() -> None:
    doc = weapon_stats.load()
    times = {w: table_row(doc, w).mode_change for w, row in doc["weapons"].items() if len(row["fire_modes"]) > 1}
    assert times["weapon_m4a1"] == pytest.approx(54 / 64, abs=1e-4)
    assert times["weapon_akm"] == pytest.approx(1.0)
    known = [t for t in times.values() if t is not None]
    # These have no such sequence in their view model; they take the common time.
    assert {w for w, t in times.items() if t is None} == {f"weapon_{w}" for w in ("car15", "glock18", "m16a1", "uzi")}
    assert 0.6 < min(known) <= max(known) < 1.7


def test_the_button_goes_through_the_modes_the_gun_has_and_round_again() -> None:
    rows = jaxguns.agent_tables(TABLES, jnp.arange(3))
    after = [np.asarray(jaxguns.mode_after(rows, jnp.full(3, mode))).tolist() for mode in (SEMI, BURST, AUTO)]
    assert [row[0] for row in (after[0], after[2])] == [AUTO, SEMI]
    assert [row[1] for row in after] == [BURST, AUTO, SEMI]
    assert after[2][2] == AUTO


def test_a_change_keeps_the_gun_from_firing_for_its_time_and_then_it_fires_one_round_per_press() -> None:
    played = _play(RIFLE, "s" * 15)
    shots = _column(played, "shots")
    # The round after the change leaves in the tick that holds its end.
    assert np.flatnonzero(shots)[0] == int(CHANGE / TICK)
    assert set(_column(played, "fire_mode")) == {SEMI}
    changing = _column(played, "changing")
    assert changing[:7] == [True] * 7
    assert not any(changing[7:])


def test_an_order_that_is_repeated_starts_no_second_change() -> None:
    played = _play(RIFLE, "s" * 40)
    assert _column(played, "changing").count(True) == int(CHANGE / TICK)
    # After it the gun fires at its cycle of 7 server ticks.
    assert sum(_column(played, "shots")) == pytest.approx((4.0 - CHANGE) / (7 / 64), abs=1)


def test_an_order_taken_back_before_the_change_starts_costs_nothing() -> None:
    # The gun waits for its cycle, so the change cannot start yet.
    asked = _play(RIFLE, "ss----------", wait=0.35)
    never = _play(RIFLE, "------------", wait=0.35)
    assert _column(asked, "shots") == _column(never, "shots")
    assert _column(asked, "fire_mode") == [AUTO] * 12


def test_automatic_to_burst_takes_two_changes_on_a_gun_with_all_three_modes() -> None:
    played = _play(SELECT, "b" * 20, fire=False)
    assert _column(played, "fire_mode")[0] == SEMI
    assert _column(played, "fire_mode")[8] == BURST
    ends = _column(played, "changing").index(False)
    assert ends == pytest.approx(2 * CHANGE / TICK, abs=1)


def test_a_burst_under_way_ends_before_the_mode_changes() -> None:
    played = _play(SELECT, "bs" + "s" * 12, fire_mode=BURST)
    assert sum(_column(played, "shots")[:3]) == 3
    assert _column(played, "fire_mode")[:3] == [BURST] * 3


def test_a_change_in_a_reload_takes_no_time() -> None:
    plain = _play(RIFLE, "-" * 25, fire=False, reload_at=0, clip=10)
    asked = _play(RIFLE, "-" + "s" * 24, fire=False, reload_at=0, clip=10)
    assert asked[1]["fire_mode"] == SEMI
    assert _column(asked, "wait") == _column(plain, "wait")
    assert not any(_column(asked, "changing"))


def test_a_new_life_keeps_the_mode_of_the_gun() -> None:
    g = _start(RIFLE, fire_mode=SEMI)
    reborn = jnp.asarray([False, True, False, False, True])
    again = _tick(g, reborn)
    assert (int(again["fire_mode"][0]), bool(again["changing"][0])) == (SEMI, False)
    # Another gun starts in its own mode, so the same order now takes a change.
    swapped = _tick(_start(RIFLE, fire_mode=SEMI, pending=1), reborn)
    assert (int(swapped["fire_mode"][0]), bool(swapped["changing"][0])) == (SEMI, True)


def test_each_gun_of_a_list_keeps_its_own_mode() -> None:
    g = _start(RIFLE) | jaxguns.gun_list(TABLES, jnp.asarray([[0, 1]]))
    g["fire_mode"], g["changing"] = jnp.asarray([SEMI]), jnp.ones(1, bool)
    away = jaxguns.switch_guns(TABLES, g, jnp.asarray([1]))
    assert (int(away["fire_mode"][0]), bool(away["changing"][0])) == (AUTO, False)
    back = jaxguns.switch_guns(TABLES, away, jnp.asarray([0]))
    assert int(back["fire_mode"][0]) == SEMI
    # The next life brings the same two guns, each in the mode it was in.
    dealt = jaxguns.deal_guns(TABLES, away, jnp.ones(1, bool), jnp.asarray([[0, 1]]))
    assert int(dealt["fire_mode"][0]) == SEMI
    other = jaxguns.deal_guns(TABLES, away, jnp.ones(1, bool), jnp.asarray([[1, 0]]))
    assert int(other["fire_mode"][0]) == AUTO


CONFIG = Level0Config(
    batch=256,
    episode_seconds=4.0,
    guns="full",
    map_seeds=1,
    orders=True,
    order_stage="aim",
    episode_loadout=True,
    weapon_draw=True,
    target_health=True,
)


def test_level_0_trains_on_each_mode_and_on_the_change_and_reads_both() -> None:
    state, obs = reset(jax.random.key(5), CONFIG)
    assert state.gun is not None
    assert set(np.asarray(state.order.fire_mode).tolist()) == set(ORDERED_FIRE_MODES)
    asked = level0order.fire_flags(state.order.fire_mode)
    tables = jax.vmap(jaxguns.agent_tables)(state.drawn_gun_table, state.gun["kit"])
    wanted = np.asarray(jaxguns.ordered_mode(tables, asked[0][:, None], asked[1][:, None]))[:, 0]
    now = np.asarray(state.gun["fire_mode"])[:, 0]
    start = np.asarray(tables.start_mode)[:, 0]
    choice = wanted != start
    assert choice.sum() > 30
    # About half of the guns have the change before them, and the others are in the ordered mode.
    assert np.isin(now, (SEMI, BURST, AUTO)).all()
    assert ((now == wanted) | (now == start)).all()
    assert 0.3 < (now == wanted)[choice].mean() < 0.7
    np.testing.assert_array_equal(np.asarray(obs.fire_mode), np.asarray(jaxguns.mode_seen(now, np.zeros(256, bool))))
    changing = np.zeros(256, bool)
    for _ in range(35):
        result = step(state, idle_intents(CONFIG.batch))
        state, obs = result.state, result.observation
        changing |= np.asarray(obs.fire_mode)[:, 3] > 0
    assert (changing == (now != wanted)).mean() > 0.95
    assert (np.asarray(state.gun["fire_mode"])[:, 0] == wanted).mean() > 0.95


def test_a_level_0_gun_plays_an_order_as_the_engagement_does() -> None:
    tables, start = level0guns.initial(SELECT, 1)
    g = {k: v[0] for k, v in start.items()}
    asks = "-----sssssssssssssss---------------bbbbbbbbbbbbbbbbbbbbbbbbbb"
    expected = _play(SELECT, asks)
    for ask, row in zip(asks, expected, strict=True):
        burst, semi = level0order.fire_flags(jnp.int32({"-": FIRE_WEAPON, "s": FIRE_SEMI, "b": FIRE_BURST}[ask]))
        no = jnp.bool_(False)
        g, shots = level0guns.tick(
            tables, g, unlimited=no, firing=jnp.bool_(True), reload=no, key=jax.random.key(0), burst=burst, semi=semi
        )
        assert (int(shots), int(g["fire_mode"][0])) == (int(row["shots"]), int(row["fire_mode"]))
    assert {SEMI, BURST, AUTO} == set(_column(expected, "fire_mode"))


def test_an_order_of_level_1_changes_the_mode_of_the_gun_in_hand_and_its_mask_follows_that_gun(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "mapgen.sim.level1env.attacker_weapons", lambda count: (["weapon_mp5", "weapon_m16a4"] * count)[:count]
    )
    config = replace(_config(1, heads=True, contract=True, area_rows=6), episode_seconds=12.0)
    env = Level1Env(
        _region_map(),
        config,
        3,
        explosive_tables=_tables(),
        level0=_plug("scripted"),
        hull_field=_fixture_field(),
    )
    env.play(None, seconds=0.5)
    obs = env.observation()
    masks = np.asarray(head_masks(obs)["fire_mode"])[0, :2]
    # The m16a4 starts in burst, so burst is no choice beside its own mode.
    assert masks.tolist() == [[True, True, True], [True, True, False]]
    shape = np.asarray(obs.alive).shape
    zero = jnp.zeros(shape, jnp.int32)

    def ordered(choice: int, seconds: float) -> tuple[list[int], bool]:
        """The mode that each learner of the first round reads after an order that stands for `seconds`, and whether it
        read a change on the way."""
        choices = Choices(**dict.fromkeys(HEAD_SIZES, zero))._replace(fire_mode=zero + choice)
        changing = False
        for _ in range(round(seconds / TICK)):
            env.step(_goto(env, 0)._replace(orders=orders_from_choices(obs, choices, zero)))
            read = np.asarray(env.observation().own_fire_mode)[0]
            changing |= bool(read[:, 3].any())
        assert np.asarray(env.observation().alive)[0].all()
        return read[:2, :3].argmax(axis=1).tolist(), changing

    assert ordered(0, 3.0) == ([AUTO, BURST], False)
    assert ordered(1, 1.5) == ([SEMI, SEMI], True)
    assert ordered(1, 0.5) == ([SEMI, SEMI], False)
    assert ordered(0, 2.5) == ([AUTO, BURST], True)
