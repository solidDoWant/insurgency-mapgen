"""A bot of levels 1 and 2 carries the knife of its class, and takes it out and swings it."""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bullet_damage, guns, jaxbatch, jaxguns, jaxscripted, jaxstock, level1guns, weapon_stats
from mapgen.sim.bullet_damage import FULL_HEALTH
from mapgen.sim.constants import TICK
from mapgen.sim.jaxbatch import JaxBatch, clear_loop_cache
from mapgen.sim.jaxbullets import BulletHits
from mapgen.sim.jaxmotor import KNIFE_SPRINT_RANGE, KNIFE_SWING_RANGE, armed_orders
from mapgen.sim.kit_draw import DrawnGun, stock_classes, stock_kit
from mapgen.sim.kit_table import gun_stats
from mapgen.sim.level0hook import gun_recoils, gun_vectors
from mapgen.sim.policy import TeamObservations, TeamOrders
from tests.sim.knife_scenes import (
    KNIFE,
    POOL,
    SWITCH_TICKS,
    Placed,
    charge,
    cut,
    drawn_kit,
    duel,
    first_cut,
    gun_state,
    kits_of,
    swing_damage_level1,
)


def test_every_class_of_the_server_carries_its_knife_in_the_last_place_of_its_gun_list() -> None:
    kits = kits_of(*(stock_kit(POOL, name) for name in stock_classes(POOL)))
    rows = kits.kit_guns[:, KNIFE]
    assert {kits.names[r].weapon for r in rows} == {"weapon_kabar"}
    assert all(kits.guns[r].melee_range == 75.0 for r in rows)
    assert (kits_of(drawn_kit("weapon_m4a1", knife=False)).kit_guns[:, KNIFE] == -1).all()


def test_an_ordered_knife_swings_after_its_draw_once_a_cycle_and_makes_no_shot() -> None:
    batch = duel(kits_of(drawn_kit("weapon_m4a1"), drawn_kit("weapon_m4a1")), Placed(40.0))
    health, shots, times = [], [], []
    for tick in range(SWITCH_TICKS + 120):
        batch.state["switch_to"] = np.asarray([[KNIFE if tick == 0 else -1, -1]], np.int32)
        batch.step()
        health.append(float(np.asarray(batch.state["health"])[0, 1]))
        shots.append(int(np.asarray(batch.state["shots_fired"])[0, 0]))
        times.append(float(gun_state(batch, "shot_at")[0]))
    lost = -np.diff([FULL_HEALTH, *health])
    swings = np.flatnonzero(lost)
    assert int(gun_state(batch, "hand")[0]) == KNIFE
    assert lost[swings[0]] == pytest.approx(60.0)
    assert swings[0] * TICK >= guns.MELEE_DRAW_SECONDS
    # The cycle is no whole number of steps, so the exact times are compared.
    assert np.diff(np.asarray(times)[swings])[0] == pytest.approx(guns.MELEE_SWING_SECONDS, abs=1e-3)
    assert not any(shots)
    assert (np.asarray(batch.state["fired_at"])[0] == -1).all()


@pytest.mark.parametrize(("units", "hits"), [(80.0, True), (82.0, False)])
def test_a_knife_reaches_as_far_as_at_level_0(units: float, hits: bool) -> None:
    health = cut(duel(kits_of(drawn_kit("weapon_m4a1"), drawn_kit("weapon_m4a1")), Placed(units)), SWITCH_TICKS)
    assert (health[-1] < FULL_HEALTH) == hits


@pytest.mark.parametrize(("yaw", "taken"), [(0.0, FULL_HEALTH), (180.0, 60.0)])
def test_a_swing_from_behind_kills_and_one_from_the_front_does_not(yaw: float, taken: float) -> None:
    batch = duel(kits_of(drawn_kit("weapon_m4a1"), drawn_kit("weapon_m4a1")), Placed(40.0, (0.0, yaw)))
    health = [h for h in cut(batch, SWITCH_TICKS) if h < FULL_HEALTH]
    assert FULL_HEALTH - health[0] == pytest.approx(taken)


@pytest.mark.parametrize(("yaw", "hits"), [(30.0, True), (90.0, False)])
def test_a_swing_meets_a_target_inside_its_arc_only(yaw: float, hits: bool) -> None:
    batch = duel(kits_of(drawn_kit("weapon_m4a1"), drawn_kit("weapon_m4a1")), Placed(40.0, (yaw, 180.0)))
    assert (cut(batch, SWITCH_TICKS)[-1] < FULL_HEALTH) == hits


def test_the_armour_of_the_chest_takes_its_part_of_a_swing() -> None:
    worn = kits_of(drawn_kit("weapon_m4a1"), drawn_kit("weapon_m4a1", gear=("sec_heavy_armor",)))
    health = [h for h in cut(duel(worn, Placed(40.0)), SWITCH_TICKS) if h < FULL_HEALTH]
    assert FULL_HEALTH - health[0] == pytest.approx(60.0 * worn.armour[1, 1])


def _empty(batch: JaxBatch, places: tuple[int, ...]) -> None:
    """Bot 0 has no round left in the guns at `places` of its list."""
    state = batch.hook_state[-1]
    for name in ("gun_list_clip", "gun_list_mags"):
        rows = np.array(state[name])
        rows[0, 0, list(places)] = 0
        state[name] = rows
    if 0 in places:
        for name in ("gun_clip", "gun_mags", "gun_estimate"):
            rows = np.array(state[name])
            rows[0, 0] = 0
            state[name] = rows


@pytest.mark.parametrize(("empty", "place"), [((), 0), ((0,), 1), ((0, 1), KNIFE)])
def test_a_bot_of_the_server_takes_its_next_gun_when_one_is_dry_and_its_knife_last(
    empty: tuple[int, ...], place: int
) -> None:
    kits = kits_of(drawn_kit("weapon_m4a1", "weapon_m9"), drawn_kit("weapon_m4a1"))
    batch = duel(kits)
    _empty(batch, empty)
    batch.step()
    assert int(np.asarray(batch.state["best_gun"])[0, 0]) == place


@pytest.mark.parametrize(
    ("apart", "swings", "sprints"), [(140.0, True, False), (160.0, False, False), (370.0, False, True)]
)
def test_a_bot_with_a_knife_swings_and_sprints_at_the_distances_of_the_server_library(
    apart: float, swings: bool, sprints: bool
) -> None:
    golden = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())
    reads = {read["name"]: read["expected"] for read in golden["static_reads"]}
    assert (reads["bot.knife_swing_range"], reads["bot.knife_sprint_range"]) == (KNIFE_SWING_RANGE, KNIFE_SPRINT_RANGE)
    seen = TeamObservations(
        time=0.0,
        players=jnp.asarray([0]),
        active=jnp.bool_(True),
        alive=jnp.ones(1, jnp.bool_),
        positions=jnp.asarray([[0.0, 0.0, 0.0], [apart, 0.0, 0.0]]),
        nav_area=jnp.asarray([1]),
        enemies=jnp.asarray([[False, True]]),
        squared_distance=jnp.asarray([[0.0, apart**2]]),
        objective_index=jnp.int32(0),
        counterattack=jnp.bool_(False),
        best_gun=jnp.asarray([KNIFE]),
        swing_reach=jnp.asarray([75.0]),
        agent_area=jnp.asarray([1, 5]),
    )
    one = jnp.zeros(1, jnp.int32)
    before = TeamOrders(one, one, one - 1, one > 0, hurry_over=jnp.asarray([jnp.inf]))
    orders = armed_orders(seen, before)
    assert [int(orders.move_area[0]), int(orders.aim_agent[0]), int(orders.switch_to[0])] == [5, 1, KNIFE]
    assert bool(orders.fire[0]) == swings
    assert (apart > float(orders.hurry_over[0])) == sprints
    # With a launcher in its hands it does nothing of this.
    busy = armed_orders(seen, before, busy=jnp.asarray([True]))
    assert int(busy.move_area[0]) == int(before.move_area[0])
    assert int(busy.switch_to[0]) == -1
    assert not bool(busy.fire[0])


@pytest.mark.parametrize("side", ["scripted", "stock"])
def test_a_bot_with_no_round_left_draws_its_knife_runs_at_the_enemy_and_cuts_it(side: str) -> None:
    drawn, apart, health = charge(side)
    assert drawn
    assert min(apart) < 81.0 < apart[0]
    assert health[-1] < FULL_HEALTH


def test_level_1_sees_the_knife_as_a_row_with_its_reach_and_no_ammunition() -> None:
    kits = kits_of(drawn_kit("weapon_m4a1"), drawn_kit("weapon_m4a1"))
    batch = duel(kits)
    blade = kits.guns[kits.kit_guns[0, KNIFE]]
    assert blade.melee_range is not None
    assert blade.melee_damage is not None
    assert blade.draw is not None

    def on_its_scale(name: str, value: float) -> float:
        _, low, high = weapon_stats.scaled_bounds(name)
        return 2.0 * (value - low) / (high - low) - 1.0

    place = np.broadcast_to(np.arange(level1guns.ROWS), (1, 2, level1guns.ROWS))
    tables = jaxguns.gun_tables(kits.guns)
    rows, mask = level1guns.gun_rows(batch.hook_state[-1], tables, gun_stats(kits), place)
    fields = list(level1guns.FIELDS)
    assert mask[0].tolist() == [[True, False, False, True]] * 2
    knife = dict(zip(fields, rows[0, 0, KNIFE].tolist(), strict=True))
    assert knife["class_melee"] == 1.0
    assert knife["melee_range"] == pytest.approx(on_its_scale("melee_range", blade.melee_range))
    assert knife["melee_damage"] == pytest.approx(on_its_scale("melee_damage", blade.melee_damage))
    assert knife["loaded"] == knife["magazines"] == knife["in_hand"] == 0.0
    assert knife["draw"] == pytest.approx(blade.draw / level1guns.DRAW_SCALE)
    # A row holds 0 in a column that is not given for its weapon, so a gun's says nothing about a swing.
    rifle = dict(zip(fields, rows[0, 0, 0].tolist(), strict=True))
    assert rifle["class_melee"] == rifle["melee_range"] == rifle["melee_damage"] == 0.0


def test_a_bot_with_a_knife_alone_has_no_first_gun() -> None:
    batch = duel(kits_of(drawn_kit(), drawn_kit("weapon_m4a1")))
    first = level1guns.first_gun(batch.hook_state[-1])[0]
    assert first[1] > 0
    assert first[0] <= 0


def test_level_0_reads_what_the_knife_in_hand_is_and_nothing_of_it_for_a_gun() -> None:
    knife, rifle = gun_vectors([DrawnGun("weapon_kabar"), DrawnGun("weapon_m4a1")], "full", True)
    columns = [weapon_stats.LAYOUT.index(name) for name in weapon_stats.MELEE_COLUMNS]
    assert knife[columns[0]] == 1.0
    # What level 0 saw of a knife that its training handed out.
    np.testing.assert_array_equal(knife[columns], weapon_stats.vector(weapon_stats.load(), "weapon_kabar")[columns])
    assert not rifle[columns].any()


def test_a_swing_gives_no_kick() -> None:
    kick = gun_recoils([DrawnGun("weapon_kabar"), DrawnGun("weapon_m4a1")])
    assert not np.asarray(kick.vertical)[0].any()
    assert np.asarray(kick.vertical)[1].any()


@pytest.mark.parametrize("knife_first", [True, False])
def test_a_swing_has_its_place_in_the_order_of_the_rounds(knife_first: bool) -> None:
    chest = bullet_damage.HIT_GROUPS.index("chest")
    # Agent 0 stabs agent 1 in the back, and agent 1 fires a round that kills.
    hits = BulletHits(["weapon_m14"] * 2, [TICK] * 2, aim_spread=[0.0, 0.0]).tick(
        key=jax.random.key(0),
        shots=jnp.asarray([0, 1]),
        target=jnp.asarray([1, 0]),
        distance=jnp.full(2, 40.0),
        stance=jnp.zeros(2, jnp.int32),
        aim_group=jnp.full(2, chest),
        spread_tan=jnp.zeros(2),
        view_error=jnp.zeros((2, 2)),
        health=jnp.full(2, FULL_HEALTH),
        first_at=jnp.asarray([0.0, TICK / 2] if knife_first else [TICK / 2, 0.0]),
        cycle=jnp.full(2, TICK),
        cuts=jnp.asarray([[0.0, 260.0], [0.0, 0.0]]),
    )
    assert np.asarray(hits.lost > 0.0).tolist() == [not knife_first, knife_first]
    assert np.asarray(hits.killer).tolist() == ([-1, 0] if knife_first else [1, -1])
    # The one who dies first neither fires nor stabs, and a swing is no round.
    assert np.asarray(hits.fired).tolist() == [0, 0 if knife_first else 1]
    assert np.asarray(hits.landed).tolist() == ([1, 0] if knife_first else [0, 1])


def test_a_swing_meets_its_target_half_way_through_its_sweep_also_when_the_trigger_is_let_go() -> None:
    golden = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())
    (sweep,) = (read["expected"] for read in golden["static_reads"] if read["name"] == "melee.swing_sweep_seconds")
    assert pytest.approx(np.mean(sweep)) == jaxguns.SWING_LANDS
    knife = kit_table_guns()
    tables = jaxguns.gun_tables(knife)
    state = {name: jnp.asarray(value[0]) for name, value in jaxguns.gun_state(knife, tables, 1).items()}
    one, hits = jnp.ones(1, jnp.bool_), []
    for tick in range(1, 25):
        # One press, in the first tick after the draw.
        press = one & (tick == 1 + round(guns.MELEE_DRAW_SECONDS / TICK + 0.5))
        state = jaxguns.gun_tick(
            tables,
            state,
            alive=one,
            aiming=press,
            live=one,
            tick=jnp.int32(tick),
            target=one * 0,
            key=jax.random.key(0),
        )
        if int(state["shots"][0]):
            hits.append(float(state["shot_at"][0]))
        if bool(press[0]):
            pressed = (tick - 1) * TICK
    assert hits == pytest.approx([pressed + jaxguns.SWING_LANDS], abs=1e-4)


def kit_table_guns() -> list[guns.Gun]:
    """The gun row of the kabar of a drawn kit."""
    every = kits_of(drawn_kit("weapon_m4a1"), drawn_kit("weapon_m4a1")).guns
    return [gun for gun in every if gun.melee_range is not None][:1]


def test_a_switch_away_ends_a_swing_that_has_not_met_its_target() -> None:
    batch = duel(kits_of(drawn_kit("weapon_m4a1"), drawn_kit("weapon_m4a1")), Placed(40.0))
    for tick in range(SWITCH_TICKS):
        batch.state["switch_to"] = np.asarray([[KNIFE if tick == 0 else -1, -1]], np.int32)
        batch.step()
        if gun_state(batch, "swing")[0] > 0:
            break
    assert gun_state(batch, "swing")[0] > 0
    batch.state["switch_to"] = np.asarray([[0, -1]], np.int32)
    batch.step()
    assert gun_state(batch, "swing")[0] == 0.0
    assert float(np.asarray(batch.state["health"])[0, 1]) == FULL_HEALTH


@pytest.mark.parametrize(("side", "module"), [("scripted", jaxscripted), ("stock", jaxstock)])
def test_the_charge_of_the_parity_guard_notices_a_bot_that_never_takes_its_knife(
    side: str, module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert first_cut(side) == pytest.approx(60.0)
    # The compiled step holds the rule, so it must be compiled again with the fault and after it.
    clear_loop_cache()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(module, "armed_orders", lambda obs, orders, **_: orders)
            assert first_cut(side) == 0.0
    finally:
        clear_loop_cache()


def test_the_swing_of_the_parity_guard_notices_a_knife_that_does_no_more_damage_from_behind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert swing_damage_level1() == pytest.approx(60.0 + FULL_HEALTH)
    # The compiled step holds the rule, so it must be compiled again with the fault and after it.
    clear_loop_cache()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(jaxbatch, "is_behind", lambda *_: jnp.zeros((), jnp.bool_))
            assert swing_damage_level1() == pytest.approx(60.0 + 60.0)
    finally:
        clear_loop_cache()
