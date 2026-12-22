"""The stock-defender policy: what draws a bot where, and play inside the JAX core."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.build.bot_settings import BOT_SETTINGS
from mapgen.model.nav import HidingSpotFlag
from mapgen.sim import bullet_hits, jaxstock, ledger, level0recoil, live_classes, stepperception
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.explosive_use import LAUNCHER
from mapgen.sim.jaxbatch import (
    TICK,
    JaxBatch,
    JaxCheckpointRules,
    JaxEngagement,
    agent_squared_distances,
    clear_loop_cache,
    loop_traces,
)
from mapgen.sim.jaxstock import (
    CHASE_AFTER,
    COMBAT,
    FIT_PARAMETERS,
    FORGET,
    GUARD,
    GUARD_SECONDS,
    HOLD,
    HOLD_LEAVES,
    HOLD_SLOT,
    HUNT_FROM,
    HURRY_CHASE,
    HURRY_OVER,
    HURRY_RETAKE,
    IDLE,
    IDLE_SLOT,
    LEAVE_GUARD,
    LOOK,
    POSTURE_AGAIN,
    POSTURES,
    REACH,
    RETAKE,
    STOCK_CVARS,
    STOCK_SETTINGS,
    VOICE_SECONDS,
    StockSettings,
    StockState,
    aim_error,
    aim_offset,
    attack_stance,
    drawn_posture,
    first_shot_delay,
    fit_inputs,
    idle_draw,
    named_areas,
    reached_areas,
    steady_seconds,
    stock_defenders,
    stock_params,
    stock_policies,
    stock_state,
    stock_tables,
)
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED
from mapgen.sim.policy import STANCES, StockFacts, TeamObservations
from mapgen.sim.settings import ROUND_SERVER, EngagementParams
from mapgen.sim.weapon_stats import bot_recoil
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map, wide_corridor_map
from tests.sim.support import with_rays_like_nav

# Area id -> the x of its centre. Areas 1 to 6 form a corridor; area 7 is near the first objective but has
# no edge, so no spawn reaches it. Area 5 is exactly `REACH` from the first objective, area 6 one more.
CENTRES = {1: 0.0, 2: 1000.0, 3: 2000.0, 4: 3000.0, 5: REACH, 6: REACH + 1, 7: 500.0}
DEFENDERS = (1, 2, 3)
# What the server library does, read from its code.
READS: dict[str, Any] = {
    r["name"].removeprefix("stock_bot."): r["expected"]
    for r in json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())["static_reads"]
    if r["name"].startswith("stock_bot.")
}
ATTACKER = 0
SHARPSHOOTER = live_classes.names(live_classes.load()).index(jaxstock.HOLDER)
HIDDEN, EXPOSED = 0, int(HidingSpotFlag.EXPOSED)


def _area(i: int, spots: tuple[int, ...] = ()) -> SimArea:
    x = CENTRES[i]
    corners = ((x - 40, -40.0, 0.0), (x + 40, -40.0, 0.0), (x + 40, 40.0, 0.0), (x - 40, 40.0, 0.0))
    center = (x, 0.0, 0.0)
    return SimArea(i, center, 0, corners, None, hiding_spots=(center,) * len(spots), hiding_spot_flags=spots)


def _stage(index: int, zone: tuple[int, ...], attack_spawn: int, defend_spawn: int) -> SimStage:
    return SimStage(
        index,
        SimObjective("capture_zone", (CENTRES[zone[0]], 0.0, 0.0), zone),
        SimZone("a", ATTACK, ((CENTRES[attack_spawn], 0.0, 0.0),), (attack_spawn,)),
        SimZone("d", DEFEND, ((CENTRES[defend_spawn], 0.0, 0.0),), (defend_spawn,)),
    )


def _hold_map(zone: tuple[int, ...] = (1,), spots: dict[int, tuple[int, ...]] | None = None) -> SimMap:
    areas = tuple(_area(i, (spots or {}).get(i, ())) for i in sorted(CENTRES))
    edges = tuple(
        SimEdge(s, t, abs(CENTRES[s] - CENTRES[t]), abs(CENTRES[s] - CENTRES[t]) / 220, "walk")
        for s in range(1, 7)
        for t in (s - 1, s + 1)
        if 1 <= t <= 6
    )
    ids = [a.id for a in areas]
    sees = {i: [j for j in ids if j != i] for i in ids}
    stages = (_stage(0, zone, 6, 2), _stage(1, (6,), 1, 5))
    return with_rays_like_nav(SimMap("hold_map", ATTACK, areas, edges, visibility_matrix(ids, sees), stages))


class _Bots:
    """The three stock defenders of one round, called one decision at a time. Each stands in the area of `nav`, the
    attacker (one, far away unless placed) where `attacker` says, and nothing happens unless a call says so."""

    def __init__(self, sim: SimMap, seed: int = 0, nav: tuple[int, ...] = (2, 3, 4), **params: float) -> None:
        self.fn = jax.jit(stock_defenders(stock_tables(sim)))
        self.params = stock_params("default", **params)
        self.state: StockState = stock_state(3, 4)
        self.key = jax.random.key(seed)
        self.nav = list(nav)
        self.shot = (-np.inf, -1)

    def call(
        self,
        time: float,
        *,
        attacker: int = 6,
        seen_by: tuple[int, ...] = (),
        alive: tuple[bool, ...] = (True, True, True),
        health: tuple[float, ...] = (100.0, 100.0, 100.0),
        fires_at: int | None = None,
        gun: float = 2400.0,
        silenced: bool = False,
        ahead: bool = False,
        open_line: bool = False,
        mates: bool = False,
        stage: int = 0,
        counterattack: bool = False,
        moved: float = 0.0,
        light: float = 1.0,
        suppression: float | None = None,
        lit_by: tuple[int, ...] = (),
        flashed: tuple[int, ...] = (),
        empty: bool = False,
        holders: tuple[int, ...] = (),
    ) -> Any:
        positions = np.zeros((4, 3), np.float32)
        positions[ATTACKER, 0] = CENTRES[attacker] + moved
        for p, area in zip(DEFENDERS, self.nav, strict=True):
            positions[p, 0] = CENTRES[area]
        enemies = np.zeros((3, 4), bool)
        for p in seen_by:
            enemies[p, ATTACKER] = True
        if fires_at is not None:
            self.shot = (time, fires_at)
        facts = StockFacts(
            agent_alive=jnp.asarray([True, *alive]),
            agent_eyes=jnp.asarray(positions + np.array([0.0, 0.0, 64.0], np.float32)),
            agent_area=jnp.asarray([attacker, *self.nav], jnp.int32),
            health=jnp.asarray(health, jnp.float32),
            shot_time=jnp.asarray([self.shot[0], -np.inf, -np.inf, -np.inf], jnp.float32),
            shot_target=jnp.asarray([self.shot[1], -1, -1, -1], jnp.int32),
            gun_range=jnp.full(4, gun, jnp.float32),
            gun_silenced=jnp.full(4, silenced),
            agent_ahead=jnp.full((3, 4), ahead),
            agent_open=jnp.full((3, 4), open_line),
            sees_teammate=jnp.full((3, 3), mates) & ~jnp.eye(3, dtype=bool),
            agent_light=jnp.full(4, light),
            agent_stance=jnp.zeros(4, jnp.int32),
            lit_time=jnp.asarray([time if p in lit_by else -1.0 for p in range(3)], jnp.float32),
            lit_user=jnp.asarray([ATTACKER if p in lit_by else -1 for p in range(3)], jnp.int32),
            flashed=jnp.asarray([p in flashed for p in range(3)]),
            kit_class=jnp.asarray([SHARPSHOOTER if p in holders else -1 for p in range(3)], jnp.int32),
        )
        obs = TeamObservations(
            time=jnp.float32(time),
            players=jnp.asarray(DEFENDERS, jnp.int32),
            active=jnp.bool_(True),
            alive=jnp.asarray(alive),
            positions=jnp.asarray(positions),
            nav_area=jnp.asarray(self.nav, jnp.int32),
            enemies=jnp.asarray(enemies),
            squared_distance=agent_squared_distances(jnp.asarray(positions))[jnp.asarray(DEFENDERS)],
            objective_index=jnp.int32(stage),
            counterattack=jnp.bool_(counterattack),
            stock=facts,
            suppression=None if suppression is None else jnp.full(3, suppression),
        )
        if empty:
            obs = obs._replace(
                ammo_estimate=jnp.zeros(3), magazine_size=jnp.full(3, 30), reloading=jnp.zeros(3, jnp.bool_)
            )
        orders, self.state = self.fn(obs, self.state, self.params, jax.random.fold_in(self.key, round(time * 10)))
        return orders

    @property
    def mode(self) -> list[int]:
        return [int(m) for m in self.state.mode]


# A time in a slot of `idle_draw` in which bots 1, 2 and 3 all stand still, and one in which bot 1 guards.
def _slot(guards: bool) -> float:
    for slot in range(1, 200):
        draws = [float(idle_draw(jnp.int32(p), jnp.float32(slot * IDLE_SLOT))) for p in DEFENDERS]
        if (draws[0] < 0.5) if guards else min(draws) >= 0.5:
            return slot * IDLE_SLOT
    raise AssertionError


QUIET = _slot(guards=False)


def test_the_policy_plays_the_numbers_read_from_the_game() -> None:
    defaults = {STOCK_CVARS[n]: pair[0] for n, pair in STOCK_SETTINGS.items() if n != "share_unseen"}
    assert defaults == READS["settings"]
    j = jaxstock
    played = {
        "aim": {
            "far_range": j.AIM_FAR,
            "dark_amount": j.DARK_AMOUNT,
            "dark_time": j.DARK_TIME,
            "head_error": j.HEAD_ERROR,
        },
        "fire": {"steady": [list(p) for p in j.STEADY], "point_blank": j.POINT_BLANK},
        "head": {"still": j.HEAD_STILL, "renews": list(j.HEAD_RENEWS)},
        "hearing": {
            "shot_chance": j.SHOT_CHANCE,
            "shot_range": j.SHOT_RANGE,
            "shot_wait": j.SHOT_WAIT,
            "shot_seen": list(j.SHOT_SEEN),
            "shot_open": list(j.SHOT_OPEN),
            "step_every": stepperception.STEP_EVERY,
            "step_radius": stepperception.STEP_RADIUS,
            "step_speed": stepperception.STEP_SPEED,
            "step_wait": list(j.STEP_WAIT),
            "death_chance": j.DEATH_CHANCE,
            "hit_range": j.HIT_RANGE,
            "turn_for": j.TURN_FOR,
            "turn_range": j.TURN_RANGE,
            "turn_error": j.TURN_ERROR,
            "turn_seconds": j.TURN_SECONDS,
            "keeps_aim": j.KEEPS_AIM,
            "look_hit": j.LOOK_HIT,
            "look_shot": j.LOOK_SHOT,
            "look_steps": stepperception.LOOK_STEPS,
            "combat_for": j.COMBAT_FOR,
        },
        "sharing": {
            "unseen_share": STOCK_SETTINGS["share_unseen"][0] / STOCK_SETTINGS["share_seen"][0],
            "forget": FORGET,
        },
        "retake": {"hunt_from": list(HUNT_FROM), "spot_wait": list(j.SPOT_WAIT)},
        "guard": {"seconds": list(GUARD_SECONDS), "leave": list(LEAVE_GUARD)},
        "hold": {
            "class": j.HOLDER,
            "reach": j.SPOT_REACH,
            "drop": j.SPOT_DROP,
            "slot": HOLD_SLOT,
            "leaves": HOLD_LEAVES,
        },
        "rockets": {
            "every": j.ROCKET_EVERY,
            "farther_than": j.ROCKET_FROM,
            "cluster": j.ROCKET_CLUSTER,
            "radius": j.ROCKET_RADIUS,
            "grace": j.ROCKET_GRACE,
            "aim": j.ROCKET_AIM,
            "limit": j.ROCKET_LIMIT,
            "after": j.ROCKET_AFTER,
            "again": j.ROCKET_AGAIN,
        },
    }
    assert played == {group: READS[group] for group in played}


def test_our_servers_values_are_those_of_the_engine_checks_and_the_ledger_names_every_setting() -> None:
    ours = {name: float(value) for name, value in BOT_SETTINGS}
    # The engine-check runs leave out the settings of hearing and of callouts.
    checked = {n: c for n, c in STOCK_CVARS.items() if not c.startswith("ins_bot_")}
    assert {n: STOCK_SETTINGS[n][1] for n in checked} == {n: ours[c] for n, c in checked.items()}
    rows = " ".join(str(r["value"]) for r in ledger.load() if r["id"].startswith("stock_bot.") and r["implemented_at"])
    assert set(STOCK_CVARS) == set(STOCK_SETTINGS)
    # The settings that the played rows give as a pair are those that the policy reads.
    assert set(re.findall(r"`(\w+)` [\d.]+, [\d.]+", rows)) == set(STOCK_CVARS.values())


def test_a_third_of_the_idle_slots_send_a_bot_to_guard_a_spawn_point() -> None:
    times = jnp.arange(0.0, 4000.0, IDLE_SLOT)
    share = np.mean([np.asarray(idle_draw(jnp.int32(p), times) < 0.5).mean() for p in range(1, 16)])
    assert 0.31 < share < 0.36
    # One draw holds for the whole slot.
    assert float(idle_draw(jnp.int32(3), jnp.float32(8.0))) == float(idle_draw(jnp.int32(3), jnp.float32(11.9)))


def test_a_bot_with_nothing_to_do_stands_still_and_then_guards_a_spawn_point_for_5_to_15_seconds() -> None:
    bots = _Bots(_hold_map(), nav=(3, 3, 3))
    orders = bots.call(QUIET)
    assert bots.mode == [IDLE, IDLE, IDLE]
    assert list(orders.move_area) == [3, 3, 3]
    start = _slot(guards=True)
    assert int(bots.call(start).move_area[0]) == 2
    bots.nav[0] = 2
    bots.call(start + 0.1)
    stay = float(bots.state.leave_at[0]) - (start + 0.1)
    assert GUARD_SECONDS[0] - 1e-3 <= stay <= GUARD_SECONDS[1] + 1e-3
    assert int(bots.call(start + 0.2).stance[0]) == STANCES.index("crouch")


def test_attackers_in_the_zone_draw_the_idle_bots_to_it() -> None:
    bots = _Bots(_hold_map(zone=(1, 2)))
    orders = bots.call(QUIET, attacker=1)
    assert bots.mode == [LOOK] * 3
    assert set(np.asarray(orders.move_area).tolist()) <= {1, 2}


def test_a_guard_leaves_for_the_contested_zone_within_8_seconds() -> None:
    start = _slot(guards=True)
    waits = []
    for seed in range(6):
        bots = _Bots(_hold_map(), seed, nav=(2, 3, 3))
        bots.call(start)
        assert bots.mode[0] == GUARD
        t = start
        while bots.mode[0] == GUARD:
            t += 0.5
            bots.call(t, attacker=1)
        waits.append(t - start)
    assert max(waits) <= LEAVE_GUARD[1] + 1.0
    assert min(waits) < GUARD_SECONDS[0]


def test_a_sharpshooter_holds_the_hidden_spots_around_the_point_and_never_one_inside_it() -> None:
    def held(spots: dict[int, tuple[int, ...]]) -> dict[int, float]:
        holds = stock_tables(_hold_map(spots=spots)).holds
        count = int((np.asarray(holds.areas[0]) >= 0).sum())
        running = np.asarray(holds.running[0])[:count]
        return dict(
            zip(np.asarray(holds.areas[0])[:count].tolist(), np.diff(running, prepend=0.0).tolist(), strict=True)
        )

    # The point is area 1. Area 2 lies next to it, and area 3 is 1000 units farther.
    assert held({1: (HIDDEN,), 2: (HIDDEN, EXPOSED, HIDDEN), 3: (HIDDEN,)}) == {2: 2.0}
    assert held({2: (EXPOSED,)}) == {2: 1.0}, "an exposed spot counts only when there is no other"
    assert held({3: (HIDDEN,)}) == {}


def test_a_sharpshooter_crouches_at_its_spot_and_leaves_it_only_for_an_enemy_in_sight() -> None:
    bots = _Bots(_hold_map(spots={2: (HIDDEN,)}), nav=(3, 3, 3))
    orders = bots.call(QUIET, holders=(0, 1))
    assert bots.mode == [HOLD, HOLD, IDLE]
    assert np.asarray(orders.move_area).tolist() == [2, 2, 3]
    bots.nav[:2] = [2, 2]
    # A shot close by, for which most other bots go and look, and an enemy that a teammate calls out.
    for k in range(1, 120):
        orders = bots.call(
            QUIET + k, attacker=3, fires_at=1, seen_by=(2,) if k > 60 else (), mates=True, holders=(0, 1)
        )
        assert bots.mode[:2] == [HOLD, HOLD]
        assert np.asarray(orders.move_area)[:2].tolist() == [2, 2]
        assert np.asarray(orders.stance)[:2].tolist() == [STANCES.index("crouch")] * 2
    assert bots.mode[2] == COMBAT
    bots.call(QUIET + 120.0, attacker=3, seen_by=(0,), holders=(0, 1))
    assert bots.mode[:2] == [COMBAT, HOLD]


def test_a_sharpshooter_leaves_a_contested_point_at_one_in_8_seconds_in_a_fifth_of_the_slots() -> None:
    slots = np.arange(1.0, 400.0) * HOLD_SLOT
    thinks = np.asarray(idle_draw(jnp.int32(DEFENDERS[0]), jnp.asarray(slots), HOLD_SLOT)) < HOLD_LEAVES
    assert 0.17 < thinks.mean() < 0.22

    def left(start: float, seed: int) -> bool:
        bots = _Bots(_hold_map(spots={2: (HIDDEN,)}), seed, nav=(2, 3, 3))
        bots.call(start, holders=(0,))
        assert bots.mode[0] == HOLD
        for k in range(1, 16):
            orders = bots.call(start + k * 0.5, attacker=1, holders=(0,))
            if bots.mode[0] != HOLD:
                assert bots.mode[0] == LOOK
                assert int(orders.move_area[0]) == 1, "it goes to the zone"
                return True
        return False

    assert not any(left(float(slots[~thinks][0]), seed) for seed in range(5))
    share = np.mean([left(float(slots[thinks][0]), seed) for seed in range(40)])
    # 7.5 seconds at one in 8 seconds.
    assert share == pytest.approx(1.0 - np.exp(-7.5 / 8.0), abs=0.2)


def test_a_bot_fights_who_it_sees_and_goes_after_them_3_seconds_after_it_lost_them() -> None:
    bots = _Bots(_hold_map())
    orders = bots.call(QUIET, attacker=5, seen_by=(0,))
    assert bots.mode[0] == COMBAT
    assert (int(orders.aim_agent[0]), int(orders.move_area[0])) == (ATTACKER, 2)
    # The attacker walks on unseen: the bot knows the area it saw last, not the new one.
    assert int(bots.call(QUIET + CHASE_AFTER - 0.1, attacker=3).move_area[0]) == 2
    assert int(bots.call(QUIET + CHASE_AFTER, attacker=3).move_area[0]) == 5
    # There it finds nobody and forgets them.
    bots.nav[0] = 5
    bots.call(QUIET + CHASE_AFTER + 0.1, attacker=3)
    assert bots.mode[0] != COMBAT


def test_a_flash_stops_a_bot_and_it_aims_anew_afterwards() -> None:
    bots = _Bots(_hold_map())
    # Long enough in sight that both fire.
    t = QUIET
    for _ in range(100):
        orders = bots.call(t, attacker=5, seen_by=(0, 1))
        t += 0.1
        if orders.fire[0] and orders.fire[1]:
            break
    assert bool(orders.fire[0])
    task = bots.mode[0]
    stopped = bots.call(t, attacker=5, seen_by=(0, 1), flashed=(0,), empty=True)
    assert (bool(stopped.fire[0]), int(stopped.aim_agent[0]), int(stopped.move_area[0])) == (False, -1, bots.nav[0])
    assert stopped.reload[:2].tolist() == [False, True], "both guns are empty"
    assert int(stopped.aim_agent[1]) == ATTACKER, "the other bot fights on"
    assert bots.mode[0] == task
    after = bots.call(t + 0.1, attacker=5, seen_by=(0, 1))
    assert int(after.aim_agent[0]) == ATTACKER
    assert not bool(after.fire[0]), "it waits before its first shot again"


def test_a_flashed_bot_does_not_turn_to_who_hit_it() -> None:
    def turns(flashed: tuple[int, ...]) -> bool:
        bots = _Bots(_hold_map())
        bots.call(QUIET, attacker=5, open_line=True)
        hit = bots.call(
            QUIET + 0.1, attacker=5, fires_at=1, health=(60.0, 100.0, 100.0), open_line=True, flashed=flashed
        )
        return bool(hit.look[0, 0] > 0.0)

    assert turns(())
    assert not turns((0,))


def test_the_stock_bots_play_at_the_normal_difficulty_everywhere() -> None:
    reads = json.loads((Path(__file__).parents[1] / "fixtures" / "perception_reads.json").read_text())["values"]
    server = next(r["expected"] for r in reads if r["name"] == "owner_server_bot_difficulty")
    assert server == int(dict(BOT_SETTINGS)["ins_bot_difficulty"]) == 1
    # The policy has no value of another difficulty: it plays the settings without a factor.
    assert not [name for name in STOCK_CVARS.values() if re.search("easy|hard|impossible", name)]


def test_a_bot_forgets_an_enemy_after_30_seconds_without_news() -> None:
    bots = _Bots(_hold_map())
    bots.call(QUIET, attacker=5, seen_by=(0,))
    bots.call(QUIET + 2.0, attacker=5, seen_by=(0,))
    assert float(bots.state.seen_for[0, ATTACKER]) == pytest.approx(2.0)
    bots.call(QUIET + 2.0 + FORGET, attacker=5)
    assert bots.mode[0] == COMBAT
    assert float(bots.state.seen_for[0, ATTACKER]) == pytest.approx(2.0)
    bots.call(QUIET + 2.1 + FORGET, attacker=5)
    assert bots.mode[0] != COMBAT
    assert float(bots.state.seen_for[0, ATTACKER]) == 0.0


@pytest.mark.parametrize(("mates", "told"), [(True, [True, True]), (False, [True, False])])
def test_a_callout_reaches_the_teammates_in_range_when_the_line_ends(mates: bool, told: list[bool]) -> None:
    # Bots 2 and 3 are 1,000 and 2,000 units from the speaker: 1,300 for one it does not see, 2,000 for one it does.
    bots = _Bots(_hold_map())
    bots.call(QUIET, attacker=5, seen_by=(0,), mates=mates)
    bots.call(QUIET + VOICE_SECONDS - 0.1, attacker=5, seen_by=(0,), mates=mates)
    assert np.isneginf(np.asarray(bots.state.known_at[1:, ATTACKER])).all()
    bots.call(QUIET + VOICE_SECONDS, attacker=5, seen_by=(0,), mates=mates)
    assert (~np.isneginf(np.asarray(bots.state.known_at[1:, ATTACKER]))).tolist() == told


def test_our_servers_callout_range_is_shorter() -> None:
    bots = _Bots(_hold_map(), share_seen=1500.0, share_unseen=975.0)
    bots.call(QUIET, attacker=5, seen_by=(0,))
    bots.call(QUIET + VOICE_SECONDS, attacker=5, seen_by=(0,))
    assert np.isneginf(np.asarray(bots.state.known_at[1:, ATTACKER])).all()


def test_a_callout_dies_with_its_speaker() -> None:
    bots = _Bots(_hold_map())
    bots.call(QUIET, attacker=5, seen_by=(0,))
    bots.call(QUIET + 1.0, attacker=5, alive=(False, True, True))
    bots.call(QUIET + VOICE_SECONDS, attacker=5, alive=(False, True, True))
    assert np.isneginf(np.asarray(bots.state.known_at[1:, ATTACKER])).all()


def _lured(**shot: Any) -> float:
    """The share of 40 seeds in which bot 1 goes to look at a shot from area 1, 1,000 units away."""
    found = 0
    for seed in range(40):
        bots = _Bots(_hold_map(zone=(5,)), seed)
        bots.call(QUIET, attacker=1)
        orders = bots.call(QUIET + 0.1, attacker=1, fires_at=3, **shot)
        found += int(orders.move_area[0]) == 1
        assert int(orders.move_area[1]) != 1  # 2,000 units away: too far to go and look
    return found / 40


def test_two_thirds_of_the_bots_near_a_shot_go_and_look() -> None:
    assert 0.5 < _lured() < 0.85


def _going(shots: int, attacker: int, **shot: Any) -> float:
    """The share of 60 seeds in which bot 1, in area 2, goes to look within `shots` decisions with a shot from area
    `attacker`."""
    found = 0
    for seed in range(60):
        bots = _Bots(_hold_map(zone=(5,)), seed)
        bots.call(QUIET, attacker=attacker)
        areas = [
            int(bots.call(QUIET + 0.1 * n, attacker=attacker, fires_at=3, **shot).move_area[0])
            for n in range(1, shots + 1)
        ]
        found += attacker in areas
    return found / 60


def test_every_shot_of_a_burst_draws_again() -> None:
    # 1 - 0.33 ** 4 = 0.99
    assert _going(4, 1) > 0.9


def test_a_shooter_in_view_or_with_a_clear_line_draws_more_bots_and_from_farther_away() -> None:
    # Area 4 is 2,000 units away.
    assert _going(1, 4) == 0.0
    assert 0.6 < _going(1, 4, open_line=True) < 0.9
    # 1 - 0.1 * 0.25 = 0.975
    assert _going(1, 4, open_line=True, ahead=True) > 0.9


def test_only_the_first_bot_in_range_hears_a_walker() -> None:
    # Bots 1 and 2 stand in the area through which an attacker runs.
    bots = _Bots(_hold_map(zone=(5,)), nav=(2, 2, 4))
    bots.call(QUIET, attacker=2, moved=100.0)
    first = bots.call(QUIET + 1.0, attacker=2, moved=420.0, open_line=True)
    assert [bool(on) for on in first.look[:, 0] > 0.0] == [True, False, False]
    # A dead bot does not take the sound from the next one.
    bots = _Bots(_hold_map(zone=(5,)), nav=(2, 2, 4))
    down = (False, True, True)
    bots.call(QUIET, attacker=2, moved=100.0, alive=down)
    second = bots.call(QUIET + 1.0, attacker=2, moved=420.0, open_line=True, alive=down)
    assert [bool(on) for on in second.look[:, 0] > 0.0] == [False, True, False]


def _looks(orders: Any) -> float | None:
    """Where on the line of areas bot 1 turns its head, or None."""
    return float(orders.look[0, 1]) if orders.look[0, 0] > 0.0 else None


def test_a_bot_turns_to_a_near_enemy_it_lost_for_three_seconds() -> None:
    # Bot 1 stands at 1,000 units and the attacker at 800, then at 850.
    bots = _Bots(_hold_map(zone=(5,)))
    assert _looks(bots.call(QUIET, attacker=7, moved=300.0, seen_by=(0,))) is None
    lost = [bots.call(QUIET + 0.1 * n, attacker=7, moved=350.0, open_line=True) for n in range(1, 41)]
    looks = [_looks(o) for o in lost]
    # Its attack keeps the true place, then each half second draws an error of up to half the distance.
    assert looks[:4] == [850.0] * 4
    later = [x for x in looks[10:29] if x is not None]
    assert len(later) == 19
    assert len(set(later)) >= 3
    assert all(abs(x - 850.0) <= 75.0 for x in later)
    assert looks[-1] is None


def test_a_bot_does_not_turn_to_a_lost_enemy_that_is_far_or_behind_a_wall() -> None:
    for place, open_line in ((0.0, True), (300.0, False)):
        bots = _Bots(_hold_map(zone=(5,)))
        bots.call(QUIET, attacker=7, moved=place, seen_by=(0,))
        looks = [_looks(bots.call(QUIET + 0.1 * n, attacker=7, moved=place, open_line=open_line)) for n in range(1, 21)]
        assert looks[12:] == [None] * 8


def test_a_bot_turns_to_who_hit_it_and_to_a_shot_with_a_clear_line() -> None:
    # The attacker at 500 units hits bot 1, or fires at another bot.
    for victim, line, seconds in ((1, False, 1.0), (3, True, 0.75), (3, False, 0.0)):
        bots = _Bots(_hold_map(zone=(5,)))
        bots.call(QUIET, attacker=7)
        health = (60.0 if victim == 1 else 100.0, 100.0, 100.0)
        first = bots.call(QUIET + 0.1, attacker=7, fires_at=victim, open_line=line, health=health)
        rest = [bots.call(QUIET + 0.1 * n, attacker=7, health=health) for n in range(2, 16)]
        looked = [_looks(o) == 500.0 for o in (first, *rest)]
        assert abs(0.1 * sum(looked) - seconds) < 0.11, (victim, line)


def test_a_silencer_leaves_a_third_of_the_range() -> None:
    assert _lured(silenced=True) == 0.0


def test_a_bot_that_is_hit_knows_who_shot_it() -> None:
    bots = _Bots(_hold_map(zone=(5,)))
    bots.call(QUIET, attacker=1)
    bots.call(QUIET + 0.1, attacker=1, fires_at=1, gun=0.0, health=(60.0, 100.0, 100.0))
    assert bots.mode[0] == COMBAT
    assert np.isneginf(np.asarray(bots.state.known_at[1:, ATTACKER])).all()


def test_a_running_enemy_is_heard_and_a_still_one_is_not() -> None:
    for moved, heard in ((200.0, True), (0.0, False)):
        bots = _Bots(_hold_map(zone=(5,)), nav=(2, 3, 4))
        bots.call(QUIET, attacker=2)
        orders = bots.call(QUIET + 1.0, attacker=2, moved=moved)
        assert (bots.mode[0] == LOOK) is heard
        assert int(orders.move_area[0]) == 2


def test_half_of_the_deaths_a_bot_sees_draw_it_to_the_place() -> None:
    drawn = 0
    for seed in range(40):
        bots = _Bots(_hold_map(zone=(5,)), seed)
        bots.call(QUIET, mates=True)
        orders = bots.call(QUIET + 0.1, mates=True, alive=(True, False, True))
        drawn += int(orders.move_area[0]) == 3
    assert 0.3 < drawn / 40 < 0.7


def test_in_a_counterattack_the_bots_hold_hiding_spots_of_the_zone_and_later_all_hunt() -> None:
    # Area 2 has one hidden spot, area 1 only an exposed one.
    bots = _Bots(_hold_map(zone=(1, 2), spots={1: (8,), 2: (1, 8)}), nav=(3, 3, 3))
    orders = bots.call(QUIET, attacker=5, counterattack=True)
    assert bots.mode == [RETAKE] * 3
    assert list(orders.move_area) == [2, 2, 2]
    bots.nav = [2, 2, 2]
    t = QUIET
    for _ in range(int(HUNT_FROM[1]) + 6):
        t += 1.0
        bots.call(t, attacker=5, counterattack=True)
        if t - QUIET < HUNT_FROM[0]:
            assert bots.mode == [RETAKE] * 3
    assert bots.mode == [LOOK] * 3
    assert list(np.asarray(bots.state.area)) == [5, 5, 5]


GAME, OURS = (stock_params(name).low for name in ("default", "server"))


def _off(distance: float, seen: float, light: float = 1.0) -> float:
    """The aim offset of a bot whose head is still."""
    return float(aim_offset(GAME, distance, light, seen, 1.0))


def test_the_aim_settles_in_a_straight_line_with_the_time_in_sight() -> None:
    # At 1,000 units: 70 units at first, gone after 3.18 s.
    assert _off(1000.0, 0.0) == pytest.approx(70.0)
    settle = 0.85 + (9.0 - 0.85) * 1000 / 3500
    assert _off(1000.0, settle / 2) == pytest.approx(35.0)
    assert _off(1000.0, settle) == 0.0
    # It goes on growing past 3,500 units.
    assert _off(7000.0, 0.0) == pytest.approx(190.0)


def test_a_dark_area_makes_the_aim_worse_for_longer() -> None:
    assert _off(1000.0, 0.0, light=0.0) == pytest.approx(1.4 * 70.0)
    assert _off(1000.0, 3.2, light=0.0) > 0.0 == _off(1000.0, 3.2)
    assert _off(1000.0, 0.0, light=0.5) == pytest.approx(1.2 * 70.0)


def test_a_moving_head_keeps_the_aim_off_until_it_was_still_for_a_second() -> None:
    assert [float(aim_offset(GAME, 300.0, 1.0, 60.0, still)) for still in (0.0, 0.5, 1.0)] == [50.0, 25.0, 0.0]


def test_the_aim_error_points_from_the_middle_of_the_hull_past_the_bone() -> None:
    def point(stance: int, off: float) -> np.ndarray[Any, Any]:
        """Where the bot points, units to the target's left and above the feet of a target 1,000 units away."""
        degrees = np.asarray(aim_error(jnp.float32(1000.0), jnp.int32(stance), jnp.float32(off)))
        middle = bullet_hits.committed_map().middle(bullet_hits.STANCES[stance], "stomach")
        # The bullets turn the shooter's left into the side of a target that faces them with the same sign.
        sign = bullet_hits.seen_view(0.0, np)[1]
        return 1000.0 * np.tan(np.radians(degrees)) * np.array([sign, 1.0]) + np.array([0.0, middle])

    assert point(0, 0.0) == pytest.approx([8.0, 46.6], abs=0.01)
    assert point(1, 0.0) == pytest.approx([18.0, 21.6], abs=0.01)
    # A bone 8 units to the side and 10.6 above the middle, of which half counts: mostly to the side.
    assert point(0, 30.0) == pytest.approx([8.0 + 30.0 * 8.0 / 9.596, 46.6 + 30.0 * 5.3 / 9.596], abs=0.01)


def test_the_time_in_sight_adds_up_over_two_sights_and_starts_again_after_the_bot_forgot() -> None:
    def seen_for(gap: float) -> float:
        bots = _Bots(_hold_map())
        for i in range(round((4.0 + gap) * 10) + 1):
            seen = i <= 20 or i > 20 + round(gap * 10)
            bots.call(QUIET + i / 10, attacker=3, seen_by=(0,) if seen else ())
        return float(bots.state.seen_for[0, ATTACKER])

    assert seen_for(5.0) == pytest.approx(4.0, abs=0.2)
    assert seen_for(31.0) == pytest.approx(2.0, abs=0.2)


def test_the_first_shot_waits_for_the_recognition_the_delay_and_a_still_head() -> None:
    for settings, distance, seconds in ((GAME, 1000.0, 0.34), (OURS, 1000.0, 1.025), (OURS, 2500.0, 1.55)):
        assert float(first_shot_delay(settings, distance)) == pytest.approx(seconds, abs=1e-4)
    assert [float(steady_seconds(d)) for d in (100.0, 500.0, 1750.0, 3000.0, 5000.0)] == pytest.approx(
        [0.0, 0.3, 0.525, 0.75, 0.75]
    )


def _watch(bots: _Bots, places: list[int]) -> list[float]:
    """How many units off bot 1 aims in each decision, with the attacker it sees in one area of `places` at each."""
    off = []
    for i, area in enumerate(places):
        bots.call(QUIET + i / 10, attacker=area, seen_by=(0,))
        off.append(float(bots.state.off[0]))
    return off


def test_a_head_that_turned_fast_brings_the_error_of_a_moving_head_back() -> None:
    # The bot stands between areas 3 and 7, so the change of area turns its head by half a circle.
    off = _watch(_Bots(_hold_map()), [3] * 80 + [7] * 30)
    assert max(off[70:80]) < 1.0
    # The head needs its tracking time to get there: no jump at once, and the largest error after some decisions.
    assert off[80] < 10.0
    assert 25.0 < max(off[80:90]) <= 50.0
    assert max(abs(o) for o in off[100:]) < 5.0


def test_a_head_that_turns_slowly_stays_still() -> None:
    bots, off = _Bots(_hold_map()), []
    for i in range(110):
        # Along the line of sight: the distance changes and the direction does not.
        bots.call(QUIET + i / 10, attacker=3, seen_by=(0,), moved=20.0 * max(i - 80, 0))
        off.append(float(bots.state.off[0]))
    assert max(off[80:]) < 1.0


def test_the_aim_follows_the_settling_error_with_the_lag_of_the_head() -> None:
    server: dict[str, Any] = {n: pair[1] for n, pair in STOCK_SETTINGS.items()}
    off = _watch(_Bots(_hold_map(), **server), [3] * 60)
    wanted = [float(aim_offset(OURS, 1000.0, 1.0, i / 10, 9.0)) for i in range(60)]
    # The head follows with a lag: where the error alone would be gone, a rest is left, and a second later it is gone.
    gone = next(i for i, w in enumerate(wanted) if w == 0.0)
    assert off[gone] > 1.0
    assert max(abs(o) for o in off[gone + 10 :]) < 1.0


def _shots(bots: _Bots, seconds: float) -> list[bool]:
    """Whether bot 1 fires in each decision while it sees an attacker 1,000 units away."""
    return [bool(bots.call(QUIET + i / 10, attacker=3, seen_by=(0,)).fire[0]) for i in range(int(seconds * 10))]


def test_our_servers_bots_fire_bursts_of_1_to_3_seconds_with_short_pauses() -> None:
    server: dict[str, Any] = {n: pair[1] for n, pair in STOCK_SETTINGS.items()}
    fired = "".join("x" if f else "." for f in _shots(_Bots(_hold_map(), **server), 30.0))
    first, *rest = [r for r in fired.replace(".", " ").split() if r]
    # Recognition and delay end after 1.025 s, then the head must be still for 0.39 s. The earliest of the engine's bots
    # fired after 1.36 s.
    assert fired.index("x") == 15
    bursts = [first, *rest[:-1]]
    assert len(bursts) > 4
    assert all(9 <= len(b) <= 31 for b in bursts)
    pauses = [len(p) for p in fired.strip(".").replace("x", " ").split()]
    assert set(pauses) <= {4, 5}  # the engine's bots paused 0.36 s here


def test_a_burst_climbs_as_the_games_bots_measured_it() -> None:
    # Median degrees off the target of rounds 1, 3, 5 and 8 of a burst at 2,500 units, in the game with our settings.
    measured = {1: 0.7, 3: 1.5, 5: 2.2, 8: 3.0}
    bots, table, one = 64, bot_recoil("weapon_aks74u"), jnp.int32(1)
    keys = jax.random.split(jax.random.key(0), (8, bots))
    punch = level0recoil.initial(bots)
    shoot = jax.vmap(lambda state, key: level0recoil.after_shots(table, state, one, key, 0.092, aimed=1.0)[0])
    for number in range(1, 9):
        settled = np.degrees(
            np.arctan(float(aim_offset(OURS, 2500.0, 1.0, 1.6 + number / 10, 0.7 + number / 10)) / 2500)
        )
        if number in measured:
            climb = float(np.median(np.asarray(punch.pitch)))
            assert np.hypot(climb, settled) == pytest.approx(measured[number], abs=0.45), number
        punch = shoot(punch, keys[number - 1])


def test_a_bot_goes_to_the_enemy_whose_weapon_light_it_notices() -> None:
    bots = _Bots(_hold_map())
    bots.call(QUIET)
    orders = bots.call(QUIET + 0.1, attacker=5, lit_by=(1,))
    assert bots.mode == [IDLE, LOOK, IDLE]
    assert int(orders.move_area[1]) == 5


def test_a_bot_in_place_draws_its_posture_with_the_measured_shares_and_stands_when_it_is_suppressed() -> None:
    def shares(suppression: float | None) -> list[float]:
        bots = [_Bots(_hold_map(), seed) for seed in range(40)]
        calls = [b.call(QUIET, attacker=3, seen_by=(0, 1, 2), suppression=suppression) for b in bots]
        found = np.concatenate([np.asarray(orders.stance) for orders in calls])
        return [float((found == k).mean()) for k in range(3)]

    for found, near, far in zip(shares(None), *(measured for _, measured in POSTURES), strict=True):
        assert min(near, far) - 0.12 < found < max(near, far) + 0.12
    assert shares(50.0) == shares(None)
    assert shares(100.0) == [1.0, 0.0, 0.0]


def test_the_shares_of_the_postures_lie_on_a_line_between_the_two_measured_distances() -> None:
    draws = jnp.linspace(0.0, 0.9999, 4000)

    def shares(distance: float) -> np.ndarray[Any, Any]:
        found = np.asarray(drawn_posture(jnp.full(4000, distance), draws))
        return np.array([(found == k).mean() for k in range(3)])

    near, far = (np.asarray(measured) for _, measured in POSTURES)
    np.testing.assert_allclose([shares(50.0), shares(300.0)], [near, near], atol=0.001)
    np.testing.assert_allclose([shares(1000.0), shares(3000.0)], [far, far], atol=0.001)
    np.testing.assert_allclose(shares(650.0), (near + far) / 2.0, atol=0.001)


def test_a_bot_draws_its_posture_again_at_the_measured_rate() -> None:
    changes = seconds = 0.0
    for seed in range(4):
        bots = _Bots(_hold_map(), seed)
        calls = [bots.call(QUIET + i / 10, attacker=3, seen_by=(0, 1, 2)).stance for i in range(200)]
        changes += float((np.diff(np.stack([np.asarray(c) for c in calls]), axis=0) != 0).sum())
        seconds += 3 * 19.9
    # A new draw changes the posture when it is another one: 1 minus the sum of the squared shares.
    other = [1.0 - sum(share**2 for share in measured) for _, measured in POSTURES]
    assert POSTURE_AGAIN * min(other) * 0.6 < changes / seconds < POSTURE_AGAIN * max(other) * 1.4


def test_a_bot_whose_orders_take_it_to_another_area_stands_while_it_fires() -> None:
    prone, crouch = STANCES.index("prone"), STANCES.index("crouch")
    # In place with no area and with its own, then on its way to area 7.
    found = np.asarray(attack_stance(np.array([crouch, prone, prone]), np.array([-1, 3, 7]), np.array([3, 3, 3])))
    assert found.tolist() == [crouch, prone, STANCES.index("stand")]


def test_training_draws_each_setting_between_the_games_and_our_servers_value_once_a_round() -> None:
    found = []
    for seed in range(12):
        bots = _Bots(_hold_map(), seed)
        bots.params = stock_params("drawn")
        bots.call(QUIET)
        first = np.asarray(bots.state.drawn)
        bots.call(QUIET + 0.1)
        assert (np.asarray(bots.state.drawn) == first).all()
        found.append(first)
    assert np.ptp(np.stack(found), axis=0).min() > 0.4
    assert stock_params("server").low == stock_params("server").high
    assert StockSettings._fields == tuple(STOCK_SETTINGS)


def test_every_bot_drops_its_task_when_the_next_stage_begins() -> None:
    bots = _Bots(_hold_map())
    bots.call(QUIET, attacker=1)
    assert bots.mode == [LOOK] * 3
    bots.call(QUIET + 0.1, attacker=1, stage=1)
    assert bots.mode == [IDLE] * 3


def test_a_bot_follows_an_enemy_only_where_its_spawn_reaches() -> None:
    assert reached_areas(_hold_map(), 0) == [1, 2, 3, 4, 5]
    assert set(named_areas(stock_tables(_hold_map()))) == {1, 2, 3, 4, 5, 6}


def test_defender_reaction_and_rate_scale_reach_the_engagement() -> None:
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    engagement = JaxEngagement(["rifle", "rifle"], reactions=[0.1, 50.0], rate_scales=[1000.0, 1000.0])
    batch = JaxBatch(sim, agents, seed=1, rounds=2, time_limit=5.0, hooks=(engagement,), ends_on_arrival=False)
    batch.run()
    assert batch.alive[:, 0].all()
    assert not batch.alive[:, 1].any()


MIDDLE = [(lo + hi) / 2 for _, lo, hi in FIT_PARAMETERS]


def _play(vector: list[float], seed: int = 5, sim: SimMap | None = None, time_limit: float = 120.0) -> bytes:
    sim = corridor_map() if sim is None else sim
    inputs = fit_inputs(vector)
    teams = [ATTACK] * 4 + [DEFEND] * 3
    stage = sim.stages[0]
    assert stage.attacker_spawn is not None
    assert stage.defender_spawn is not None
    spawn = {ATTACK: stage.attacker_spawn.nav_areas[0], DEFEND: stage.defender_spawn.nav_areas[0]}
    agents = [AgentSpec(t, ((spawn[t],),)) for t in teams]
    rules = JaxCheckpointRules(sim, ROUND_SERVER)
    hooks = (
        stock_policies(sim, attackers=ATTACK, defenders=DEFEND, attack=inputs.attack, defend=inputs.defend),
        JaxEngagement(
            ["rifle"] * len(teams),
            inputs.engagement,
            reactions=inputs.reactions(teams, DEFEND),
            rate_scales=inputs.rate_scales(teams, DEFEND),
        ),
        rules,
    )
    batch = JaxBatch(sim, agents, seed=seed, rounds=3, time_limit=time_limit, hooks=hooks, ends_on_arrival=False)
    batch.run()
    return dumps({"rounds": batch.document()["rounds"], "rules": rules.document(batch)["rounds"]})


def test_a_round_with_stock_defenders_gives_the_same_bytes_twice() -> None:
    assert _play(MIDDLE) == _play(MIDDLE)


def test_two_fit_vectors_play_one_after_the_other_with_one_compile() -> None:
    _play(MIDDLE)
    before = loop_traces()
    other = [lo + (hi - lo) * 0.25 for _, lo, hi in FIT_PARAMETERS]
    assert _play(other) != _play(MIDDLE)
    assert loop_traces() == before


def test_a_map_of_the_same_shapes_reuses_the_loop_of_another_map_and_plays_as_with_its_own() -> None:
    # Different geometry, objectives and time limit; equal table shapes and team sizes.
    clear_loop_cache()
    alone = _play(MIDDLE, sim=wide_corridor_map(), time_limit=40.0)
    clear_loop_cache()
    first = _play(MIDDLE, time_limit=120.0)
    before = loop_traces()
    shared = _play(MIDDLE, sim=wide_corridor_map(), time_limit=40.0)
    assert loop_traces() == before
    assert shared == alone
    assert shared != first


def test_the_fit_vector_holds_one_engagement_correction_and_two_numbers_of_the_defenders() -> None:
    bounds = {name: (lo, hi) for name, lo, hi in FIT_PARAMETERS}
    assert bounds == {
        "engagement_correction": (0.5, 2.0),
        "defender_reaction": (0.1, 1.5),
        "defender_rate_scale": (0.2, 5.0),
    }


def test_the_attackers_play_the_puppets_reaction_and_the_default_route_spread_and_aggression_for_every_vector() -> None:
    low = fit_inputs([lo for _, lo, _ in FIT_PARAMETERS])
    high = fit_inputs([hi for _, _, hi in FIT_PARAMETERS])
    for inputs in (low, high):
        # The puppets' configured reaction time (`mapgen_puppet_reaction_time`, AimKnobs' default).
        assert inputs.attacker_reaction == inputs.attack.reaction == inputs.engagement.reaction_time == 0.3
        assert (inputs.attack.spread, inputs.attack.aggression) == (0.7, 0.6)


@pytest.mark.parametrize("correction", [0.5, 1.0, 2.0])
def test_the_engagement_correction_scales_every_kill_rate_and_leaves_the_half_distances(correction: float) -> None:
    vector = [(lo + hi) / 2 for _, lo, hi in FIT_PARAMETERS]
    vector[0] = correction
    inputs = fit_inputs(vector)
    base = EngagementParams()
    assert inputs.engagement.base_rate == tuple((w, v * correction) for w, v in base.base_rate)
    assert inputs.engagement.half_distance == base.half_distance


def _shortcut_map(*, stock_bots: bool) -> SimMap:
    """The defenders spawn in area 1. The nav leads to area 3 through area 2; an inferred link goes there directly."""
    spots = {1: (0.0, 0.0), 2: (0.0, 600.0), 3: (600.0, 0.0), 4: (3000.0, 0.0)}
    areas = tuple(
        SimArea(
            i,
            (x, y, 0.0),
            0,
            ((x - 40, y - 40, 0), (x + 40, y - 40, 0), (x + 40, y + 40, 0), (x - 40, y + 40, 0)),
            None,
        )
        for i, (x, y) in spots.items()
    )
    lengths = {(1, 2): 600.0, (2, 3): 849.0, (3, 4): 2400.0}
    nav = [SimEdge(a, b, d, d / 220, "walk") for (s, t), d in lengths.items() for a, b in ((s, t), (t, s))]
    added = [SimEdge(a, b, 600.0, 600 / 220, "walk", stock_bots, True) for a, b in ((1, 3), (3, 1))]
    stage = SimStage(
        0,
        SimObjective("capture_zone", (600.0, 0.0, 0.0), (3,)),
        SimZone("a", ATTACK, ((3000.0, 0.0, 0.0),), (4,)),
        SimZone("d", DEFEND, ((0.0, 0.0, 0.0),), (1,)),
    )
    sees: dict[int, list[int]] = {i: [] for i in spots}
    return with_rays_like_nav(
        SimMap("shortcut", ATTACK, areas, (*nav, *added), visibility_matrix(list(spots), sees), (stage,))
    )


@pytest.mark.parametrize("stock_bots", [False, True])
def test_a_stock_bot_walks_the_nav_way_round_and_never_an_inferred_link(stock_bots: bool) -> None:
    # The second case is the control: the same link opened to stock bots is the way they take.
    sim = _shortcut_map(stock_bots=stock_bots)
    agents = [AgentSpec(ATTACK, ((4,),)), *(AgentSpec(DEFEND, ((1,),)) for _ in range(3))]
    policies = stock_policies(sim, attackers=ATTACK, defenders=DEFEND)
    batch = JaxBatch(sim, agents, seed=3, rounds=4, time_limit=20.0, hooks=(policies,), ends_on_arrival=False)
    steps = set()
    before = batch.area_ids[:, 1:]
    for _ in range(199):
        batch.step()
        now = batch.area_ids[:, 1:]
        steps |= set(zip(before.ravel().tolist(), now.ravel().tolist(), strict=True))
        before = now
    assert ((1, 3) in steps) is stock_bots
    assert ((1, 2) in steps and (2, 3) in steps) or stock_bots


def _long_map() -> SimMap:
    """The one defender spawns 2,500 units from the objective, on a straight way."""
    places, half = {1: 0.0, 2: 1250.0, 3: 2500.0, 4: 3750.0}, 625
    areas = tuple(
        SimArea(
            i, (x, 0.0, 0.0), 0, ((x - half, -40, 0), (x + half, -40, 0), (x + half, 40, 0), (x - half, 40, 0)), None
        )
        for i, x in places.items()
    )
    edges = [
        SimEdge(a, b, abs(places[a] - places[b]), abs(places[a] - places[b]) / RUN_SPEED, "walk")
        for s, t in ((1, 2), (2, 3), (3, 4))
        for a, b in ((s, t), (t, s))
    ]
    stage = SimStage(
        0,
        SimObjective("capture_zone", (places[3], 0.0, 0.0), (3,)),
        SimZone("a", ATTACK, ((places[4], 0.0, 0.0),), (4,)),
        SimZone("d", DEFEND, ((places[1], 0.0, 0.0),), (1,)),
    )
    sees: dict[int, list[int]] = {i: [] for i in places}
    return with_rays_like_nav(
        SimMap("long", ATTACK, areas, tuple(edges), visibility_matrix(list(places), sees), (stage,))
    )


def test_a_stock_bot_sprints_until_its_goal_is_1400_units_away_and_runs_the_rest() -> None:
    # An attacker in the zone calls the bot there.
    agents = [AgentSpec(ATTACK, ((3,),)), AgentSpec(DEFEND, ((1,),))]
    policies = stock_policies(_long_map(), attackers=ATTACK, defenders=DEFEND)
    batch = JaxBatch(_long_map(), agents, seed=3, rounds=1, time_limit=20.0, hooks=(policies,), ends_on_arrival=False)
    places = []
    for _ in range(150):
        batch.step()
        places.append(float(np.asarray(batch.positions)[0, 1, 0]))
    speeds, left = np.diff(places) / TICK, 2500.0 - np.asarray(places[:-1])
    # The first decisions and the step across the limit are neither.
    far, near = left[5:] > 1400.0 + 30.0, (left[5:] < 1400.0) & (left[5:] > 30.0)
    assert far.sum() > 20
    assert near.sum() > 50
    np.testing.assert_allclose(speeds[5:][far], SPRINT_SPEED, rtol=1e-3)
    np.testing.assert_allclose(speeds[5:][near], RUN_SPEED, rtol=1e-3)


def test_a_stock_bot_sprints_from_the_distance_of_its_task_and_never_in_sight_of_an_attacker() -> None:
    bots = _Bots(_hold_map())
    orders = bots.call(QUIET, seen_by=(2,))
    assert orders.hurry_over.tolist() == [HURRY_OVER, HURRY_OVER, np.inf]
    orders = bots.call(QUIET + CHASE_AFTER + 0.1)
    assert bots.mode[2] == COMBAT
    assert float(orders.hurry_over[2]) == HURRY_CHASE
    bots = _Bots(_hold_map())
    orders = bots.call(QUIET, counterattack=True)
    assert bots.mode == [RETAKE] * 3
    assert orders.hurry_over.tolist() == [HURRY_RETAKE] * 3


def _rocket_run(
    *,
    apart: float = 0.0,
    distance: float = 2000.0,
    rockets: int = 1,
    unseen_from: float = np.inf,
    since: float = 60.0,
    seconds: float = 8.0,
    mate: tuple[float, float] | None = None,
    aside_from: float = np.inf,
) -> tuple[list[tuple[float, int]], list[tuple[float, bool, int]]]:
    """One stock defender with an RPG-7 at x = 0 and two attackers, the first at `distance` and in sight until
    `unseen_from`, the second `apart` units behind it. `since` is how long all are in the game when it first sees one.
    `mate` is where a teammate without a launcher stands, until it steps 100 units aside at `aside_from`.
    The times of its rockets with the area each is for, and per decision the time, the gun's trigger and the area it
    moves to."""
    fn = jax.jit(stock_defenders(stock_tables(_hold_map())))
    state, params, key = stock_state(2, 4), stock_params("default"), jax.random.key(0)
    team = jnp.asarray([0, 3], jnp.int32)
    # The teammate is out of the game when no place is given for it.
    alive = np.array([True, True, True, mate is not None])
    stands = (-300.0, 0.0) if mate is None else mate
    shots, gun, held = [], [], rockets
    for tick in range(round((since + seconds) * 10) + 1):
        now = tick / 10 - since
        seen = np.zeros((2, 4), bool)
        seen[0, 1] = 0.0 <= now < unseen_from
        aside = 100.0 if now >= aside_from else 0.0
        positions = np.array(
            [[0.0, 0, 0], [distance, 0, 0], [distance + apart, 0, 0], [stands[0], stands[1] + aside, 0]], np.float32
        )
        facts = StockFacts(
            agent_alive=jnp.asarray(alive),
            agent_eyes=jnp.asarray(positions + np.array([0.0, 0.0, 64.0], np.float32)),
            agent_area=jnp.asarray([1, 3, 4, 1], jnp.int32),
            health=jnp.full(2, 100.0),
            shot_time=jnp.full(4, -jnp.inf),
            shot_target=jnp.full(4, -1, jnp.int32),
            gun_range=jnp.full(4, 2400.0),
            gun_silenced=jnp.zeros(4, bool),
            sees_teammate=jnp.zeros((2, 2), bool),
            agent_light=jnp.ones(4),
            agent_stance=jnp.zeros(4, jnp.int32),
            lit_time=jnp.full(2, -1.0),
            lit_user=jnp.full(2, -1, jnp.int32),
            kit_class=jnp.full(2, -1, jnp.int32),
            agent_ahead=jnp.asarray(seen),
            agent_open=jnp.asarray(seen),
        )
        obs = TeamObservations(
            time=jnp.float32(tick / 10),
            players=team,
            active=jnp.bool_(True),
            alive=jnp.asarray(alive[[0, 3]]),
            positions=jnp.asarray(positions),
            nav_area=jnp.ones(2, jnp.int32),
            enemies=jnp.asarray(seen),
            squared_distance=agent_squared_distances(jnp.asarray(positions))[team],
            objective_index=jnp.int32(0),
            counterattack=jnp.bool_(False),
            explosives=jnp.asarray([[0, 0, held, 0, 0], [0] * 5], jnp.int32),
            stock=facts,
        )
        orders, state = fn(obs, state, params, jax.random.fold_in(key, tick))
        if int(orders.throw_kind[0]) == LAUNCHER:
            shots.append((round(now, 1), int(orders.throw_area[0])))
            held -= 1
        gun.append((round(now, 1), bool(orders.fire[0]), int(orders.move_area[0])))
    return shots, gun


def test_a_stock_bot_fires_its_rocket_at_a_group_far_away() -> None:
    shots, gun = _rocket_run()
    up, away = jaxstock._rocket_times()
    assert len(shots) == 1
    when, area = shots[0]
    # It takes the launcher out as it sees them, and fires at the first decision after that.
    assert up <= when <= up + 0.11
    assert area == 3
    # It stands and fires no gun until its gun is back in its hands, and then it fires that.
    assert not any(fires or area != 1 for now, fires, area in gun if 0.0 <= now < when + away - 0.05)
    assert any(fires for now, fires, _ in gun if now >= when + away)


@pytest.mark.parametrize(
    "case",
    [
        {"apart": jaxstock.ROCKET_RADIUS + 1.0},
        {"distance": jaxstock.ROCKET_FROM},
        {"rockets": 0},
        {"since": 5.0},
        {"unseen_from": 0.3},
    ],
    ids=["one enemy alone", "too near", "no launcher", "just spawned", "out of sight again"],
)
def test_a_stock_bot_keeps_its_rocket(case: dict[str, Any]) -> None:
    assert _rocket_run(**case)[0] == []


def test_a_stock_bot_fires_once_the_group_has_been_in_the_game_long_enough() -> None:
    shots, _ = _rocket_run(since=jaxstock.ROCKET_GRACE - 3.0)
    assert len(shots) == 1
    assert shots[0][0] >= 3.0 + jaxstock._rocket_times()[0]


@pytest.mark.parametrize(("beside", "fires"), [(0.0, False), (15.0, False), (17.0, True)])
def test_a_stock_bot_fires_no_rocket_through_a_teammate(beside: float, fires: bool) -> None:
    shots, _ = _rocket_run(mate=(600.0, beside), seconds=jaxstock.ROCKET_LIMIT)
    assert len(shots) == int(fires)


def test_a_teammate_behind_the_stock_bot_or_its_enemy_stops_no_rocket() -> None:
    for x in (-300.0, 2300.0):
        assert len(_rocket_run(mate=(x, 0.0))[0]) == 1


def test_a_stock_bot_fires_its_rocket_once_the_teammate_has_stepped_aside() -> None:
    shots, _ = _rocket_run(mate=(600.0, 0.0), aside_from=3.0)
    assert len(shots) == 1
    assert 3.0 <= shots[0][0] <= 3.11
