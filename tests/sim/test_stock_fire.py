"""A simulated stock bot fires at one attacker, as the game's own bot did in the engine runs of `stock_fire.*`.

The simulated bot differs from the game's in some cells (ledger row `stock_bot.aim`).
`KNOWN_GAPS` holds their size. A gap that closes, that changes its side or that grows fails here, as a new one does."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bullet_hits, jaxstock, level0recoil, level2env
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.climbs import stock_bot_policy
from mapgen.sim.constants import TICK
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, JaxPolicies, clear_loop_cache
from mapgen.sim.jaxbullets import BulletHits
from mapgen.sim.jaxguns import agent_tables
from mapgen.sim.jaxstock import StockState, stock_state
from mapgen.sim.kits import kit_guns
from mapgen.sim.level0hook import Level0Hook
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env, sample_episode
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.policy import STANCES
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.support import on_the_games_server, with_rays_like_nav

# As many tries as the measured sizes of the gaps come from: at 1,000 units the rate of 128 tries scatters by a quarter.
ROUNDS = 512
WATCH = 10.0
# The game's bot fired one magazine at most in a try. The simulated bot can reload before its last two rounds, and fires
# on with a gun at rest and an aim that has settled.
MAGAZINE = 30
# (light, units): the simulated bot's hits for each shot over those of the game's bot, measured over 512 tries. A hit
# is counted for each round on both sides. At 2,500 units the game's bots began to fire later, so their first pause came
# when their aim error was gone, and the round after it hit. The simulated bot's first pause comes too early for that.
# At 300 units in the dark and at 1,000 units in the light it hits too often, and why is not known. At 1,000 units most
# of its hits come from the two rounds that leave in the first tick after a pause, while the gun is at rest. At 2,500
# units the second of them mostly passes over the target by the punch of the first, so the bot hits still less there.
# The game's bots do correct their aim during a burst: the angle of
# their rounds off the chest falls. Their view between two lines of the recording is not known, as the recorder writes
# one only when keys, stance or eye height change or the yaw moved by more than 8 degrees. At 2,500
# units in the light only part of the game's tries are like the simulated ones (`QUICK_AT_2500`).
#
# Both sizes changed (1.245 and 0.079 before) when the bot got a hiding spot and its retreat began with the decision of
# its fight. It no longer reloads after 28 rounds where it stands: all 30 rounds leave, as in the game's tries, and the
# last one, with the aim error gone, is 0.5 of the 1.0 hits more in each try at 300 units in the dark and 17 of the 26
# more at 2,500 in the light. The rest comes from the first round, which leaves later and so with a smaller error: 0.9 s
# after the head is on the target at 300 units in the dark (0.7 before; 0.84 is the median of the game's last run).
KNOWN_GAPS = {("dark", 300): 1.406, ("bright", 2500): 0.207}
# The game's tries at 2,500 units in the light, by how many server ticks passed between the head's return to the target
# and the first round: 140 tries of the two runs that logged the view in every tick. Those that fired within 200 ticks
# (94 tries, 2,606 rounds, 8 hits) are of the simulated kind; in 75 of them it took at least 70 ticks (2,037 rounds,
# 3 hits). The simulated bot is held against those 75: a weak check, as two standard errors of 3 hits are more than
# their rate.
QUICK_AT_2500 = (3, 2037)
# MISSING in the simulator: the tries that fired later, 46 of 140 with 1,362 of the 3,968 rounds and 33 of the 41 hits.
# A scared bot without cover retreats without a look at its enemy or a round, until it was idle for 5 s
# (`CINSBotRetreat::Update`): in 109 of the 140 tries the sights went up for the first round at tick 344 or later, and
# in none between 300 and 343. The simulated one has a hiding spot in every try (`_held_defend`).
LATE_AT_2500 = 46 / 140
# The part of the game's bots that crouched for most of their rounds, in the runs that logged it (held bots that fired:
# 16 of 31, 10 of 10, 2 of 20, 18 of 58, 7 of 18, 8 of 18). A crouched bot hits much more often, and nobody has read
# what decides the posture, so the simulated bots count with these shares and not with their own.
CROUCHED = {
    ("bright", 300): 0.52,
    ("bright", 1000): 1.0,
    ("bright", 2500): 0.1,
    ("dark", 300): 0.31,
    ("dark", 1000): 0.39,
    ("dark", 2500): 0.44,
}
# Units from the attacker's area to the one around the corner.
BESIDE = 400.0
# The arousal of the game's bot in these runs. It was not logged: it follows from their schedule and the measured rates.
# One bot played the 80 to 90 tries of a run, each 10 s long and 2 s apart, so it never calmed down. It reached its
# highest level, which is 10 with our server's settings, by the fourth try and kept it.
AROUSAL = 10.0
# The point that the head of the game's bot was on when a try began, in units ahead of the bot and to its left, and in
# how many of the tries that count. In the dark the head turned to such a point in the first ticks after the sight and
# rested there until the bot recognised its target: 2.65 degrees to the left at 300 units, 1.9 to the right at 1,000 and
# 2.4 to the left at 2,500, in most tries of a second set of runs that logged the view in every server tick. How far
# away the point was follows from how the head left it: the head follows a point that moves to the aim point in a
# straight line, and with these distances that gives its first 15 ticks to 0.002 degrees. In the light the head turned
# away to the other side and came back from behind, so its point is not known: there it is the target of the try before,
# by the order of the tries and the places in their logs. None of this comes from the hits.
LOOKED_AT = {
    ("bright", 300): {(-4916.0, 0.0): 20, (350.0, 0.0): 2, (5516.0, 0.0): 15},
    ("bright", 1000): {(-4216.0, 0.0): 13, (1000.0, 0.0): 40},
    ("bright", 2500): {(-2716.0, 0.0): 25, (-2766.0, 0.0): 5},
    ("dark", 300): {(4900.0, 227.0): 1},
    ("dark", 1000): {(4800.0, -159.0): 1},
    ("dark", 2500): {(5400.0, 226.0): 1},
}
# What a bot does not have when a try begins.
FORGOTTEN = {
    *("arousal", "target", "since", "burst_end", "still", "off", "drift", "renew_at", "glide_rate", "aware"),
    *("tracks_until", "sighted", "aims_until", "attacks", "scared", "cover", "cover_until", "runs_off"),
    *("fight", "fight_at", "post", "post_until"),
    *("seen_for", "known_at", "where", "last_seen", "known_since", "seen_at", "chase_at", "lost_who"),
    *("primary", "foe", "foe_at", "foe_line", "foe_seen", "chased", "ask_at", "turn_until", "attack_at", "view_since"),
    *("where_at", "walk_to", "walk_rank", "walk_leg"),
}
GOLDEN = Path("tests/fixtures/engine_golden.json")


def _two_errors(hits: np.ndarray[Any, Any], shots: np.ndarray[Any, Any]) -> float:
    """Two standard errors of the hits for each shot over the tries, as the golden values have them: the shots of one
    try are not independent."""
    off, tries = hits - hits.sum() / shots.sum() * shots, len(shots)
    return float(2.0 * np.sqrt((off**2).sum() / (tries * (tries - 1))) / shots.mean())


# Units from the bot's area to the one with the hiding spot: nearer than the attacker in every try.
COVER_AWAY = 250.0


def _line(distance: float, light: float, *, corner: bool = False, cover: bool = False) -> SimMap:
    """The bot and the attacker on ground with nav light `light`, `distance` apart with a free line. With `corner` a
    third area lies beside the attacker's, out of the bot's sight. With `cover` one beside the bot's has a hiding spot
    in full view, like those of the measured map."""

    def area(number: int, x: float, y: float = 0.0) -> SimArea:
        corners = ((x - 40, y - 40, 0.0), (x + 40, y - 40, 0.0), (x + 40, y + 40, 0.0), (x - 40, y + 40, 0.0))
        return SimArea(number, (x, y, 0.0), 0, corners, None, corner_light=(light, light, light, light))

    seconds = distance / 220
    stage = SimStage(
        0,
        SimObjective("capture_zone", (0.0, 0.0, 0.0), (1,)),
        SimZone("a", 2, ((distance, 0.0, 0.0),), (2,)),
        SimZone("d", 3, ((0.0, 0.0, 0.0),), (1,)),
    )
    edges = (SimEdge(1, 2, distance, seconds, "walk"), SimEdge(2, 1, distance, seconds, "walk"))
    if corner:
        edges += (SimEdge(2, 3, BESIDE, BESIDE / 220, "walk"), SimEdge(3, 2, BESIDE, BESIDE / 220, "walk"))
        areas = (area(1, 0.0), area(2, distance), area(3, distance, BESIDE))
        sees = visibility_matrix([1, 2, 3], {1: [2], 2: [1, 3], 3: [2]})
        return with_rays_like_nav(SimMap("corner", 2, areas, edges, sees, (stage,)))
    if cover:
        edges += (
            SimEdge(1, 3, COVER_AWAY, COVER_AWAY / 220, "walk"),
            SimEdge(3, 1, COVER_AWAY, COVER_AWAY / 220, "walk"),
        )
        spot = replace(area(3, 0.0, COVER_AWAY), hiding_spots=((0.0, COVER_AWAY, 0.0),), hiding_spot_flags=(1,))
        sees = visibility_matrix([1, 2, 3], {1: [2, 3], 2: [1, 3], 3: [1, 2]})
        return with_rays_like_nav(SimMap("cover", 2, (area(1, 0.0), area(2, distance), spot), edges, sees, (stage,)))
    sees = visibility_matrix([1, 2], {1: [2], 2: [1]})
    return with_rays_like_nav(SimMap("line", 2, (area(1, 0.0), area(2, distance)), edges, sees, (stage,)))


def _world(sim: SimMap, config: Level2Config) -> Level2Env:
    """Level 2's world on `sim`, with the numbers of the game's own bots and not a draw of training."""
    return Level2Env(sim, config, 5, episode=on_the_games_server(sample_episode(config, 5)))


def _bots_of_the_game_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The game's bots of these runs had this gun and stood or crouched. As many simulated ones hold each of the two
    postures from start to end, so both rates come from enough tries."""
    monkeypatch.setattr(level2env, "defender_weapons", lambda count: ["weapon_aks74u"] * count)
    monkeypatch.setattr(jaxstock, "POSTURES", tuple((far, (0.5, 0.5, 0.0)) for far, _ in jaxstock.POSTURES))
    monkeypatch.setattr(jaxstock, "POSTURE_AGAIN", 0.0)
    monkeypatch.setattr(jaxstock, "_stock_defend", _held_defend)


_decide = jaxstock._stock_defend


@stock_bot_policy
def _held_defend(
    tables: jaxstock.StockTables, obs: Any, state: StockState, params: Any, key: jax.Array
) -> tuple[Any, StockState]:
    """The stock defenders with their feet held, as the plugin of the game's runs held its bot (`StockFireHold`): it
    took the move keys and the sprint out of the commands and left the bot its decisions. A bot this excited retreats
    to a hiding spot and fires on the way (`CINSBotRetreatToCover`), so it never arrived and went on firing. A bot
    without any spot to go to runs off and fires no round (`CINSBotRetreat`), so the map needs one. At 300 units the
    measured map has none that is nearer than the attacker. The tries there without a round (56 of 140 in the last run)
    are not counted, and the bots of the others probably kept a spot from before the try: nothing logged it.
    A held bot crouched for the share of its rounds in `CROUCHED`, so it keeps its posture, where one that walks
    stands."""
    orders, after = _decide(tables, obs, state, params, key)
    halt = obs.nav_area if obs.stock.halt is None else obs.stock.halt
    held = orders._replace(
        move_area=jnp.where(after.scared, halt, orders.move_area),
        hurry_over=jnp.where(after.scared, jnp.inf, orders.hurry_over),
        stance=jnp.where(after.scared, after.posture, orders.stance).astype(jnp.int32),
    )
    return held, after


# The way the game's target looked in all of these runs, radians: its right side was to the bot, which aimed 8.7 units
# behind it in every try in which its aim settled. The simulated bot looks along 0.
SIDEWAYS = -math.pi / 2.0


@pytest.fixture
def target_stands_sideways(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The attacker of `_line` keeps its right side to the bot. Its own motor would turn it to the bot."""
    facing, bodies = JaxEngagement._facing, JaxPolicies._stock_bodies

    def stock_bodies(self: JaxPolicies, core: Any, own: Any, sight: Any) -> Any:
        out = bodies(self, core, own, sight)
        return {**out, **{name: out[name].at[0].set(SIDEWAYS) for name in ("stock.view", "stock.body")}}

    monkeypatch.setattr(
        JaxEngagement, "_facing", staticmethod(lambda core, own, sight: facing(core, own, sight).at[0].set(SIDEWAYS))
    )
    monkeypatch.setattr(JaxPolicies, "_stock_bodies", stock_bodies)
    # A step compiled without the patches would play on without them, and one with them in later tests.
    clear_loop_cache()
    yield
    clear_loop_cache()


def _start_as_in_the_game(
    env: Level2Env, engagement: int, magazine: np.ndarray[Any, Any], looked_at: dict[tuple[float, float], int]
) -> None:
    """Let the try begin now: the bots know of nobody, are excited like the game's one, have their head on a point as
    many units ahead and to the left as `looked_at` says (with how often), and have their gun in hand with
    `magazine` rounds in it, a full one."""
    team, guns = env.batch.hook_state[0], env.batch.hook_state[engagement]
    # The first step of the commander lasted a second, in which the bots saw the attacker.
    fresh = stock_state(1, 2)._replace(arousal=np.full(1, AROUSAL, np.float32))
    for index, name in enumerate(StockState._fields):
        if name in FORGOTTEN:
            key = f"state.{env.defend_team}.{index}"
            team[key] = np.broadcast_to(np.asarray(getattr(fresh, name)), np.shape(team[key])).copy()
        elif name == "look_at":
            # Both postures get the same shares: which one a round holds is drawn.
            ahead = np.repeat(np.asarray(list(looked_at)), list(looked_at.values()), axis=0)
            points = np.zeros_like(np.asarray(team[f"state.{env.defend_team}.{index}"]))
            points[:, 0, :2] = ahead[np.arange(len(points)) * len(ahead) // len(points)]
            team[f"state.{env.defend_team}.{index}"] = points
    guns["gun_wait"] = np.zeros_like(np.asarray(guns["gun_wait"]))
    guns["gun_racked"] = np.ones_like(np.asarray(guns["gun_racked"]))
    # A bot fired in that second, and the reload would come before the last rounds that count.
    for name in ("gun_clip", "gun_estimate"):
        rounds = np.array(guns[name])
        rounds[:, 1] = magazine
        guns[name] = rounds
    # The attacker fired in that second too. The game's puppet had no gun, so its bot was never suppressed: a
    # suppressed bot stands.
    guns["suppression_hold"] = np.zeros_like(np.asarray(guns["suppression_hold"]))
    for name in ("aim_punch", "kick_ahead", "view_climb", "suppression"):
        env.batch.state[name] = np.zeros_like(np.asarray(env.batch.state[name]))


def _fire(env: Level2Env, looked_at: dict[tuple[float, float], int]) -> tuple[Any, ...]:
    """The tries of `env`: the number of its engagement hook, and for each try the rounds fired, the rounds of the
    first magazine and how many of them hit, and those rounds by stance; with them the highest aim punch, the fastest
    turn of a head, and for each try the server ticks from the head's arrival within 30 degrees of the target to the
    first round (NaN without one)."""
    batch = env.batch
    engagement = next(i for i, hook in enumerate(batch.hooks) if isinstance(hook, JaxEngagement))
    # The game counts each bullet that hurts, and two rounds can leave in one tick: count rounds, not ticks.
    hook = batch.hooks[engagement]
    assert isinstance(hook, JaxEngagement)
    hook.count_rounds = True
    for name in ("rounds_fired", "rounds_hit"):
        batch.hook_state[engagement][name] = np.zeros((ROUNDS, 2), np.int32)
    # The attacker outlives every hit, has no rounds and stays where it is.
    batch.state["health"] = np.full_like(np.asarray(batch.state["health"]), 1e6)
    places = np.asarray(batch.state["positions"]).copy()
    magazine = np.asarray(batch.hook_state[engagement]["gun_clip"])[:, 1].copy()
    # No commander: an attacker with an order walks, and is hit more often than the game's puppet, which stood still.
    env.play(None, seconds=1 / 64)
    _start_as_in_the_game(env, engagement, magazine, looked_at)
    # A round of the second before is none of the try's.
    landed = np.asarray(batch.hook_state[engagement]["rounds_hit"])[:, 1].copy()
    fired, shots, hits = (np.zeros(ROUNDS, dtype=int) for _ in range(3))
    held = np.zeros((len(STANCES), ROUNDS), dtype=int)
    stance = f"stance.{env.defend_team}"
    punch, first = np.zeros(2), np.ones(ROUNDS, bool)
    clip, yaw, fastest = magazine, np.asarray(batch.state["view"])[:, 1, 0], 0.0
    back, shot_at = np.full(ROUNDS, np.nan), np.full(ROUNDS, np.nan)
    for step in range(round(WATCH / TICK)):
        guns = batch.hook_state[engagement]
        for name in ("gun_clip", "gun_estimate"):
            rounds = np.array(guns[name])
            rounds[:, 0] = 0
            guns[name] = rounds
        batch.state["positions"] = places.copy()
        # Nor does the attacker's spawn protect it.
        batch.state["protected"] = np.zeros_like(np.asarray(batch.state["protected"]))
        batch.step()
        before, yaw = yaw, np.asarray(batch.state["view"])[:, 1, 0]
        fastest = max(fastest, np.nanmax(np.abs((yaw - before + 180.0) % 360.0 - 180.0)))
        left = np.asarray(batch.hook_state[engagement]["gun_clip"])[:, 1]
        first &= left <= clip
        clip = left.copy()
        counts = first & (fired < MAGAZINE)
        leave = np.asarray(batch.hook_state[engagement]["gun_shots"])[:, 1]
        fired += leave
        near = np.abs((yaw + 180.0) % 360.0 - 180.0) <= 30.0
        back[near & np.isnan(back)] = step
        shot_at[(leave > 0) & np.isnan(shot_at)] = step
        total = np.asarray(batch.hook_state[engagement]["rounds_hit"])[:, 1]
        assert (total - landed <= leave).all(), "more hits than rounds"
        hits += np.where(counts, total - landed, 0)
        landed = total
        shots += np.where(counts, leave, 0)
        held[np.asarray(batch.hook_state[0][stance])[:, 0], np.arange(ROUNDS)] += np.where(counts, leave, 0)
        punch = np.maximum(punch, np.asarray(batch.state["aim_punch"]).max(axis=0))
    return engagement, fired, shots, hits, held, punch, fastest, (shot_at - back) * TICK * 64


def _agrees_outside_the_known_gap(
    rate: float, error: float, game: float, tolerance: float, known: float | None
) -> None:
    agrees = abs(rate - game) <= tolerance
    if known is None:
        assert agrees, (rate, game, tolerance)
    else:
        assert not agrees, f"the gap is closed ({rate} against {game}): take it off the list"
        assert (rate > game) == (known > 1.0), (rate, game)
        assert abs(rate / game - known) <= error / game, f"the gap changed from {known} to {rate / game}"


@pytest.mark.usefixtures("target_stands_sideways")
@pytest.mark.parametrize("light", ["bright", "dark"])
@pytest.mark.parametrize("distance", [300, 1000, 2500])
def test_a_stock_bot_hits_as_often_as_the_games_bot_outside_the_known_gaps(
    monkeypatch: pytest.MonkeyPatch, distance: int, light: str
) -> None:
    rows = {v["name"]: v for v in json.loads(GOLDEN.read_text())["values"]}
    golden = rows[f"stock_fire.{light}.{distance}.hits_per_shot"]
    _bots_of_the_game_runs(monkeypatch)
    config = Level2Config(
        stage=LEVEL2_STAGES[1],
        attackers=1,
        defenders=1,
        rounds=ROUNDS,
        stock_defenders=True,
        time_limit=60.0,
        # The game's bots fired with their sights up.
        sights=True,
        # They had the bot settings of the server's respawn plugin (``mapgen.build.bot_settings``).
        stock_settings="plugin",
    )
    env = _world(_line(float(distance), float(light == "bright"), cover=True), config)
    batch = env.batch
    engagement, _, shots, hits, held, punch, fastest, waited = _fire(env, LOOKED_AT[light, distance])
    assert np.asarray(batch.hook_state[engagement]["facing"])[:, 0] == pytest.approx(SIDEWAYS)
    assert shots.sum() > 25 * ROUNDS
    assert held[STANCES.index("prone")].sum() == 0
    # Half of them crouch, as `_bots_of_the_game_runs` sets it: nothing in the scene stands a bot up.
    assert (2 * held[1] > shots).mean() == pytest.approx(0.5, abs=0.1)
    game, share = golden["expected"], CROUCHED[light, distance]
    parts = [(share, 2 * held[1] > shots), (1.0 - share, 2 * held[0] > shots)]
    rate = sum(part * hits[who].sum() / shots[who].sum() for part, who in parts)
    error = math.hypot(*(part * _two_errors(hits[who], shots[who]) for part, who in parts))
    _agrees_outside_the_known_gap(rate, error, game, golden["tolerance"], KNOWN_GAPS.get((light, distance)))
    if (light, distance) == ("bright", 2500):
        late = float((waited > 200).mean())
        assert late < LATE_AT_2500 / 10, f"{late} of the bots wait now: hold them against the game's late tries"
        quick, rounds = QUICK_AT_2500
        assert abs(rate - quick / rounds) <= math.hypot(error, 2.0 * math.sqrt(quick) / rounds)
    # A head that comes from behind has the full speed of the game's: 23.0 degrees a server tick in the same runs.
    if min(LOOKED_AT[light, distance])[0] < 0:
        assert fastest / (23.0 * 64 * TICK) == pytest.approx(1.0, rel=0.01)
    # Only the stock bot's bullets climb.
    assert punch[0] == 0.0
    assert punch[1] > 2.0


def test_a_stock_bot_aims_from_the_same_line_at_every_side_of_a_target() -> None:
    bullets = BulletHits(["weapon_aks74u"] * 2, [0.092] * 2)
    places = jnp.asarray([[0.0, 0.0, 0.0], [300.0, 0.0, 0.0]])

    def aim(group: int, facing: float) -> tuple[float, float]:
        up, turn = bullets._aim_point(
            stance=jnp.zeros(2, jnp.int32),
            aim_group=jnp.full(2, group),
            distance=jnp.full(2, 300.0),
            positions=places,
            target=jnp.asarray([1, 0]),
            facing=jnp.asarray([0.0, facing]),
        )
        return float(up[0]), float(turn[0])

    front, right, left = (aim(bullet_hits.CENTRE_LINE, turn) for turn in (math.pi, -math.pi / 2, math.pi / 2))
    assert front == right == left == (pytest.approx(jaxstock._group_middles()[0]), 0.0)
    # The middle of the stomach lies off that line in the side view.
    stomach = bullet_hits.bullet_damage.HIT_GROUPS.index("stomach")
    assert abs(aim(stomach, -math.pi / 2)[1]) > 0.01


def test_the_aim_of_a_stock_bot_climbs_with_the_gun_in_its_hand() -> None:
    def climb(guns: tuple[str, str], row: int) -> float:
        """The aim punch of a bot with these two guns after one round of the gun of catalogue row `row`."""
        first, second = guns
        engagement = JaxEngagement(
            ["rifle"],
            guns=kit_guns([first]),
            bullet_weapons=[first],
            secondaries=kit_guns([second]),
            secondary_weapons=[second],
            aim_punch=[True],
        )
        own = {name: value[0] for name, value in engagement._punch_state(1, 1).items()}
        core = {"alive": jnp.ones(1, bool), "shots_fired": jnp.ones(1, jnp.int32), "gun_row": jnp.asarray([row])}
        return float(engagement._punch(core, own, {}, jax.random.key(0))["aim_punch"][0])

    smg, machine_gun = (climb(("weapon_mp5", "weapon_rpk"), row) for row in (0, 1))
    assert smg != pytest.approx(machine_gun, rel=0.05)
    assert climb(("weapon_rpk", "weapon_mp5"), 0) == pytest.approx(machine_gun)


def test_the_second_round_of_a_tick_takes_the_punch_and_the_kick_of_the_first() -> None:
    engagement = JaxEngagement(
        ["rifle"] * 2,
        guns=kit_guns(["weapon_m4a1"] * 2),
        bullet_weapons=["weapon_m4a1"] * 2,
        aim_punch=[True, False],
    )
    # The batch gives the hook the teams and the spawn zones.
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    JaxBatch(corridor_map(), agents, seed=0, rounds=1, time_limit=20.0, hooks=(engagement,), ends_on_arrival=False)
    own = {name: value[0] for name, value in engagement._punch_state(1, 2).items()}
    key = jax.random.key(0)
    core = {
        "alive": jnp.ones(2, bool),
        "round_over": jnp.zeros(2, bool),
        "positions": jnp.asarray([[0.0, 0.0, 0.0], [1000.0, 0.0, 0.0]]),
        "area_index": jnp.zeros(2, jnp.int32),
        "health": jnp.full(2, 100.0),
        "stage": jnp.asarray(0),
        "view": jnp.asarray([[0.0, 0.0], [180.0, 0.0]]),
        "kick_ahead": jnp.zeros((2, 2)),
        # What `mapgen.sim.level0hook` wrote for a learner.
        "kick_between": jnp.full((2, 3, 2), 0.5),
        "gun_row": jnp.zeros(2, jnp.int32),
        "bot_view_kick": jnp.full(2, 0.8),
    }
    seen: list[Any] = []

    def spy(**kwargs: Any) -> Any:
        seen.append(np.degrees(np.asarray(kwargs["kicks"])))
        raise StopIteration

    assert engagement._bullets is not None
    assert engagement._guns is not None
    engagement._bullets.tick = spy  # type: ignore[method-assign]
    with pytest.raises(StopIteration):
        engagement._bullet_hits(
            core,
            own,
            key=key,
            guns={"shots": jnp.full(2, 2), "shot_at": jnp.zeros(2), "kit": jnp.zeros(2, jnp.int32)},
            tables=agent_tables(engagement._guns, jnp.zeros(2, jnp.int32)),
            has=jnp.ones(2, bool),
            target=jnp.asarray([1, 0]),
            distance=jnp.full(2, 1000.0),
            walls=jnp.zeros((2, 2)),
        )
    # What one round leaves of the same draws.
    after: dict[str, Any] = {}
    engagement._punch({**core, "shots_fired": jnp.ones(2, jnp.int32), "view_climb": jnp.zeros(2)}, own, after, key)
    kick, punch = np.asarray(after["punch.kick"])[0], float(after["punch.pitch"][0])
    assert punch > 0.3
    between = seen[0]
    assert list(between[0, 0]) == [0.0, 0.0]
    left = float(level0recoil.last_turn(engagement._recoils.cycle[0]))
    assert between[0, 1] == pytest.approx([left * kick[0], 0.8 * left * kick[1] + punch], rel=1e-4)
    assert between[1] == pytest.approx(np.full((3, 2), 0.5))


def test_a_round_of_a_stock_bot_leaves_off_its_view_by_the_last_tick_of_its_kick() -> None:
    engagement = JaxEngagement(
        ["rifle"] * 3,
        guns=kit_guns(["weapon_aks74u"] * 3),
        bullet_weapons=["weapon_aks74u"] * 3,
        aim_punch=[True, True, False],
    )
    own = {name: value[0] for name, value in engagement._punch_state(1, 3).items()}
    core = {
        "alive": jnp.ones(3, bool),
        "shots_fired": jnp.asarray([1, 0, 1]),
        "gun_row": jnp.zeros(3, jnp.int32),
        "kick_ahead": jnp.full((3, 2), 7.0),
        "view_climb": jnp.zeros(3),
        "bot_view_kick": jnp.asarray([0.8, 0.8, 0.3]),
    }
    after: dict[str, Any] = {}
    out = engagement._punch(core, own, after, jax.random.key(0))
    ahead, kick = np.asarray(out["kick_ahead"]), np.asarray(after["punch.kick"])
    # The first bot holds its trigger and the second one does not. The third agent is no stock bot: its own motor
    # writes the entry.
    assert ahead[0] == pytest.approx([0.288 * kick[0, 0], 0.8 * 0.288 * kick[0, 1]], rel=0.02)
    assert ahead[0, 1] > 0.05
    assert list(ahead[1]) == [0.0, 0.0]
    assert list(ahead[2]) == [7.0, 7.0]
    # A head that stands still keeps what the kick turned in this tick of the simulator.
    climb = np.asarray(out["view_climb"])
    assert climb[0] > ahead[0, 1]
    assert list(climb[1:]) == [0.0, 0.0]


def test_a_stock_bot_turns_to_its_enemy_in_the_step_that_decides_it() -> None:
    config = Level2Config(stage=LEVEL2_STAGES[1], attackers=1, defenders=1, rounds=16, stock_defenders=True)
    env = _world(_line(600.0, 1.0), config)
    batch, hook = env.batch, env.batch.hooks[0]
    assert isinstance(hook, Level0Hook)
    bot, turned = int(np.flatnonzero(np.asarray(hook._players) == 1)[0]), np.zeros(16, bool)
    for _ in range(30):
        batch.step()
        own = batch.hook_state[0]
        motors = jax.tree_util.tree_unflatten(hook._tree, [np.asarray(own[name]) for name in hook._names])
        # The orders of our own bots wait for a step in some rounds and not in the others.
        assert 0 < motors["early"][:, bot].sum() < 16
        aimed = np.asarray(own[f"aim_agent.{env.defend_team}"])[:, 0]
        np.testing.assert_array_equal(motors["motor"].aim_id[:, bot], aimed)
        turned |= aimed >= 0
    assert (turned & motors["early"][:, bot]).any()
    assert (turned & ~motors["early"][:, bot]).any()


@pytest.mark.parametrize(("weapon", "fires"), [("weapon_rpk", True), ("weapon_mosin", False)])
def test_a_stock_bot_fires_at_the_place_where_it_lost_its_enemy(
    monkeypatch: pytest.MonkeyPatch, weapon: str, fires: bool
) -> None:
    monkeypatch.setattr(level2env, "defender_weapons", lambda count: [weapon] * count)
    config = Level2Config(
        stage=LEVEL2_STAGES[1],
        attackers=1,
        defenders=1,
        rounds=8,
        stock_defenders=True,
        time_limit=60.0,
        stock_settings="plugin",
    )
    batch = _world(_line(600.0, 1.0, corner=True), config).batch
    engagement = next(i for i, hook in enumerate(batch.hooks) if isinstance(hook, JaxEngagement))
    batch.state["health"] = np.full_like(np.asarray(batch.state["health"]), 1e6)
    shots, off = 0, []
    for tick in range(round(6.0 / TICK)):
        # The attacker stands in the open for 2.5 s, then around the corner.
        batch.state["positions"] = np.tile(
            np.array([[600.0, 0.0 if tick < 25 else BESIDE, 0.0], [0.0, 0.0, 0.0]], np.float32), (8, 1, 1)
        )
        # The attacker does not shoot: a shot or a hit is news, which gives the bot the place behind the corner.
        guns = batch.hook_state[engagement]
        guns["gun_clip"] = jnp.asarray(guns["gun_clip"]).at[:, 0].set(0)
        batch.step()
        if tick >= 27:
            fired = np.asarray(batch.hook_state[engagement]["gun_shots"])[:, 1]
            shots += int(fired.sum())
            off += np.abs(np.asarray(batch.state["view"])[fired > 0, 1, 0]).tolist()
    assert (shots > 8) == fires
    # It points at the open place, 34 degrees from where the attacker is now.
    assert max(off, default=0.0) < 6.0
