"""Consolidated micro-tests: maps slow."""

from __future__ import annotations

import ast
import json
import pickle
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mapgen
from mapgen.sim import (
    areagrid,
    breakage,
    foliage,
    kit_catalogue,
    kit_items,
    kit_table,
    level0exam,
    level1exam,
    level1loop,
    level1memory,
    level1recall,
    level1trainer,
    level2env,
)
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.breakage import Fact
from mapgen.sim.curriculum import LEVEL0_MOVE_AND_SHOOT, ExamRule, StageDeclaration, StageMetric
from mapgen.sim.curriculum_trainer import CurriculumTrainer
from mapgen.sim.examcache import ScriptedReference
from mapgen.sim.features import CurriculumStage
from mapgen.sim.guns import stock_spreads
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, JaxPolicies, JaxTeam, next_power_of_two
from mapgen.sim.jaxplay import ATTACK as _jaxplay_ATTACK
from mapgen.sim.jaxplay import DEFEND as _jaxplay_DEFEND
from mapgen.sim.jaxplay import DefenderTally, KillLog, play, prepare
from mapgen.sim.jaxprotection import JaxSpawnProtection
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.kit_draw import DrawnGun
from mapgen.sim.kits import kit_guns
from mapgen.sim.level0draw import GROUPS
from mapgen.sim.level0env import Level0Config
from mapgen.sim.level0tables import map_world
from mapgen.sim.level1env import _call_draws, _slow_errors
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env, Orders, no_orders, sample_episode
from mapgen.sim.level2stage import LEVEL2
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.netlatency import latency
from mapgen.sim.ordercontract import GOAL_HOLD
from mapgen.sim.policy import DECISION_STEP, EVENT_HISTORY, EVENT_KINDS, Event, TeamObservations, TeamOrders
from mapgen.sim.rehearsal import Rehearsing
from mapgen.sim.screen import load_sim_map
from mapgen.sim.settings import HABITS, PositionNoise
from mapgen.sim.skillknobs import TeamSkills
from mapgen.sim.somerows import PART, for_some
from tests.sim import parity_world as world
from tests.sim.jax_support import ATTACK as _jax_event_history_ATTACK
from tests.sim.jax_support import DEFEND as _jax_event_history_DEFEND
from tests.sim.jax_support import corridor_map
from tests.sim.run_configs import STAGES1, level0_stages, level1_stage, level2_stage
from tests.sim.support import on_motor, with_rays_like_nav
from tests.sim.test_foliage import _plant
from tests.sim.trace_only import trace_only

# --- test_area_grid ---


def _areas(seed: int, slope: float) -> tuple[np.ndarray, np.ndarray]:
    """Areas on a 25-unit grid over three storeys, with gaps, overlaps and, with `slope`, uneven corners."""
    rng = np.random.default_rng(seed)
    count = 160
    low = rng.integers(-24, 24, size=(count, 2)) * 25.0
    rects = np.concatenate([low, low + rng.integers(1, 9, size=(count, 2)) * 25.0], axis=1)
    floor = rng.choice([-140.0, 0.0, 12.0, 136.0], size=(count, 1))
    return (rects, floor + rng.uniform(-slope, slope, size=(count, 4)))


def _points(rects: np.ndarray, heights: np.ndarray, seed: int) -> np.ndarray:
    """Points on the areas and their corners, near them, high over them and far outside the map."""
    rng = np.random.default_rng(seed)
    pick = rng.integers(len(rects), size=400)
    corner = np.concatenate([rects[pick, :2], heights[pick, :1]], axis=1)
    middle = np.concatenate([(rects[pick, :2] + rects[pick, 2:]) / 2, heights[pick, :1]], axis=1)
    near = middle + rng.normal(size=(400, 3)) * [90, 90, 50]
    wide = rng.uniform([-1500, -1500, -700], [1500, 1500, 900], size=(400, 3))
    return np.concatenate([corner, middle, near, wide]).astype(np.float32)


@pytest.mark.parametrize("slope", [0.0, 20.0])
def test_the_grid_finds_the_area_a_test_of_every_area_finds(slope: float) -> None:
    rects, heights = _areas(5, slope)
    grid = jax.tree.map(jnp.asarray, areagrid.area_grid(rects, heights))
    assert grid is not None
    points = jnp.asarray(_points(rects, heights, 6))
    r, h = (jnp.asarray(rects, jnp.float32), jnp.asarray(heights, jnp.float32))
    every = np.asarray(jax.jit(areagrid.area_at)(None, r, h, len(rects), points))
    found = np.asarray(jax.jit(areagrid.area_at)(grid, r, h, len(rects), points))
    a, b = (np.asarray(areagrid.height_at(r[k], h[k], points[:, :2])) for k in (every, found))
    tied = (np.abs(a - b) < 0.001) & (slope > 0)
    assert ((every == found) | tied).all()
    assert (every == found).mean() > 0.95


def test_a_padded_grid_gives_the_same_areas() -> None:
    rects, heights = _areas(7, 0.0)
    points = jnp.asarray(_points(rects, heights, 8))
    plain = jax.tree.map(jnp.asarray, areagrid.area_grid(rects, heights))
    padded = jax.tree.map(jnp.asarray, areagrid.area_grid(rects, heights, next_power_of_two))
    assert plain is not None
    assert padded is not None
    assert padded.near.count.shape[0] == next_power_of_two(plain.near.count.shape[0] - 1) + 1
    r, h = (jnp.asarray(rects, jnp.float32), jnp.asarray(heights, jnp.float32))
    at = jax.jit(areagrid.area_at)
    assert (np.asarray(at(plain, r, h, len(r), points)) == np.asarray(at(padded, r, h, len(r), points))).all()


def test_a_small_map_has_no_grid() -> None:
    rects, heights = _areas(9, 0.0)
    assert areagrid.area_grid(rects[: areagrid.DIRECT_AREAS], heights[: areagrid.DIRECT_AREAS]) is None


# --- test_config_exam_traces ---


def test_a_level0_exam_traces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(level0exam, "EXAM_HEIGHT_SPAN", 0.0)
    env = level0_stages(tmp_path, monkeypatch)[LEVEL0_MOVE_AND_SHOOT.name]
    with trace_only():
        env.exam(env.start(None))


def test_the_exam_of_the_last_level1_stage_traces_five_programs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The games of the cells, those of the kit cells, the two seatings against one holder, and the ledge. The Elo
    games and the cells do not need one for each pair of policies, nor for each seating. A program takes minutes to
    compile."""
    made: list[Any] = []
    program = level1loop._Loop.program

    def noted(self: Any, *args: Any) -> Any:
        made.append(args)
        return program(self, *args)

    monkeypatch.setattr(level1loop._Loop, "program", noted)
    sim, small, one, tables_for = level1_stage(list(STAGES1)[-1], monkeypatch)
    with trace_only():
        net = level1trainer.default_net(small)
        params = level1trainer.initial_params([sim], small, net, one.seed, None, tables_for)
        policy = level1trainer.policy_factory(params, net)
        level1exam.run(
            policy,
            warm_start=policy,
            regions=[sim],
            inference_p99_ms=0.0,
            config=small,
            episodes=1,
            elo_games=1,
            tables_for=tables_for,
        )
    assert len(made) == 5


def test_the_exam_of_the_last_level2_stage_traces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = level2_stage(LEVEL2[-1].name, tmp_path, monkeypatch)
    with trace_only():
        env.exam(env.start(None))


# --- test_draw_shares ---

EVERY = 2

THRESHOLD = 0.8

DRAWN = Level0Config(batch=8, guns="full", target_health=True, episode_loadout=True, weapon_draw=True)


@dataclass
class DrawnStage(Rehearsing):
    """A stage that plays a drawn weapon: its exam of one class scores `lagging` (the others score 0.9), and each
    training step notes the draw shares it trained on."""

    lagging: str = "shotgun"
    seen: list[tuple[float, ...] | None] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.trainer = SimpleNamespace(env=DRAWN, config=SimpleNamespace(urgency=False), _scripted=ScriptedReference())
        self.train_config = DRAWN

    def start(self, checkpoint: bytes | None) -> Any:
        return {"steps": 0 if checkpoint is None else json.loads(checkpoint)["steps"]}

    def step(self, state: Any, step: int) -> Any:
        self.seen.append(self.draw_shares)
        return {"steps": state["steps"] + 1}

    def save(self, state: Any) -> bytes:
        return json.dumps(state, sort_keys=True).encode()

    def exam(self, _state: Any) -> dict[str, Any]:
        score = 0.5 if self.trainer.env.exam_class == self.lagging else 0.9
        split = {"policy": {"score": score}, "scripted": {"score": THRESHOLD}, "spread": {"score": 0.0625}}
        return {"training": split, "holdout": split}


def _stage(cap: int = 3 * EVERY) -> StageDeclaration:
    return StageDeclaration(
        CurriculumStage("one"),
        0,
        (StageMetric("score", "Score", "higher"),),
        (ExamRule("score", "value", THRESHOLD),),
        ("position",),
        step_cap=cap,
    )


def _exams(run: Path) -> list[dict[str, Any]]:
    return list(json.loads((run / "exams.json").read_text())["exams"])


def test_the_lagging_class_gets_a_larger_share_after_each_exam_and_the_exam_records_it(tmp_path: Path) -> None:
    env = DrawnStage()
    CurriculumTrainer(tmp_path, {"one": env}, stages=(_stage(),), checkpoint_every=EVERY, adapt_draw_shares=True).run()
    exams = _exams(tmp_path)
    assert exams
    for exam in exams:
        assert exam["draw_shares"]["shotgun"] == pytest.approx(1 / 3, abs=1e-06)
        assert [exam["draw_shares"][g] for g in GROUPS if g != "shotgun"] == pytest.approx([1 / 6] * 4, abs=1e-06)
    assert env.seen[:EVERY] == [None] * EVERY
    moved = env.seen[EVERY]
    assert moved is not None
    assert moved[GROUPS.index("shotgun")] == pytest.approx(1 / 3)
    assert all(s == moved for s in env.seen[EVERY:])
    assert env.draw_shares is None


def test_without_the_switch_the_draw_keeps_its_shares(tmp_path: Path) -> None:
    env = DrawnStage()
    CurriculumTrainer(tmp_path, {"one": env}, stages=(_stage(),), checkpoint_every=EVERY).run()
    assert all("draw_shares" not in exam for exam in _exams(tmp_path))
    assert set(env.seen) == {None}


def test_a_resumed_stage_trains_on_at_the_shares_of_its_last_exam(tmp_path: Path) -> None:
    first = DrawnStage(lagging="lmg")
    stopped = CurriculumTrainer(
        tmp_path,
        {"one": first},
        stages=(_stage(),),
        checkpoint_every=EVERY,
        adapt_draw_shares=True,
        stop_after_checkpoints=1,
    ).run()
    assert stopped.stopped is not None
    again = DrawnStage(lagging="lmg")
    CurriculumTrainer(
        tmp_path, {"one": again}, stages=(_stage(),), checkpoint_every=EVERY, adapt_draw_shares=True
    ).run()
    resumed = again.seen[0]
    assert resumed is not None
    assert resumed[GROUPS.index("lmg")] == pytest.approx(1 / 3, abs=1e-06)


# --- test_equal_teams ---

SIDE = 4

ROUNDS = 384

_equal_teams_ATTACK, _equal_teams_DEFEND = (2, 3)


def _duel() -> SimMap:
    """The two spawns, 512 units apart in sight of each other, and an objective far from both that nobody sees."""
    spots = {1: (0.0, -256.0), 2: (0.0, 256.0), 3: (3000.0, 0.0)}
    areas = tuple(
        (
            SimArea(
                i,
                (x, y, 0.0),
                0,
                ((x - 60, y - 60, 0), (x + 60, y - 60, 0), (x + 60, y + 60, 0), (x - 60, y + 60, 0)),
                None,
            )
            for i, (x, y) in spots.items()
        )
    )
    ways = ((1, 2, 512.0), (1, 3, 3011.0), (2, 3, 3011.0))
    edges = tuple((SimEdge(a, b, d, d / 220.0, "walk") for s, t, d in ways for a, b in ((s, t), (t, s))))
    stage = SimStage(
        0,
        SimObjective("capture_zone", (*spots[3], 0.0), (3,)),
        SimZone("a", _equal_teams_ATTACK, ((*spots[1], 0.0),), (1,)),
        SimZone("d", _equal_teams_DEFEND, ((*spots[2], 0.0),), (2,)),
    )
    sees = visibility_matrix(list(spots), {1: [2], 2: [1], 3: []})
    return with_rays_like_nav(SimMap("duel", _equal_teams_ATTACK, areas, edges, sees, (stage,)))


def _hold(area: int) -> Orders:
    base = no_orders(SIDE)
    one = base._replace(area=jnp.full(SIDE, area, jnp.int32), goal_kind=jnp.full(SIDE, GOAL_HOLD, jnp.int32))
    held: Orders = jax.tree.map(lambda x: jnp.broadcast_to(x, (ROUNDS, *x.shape)), one)
    return held


def _fight(monkeypatch: pytest.MonkeyPatch, defenders_health: float = 100.0) -> Level2Env:
    """Two teams of level 2 with the same guns and the same skill, each ordered to hold its spawn."""
    for name in ("attacker_weapons", "defender_weapons"):
        monkeypatch.setattr(level2env, name, lambda count: ["weapon_akm"] * count)
    monkeypatch.setattr(
        level2env, "JaxSpawnProtection", lambda s: JaxSpawnProtection(replace(s, spawn_protect_time=0.0))
    )
    config = Level2Config(
        stage=LEVEL2_STAGES[1], attackers=SIDE, defenders=SIDE, rounds=ROUNDS, opponent_commanded=True, time_limit=60.0
    )
    episode = replace(sample_episode(config, 3), composition="mixed", skill=(0.5,) * (2 * SIDE))
    env = Level2Env(_duel(), config, 3, episode=episode)
    health: Any = np.array(env.batch.state["health"])
    health[:, SIDE:] = defenders_health
    env.batch.state["health"] = health
    guns = env.batch.hook_state[next((i for i, h in enumerate(env.batch.hooks) if isinstance(h, JaxEngagement)))]
    guns["gun_wait"] = np.zeros_like(np.asarray(guns["gun_wait"]))
    guns["gun_racked"] = np.ones_like(np.asarray(guns["gun_racked"]))
    positions: Any = np.array(env.batch.positions)
    across = np.array([-45.0, -15.0, 15.0, 45.0], np.float32)
    positions[:, :SIDE, :2] = np.stack([across, np.full(SIDE, -256.0)], axis=1)
    positions[:, SIDE:, :2] = np.stack([-across, np.full(SIDE, 256.0)], axis=1)
    env.batch.state["positions"] = positions
    env.set_orders(_hold(1), side="attack")
    env.set_orders(_hold(2), side="defend")
    return env


@pytest.mark.parametrize("defenders_health", [100.0, 300.0])
def test_neither_side_of_level_2_wins_a_fight_of_equal_teams(
    monkeypatch: pytest.MonkeyPatch, defenders_health: float
) -> None:
    env = _fight(monkeypatch, defenders_health)
    for _ in range(120):
        env.batch.step()
    dead = (~np.asarray(env.batch.alive)).reshape(ROUNDS, 2, SIDE).sum(axis=2)
    assert dead.mean() > 1.0
    lead = (dead[:, 0] - dead[:, 1]).astype(float)
    fair = abs(lead.mean()) < 3.0 * lead.std() / np.sqrt(ROUNDS)
    assert bool(fair) == (defenders_health == 100.0)


def test_the_body_of_a_standing_bot_stays_where_it_looks_when_its_target_dies(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _fight(monkeypatch)
    for _ in range(30):
        start = np.array(env.batch.positions)
        env.batch.step()
        stood = np.asarray(env.batch.alive) & (np.asarray(env.batch.positions) == start).all(axis=-1)
        body, view = (np.asarray(env.batch.state["body_yaw"]), np.asarray(env.batch.state["view"])[..., 0])
        np.testing.assert_allclose(body[stood], view[stood], atol=0.001)
    assert (~np.asarray(env.batch.alive)).any()
    assert stood.any()


def test_the_scripted_attackers_and_defenders_open_fire_in_the_same_tick() -> None:
    sim = _duel()
    batch = JaxBatch(
        sim,
        [
            *(AgentSpec(_equal_teams_ATTACK, ((1,),)) for _ in range(2)),
            *(AgentSpec(_equal_teams_DEFEND, ((2,),)) for _ in range(2)),
        ],
        seed=3,
        rounds=2,
        time_limit=20.0,
        hooks=(
            on_motor(
                scripted_policies(sim, attackers=_equal_teams_ATTACK, defenders=_equal_teams_DEFEND),
                (_equal_teams_ATTACK, _equal_teams_DEFEND),
            ),
            JaxEngagement(["rifle"] * 4, guns=kit_guns(["weapon_akm"] * 4)),
        ),
        ends_on_arrival=False,
    )
    guns = batch.hook_state[1]
    guns["gun_wait"] = np.zeros_like(np.asarray(guns["gun_wait"]))
    guns["gun_racked"] = np.ones_like(np.asarray(guns["gun_racked"]))
    first = np.full(4, -1)
    for tick in range(20):
        batch.step()
        fired = np.asarray(batch.hook_state[1]["gun_shots"])[0] > 0
        first = np.where((first < 0) & fired, tick, first)
    assert (first >= 0).all()
    assert len(set(first.tolist())) == 1


# --- test_round_streams ---

BOTS = 4

NOW = 7


def _remembered(rounds: int, team: int, noise: PositionNoise, now: int = NOW) -> dict[str, Any]:
    """What `team`'s two players know of the two enemies, all seen at the tick `now`."""
    shape, teams = ((rounds, BOTS, BOTS), np.asarray([0, 0, 1, 1]))
    players, enemies = (np.flatnonzero(teams == team), np.flatnonzero(teams != team))
    skills, habits = (TeamSkills(), np.ones((BOTS, len(HABITS)), np.float32))
    memory = level1memory.setup(rounds, BOTS, skills=skills, seed=3, step=1, habits=habits)
    memory |= level1memory.events_setup(rounds, team, len(players), len(enemies))
    return level1recall.recall(
        level1recall.Rules(noise, None, None, 0, skills.mark_noise, grenades=False),
        team,
        level1recall.Tables(None, None, None, None, None),
        level1recall.Seats(players, enemies, teams != team, habits),
        level1recall.Moment(now, -1, -1),
        memory=memory,
        core={"alive": np.ones((rounds, BOTS), bool), "positions": np.zeros((rounds, BOTS, 3), np.float32)},
        sight={"last_tick": np.full(shape, now), "last_position": np.zeros((*shape, 3), np.float32)},
        errors=_slow_errors(3, now, team, (rounds, len(players), len(enemies), 3)).astype(np.float32),
        worn=None,
    )


def test_a_round_draws_the_same_errors_and_callouts_in_a_batch_of_any_size() -> None:
    few, many = (np.asarray(_remembered(rounds, 0, PositionNoise())["enemy_position"]) for rounds in (3, 60))
    assert np.array_equal(few, many[:3])
    assert np.array_equal(_call_draws(3, NOW, (3, 4, 5)), _call_draws(3, NOW, (6, 4, 5))[:, :3])


def test_ten_looks_at_a_still_enemy_place_it_not_much_better_than_one() -> None:
    readings = np.stack([np.asarray(_remembered(400, 0, PositionNoise(), t)["enemy_position"]) for t in range(40, 50)])
    one, ten = (readings[0].std(), readings.mean(axis=0).std())
    assert one == pytest.approx(PositionNoise().near, rel=0.1)
    assert ten > 0.75 * one
    later = np.asarray(_remembered(400, 0, PositionNoise(), 90)["enemy_position"])
    assert abs(np.corrcoef(readings[0].ravel(), later.ravel())[0, 1]) < 0.1


def test_the_same_slot_of_the_two_teams_has_errors_of_its_own() -> None:
    ours, theirs = (np.asarray(_remembered(400, team, PositionNoise())["enemy_position"]).ravel() for team in (0, 1))
    assert abs(np.corrcoef(ours, theirs)[0, 1]) < 0.1


# --- test_row_slots ---


def test_only_an_upgrade_of_a_row_slot_changes_the_played_gun() -> None:
    shop = kit_items.live()
    guns, pool = (kit_catalogue.Guns(shop), shop.pool)
    wrong: list[tuple[str, tuple[str, ...], str]] = []
    checked = 0
    for g, name in enumerate(guns.names):
        usable = sorted({u for c in guns.candidates[g] for u in c})
        outside = [u for u in usable if guns.slot[u] not in kit_catalogue.ROW_SLOTS]
        for base in [(), *((u,) for u in usable if guns.slot[u] == "magazine")]:
            without = repr(kit_table._played(pool, DrawnGun(name, tuple(shop.upgrades[u] for u in base)), 0))
            for u in outside:
                if any(guns.clash[u, v] for v in base):
                    continue
                fitted = tuple(shop.upgrades[v] for v in sorted((*base, u)))
                checked += 1
                if repr(kit_table._played(pool, DrawnGun(name, fitted), 0)) != without:
                    wrong.append((name, fitted, guns.slot[u]))
        for u in (u for u in usable if guns.slot[u] in kit_catalogue.ROW_SLOTS):
            for base in [(), *((m,) for m in usable if guns.slot[m] == "magazine" and (not guns.clash[u, m]))]:
                chosen = tuple(sorted({*base, u}))
                full = tuple(shop.upgrades[v] for v in chosen)
                checked += 1
                if repr(kit_table._played(pool, DrawnGun(name, full), 0)) != repr(
                    kit_table._played(pool, DrawnGun(name, guns.row_part(g, chosen)), 0)
                ):
                    wrong.append((name, full, "row"))
    assert checked
    assert not wrong, f"{len(wrong)} of {checked}, the first: {wrong[:5]}"


# --- test_somerows ---

SIZE = 4 * PART + 3


def _far(point: Any, scale: Any, table: Any) -> jax.Array:
    return jnp.sum(table * point) * scale


@pytest.mark.parametrize("count", [0, 1, SIZE // PART, SIZE // PART + 1, SIZE])
def test_the_chosen_rows_get_the_function_and_the_others_the_other_value(count: int) -> None:
    chosen = for_some(_far, -1.0)
    rng = np.random.default_rng(count)
    needed = np.zeros(SIZE, bool)
    needed[rng.choice(SIZE, count, replace=False)] = True
    points, table = (rng.normal(size=(SIZE, 3)).astype(np.float32), jnp.asarray([1.0, 2.0, 3.0]))

    def one(want: Any, point: Any) -> Any:
        return chosen(want, (point, jnp.float32(2.0)), table)

    found = np.asarray(jax.jit(jax.vmap(one))(jnp.asarray(needed), jnp.asarray(points)))
    np.testing.assert_allclose(found, np.where(needed, points @ np.asarray(table) * 2.0, -1.0), rtol=1e-05)


def test_only_the_needed_rows_run() -> None:
    """The compiled program holds the function for an eighth of the batch alone, in a loop."""

    def one(want: Any, point: Any) -> Any:
        return for_some(_far, 0.0)(want, (point, jnp.float32(1.0)), jnp.ones(3))

    text = str(jax.make_jaxpr(jax.vmap(one))(jnp.zeros(SIZE, bool), jnp.zeros((SIZE, 3))))
    assert "while" in text
    assert f"f32[{SIZE // PART},3]" in text
    assert text.count("mul") == 2


def test_a_shared_argument_that_the_batch_maps_is_refused() -> None:
    with pytest.raises(ValueError, match="same for the whole batch"):
        jax.vmap(lambda t: for_some(_far, 0.0)(True, (jnp.ones(3), jnp.float32(1.0)), t))(jnp.ones((2, 3)))


# --- test_worker_tables ---

ROOT = Path(mapgen.__file__).parent

SHARED: Final = "handed over: `sprinklers.shared` wraps the start of the pool"

IN_MAP: Final = "read only to build the `SimMap`, which holds the result and is sent"

REBUILT: Final = "a cache: whoever misses an entry makes it again from what was sent, or reads the file"

WORKER: Final = "filled by the start of the process itself"

NO_MAP: Final = "holds nothing of a map"

TABLES: Final[dict[str, str]] = {
    "analyze/cache.py _imports_seen": NO_MAP,
    "geometry/collision.py _SKY_CACHE": REBUILT,
    "sim/aimexam.py _RESETS": NO_MAP,
    "sim/breakage.py _FACTS": IN_MAP,
    "sim/climbs.py _STOCK_BOT_POLICIES": NO_MAP,
    "sim/countedareas.py _COUNTED": REBUILT,
    "sim/examcache.py _memo": REBUILT,
    "sim/foliage.py _KNOWN": IN_MAP,
    "sim/grenadeenv.py _MEMO": REBUILT,
    "sim/jaxbatch.py _joined_tables": REBUILT,
    "sim/jaxbatch.py _loops": REBUILT,
    "sim/jaxbatch.py _map_tables": REBUILT,
    "sim/jaxbatch.py _map_tables_owner": REBUILT,
    "sim/jaxbatch.py _stacked_inputs": REBUILT,
    "sim/jaxbatch.py _steps": REBUILT,
    "sim/jaxbullets.py _SHARED": REBUILT,
    "sim/jaxcache.py _compiled": NO_MAP,
    "sim/jaxplay.py _ray_maps": REBUILT,
    "sim/jaxstock.py _tables_kept": REBUILT,
    "sim/kit_device.py _shared": REBUILT,
    "sim/ledger.py WRITTEN_NOT_PLAYED": NO_MAP,
    "sim/level0env.py _RESETS": NO_MAP,
    "sim/level0tables.py _COVERED_SIGHT": REBUILT,
    "sim/level0tables.py _FIELDS": REBUILT,
    "sim/level0tables.py _PASSABLE": REBUILT,
    "sim/level0tables.py _TABLES": REBUILT,
    "sim/level0tables.py _TRIANGLES": REBUILT,
    "sim/level1areas.py _MAPS": REBUILT,
    "sim/level1exam.py _WORKER": WORKER,
    "sim/level1team.py _worker": WORKER,
    "sim/level2commanders.py _ROW_SHAPES": REBUILT,
    "sim/level2env.py _MAP_TABLES": REBUILT,
    "sim/level2exam.py _WORKER": WORKER,
    "sim/level2stage.py _WORKER": WORKER,
    "sim/mapshare.py _BY_MAP": REBUILT,
    "sim/mapshare.py _groups": REBUILT,
    "sim/mapshare.py _kept": REBUILT,
    "sim/parallel.py _installed": WORKER,
    "sim/positionalexam.py _RESETS": NO_MAP,
    "sim/regions.py _MEMO": REBUILT,
    "sim/regions.py _SOURCES": REBUILT,
    "sim/rehearsal.py _JOINED": REBUILT,
    "sim/setuptiming.py _PARTS": NO_MAP,
    "sim/setuptiming.py _SINKS": NO_MAP,
    "sim/setuptiming.py listeners": NO_MAP,
    "sim/sightfield.py _PLATES": REBUILT,
    "sim/skillexam.py _RESETS": NO_MAP,
    "sim/spawnplaces.py _UNDER": REBUILT,
    "sim/sprinklers.py _LEARNED": SHARED,
    "sim/weapon_stats.py _CHECKED": REBUILT,
    "spec/sightline.py _CACHE": NO_MAP,
}

SHARING: Final = {"sim/level1exam.py": 2}

OTHERS: Final = {"sim/hullroutes.py", "sim/level2stage.py", "sim/regions.py", "sim/render.py", "sim/tracereport.py"}

_CONTAINERS: Final = frozenset(
    {
        "Counter",
        "OrderedDict",
        "WeakKeyDictionary",
        "WeakValueDictionary",
        "defaultdict",
        "deque",
        "dict",
        "list",
        "set",
    }
)


def _starts_empty(value: ast.expr, filled: bool) -> bool:
    if isinstance(value, ast.Dict):
        return not value.keys
    if isinstance(value, ast.List):
        return not value.elts
    if isinstance(value, ast.Call):
        return ast.unparse(value.func).split(".")[-1] in _CONTAINERS and (not (value.args or value.keywords))
    return filled and isinstance(value, ast.Constant) and (value.value is None)


def _tables() -> set[str]:
    """`FILE NAME` of every name of a module that starts as an empty container, or as None and is set by a function."""
    found = set()
    for path in ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        filled = {name for node in ast.walk(tree) if isinstance(node, ast.Global) for name in node.names}
        for node in tree.body:
            targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
            value = getattr(node, "value", None)
            for target in targets:
                if isinstance(target, ast.Name) and value is not None and _starts_empty(value, target.id in filled):
                    found.add(f"{path.relative_to(ROOT).as_posix()} {target.id}")
    return found


def test_every_table_that_a_process_fills_says_how_a_new_process_gets_it() -> None:
    found = _tables()
    new, gone = (sorted(found - TABLES.keys()), sorted(TABLES.keys() - found))
    assert not new, (
        f"a spawned process finds {new} empty. If it holds something of a map that this process has read, "
        "hand it over as `sprinklers.shared` does, or put it into the `SimMap`. Then add it to TABLES with its word."
    )
    assert not gone, f"take these out of TABLES: {gone}"


def test_every_pool_that_plays_rounds_hands_over_the_shared_tables() -> None:
    pools = {}
    for path in ROOT.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if count := text.count('get_context("spawn")'):
            pools[path.relative_to(ROOT).as_posix()] = (count, text)
    assert pools.keys() == SHARING.keys() | OTHERS, "a pool that plays rounds goes into SHARING, any other into OTHERS"
    for file, expected in SHARING.items():
        count, text = pools[file]
        assert (count, re.findall("initializer=([\\w.]+)\\(", text)) == (expected, ["sprinklers.shared"] * expected)


def test_a_map_that_is_sent_to_a_process_keeps_its_breakables_and_plants() -> None:
    source = world.window_yard(world.WINDOW)
    assert source.mesh is not None
    mesh = breakage.with_facts(source.sim, source.mesh, {world.WINDOW.entity: Fact(5.0, True)})
    balls = _plant()
    balls[:, :3] += np.asarray(source.sim.areas[0].center) - balls[:, :3].mean(axis=0)
    foliage.attach(mesh, foliage.foliage_of(balls))
    played = map_world(source.sim, mesh)
    sent = pickle.loads(pickle.dumps(played))
    fields = [m.hull_field for m in (played, sent)]
    for held in ([breakage.breakables_in(hf) for hf in fields], [foliage.veils_of(hf) for hf in fields]):
        before, after = held
        assert before is not None
        assert after is not None
        for name, column in before._asdict().items():
            np.testing.assert_array_equal(getattr(after, name), column, err_msg=name)
    veils = foliage.veils_of(fields[0])
    assert veils is not None
    assert (np.asarray(veils.balls)[:, 4] > 0).any(), "no plant near the yard: the comparison shows nothing"


# --- test_netlatency ---


def test_latency_reports_ordered_percentiles_for_the_asked_width_and_batch() -> None:
    row = latency(hidden=8, bots=5, repetitions=10)
    assert (row["hidden"], row["bots"], row["repetitions"]) == (8, 5, 10)
    assert 0 < row["p50_ms"] <= row["p99_ms"]


# --- test_jax_event_history ---

FROM_TICK = 40


class _Counterattack:
    """Raises the counterattack flag from `FROM_TICK` on, as the checkpoint rules do."""

    def setup(self, batch: JaxBatch) -> dict[str, Any]:
        return {}

    def tick(self, batch: JaxBatch, core: Any, own: Any, *, sight: Any, key: Any, tick: Any) -> tuple[Any, Any]:
        return ({**core, "counterattack": tick >= FROM_TICK}, own)


def _watch(obs: TeamObservations, state: Any, params: Any, key: Any) -> tuple[TeamOrders, Any]:
    count = obs.alive.shape[0]
    orders = TeamOrders(
        jnp.full(count, -1, jnp.int32),
        jnp.zeros(count, jnp.int32),
        jnp.full(count, -1, jnp.int32),
        jnp.zeros(count, bool),
    )
    return (orders, jnp.stack([obs.event_kind.astype(jnp.float32), obs.event_time]))


def _batch(rounds: int = 2) -> JaxBatch:
    agents = [AgentSpec(_jax_event_history_ATTACK, ((1,),)), AgentSpec(_jax_event_history_DEFEND, ((10,),))]
    teams = {
        _jax_event_history_ATTACK: JaxTeam(
            _watch, lambda players: jnp.zeros((2, players, EVENT_HISTORY)), jnp.float32(0)
        )
    }
    return JaxBatch(
        corridor_map(),
        agents,
        seed=3,
        rounds=rounds,
        time_limit=30.0,
        hooks=(_Counterattack(), JaxPolicies(corridor_map(), teams, [1])),
        ends_on_arrival=False,
    )


def _own(batch: JaxBatch) -> dict[str, np.ndarray[Any, Any]]:
    own = batch.hook_state[1]
    return {
        k.split(".")[0]: np.asarray(v)
        for k, v in own.items()
        if k.startswith("event_") and k.endswith(f".{_jax_event_history_ATTACK}")
    }


def test_the_history_holds_the_counterattack_events_newest_first_with_empty_slots_after_them() -> None:
    batch = _batch()
    for _ in range(FROM_TICK - 1):
        batch.step()
    empty = _own(batch)
    assert np.all(empty["event_kind"] == -1)
    for _ in range(40):
        batch.step()
    own = _own(batch)
    kind = own["event_kind"][0, 0]
    times = own["event_time"][0, 0]
    counter = EVENT_KINDS.index(Event("counterattack", 0.0).kind)
    assert kind[0] == counter
    assert np.all(kind == counter)
    assert np.allclose(-np.diff(times), DECISION_STEP)
    assert np.all(np.isnan(own["event_position"][0, 0]))
    assert np.all(own["event_source"][0, 0] == -1)
    assert 0 <= batch.time - times[0] < DECISION_STEP
    assert len(kind) == EVENT_HISTORY


def test_the_policy_observes_the_history_the_state_keeps() -> None:
    batch = _batch()
    for _ in range(FROM_TICK + 30):
        batch.step()
    seen = np.asarray(batch.hook_state[1][f"state.{_jax_event_history_ATTACK}.0"])
    own = _own(batch)
    assert np.all(seen[:, 0, 0, 1:] == own["event_kind"][:, 0, 1:])


def test_the_same_seed_gives_the_same_history_bytes() -> None:

    def play() -> bytes:
        batch = _batch()
        for _ in range(FROM_TICK + 30):
            batch.step()
        return b"".join((v.tobytes() for _, v in sorted(_own(batch).items())))

    assert play() == play()


# --- test_jaxplay ---

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"


def _tallies(*radii: float) -> list[tuple[list[int], list[int]]]:
    """One play with a tally per radius, so the loop compiles once."""
    sim = load_sim_map(BSP)
    tallies = [DefenderTally(sim, 2, near) for near in radii]
    played = play(
        sim,
        lambda agents: scripted_policies(sim, attackers=_jaxplay_ATTACK, defenders=_jaxplay_DEFEND),
        attackers=2,
        defenders=2,
        seed=1,
        rounds=2,
        time_limit=30.0,
        probes=tuple(tallies),
    )
    owns = [played.own(t) for t in tallies]
    return [([int(v) for v in own["alive"]], [int(v) for v in own["near"]]) for own in owns]


def test_every_living_defender_is_near_with_a_huge_radius_and_none_with_a_negative_one() -> None:
    (alive, near), (_, none_near) = _tallies(1000000000.0, -1.0)
    assert all(a > 0 for a in alive)
    assert near == alive
    assert none_near == [0, 0]


def test_played_rounds_give_each_side_the_guns_of_its_baseline_kits() -> None:
    sim = load_sim_map(BSP)
    prepared = prepare(
        sim,
        lambda agents: scripted_policies(sim, attackers=_jaxplay_ATTACK, defenders=_jaxplay_DEFEND),
        attackers=3,
        defenders=2,
        seed=1,
        rounds=1,
        time_limit=30.0,
    )
    (engage,) = [h for h in prepared.batch.hooks if isinstance(h, JaxEngagement)]
    expected = ["weapon_mp5", "weapon_mk18", "weapon_m16a4", "weapon_rpk", "weapon_akm"]
    assert engage.guns == tuple(kit_guns(expected, stock_spreads(False)))
    assert all(not gun.missing() for gun in engage.guns)


FAR = 100000.0


class _WaveInstantly:
    """A probe that runs before the kill log and, in tick 3, kills agent 0 and has a respawn wave bring it back."""

    def trace_key(self) -> str:
        return "wave-instantly"

    def setup(self, batch: Any) -> dict[str, Any]:
        return {"stood": np.zeros((batch.alive.shape[0], 2), np.float32)}

    def tick(self, batch: Any, core: Any, own: Any, *, sight: Any, key: Any, tick: Any) -> Any:
        now = tick == 3
        stood = jnp.where(now, core["positions"][0, :2], own["stood"])
        moved = core["positions"].at[0, 0].add(jnp.where(now, FAR, 0.0))
        core = {**core, "respawns": core["respawns"].at[0].add(now.astype(jnp.int32)), "positions": moved}
        return (core, {"stood": stood})


def test_the_kill_log_counts_a_death_that_a_respawn_wave_undid_in_the_same_tick() -> None:
    sim = load_sim_map(BSP)
    log, wave = (KillLog(), _WaveInstantly())
    played = play(
        sim,
        lambda agents: scripted_policies(sim, attackers=_jaxplay_ATTACK, defenders=_jaxplay_DEFEND),
        attackers=2,
        defenders=2,
        seed=1,
        rounds=2,
        time_limit=2.0,
        probes=(wave, log),
    )
    own = played.own(log)
    for r in range(2):
        count = int(own["count"][r])
        logged = list(zip(own["victim"][r][:count].tolist(), own["tick"][r][:count].tolist(), strict=True))
        assert (0, 3) in logged
        xy = own["xy"][r][logged.index((0, 3))]
        stood = played.own(wave)["stood"][r]
        assert np.abs(xy - stood).max() < 200.0
        assert xy[0] < FAR / 2
