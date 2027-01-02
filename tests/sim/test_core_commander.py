"""The level 2 in the brain gives the same input, orders and order inputs as core does for the same state."""

from __future__ import annotations

import inspect
import itertools
import json
import math
import shutil
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.build.brain import attacker_brain, recorded_answers, replay_recording
from mapgen.build.core_commander import CommanderTeam
from mapgen.build.core_players import ROWS, CorePlayers
from mapgen.build.core_policy import (
    DEFAULT_ORDER_HOLD_TICKS,
    LOWER_DIR,
    CoreModelError,
    input_vectors,
    load_core_model,
)
from mapgen.build.orders_followed import shares
from mapgen.build.puppet_protocol import PuppetStep, TeamMember, write_request
from mapgen.sim.core.adapters import (
    ACTION_LAYOUT_VERSION,
    FLAT_ACTION_DIM,
    LEGACY_ACTION_LAYOUT_VERSION,
    LEGACY_FLAT_ACTION_DIM,
    LEGACY_V2_ACTION_LAYOUT_VERSION,
    LEGACY_V2_FLAT_ACTION_DIM,
    LEGACY_V3_ACTION_LAYOUT_VERSION,
    LEGACY_V3_FLAT_ACTION_DIM,
    commander_obs_dim,
    extract_commander_obs,
)
from mapgen.sim.core.checkpoint import compute_checkpoint_digest
from mapgen.sim.core.hierarchy import (
    COMMANDER_ACTION_DIM,
    L1_ACTION_DIM,
    L1_DIRECTIVE_DIM,
    L2_ORDER_DIM,
    LEGACY_L1_ACTION_DIM,
    LEGACY_L1_DIRECTIVE_DIM,
    LEGACY_V2_L1_ACTION_DIM,
    decode_commander_action,
    empty_bot_order,
    project_l2_order_obs,
)
from mapgen.sim.core.hierarchy_l2 import make_level2_commander_env
from mapgen.sim.core.map_bridge import MapSpec, map_spec_from_simmap
from mapgen.sim.core.movement import _update_area_indices
from mapgen.sim.core.state import TEAM_SECURITY
from mapgen.sim.core.step_obs import (
    COOKING_OBS_DIM,
    ENEMY_SET_DIM,
    LEGACY_OBS_LAYOUT_VERSION,
    LEGACY_V6_OBS_LAYOUT_VERSION,
    LEGACY_V7_ENEMY_OBS_DIM,
    LEGACY_V7_OBS_LAYOUT_VERSION,
    MACRO_OBS_DIM,
    OBS_LAYOUT_VERSION,
    ORDNANCE_STOCK_OBS_DIM,
)
from mapgen.sim.core.step_reset import sim_reset
from mapgen.sim.core.train_runner import CoreLevel
from mapgen.sim.map import SimMap
from mapgen.sim.policy import Contact, ObjectiveState, Observation
from tests.sim.test_core_map_bridge import _corridor_simmap
from tests.sim.test_core_policy import L0_WIDTH, RAYS, WIDTH, save_model

SEED = 7
HOLD = 50


class Layout(NamedTuple):
    """The numbers of a model of one layout of the inputs, without the inputs of any order."""

    actions: int  # The layout of the actions that its trainer wrote.
    l0_inputs: int
    inputs: int  # of levels above 0
    directive: int
    l0_outputs: int
    l1_outputs: int


_V7_L0 = L0_WIDTH - (ENEMY_SET_DIM - LEGACY_V7_ENEMY_OBS_DIM)
_V5_L0 = _V7_L0 - COOKING_OBS_DIM
_V6_L0 = _V5_L0 + ORDNANCE_STOCK_OBS_DIM
LAYOUTS: Final = {
    LEGACY_OBS_LAYOUT_VERSION: Layout(
        LEGACY_ACTION_LAYOUT_VERSION,
        _V5_L0,
        _V5_L0 + MACRO_OBS_DIM,
        LEGACY_L1_DIRECTIVE_DIM,
        LEGACY_FLAT_ACTION_DIM,
        LEGACY_L1_ACTION_DIM,
    ),
    LEGACY_V6_OBS_LAYOUT_VERSION: Layout(
        LEGACY_V2_ACTION_LAYOUT_VERSION,
        _V6_L0,
        _V6_L0 + MACRO_OBS_DIM,
        L1_DIRECTIVE_DIM,
        LEGACY_V2_FLAT_ACTION_DIM,
        LEGACY_V2_L1_ACTION_DIM,
    ),
    LEGACY_V7_OBS_LAYOUT_VERSION: Layout(
        LEGACY_V3_ACTION_LAYOUT_VERSION,
        _V7_L0,
        WIDTH - (L0_WIDTH - _V7_L0),
        L1_DIRECTIVE_DIM,
        LEGACY_V3_FLAT_ACTION_DIM,
        L1_ACTION_DIM,
    ),
    OBS_LAYOUT_VERSION: Layout(
        ACTION_LAYOUT_VERSION, L0_WIDTH, WIDTH, L1_DIRECTIVE_DIM, FLAT_ACTION_DIM, L1_ACTION_DIM
    ),
}
PAIRS: Final = tuple(itertools.product(LAYOUTS, LAYOUTS))  # of level 1 and of level 0
NO_ORDER_INPUTS: Final = "the level-1 model has no inputs for the orders of a level 2"


def _named(layout: int) -> dict[str, int]:
    return {"obs_layout_version": layout, "action_layout_version": LAYOUTS[layout].actions}


def save_two(folder: Path, layouts: tuple[int, int], *, orders: bool, seed: int = 0) -> Path:
    """An untrained level 1 with its level 0. `layouts` are theirs. `orders`: level 1 takes orders of a level 2."""
    upper, lower = layouts
    l0 = save_model(
        folder / "l0",
        {"dt": 0.1, "stride": 1} | _named(lower),
        level="level0",
        sizes=(LAYOUTS[lower].l0_inputs + LAYOUTS[lower].directive, LAYOUTS[lower].l0_outputs),
        seed=seed,
    )
    l1_meta = {"dt": 0.1, "stride": 6, "action_space": "l1_directive", "lower_checkpoint": "/runs/l0"}
    l1 = save_model(
        folder / "l1",
        l1_meta | {"lower_checkpoint_digest": compute_checkpoint_digest(l0)} | _named(upper),
        sizes=(LAYOUTS[upper].inputs + (L2_ORDER_DIM if orders else 0), LAYOUTS[upper].l1_outputs),
        seed=seed,
    )
    shutil.copytree(l0, l1 / LOWER_DIR)
    return l1


def save_stack(
    folder: Path,
    *,
    seed: int = 0,
    layouts: tuple[int, int] = (OBS_LAYOUT_VERSION, OBS_LAYOUT_VERSION),
    orders: bool = True,
) -> Path:
    """An untrained level 2 with its level 1 and level 0, as the trainers lay them out."""
    l1 = save_two(folder, layouts, orders=orders, seed=seed)
    l0 = l1 / LOWER_DIR
    l2_meta = {
        "dt": 0.1,
        "stride": 10,
        "max_ticks": 6000,
        "commander_mode": True,
        "action_space": "commander_orders",
        "lower_checkpoint": "/runs/l1",
        "lower_checkpoint_digest": compute_checkpoint_digest(l1),
        "l0_checkpoint_digest": compute_checkpoint_digest(l0),
    }
    l2_meta |= _named(layouts[0])
    l2 = save_model(
        folder / "l2", l2_meta, level="level2", sizes=(_commander_inputs(), COMMANDER_ACTION_DIM), seed=seed
    )
    shutil.copytree(l1, l2 / LOWER_DIR)
    return l2


def _commander_inputs() -> int:
    return commander_obs_dim(_corridor_spec().config.caps)


def _corridor_spec() -> MapSpec:
    return map_spec_from_simmap(replace(_corridor_simmap(), doors=()), num_rays=RAYS)


@pytest.fixture(scope="module")
def sim() -> SimMap:
    return replace(_corridor_simmap(), doors=())


@pytest.fixture(scope="module")
def spec() -> MapSpec:
    return _corridor_spec()


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save_stack(tmp_path_factory.mktemp("stack"))


@pytest.fixture(scope="module")
def players(saved: Path, sim: SimMap) -> CorePlayers:
    return CorePlayers(load_core_model(saved), sim)


def test_three_models_load_and_the_recording_can_name_them(saved: Path) -> None:
    model = load_core_model(saved)
    assert model.commander is not None
    assert model.lower is not None
    assert (model.level, model.stride, model.commander.stride, model.commander.hold) == ("level1", 6, 10, HOLD)
    assert model.commander.digests == {
        "level2": compute_checkpoint_digest(saved),
        "level1": compute_checkpoint_digest(saved / LOWER_DIR),
        "level0": compute_checkpoint_digest(saved / LOWER_DIR / LOWER_DIR),
    }


@pytest.mark.parametrize(
    ("swapped", "message"),
    [(LOWER_DIR, "trained on"), (f"{LOWER_DIR}/{LOWER_DIR}", "trained on"), (None, "needs the level-1 model")],
)
def test_a_wrong_pair_is_refused(saved: Path, tmp_path: Path, swapped: str | None, message: str) -> None:
    folder = shutil.copytree(saved, tmp_path / "l2")
    if swapped is None:
        shutil.rmtree(folder / LOWER_DIR)
    else:
        other = save_stack(tmp_path / "other", seed=1) / swapped
        for name in ("meta.json", "weights.npz"):
            shutil.copy(other / name, folder / swapped / name)
    with pytest.raises(CoreModelError, match=message):
        load_core_model(folder)


def _plays(folder: Path, sim: SimMap, outputs: tuple[int, ...]) -> None:
    """Load the model as the brain does and ask it for one answer. `outputs` are those of level 1 or the only level,
    then those of the level 0 under it."""
    players = CorePlayers(load_core_model(folder), sim)
    seen = [Observation(0.0, player, (0.0, 0.0, 0.0), 100, (0.0, 0.0), 0) for player in (3, 4)]
    nobody, fresh = [seen[0]] * ROWS, np.ones(ROWS, np.bool_)
    orders = None
    if players.model.commander is not None:
        orders = np.zeros((ROWS, L2_ORDER_DIM), np.float32)
    actions, _ = players.decide(nobody, players.no_memory(), fresh, orders=orders)
    assert actions.shape == (ROWS, outputs[0])
    if players.model.lower is not None:
        directives = players.anchor_directives(nobody, actions)
        low, _ = players.act_lower(nobody, players.no_memory(players.model.lower), fresh, directives)
        assert low.shape == (ROWS, outputs[1])
    intents = players.team(TEAM_SECURITY).intents(seen)
    assert intents is not None
    assert len(intents) == len(seen)


@pytest.mark.parametrize("level", ["level0", "level1"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_one_level_of_each_layout_plays(tmp_path: Path, sim: SimMap, layout: int, level: CoreLevel) -> None:
    of = LAYOUTS[layout]
    sizes = (of.l0_inputs if level == "level0" else of.inputs, of.l0_outputs)
    folder = save_model(tmp_path / "one", {"dt": 0.1, "stride": 1} | _named(layout), level=level, sizes=sizes)
    _plays(folder, sim, (of.l0_outputs,))


@pytest.mark.parametrize("layouts", PAIRS)
def test_two_levels_of_each_pair_of_layouts_play(tmp_path: Path, sim: SimMap, layouts: tuple[int, int]) -> None:
    folder = save_two(tmp_path, layouts, orders=False)
    _plays(folder, sim, (LAYOUTS[layouts[0]].l1_outputs, LAYOUTS[layouts[1]].l0_outputs))


@pytest.mark.parametrize("layouts", PAIRS)
def test_three_levels_of_each_pair_of_layouts_play(tmp_path: Path, sim: SimMap, layouts: tuple[int, int]) -> None:
    folder = save_stack(tmp_path, layouts=layouts)
    outputs = (LAYOUTS[layouts[0]].l1_outputs, LAYOUTS[layouts[1]].l0_outputs)
    _plays(folder, sim, outputs)
    # Level 1 with its order inputs also plays without the level 2.
    _plays(folder / LOWER_DIR, sim, outputs)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_level_1_without_order_inputs_is_refused_under_a_level_2(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, layout: int
) -> None:
    folder = save_stack(tmp_path, layouts=(layout, layout), orders=False)
    with pytest.raises(CoreModelError, match=NO_ORDER_INPUTS):
        load_core_model(folder)
    # Nor is it taken for one with order inputs on its own, though another layout has that width with them.
    caplog.clear()
    load_core_model(folder / LOWER_DIR)
    assert "takes orders of a level 2" not in caplog.text


def _scene(spec: MapSpec, seed: int, *, size: int, dead: tuple[int, ...], stage: int, counter: bool):  # noqa: ANN202
    """A state of core, and the plugin's report of the same state. The last teammate is a human."""
    rng = np.random.default_rng(seed)
    tick = 370
    state, _ = sim_reset(jax.random.key(seed), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    agents = state.agents
    total = agents.alive.shape[1]
    half = total // 2
    pos = np.zeros((total, 3), np.float32)
    pos[:half] = rng.uniform((0, 0, 0), (200, 150, 8), (half, 3))
    pos[half:] = rng.uniform((500, 0, 0), (640, 150, 8), (total - half, 3))
    active = np.zeros(total, np.bool_)
    active[:size] = True
    active[half:] = True
    alive = active.copy()
    alive[list(dead)] = False
    alive[half + 1] = False
    health = np.where(alive, rng.integers(1, 101, total), 0).astype(np.float32)
    yaw = rng.uniform(-10, 10, total).astype(np.float32)
    controlled = np.zeros(total, np.bool_)
    controlled[: size - 1] = True
    sight = np.zeros((total, total), np.bool_)
    for i in range(size - 1):
        for j in range(half, total):
            sight[i, j] = alive[i] and alive[j] and rng.random() < 0.2
    capture = 0.375
    state = state._replace(
        tick=jnp.full_like(state.tick, tick),
        agents=agents._replace(
            pos=jnp.asarray(pos[None]),
            yaw=jnp.asarray(yaw[None], agents.yaw.dtype),
            health=jnp.asarray(health[None], agents.health.dtype),
            alive=jnp.asarray(alive[None]),
            active_mask=jnp.asarray(active[None]),
            area_idx=_update_area_indices(jnp.asarray(pos[None]), agents.area_idx, spec.tables),
        ),
        perception=state.perception._replace(sight_matrix=jnp.asarray(sight[None])),
        objectives=state.objectives._replace(
            stage=jnp.full_like(state.objectives.stage, stage),
            capture_progress=jnp.full_like(state.objectives.capture_progress, capture),
            counterattack=jnp.full_like(state.objectives.counterattack, counter),
        ),
        controlled_mask=jnp.asarray(controlled[None]),
    )
    origin = np.asarray((*spec.origin_xy, 0.0))

    def world(i: int) -> tuple[float, float, float]:
        x, y, z = (float(v) for v in pos[i] + origin)
        return x, y, z

    members = [TeamMember(100 + i, i < size - 1, bool(alive[i]), int(health[i]), world(i)) for i in range(size)]
    # The report's objective position is not the zone's centre: core takes the map's.
    objective = ObjectiveState(stage, (1.0, 2.0, 3.0), capture, False, counterattack=counter)
    observations = [
        Observation(
            tick * 0.1,
            100 + i,
            world(i),
            100,
            (float(yaw[i]), 0.0),
            int(health[i]),
            enemies=tuple(Contact(200 + j, world(j)) for j in range(half, total) if sight[i, j]),
            objective=objective,
        )
        for i in range(size - 1)
        if alive[i]
    ]
    return state, members, observations, tick * 0.1


@pytest.mark.parametrize(
    ("seed", "size", "dead", "stage", "counter"),
    [(1, 8, (2, 5), 0, False), (2, 8, (), 0, True), (3, 6, (0,), 1, False), (4, 8, (1, 3, 7), 1, True)],
)
def test_inputs_orders_and_order_inputs_are_those_of_core(  # noqa: PLR0917
    players: CorePlayers, spec: MapSpec, seed: int, size: int, dead: tuple[int, ...], stage: int, counter: bool
) -> None:
    commander = players.model.commander
    assert commander is not None
    state, members, observations, time = _scene(spec, seed, size=size, dead=dead, stage=stage, counter=counter)
    total = state.agents.alive.shape[1]
    wanted = extract_commander_obs(
        jnp.zeros((1, total, 1)),
        state,
        controlled_agent=0,
        controlled_mask=state.controlled_mask,
        team_commander=True,
        max_ticks=6000,
        attacking_team=spec.rules.attacking_team,
        tables=spec.tables,
    )
    assert wanted.shape == (1, 146)
    assert float(wanted[0, total * 8]) > 0, "no enemy is seen"
    team = CommanderTeam(commander, players.spec, TEAM_SECURITY, 0.1)
    np.testing.assert_allclose(team.input(observations, members, time), wanted[0], atol=1e-6)

    team.step(observations, members, time)
    action, _, _ = commander.policy.act_fn(wanted, jnp.zeros((1, 8)), prev_done=jnp.asarray([True]))
    orders = decode_commander_action(action, state, spec.tables, prev_orders=empty_bot_order(1, total))
    for name in ("goal_kind", "target_xy", "urgency", "utility_intent"):
        np.testing.assert_allclose(getattr(team.orders, name)[0, :total], getattr(orders, name)[0], atol=1e-4)
    projected = project_l2_order_obs(orders, state.agents, tables=spec.tables)[0]
    rows = team.order_inputs(observations, [o.player for o in observations])
    np.testing.assert_allclose(rows, projected[jnp.asarray([o.player - 100 for o in observations])], atol=1e-5)

    assert team.record is not None
    told = {row["player"]: row for row in team.record["orders"]}  # ty: ignore[not-iterable]
    # The puppets, dead ones too; the human gets no order.
    assert sorted(told) == [100 + i for i in range(size - 1)]
    for player, row in told.items():
        assign = float(np.clip(action[0, COMMANDER_ACTION_DIM - 16 + player - 100], -1, 1))
        assert row["group"] == min(math.floor(0.5 * (assign + 1) * 4), 3)


def test_the_team_decides_every_ten_ticks_and_holds_its_orders(players: CorePlayers, spec: MapSpec) -> None:
    commander = players.model.commander
    assert commander is not None
    _, members, observations, _ = _scene(spec, 1, size=8, dead=(), stage=0, counter=False)
    team = CommanderTeam(commander, players.spec, TEAM_SECURITY, 0.1)
    keep, given = 1.0, []

    def act(obs, hidden, *, prev_done):  # noqa: ANN001, ANN202
        action = np.zeros((1, COMMANDER_ACTION_DIM), np.float32)
        action[0, 0] = keep
        action[0, [2, 7, 12, 17]] = 0.01 * len(given)
        given.append(bool(prev_done[0]))
        return action, hidden, action

    team._act = act  # ty: ignore[invalid-assignment]
    new, targets = {}, {}
    for tick in range(131):
        keep = -1.0 if tick == 100 else 1.0
        team.step(observations, members, tick * 0.1)
        if team.record is not None:
            new[tick] = team.record["new"]
            targets[tick] = float(team.orders.target_xy[0, 0, 0])
    assert list(new) == list(range(0, 131, 10))
    assert given == [True] + [False] * 13
    assert [tick for tick, replaced in new.items() if replaced] == [0, 50]
    assert targets[40] == targets[0] != targets[50] == targets[120]

    # No request comes while all puppets are dead: the memory and the orders outlast the gap.
    team.step(observations, members, 40.0)
    assert given[-1] is False
    assert team.record is not None
    assert team.record["new"]

    team.restart()
    team.step(observations, members, 0.0)
    assert given[-1]
    assert team.record is not None
    assert team.record["new"]


@pytest.mark.parametrize(
    ("hold", "times", "replaced"),
    [
        # A hold that is no multiple of the stride: only a tick that is a multiple of both opens the gate.
        (25, range(0, 121, 10), [0, 50, 100]),
        # No requests while all puppets are dead: the orders that core would have taken in between are due.
        (HOLD, [0, 10, 420, 430, 500], [0, 420, 500]),
    ],
)
def test_orders_are_replaced_when_cores_gate_opens(
    players: CorePlayers, spec: MapSpec, hold: int, times: Sequence[int], replaced: list[int]
) -> None:
    commander = players.model.commander
    assert commander is not None
    _, members, observations, _ = _scene(spec, 1, size=8, dead=(), stage=0, counter=False)
    team = CommanderTeam(replace(commander, hold=hold), players.spec, TEAM_SECURITY, 0.1)

    def act(obs, hidden, *, prev_done):  # noqa: ANN001, ANN202
        action = np.zeros((1, COMMANDER_ACTION_DIM), np.float32)
        action[0, 0] = 1.0
        return action, hidden, action

    team._act = act  # ty: ignore[invalid-assignment]
    new = []
    for tick in times:
        team.step(observations, members, tick * 0.1)
        assert team.record is not None
        if team.record["new"]:
            new.append(tick)
    assert new == replaced


def test_the_default_hold_is_that_of_cores_training() -> None:
    assert inspect.signature(make_level2_commander_env).parameters["min_order_hold_ticks"].default == (
        DEFAULT_ORDER_HOLD_TICKS
    )


def _timed(observations: Sequence[Observation], stage: int, counter: bool, left: float) -> tuple[Observation, ...]:
    """The observations with an objective whose clock has `left` seconds."""
    objective = ObjectiveState(
        stage,
        (0.0, 0.0, 0.0),
        0.0,
        contested=False,
        counterattack=counter,
        round_left=0.0 if counter else left,
        counterattack_left=left if counter else 0.0,
    )
    return tuple(replace(o, objective=objective) for o in observations)


def test_the_clock_of_level_2_is_the_share_of_the_running_clock(players: CorePlayers, spec: MapSpec) -> None:
    commander = players.model.commander
    assert commander is not None
    _, members, observations, _ = _scene(spec, 1, size=8, dead=(), stage=0, counter=False)
    team = CommanderTeam(commander, players.spec, TEAM_SECURITY, 0.1)
    # The clock is the one input that differs from the same report at a full clock.
    seen = {}

    def share(time: float, stage: int, counter: bool, left: float) -> float:
        now = np.asarray(team.input(_timed(observations, stage, counter, left), members, time)).reshape(-1)
        full = CommanderTeam(commander, players.spec, TEAM_SECURITY, 0.1)
        other = np.asarray(full.input(_timed(observations, stage, counter, 1.0), members, 0.0)).reshape(-1)
        changed = np.flatnonzero(np.abs(now - other) > 1e-4)
        assert len(changed) <= 1
        seen.update(dict.fromkeys(changed.tolist()))
        at = next(iter(seen), None)
        return 1.0 if at is None or not len(changed) else float(now[at])

    steps = [
        # time, stage, counterattack, seconds left, share
        (0.0, 0, False, 0.0, 1.0),  # before the clock runs
        (1.0, 0, False, 900.0, 1.0),
        (451.0, 0, False, 450.0, 0.5),
        (721.0, 0, False, 180.0, 0.2),
        (722.0, 0, True, 65.0, 1.0),  # the capture starts a counterattack
        (761.0, 0, True, 26.0, 0.4),
        (788.0, 1, False, 600.0, 1.0),  # the next stage, past the 6000 ticks of the training
        (1088.0, 1, False, 300.0, 0.5),
        (1089.0, 1, False, 500.0, 1.0),  # the clock rose
        (1339.0, 1, False, 250.0, 0.5),
        (1589.0, 1, False, 0.0, 0.0),  # it ran out
    ]
    for time, stage, counter, left, expected in steps:
        assert share(time, stage, counter, left) == pytest.approx(expected, abs=1e-5), (time, stage, counter, left)
    assert len(seen) == 1
    team.restart()
    assert share(0.0, 0, False, 120.0) == pytest.approx(1.0)


def test_the_clock_inputs_of_levels_1_and_0_are_the_seconds_left(players: CorePlayers, spec: MapSpec) -> None:
    """A level 2 and its share of the clock change nothing below it: levels 1 and 0 read the seconds that are left, over
    a fixed length, whatever the time of the round and the length of the training."""
    model = players.model
    assert model.lower is not None
    _, _, observations, _ = _scene(spec, 1, size=8, dead=(), stage=0, counter=False)

    def at(time: float, max_ticks: int, left: float, m=model):  # noqa: ANN001, ANN202
        rows = tuple(replace(o, time=time) for o in _timed(observations, 0, False, left))
        return np.asarray(input_vectors(rows, TEAM_SECURITY, players.spec, replace(m, max_ticks=max_ticks)))

    for level in (model, model.lower):
        base = at(1.0, 6000, 450.0, level)
        np.testing.assert_array_equal(at(2000.0, 100, 450.0, level), base)
        other = at(1.0, 6000, 225.0, level)
        columns = np.flatnonzero((other != base).any(axis=0))
        if level is model:  # Level 0's cut of the input has no objective.
            assert len(columns) == 1
        for column in columns:
            np.testing.assert_allclose(base[:, column], 450.0 / 900.0, rtol=1e-6)
            np.testing.assert_allclose(other[:, column], 225.0 / 900.0, rtol=1e-6)


@pytest.mark.parametrize("place", ["extra_meta", "config"])
def test_the_hold_is_read_from_the_file_of_level_2(saved: Path, tmp_path: Path, place: str) -> None:
    folder = shutil.copytree(saved, tmp_path / "l2")

    def write(value: object) -> None:
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        meta.setdefault(place, {})["min_order_hold_ticks"] = value
        (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    for value in (0, 30):
        write(value)
        commander = load_core_model(folder).commander
        assert commander is not None
        assert commander.hold == value
    for value in (-1, 2.5, "50", True, None):
        write(value)
        with pytest.raises(CoreModelError, match="min_order_hold_ticks"):
            load_core_model(folder)


def test_the_hold_of_extra_meta_comes_before_that_of_the_config(saved: Path, tmp_path: Path) -> None:
    folder = shutil.copytree(saved, tmp_path / "l2")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    for place, value in (("config", 20), ("extra_meta", 70)):
        meta.setdefault(place, {})["min_order_hold_ticks"] = value
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    commander = load_core_model(folder).commander
    assert commander is not None
    assert commander.hold == 70


def test_without_the_list_of_the_team_a_dead_puppet_is_remembered(players: CorePlayers, spec: MapSpec) -> None:
    commander = players.model.commander
    assert commander is not None
    _, _, observations, time = _scene(spec, 2, size=8, dead=(), stage=0, counter=False)
    team = CommanderTeam(commander, players.spec, TEAM_SECURITY, 0.1)
    before = np.asarray(team.input(observations, team.members(observations, None), time)).reshape(-1)
    after = np.asarray(team.input(observations[1:], team.members(observations[1:], None), time)).reshape(-1)
    # Position and area stay; no health, not alive, still controlled.
    np.testing.assert_array_equal(after[:4], before[:4])
    np.testing.assert_array_equal(after[4:7], (0.0, 0.0, 1.0))


def test_a_game_with_three_levels_is_recorded_and_replays(players: CorePlayers, spec: MapSpec, sim: SimMap) -> None:
    _, members, observations, _ = _scene(spec, 1, size=8, dead=(2,), stage=0, counter=False)
    brain = attacker_brain(sim, SEED, model=players)
    for tick in range(25):
        now = tick * 0.1
        step = PuppetStep(
            TEAM_SECURITY, now, tuple(replace(o, time=now) for o in observations), team_members=tuple(members)
        )
        brain.handle(write_request(step))
    recording = brain.recording()
    document = json.loads(recording)
    assert players.model.commander is not None
    assert document["models"] == dict(players.model.commander.digests)
    decisions = document["rounds"][0]["orders"]
    assert [d["time"] for d in decisions] == pytest.approx([0.0, 1.0, 2.0])
    # The dead puppet is known only from the plugin's list, and it gets an order too.
    assert {row["player"]: row["alive"] for row in decisions[0]["orders"]}[102] is False
    assert replay_recording(recording, sim, players) == recorded_answers(recording)


def test_the_share_of_followed_orders_counts_against_the_others() -> None:
    def request(time: float) -> str:
        def puppet(player: int, x: float) -> dict[str, object]:
            return {"player": player, "time": time, "health": 100, "position": [x, 0.0, 0.0]}

        # The first walks to its target, the second stands.
        return json.dumps({"observations": [puppet(1, 100.0 * time), puppet(2, 0.0)]})

    order = {"player": 1, "kind": "move", "target": [1000.0, 0.0]}
    other = {"player": 2, "kind": "leave", "target": [-1000.0, 0.0]}
    recording = {
        "rounds": [
            {
                "steps": [{"request": request(t / 10)} for t in range(51)],
                "orders": [{"time": 0.0, "orders": [order, other]}],
            }
        ]
    }
    assert shares(recording) == {
        "move": {"orders": 1, "followed": 1, "others": 1, "others_followed": 0},
        # Walking to +x leaves the target of the second.
        "leave": {"orders": 1, "followed": 0, "others": 1, "others_followed": 1},
    }
