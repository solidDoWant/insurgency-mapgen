"""The level 2 in the brain gives the same input, orders and order inputs as core does for the same state."""

from __future__ import annotations

import inspect
import json
import math
import shutil
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.build.brain import attacker_brain, recorded_answers, replay_recording
from mapgen.build.core_commander import CommanderTeam
from mapgen.build.core_players import CorePlayers
from mapgen.build.core_policy import DEFAULT_ORDER_HOLD_TICKS, LOWER_DIR, CoreModelError, load_core_model
from mapgen.build.orders_followed import shares
from mapgen.build.puppet_protocol import PuppetStep, TeamMember, write_request
from mapgen.sim.core.adapters import commander_obs_dim, extract_commander_obs
from mapgen.sim.core.checkpoint import compute_checkpoint_digest
from mapgen.sim.core.hierarchy import (
    COMMANDER_ACTION_DIM,
    L1_ACTION_DIM,
    L2_ORDER_DIM,
    decode_commander_action,
    empty_bot_order,
    project_l2_order_obs,
)
from mapgen.sim.core.hierarchy_l2 import make_level2_commander_env
from mapgen.sim.core.map_bridge import MapSpec, map_spec_from_simmap
from mapgen.sim.core.movement import _update_area_indices
from mapgen.sim.core.state import TEAM_SECURITY
from mapgen.sim.core.step_reset import sim_reset
from mapgen.sim.map import SimMap
from mapgen.sim.policy import Contact, ObjectiveState, Observation
from tests.sim.test_core_map_bridge import _corridor_simmap
from tests.sim.test_core_policy import RAYS, WIDTH, save_model

SEED = 7
HOLD = 50


def save_stack(folder: Path, *, seed: int = 0) -> Path:
    """An untrained level 2 with its level 1 and level 0, as the trainers lay them out."""
    l0 = save_model(folder / "l0", {"dt": 0.1, "stride": 1}, level="level0", seed=seed)
    l1_meta = {"dt": 0.1, "stride": 6, "action_space": "l1_directive", "lower_checkpoint": "/runs/l0"}
    l1 = save_model(
        folder / "l1",
        l1_meta | {"lower_checkpoint_digest": compute_checkpoint_digest(l0)},
        sizes=(WIDTH + L2_ORDER_DIM, L1_ACTION_DIM),
        seed=seed,
    )
    shutil.copytree(l0, l1 / LOWER_DIR)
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
    projected = project_l2_order_obs(orders, state.agents)[0]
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
