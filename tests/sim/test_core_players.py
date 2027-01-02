"""A model of the simulator's core plays puppets: their memories, its pace, and the replay of a recording."""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.build import core_players
from mapgen.build.brain import GameMap, PuppetBrain, attacker_brain, recorded_answers, replay_recording
from mapgen.build.core_players import MAPS_DIR, CorePlayers, load_players
from mapgen.build.core_policy import LOWER_DIR, CoreModelError, core_intents, input_vectors, load_core_model
from mapgen.build.puppet_level0 import AimKnobs
from mapgen.build.puppet_protocol import PuppetStep, WireCommand, read_response, write_request
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.core.adapters import (
    FLAT_ACTION_DIM,
    FLAT_DEPLOY_UTILITY_IDX,
    FLAT_FIRE_IDX,
    FLAT_STANCE_SLICE,
    FLAT_THROW_UNDERHAND_IDX,
    PICKUP_ACTION_DIM,
    PICKUP_ORDER_OBS_DIM,
)
from mapgen.sim.core.checkpoint import META_NAME, WEIGHTS_NAME
from mapgen.sim.core.exams_eval import _fixed_objective_l1_directive
from mapgen.sim.core.explosives import ORD_FRAG, ORD_NONE, ORD_SMOKE
from mapgen.sim.core.hierarchy import (
    L1_ACTION_DIM,
    L1_DIRECTIVE_DIM,
    L2_ORDER_DIM,
    decode_l1_directive_xy_yaw,
    eval_frozen_policy_single,
    policy_hidden_dim,
    project_l1_directive_obs,
    project_l1_directive_obs_xy_yaw,
)
from mapgen.sim.core.map_bridge import map_spec_from_simmap
from mapgen.sim.core.state import TEAM_INSURGENT, TEAM_SECURITY, BucketCaps
from mapgen.sim.core.step import l0_obs_dim, obs_dim
from mapgen.sim.core.train_runner import _build_checkpoint_extra_meta
from mapgen.sim.map import SimMap, read_sim_map, source_stamp_path, write_sim_map
from mapgen.sim.policy import BodyState, Contact, GunCount, ObjectiveState, Observation, PolicyFormatError
from mapgen.sim.regions import MESH_SUFFIX, write_mesh
from tests.sim.test_core_map_bridge import _corridor_simmap, _detour_simmap
from tests.sim.test_core_policy import PLAIN, RAYS, save_model

SEED = 7
STRIDE = 2


@pytest.fixture(scope="module")
def sim() -> SimMap:
    return replace(_corridor_simmap(), doors=())


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save_model(tmp_path_factory.mktemp("model") / "latest", {"dt": 0.1, "stride": STRIDE, "max_ticks": 900})


@pytest.fixture(scope="module")
def players(saved: Path, sim: SimMap) -> Iterator[CorePlayers]:
    # Two rows compile faster than 32, and a third puppet has to take the place of another one.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(core_players, "ROWS", 2)
        yield load_players(saved, game_of(sim))


def game_of(sim: SimMap, build: Callable[[], SimMap] | None = None) -> GameMap:
    """The map in the game, whose simulator map is `sim`."""
    return GameMap(sim.map_name, "game-bsp", sim.nav_sha256 or "", (lambda: sim) if build is None else build)


def report(sim: SimMap, player: int, time: float, *, stage: int = 0, x: float = 60.0) -> Observation:
    """A puppet in the first area, an enemy and a teammate ahead of it, with everything that the plugin reports."""
    objective = sim.stages[stage].objective
    assert objective is not None
    return Observation(
        time=time,
        player=player,
        position=(-512.0 + x + 30.0 * time, -256.0 + 10.0 * player, 0.0),
        nav_area=100,
        view=(20.0 * time, -5.0),
        health=100,
        enemies=(Contact(40, (-100.0, -180.0, 0.0), 0),),
        allies=(Contact(41, (-100.0, -200.0, 0.0), 0),),
        team_alive=2,
        team_size=2,
        objective=ObjectiveState(
            stage,
            objective.position,
            0.0,
            contested=False,
            counterattack=False,
            cache_health=1.0,
            is_cache=False,
            round_left=600.0,
            counterattack_left=0.0,
        ),
        guns=(),
        gun=GunCount(20, 3, 30, False),
        body=BodyState(
            (30.0, 0.0, 0.0),
            0,
            on_ground=True,
            stamina=0.9,
            lean=0.0,
            crouch_share=0.0,
            sights=0.0,
            frags=1,
            ordnance=(1, 0, 0, 0, 0, 0, 0, 0),
            throw_left=0.0,
            blind=0.0,
            deaf=0.0,
            deaf_share=1.0,
            suppression=0.0,
            on_ladder=False,
            stance_changing=False,
            gun_lowered=False,
            fire_left=0.0,
            reload_time=0.0,
            crawl_blocks_reload=False,
            in_zone=False,
            has_light=False,
            light_on=False,
            has_laser=False,
            laser_on=False,
        ),
        sounds=(),
    )


def turns(
    brain: PuppetBrain, time: float, observations: Sequence[Observation], running: bool | None = None
) -> dict[int, tuple[float, ...]]:
    """The turn that each puppet is told, which is another number for each input and each memory."""
    return {
        c.player: c.intent.view_change
        for c in answers(brain, time, observations, running)
        if c.intent is not None and c.intent.view_change is not None
    }


def answers(
    brain: PuppetBrain, time: float, observations: Sequence[Observation], running: bool | None = None
) -> list[WireCommand]:
    body = write_request(PuppetStep(TEAM_SECURITY, time, tuple(observations), running=running))
    return list(read_response(brain.handle(body)))


def by_hand(players: CorePlayers, reports: Sequence[Observation]) -> tuple[float, ...]:
    """The last turn of a model that gets these reports of one puppet, one after the other."""
    model = players.model
    hidden, action = None, None
    for o in reports:
        vectors = input_vectors([o, o], TEAM_SECURITY, players.spec, model)
        action, hidden, _ = model.policy.act_fn(vectors, hidden)
    assert action is not None
    turn = core_intents(action, [reports[-1]])[0].view_change
    assert turn is not None
    return turn


def with_order_inputs(folder: Path, to: Path) -> Path:
    """The level-1 model of `folder` with inputs for level-2 orders that weigh nothing."""
    shutil.copytree(folder, to)
    meta = json.loads((to / META_NAME).read_text())
    width = meta["obs_dim"]
    with np.load(to / WEIGHTS_NAME) as saved_arrays:
        arrays = dict(saved_arrays)
    for name, array in arrays.items():
        if array.ndim and array.shape[0] == width:
            arrays[name] = np.concatenate([array, np.zeros((L2_ORDER_DIM, *array.shape[1:]), array.dtype)])
    np.savez(to / WEIGHTS_NAME, **arrays)
    (to / META_NAME).write_text(json.dumps(meta | {"obs_dim": width + L2_ORDER_DIM}))
    return to


def test_a_level_1_model_with_order_inputs_orders_its_puppets_as_without_them(
    players: CorePlayers, saved: Path, sim: SimMap, tmp_path: Path
) -> None:
    wide = CorePlayers(load_core_model(with_order_inputs(saved, tmp_path / "wide")), sim)
    reports = [report(sim, 1, 0.0), report(sim, 2, 0.0, x=90.0)]
    fresh = np.ones(2, np.bool_)
    wanted, wanted_memory = players.decide(reports, players.no_memory()[:2], fresh)
    actions, memory = wide.decide(reports, wide.no_memory()[:2], fresh)
    np.testing.assert_allclose(actions, wanted, atol=1e-6)
    np.testing.assert_allclose(memory, wanted_memory, atol=1e-6)
    assert core_intents(actions, reports) == core_intents(wanted, reports)


def test_a_death_and_a_new_stage_keep_the_memory_and_a_new_round_clears_it(players: CorePlayers, sim: SimMap) -> None:
    brain = attacker_brain(sim, SEED, model=players)
    decided = []
    for step in range(9):
        now = 0.1 * step
        # Puppet 5 is dead at the steps 2 to 5 and comes back in the next stage.
        reports = [report(sim, 6, now, stage=int(step >= 5))]
        if step < 2 or step > 5:
            reports.append(report(sim, 5, now, stage=int(step >= 5)))
        else:
            reports = [replace(reports[0], team_alive=1)]
            if step % STRIDE == 0:
                # In the training a dead player stands where it fell, with no health and nobody in sight.
                gone = replace(report(sim, 5, 0.1), time=now, health=0, enemies=(), allies=(), team_alive=1)
                decided.append(gone)
        got = turns(brain, now, reports)
        if step % STRIDE == 0 and 5 in got:
            decided.append(reports[-1])
            np.testing.assert_allclose(got[5], by_hand(players, decided), atol=1e-4)
    first = [report(sim, 5, 0.0)]
    # The memory of the round is not nothing, so a brain that forgets at a death would give another answer.
    assert np.abs(np.subtract(by_hand(players, decided), by_hand(players, decided[-1:]))).max() > 1e-3
    np.testing.assert_allclose(turns(brain, 0.0, first)[5], by_hand(players, first), atol=1e-4)


def test_the_model_decides_every_stride_and_the_puppet_repeats_it(
    players: CorePlayers, sim: SimMap, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = []
    decide = CorePlayers.decide

    def counted(self: CorePlayers, *arguments: object) -> object:
        asked.append(now)
        return decide(self, *arguments)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(CorePlayers, "decide", counted)
    brain = attacker_brain(sim, SEED, model=players)
    told = []
    # The server's ticks make a step a little longer than 0.1 s, and one request comes late.
    for now in (0.0, 0.106, 0.212, 0.318, 0.424, 0.742, 0.848):
        told.append(turns(brain, now, [report(sim, 5, now)])[5])
    assert asked == [0.0, 0.212, 0.424, 0.742]
    assert told[0] == told[1] != told[2] == told[3] != told[4]
    # A puppet that joins between two decisions gets its own at once. The other one still repeats its own.
    now = 0.88
    both = turns(brain, now, [report(sim, 5, now), report(sim, 6, now)])
    assert asked[-1] == now
    assert both[5] == told[-1] != both[6]


def test_the_model_waits_for_the_round_and_its_clock_starts_there(
    players: CorePlayers, sim: SimMap, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = []
    decide = CorePlayers.decide

    def counted(self: CorePlayers, seen: Sequence[Observation], hidden: np.ndarray, fresh: np.ndarray) -> object:
        asked.append((seen[0].time, bool(fresh[0]), float(np.abs(hidden[0]).max())))
        return decide(self, seen, hidden, fresh)

    monkeypatch.setattr(CorePlayers, "decide", counted)
    brain = attacker_brain(sim, SEED, model=players)
    for _ in range(2):
        asked.clear()
        for now in (0.0, 0.1, 15.0):
            assert answers(brain, now, [report(sim, 5, now)], running=False) == []
        assert not asked
        first = report(sim, 5, 15.1)
        # The clock of the model is not the time of the request.
        np.testing.assert_allclose(
            turns(brain, 15.1, [first], running=True)[5], by_hand(players, [replace(first, time=0.0)]), atol=1e-4
        )
        assert asked[0] == (0.0, True, 0.0)
        turns(brain, 15.3, [report(sim, 5, 15.3)], running=True)
        # After the end of the round the plugin would keep the last orders, so the model goes on.
        assert turns(brain, 15.5, [report(sim, 5, 15.5)], running=False)
        assert [t for t, _, _ in asked] == pytest.approx([0.0, 0.2, 0.4])


# The level-0 model's inputs beyond its own and its outputs, and the share of pick-up orders in its training: without
# and with pick-up orders.
@pytest.mark.parametrize(
    "lower_shape",
    [
        (L1_DIRECTIVE_DIM, FLAT_ACTION_DIM, 0.0),
        (PICKUP_ORDER_OBS_DIM + L1_DIRECTIVE_DIM, PICKUP_ACTION_DIM, 0.15),
    ],
    ids=["directive", "pickup-orders-and-directive"],
)
def test_a_level_1_model_directs_its_level_0_model(
    sim: SimMap, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lower_shape: tuple[int, int, float]
) -> None:
    more, outputs, pickups = lower_shape
    monkeypatch.setattr(core_players, "ROWS", 2)
    act_lower, played = CorePlayers.act_lower, []

    def recorded(self: CorePlayers, *arguments: object, **more: object) -> tuple[np.ndarray, np.ndarray]:
        actions, after = act_lower(self, *arguments, **more)  # ty: ignore[invalid-argument-type]
        played.append(actions)
        return actions, after

    monkeypatch.setattr(CorePlayers, "act_lower", recorded)
    extra = {"dt": 0.1, "stride": STRIDE, "max_ticks": 900, "action_space": "l1_directive"}
    base_obs_width = obs_dim(BucketCaps(rays=RAYS))
    folder = save_model(
        tmp_path / "latest",
        {**extra, "lower_checkpoint": "/runs/level0/latest"},
        sizes=(base_obs_width, L1_ACTION_DIM),
        # Active directive that asks for ORD_FRAG (ORD_NONE logit at index 5 suppressed).
        bias=jnp.full((L1_ACTION_DIM,), 3.0, dtype=jnp.float32).at[5].set(-3.0),
    )
    # Another length of the round: the level-0 model reads compact L0 obs plus L1 directive suffix.
    save_model(
        folder / LOWER_DIR,
        {"dt": 0.1, "stride": 1, "max_ticks": 500},
        level="level0",
        seed=5,
        sizes=(l0_obs_dim(BucketCaps(rays=RAYS)) + more, outputs),
        pickup_order_prob=pickups,
    )
    players = load_players(folder, game_of(sim))
    upper, lower = players.model.policy, players.model.lower
    assert lower is not None
    brain = attacker_brain(sim, SEED, model=players)
    memory, lower_memory = None, jnp.zeros((2, policy_hidden_dim(lower.policy)))
    directive = None
    for round_ in range(2):
        # The second round has a freeze: neither model decides in it.
        freeze = 15.0 * round_
        if round_:
            assert answers(brain, 0.0, [report(sim, 5, 0.0)], running=False) == []
        for step in range(5):
            o = report(sim, 5, 0.1 * step)
            sent = replace(o, time=freeze + o.time)
            vectors = input_vectors([o, o], TEAM_SECURITY, players.spec, players.model)
            pos_xy = jnp.asarray([[o.position[0], o.position[1]]] * 2, dtype=jnp.float32)
            yaw = jnp.asarray([o.view[0], o.view[0]], dtype=jnp.float32)
            new = jnp.full(2, step == 0)
            if step % STRIDE == 0:
                orders, memory, _ = upper.act_fn(vectors, memory, prev_done=new)
                directive = decode_l1_directive_xy_yaw(orders, pos_xy, yaw)
            assert directive is not None
            assert directive.has_directive.all()
            assert directive.utility_intent.all()
            dir_obs = project_l1_directive_obs_xy_yaw(directive, pos_xy, yaw)
            # Zero action blending: L0 alone outputs the raw 10 Hz controls conditioned on the projected directive.
            # Core puts the zeros of "no pick-up order" before the directive, and no puppet gets the pick-up output.
            act, lower_memory = eval_frozen_policy_single(lower.policy, vectors, lower_memory, new, suffix=dir_obs)
            act = act[:, :FLAT_ACTION_DIM]
            want = core_intents(act, [o])[0].view_change
            assert want is not None
            got = turns(brain, sent.time, [sent], running=True if round_ else None)[5]
            np.testing.assert_allclose(got, want, atol=1e-4, err_msg=f"{round_} {step}")
            np.testing.assert_allclose(played[-1][0], act[0], atol=1e-5, err_msg=f"{round_} {step}")
    other = save_model(
        tmp_path / "other",
        {**extra, "lower_checkpoint": "/runs/level0/latest"},
        sizes=(base_obs_width, L1_ACTION_DIM),
    )
    save_model(
        other / LOWER_DIR,
        {"dt": 0.1},
        level="level0",
        seed=6,
        sizes=(l0_obs_dim(BucketCaps(rays=RAYS)) + L1_DIRECTIVE_DIM, FLAT_ACTION_DIM),
    )
    assert load_core_model(other).digest != players.digest
    with pytest.raises(CoreModelError, match=r"every 0\.200 s"):
        CorePlayers(replace(players.model, dt=0.2), sim)


def presses(outputs: int, *more: int) -> jnp.ndarray:
    """A bias that makes a model press the deploy output and the output after it, and choose `more`."""
    deploy_idx = FLAT_DEPLOY_UTILITY_IDX if outputs == FLAT_ACTION_DIM else 12
    underhand_idx = FLAT_THROW_UNDERHAND_IDX if outputs == FLAT_ACTION_DIM else 13
    return jnp.zeros(outputs, jnp.float32).at[jnp.asarray([deploy_idx, underhand_idx, *more])].set(10.0)


def ordnance_orders(players: CorePlayers, sim: SimMap) -> tuple[str | None, bool]:
    o = report(sim, 5, 0.0)
    assert o.body is not None
    o = replace(o, body=replace(o.body, ordnance=(1, 1, 0, 0, 0, 0, 0, 0)))
    (command,) = answers(attacker_brain(sim, SEED, model=players), 0.0, [o])
    assert command.intent is not None
    return None if command.throw is None else command.throw.kind, command.intent.detonate


@pytest.mark.parametrize(
    "case",
    [
        # (action layout, outputs, outputs chosen besides, what the brain orders)
        # Layouts 1 and 2: the model's own output chooses the throw, and output 13 detonates.
        (1, 16, (), ("frag", True)),
        (2, 25, (16 + ORD_SMOKE,), ("smoke", True)),
        # Layout 3 on: the deploy output carries out an order, and there is none.
        (3, 16, (), (None, False)),
        (4, FLAT_ACTION_DIM, (), (None, False)),
    ],
    ids=["layout-1", "layout-2", "layout-3", "layout-4"],
)
def test_a_level_0_model_alone_throws_only_what_its_layout_lets_it_choose(
    sim: SimMap,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[int, int, tuple[int, ...], tuple[str | None, bool]],
) -> None:
    layout, outputs, chosen, want = case
    monkeypatch.setattr(core_players, "ROWS", 2)
    folder = save_model(
        tmp_path / "latest",
        {"dt": 0.1, "stride": 1, "max_ticks": 900, "action_layout_version": layout},
        level="level0",
        sizes=(PLAIN[0], outputs),
        bias=presses(outputs, *chosen),
    )
    assert ordnance_orders(load_players(folder, game_of(sim)), sim) == want


@pytest.mark.parametrize(("ordered", "want"), [(ORD_NONE, None), (ORD_FRAG, "frag"), (ORD_SMOKE, "smoke")])
def test_a_level_0_model_under_a_level_1_throws_the_ordered_kind(
    sim: SimMap, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ordered: int, want: str | None
) -> None:
    monkeypatch.setattr(core_players, "ROWS", 2)
    folder = save_model(
        tmp_path / "latest",
        {
            "dt": 0.1,
            "stride": STRIDE,
            "max_ticks": 900,
            "action_space": "l1_directive",
            "lower_checkpoint": "/runs/level0/latest",
        },
        sizes=(obs_dim(BucketCaps(rays=RAYS)), L1_ACTION_DIM),
        bias=jnp.zeros(L1_ACTION_DIM, jnp.float32).at[jnp.asarray([0, 4 + ordered])].set(10.0),
    )
    save_model(
        folder / LOWER_DIR,
        {"dt": 0.1, "stride": 1, "max_ticks": 900},
        level="level0",
        sizes=(l0_obs_dim(BucketCaps(rays=RAYS)) + L1_DIRECTIVE_DIM, FLAT_ACTION_DIM),
        bias=presses(FLAT_ACTION_DIM),
    )
    assert ordnance_orders(load_players(folder, game_of(sim)), sim) == (want, False)


def test_another_player_in_a_place_starts_with_no_memory(players: CorePlayers, sim: SimMap) -> None:
    brain = attacker_brain(sim, SEED, model=players)
    for step in range(4):
        turns(brain, 0.1 * step, [report(sim, 5, 0.1 * step), report(sim, 6, 0.1 * step)])
    new = report(sim, 9, 0.4)
    got = turns(brain, 0.4, [report(sim, 6, 0.4), new])
    np.testing.assert_allclose(got[9], by_hand(players, [new]), atol=1e-4)
    with pytest.raises(PolicyFormatError, match="more than 2 puppets"):
        turns(brain, 0.5, [report(sim, p, 0.5) for p in (5, 6, 9)])


def test_the_brain_keeps_only_the_area_pairs_that_the_inputs_read(players: CorePlayers, sim: SimMap) -> None:
    full, areas = map_spec_from_simmap(sim, num_rays=RAYS), len(sim.areas)
    tables = players.spec.tables
    assert full.tables.walk_next.shape[0] > areas
    assert tables.walk_next.shape == (areas, areas)
    assert tables.walk_dist is None
    reports = [report(sim, 1, 0.0), report(sim, 2, 4.0, x=200.0)]
    ours, cores = (np.asarray(input_vectors(reports, TEAM_SECURITY, s, players.model)) for s in (players.spec, full))
    np.testing.assert_array_equal(ours, cores)


def test_a_recording_replays_to_the_same_bytes(players: CorePlayers, sim: SimMap, tmp_path: Path) -> None:
    brain = attacker_brain(sim, SEED, model=players, knobs=AimKnobs(aim_spread=1.5))
    for _ in range(2):
        for step in range(6):
            now = 0.1 * step
            turns(brain, now, [report(sim, p, now) for p in ((5, 6) if step < 3 else (6,))])
    recording = brain.recording()
    assert recording == brain.recording()
    replayed = replay_recording(recording, sim, CorePlayers(players.model, sim))
    assert [len(r) for r in replayed] == [6, 6]
    assert replayed == recorded_answers(recording)
    other = load_core_model(save_model(tmp_path / "other", {"dt": 0.1, "stride": 3}))
    with pytest.raises(PolicyFormatError, match="model"):
        replay_recording(recording, sim, CorePlayers(other, sim))


@pytest.mark.parametrize(("choice", "stance"), [(0, "stand"), (1, "crouch"), (2, "prone")])
def test_a_stance_that_the_model_orders_reaches_the_plugin(
    players: CorePlayers, sim: SimMap, monkeypatch: pytest.MonkeyPatch, choice: int, stance: str
) -> None:
    actions = np.zeros((2, FLAT_ACTION_DIM), np.float32)
    actions[:, FLAT_STANCE_SLICE[0] + choice] = 1.0
    monkeypatch.setattr(players, "decide", lambda seen, hidden, fresh: (actions, hidden))
    command = answers(attacker_brain(sim, SEED, model=players), 0.0, [report(sim, 5, 0.0)])[0]
    assert command.stance == stance


@pytest.mark.parametrize("spread", [0.0, 2.0])
def test_the_aim_error_is_that_of_the_setting(
    players: CorePlayers, sim: SimMap, monkeypatch: pytest.MonkeyPatch, spread: float
) -> None:
    fire = np.zeros((2, FLAT_ACTION_DIM), np.float32)
    fire[:, FLAT_FIRE_IDX] = 1.0
    monkeypatch.setattr(players, "decide", lambda seen, hidden, fresh: (fire, hidden))
    brain = attacker_brain(sim, SEED, model=players, knobs=AimKnobs(aim_spread=spread))
    command = answers(brain, 0.0, [report(sim, 5, 0.0)])[0]
    assert command.intent is not None
    assert (command.intent.aim_at, command.intent.fire, command.intent.fire_along_view) == (None, True, True)
    assert (command.aim_error == (0.0, 0.0)) == (spread == 0.0)
    assert not brain.movement_helpers
    recording = brain.recording()
    assert replay_recording(recording, sim, players) == recorded_answers(recording)


def test_a_value_that_the_plugin_does_not_report_is_logged_once(
    players: CorePlayers, sim: SimMap, caplog: pytest.LogCaptureFixture
) -> None:
    brain = attacker_brain(sim, SEED, model=players)
    players._unreported.clear()
    seen = report(sim, 5, 0.0)
    assert seen.body is not None
    less = replace(seen, body=replace(seen.body, sights=None))
    with caplog.at_level(logging.WARNING):
        turns(brain, 0.0, [seen])
        assert not caplog.records
        turns(brain, 0.1, [replace(less, time=0.1)])
        turns(brain, 0.2, [replace(less, time=0.2)])
    assert [r.message for r in caplog.records] == ["the plugin reports no sights: the model reads its stand-in value"]


def test_an_objective_at_another_stage_of_the_map_is_logged(
    players: CorePlayers, sim: SimMap, caplog: pytest.LogCaptureFixture
) -> None:
    brain = attacker_brain(sim, SEED, model=players)
    right = report(sim, 5, 0.0)
    assert right.objective is not None
    players._checked.clear()
    with caplog.at_level(logging.WARNING):
        turns(brain, 0.0, [right])
        assert not caplog.records
        turns(brain, 0.1, [replace(right, time=0.1, objective=replace(right.objective, index=1))])
    assert "objective 1 stands at stage 0" in caplog.text


def test_a_model_that_can_not_play_the_puppets_is_refused(players: CorePlayers, sim: SimMap) -> None:
    with pytest.raises(CoreModelError, match=r"every 0\.017 s"):
        CorePlayers(replace(players.model, dt=1 / 60, stride=1), sim)
    with pytest.raises(CoreModelError, match="Security"):
        CorePlayers(replace(players.model, team=TEAM_INSURGENT), sim)


def test_on_a_map_of_its_training_a_model_walks_with_the_files_of_the_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(core_players, "ROWS", 1)
    sim = _detour_simmap()
    built: list[SimMap] = []

    def build() -> SimMap:
        built.append(sim)
        return sim

    game = game_of(sim, build)
    folder = save_model(tmp_path / "latest", {"dt": 0.1, "stride": STRIDE, "maps": [sim.map_name]})
    with pytest.raises(CoreModelError, match=r"Copy the map files of the training to .*maps"):
        load_players(folder, game)
    maps = folder / MAPS_DIR
    file = write_sim_map(sim, maps)
    hull = {"map": sim.map_name, "nav_sha256": sim.nav_sha256, "blocked": [[10, 13]]}
    (maps / f"{sim.map_name}.simhull.json").write_text(json.dumps(hull))
    with pytest.raises(CoreModelError, match="another nav mesh"):
        load_players(folder, replace(game, nav_sha256="other"))
    source_stamp_path(file).write_text(json.dumps({"bsp_sha256": game.bsp_sha256}))
    # From area 10 the short way to area 13 is blocked: the way point is area 11.
    players = load_players(folder, game)
    assert int(players.spec.tables.walk_next[0, 3]) == 1
    assert [d.entity for d in players.sim_map.doors] == [d.entity for d in sim.doors]
    # The slow map of the build was not made for any of these.
    assert not built
    # A file of another BSP, or of an unknown one, may name other doors.
    for stamp in ('{"bsp_sha256": "other"}', "[]", "no json"):
        source_stamp_path(file).write_text(stamp)
        players = load_players(folder, game)
        assert int(players.spec.tables.walk_next[0, 3]) == 1
        assert built.pop() is players.sim_map
    # A model that never saw this map plays on the build's own map.
    other = save_model(tmp_path / "other", {"dt": 0.1, "stride": STRIDE, "maps": ["elsewhere"]})
    assert int(load_players(other, game).spec.tables.walk_next[0, 3]) == 3
    assert built.pop() is sim


def test_map_files_that_are_not_those_of_the_training_give_one_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(core_players, "ROWS", 1)
    sim = _detour_simmap()
    training = tmp_path / "training"
    lists = f"{sim.map_name}.simhull.json"
    hull = {"map": sim.map_name, "nav_sha256": sim.nav_sha256, "blocked": [[10, 13]]}
    write_sim_map(sim, training)
    (training / lists).write_text(json.dumps(hull))
    # The trainer's own metadata, from another number of players than the brain has. The second map is not copied.
    specs = [
        map_spec_from_simmap(sim, num_agents=4, num_rays=RAYS, sim_cache=training),
        map_spec_from_simmap(_corridor_simmap(), num_agents=4, num_rays=RAYS),
    ]
    meta = _build_checkpoint_extra_meta(specs, stride=STRIDE, max_ticks=900)
    assert len(meta["map_digests"]) == 2
    folder = save_model(tmp_path / "latest", meta)
    maps = folder / MAPS_DIR
    source_stamp_path(write_sim_map(sim, maps)).write_text(json.dumps({"bsp_sha256": "game-bsp"}))
    (maps / lists).write_text(json.dumps(hull))
    load_players(folder, game_of(sim))
    assert "digest" not in caplog.text
    # The same nav mesh, but the list of the links that a player can't walk is another.
    (maps / lists).write_text(json.dumps({**hull, "blocked": []}))
    load_players(folder, game_of(sim))
    (warning,) = [r.getMessage() for r in caplog.records if "not those that the model was trained on" in r.getMessage()]
    assert sim.map_name in warning
    assert "files in its folder `maps` are others" in warning
    assert "core has changed since the training" in warning
    del meta["map_digests"]
    older = save_model(tmp_path / "older", meta)
    shutil.copytree(maps, older / MAPS_DIR)
    load_players(older, game_of(sim))
    assert f"names no digest of {sim.map_name}" in caplog.text


def test_a_model_loads_with_the_collision_mesh_beside_the_map_of_its_training(
    sim: SimMap, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(core_players, "ROWS", 1)
    sim = replace(sim, nav_sha256="nav")
    folder = save_model(tmp_path / "latest", {"dt": 0.1, "stride": STRIDE, "maps": [sim.map_name]})
    maps = folder / MAPS_DIR
    file = write_sim_map(sim, maps)
    source_stamp_path(file).write_text(json.dumps({"bsp_sha256": "game-bsp"}))
    corners = [[-600.0, -300.0, 0.0], [200.0, -300.0, 0.0], [200.0, 0.0, 0.0], [-600.0, 0.0, 0.0]]
    floor = CollisionMesh(np.array(corners), np.array([[0, 1, 2], [0, 2, 3]], np.int64), [False, False])
    write_mesh(maps / f"{sim.map_name}{MESH_SUFFIX}", floor)

    players = load_players(folder, game_of(sim))

    core = map_spec_from_simmap(read_sim_map(file), num_rays=RAYS, sim_cache=maps)
    # Only the field of floors that comes from the mesh has this table.
    assert core.tables.hull_free is not None
    np.testing.assert_array_equal(players.spec.tables.hull_grid, core.tables.hull_grid)
    np.testing.assert_array_equal(players.spec.tables.hull_free, core.tables.hull_free)
    reports = [report(sim, 1, 0.0)]
    ours, cores = (np.asarray(input_vectors(reports, TEAM_SECURITY, s, players.model)) for s in (players.spec, core))
    np.testing.assert_array_equal(ours, cores)
    assert turns(attacker_brain(players.sim_map, SEED, model=players), 0.0, reports)


def exam_inputs(players: CorePlayers, reports: Sequence[Observation]) -> np.ndarray:
    """The directive inputs that core's 8v8 level-0 exam gives agents in these places, at their objective's stage."""
    origin = np.asarray(players.spec.origin_xy)
    pos = [[o.position[0] - origin[0], o.position[1] - origin[1], o.position[2]] for o in reports]
    agents = SimpleNamespace(
        alive=jnp.ones((1, len(reports)), bool),
        pos=jnp.asarray([pos], jnp.float32),
        yaw=jnp.asarray([[o.view[0] for o in reports]], jnp.float32),
    )
    assert reports[0].objective is not None
    stage = jnp.asarray([reports[0].objective.index], jnp.int32)
    state = SimpleNamespace(agents=agents, objectives=SimpleNamespace(stage=stage))
    directive = _fixed_objective_l1_directive(state, players.spec.tables)  # ty: ignore[invalid-argument-type]
    return np.asarray(project_l1_directive_obs(directive, agents))[0]


def seen_by_model(players: CorePlayers, reports: Sequence[Observation]) -> np.ndarray:
    """The inputs that `players` give the model for these reports."""
    act, seen = players._act, []

    def recorded(vectors: jnp.ndarray, *arguments: object, **more: object) -> object:
        seen.append(np.asarray(vectors))
        return act(vectors, *arguments, **more)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(players, "_act", recorded)
        players.decide(reports, players.no_memory(), np.ones(len(reports), np.bool_))
    return seen[0]


def goal_model(folder: Path) -> Path:
    """A level-0 model that reads a directive."""
    return save_model(
        folder,
        {"dt": 0.1, "stride": 1, "max_ticks": 900},
        level="level0",
        sizes=(l0_obs_dim(BucketCaps(rays=RAYS)) + L1_DIRECTIVE_DIM, FLAT_ACTION_DIM),
    )


def test_a_level_0_model_alone_gets_the_order_of_the_exam_only_when_asked(
    sim: SimMap, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(core_players, "ROWS", 2)
    folder = goal_model(tmp_path / "latest")
    plain, ordered = load_players(folder, game_of(sim)), load_players(folder, game_of(sim), exam_order=True)
    assert not plain.exam_order
    assert ordered.exam_order
    # The second stage is the next objective, after a capture.
    for stage in (0, 1):
        reports = [report(sim, 1, 0.0, stage=stage), report(sim, 2, 3.0, stage=stage, x=200.0)]
        base = np.asarray(input_vectors(reports, TEAM_SECURITY, plain.spec, plain.model))
        np.testing.assert_array_equal(seen_by_model(plain, reports), base)
        got = seen_by_model(ordered, reports)
        np.testing.assert_array_equal(got[:, : base.shape[1]], base)
        order = got[:, base.shape[1] :]
        assert order.shape[1] == L1_DIRECTIVE_DIM
        np.testing.assert_allclose(order, exam_inputs(ordered, reports), atol=1e-6)
        # Full urgency, no utility, and the way to the zone of this stage in the puppet's own frame.
        np.testing.assert_array_equal(order[:, 5], 1.0)
        np.testing.assert_array_equal(order[:, 6:], 0.0)
        zones = plain.spec.tables.objective_zones
        assert zones is not None
        for o, row in zip(reports, order, strict=True):
            away = np.asarray(zones[stage, :2]) + np.asarray(plain.spec.origin_xy) - np.asarray(o.position[:2])
            turn = np.arctan2(away[1], away[0]) - np.radians(o.view[0])
            np.testing.assert_allclose(row[:2], [np.cos(turn), -np.sin(turn)], atol=1e-4)
            np.testing.assert_allclose(row[3:5], [np.cos(turn), -np.sin(turn)], atol=1e-4)


def test_the_order_of_the_exam_is_refused_with_a_level_1_or_without_inputs_for_it(
    sim: SimMap, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(core_players, "ROWS", 2)
    folder = save_model(
        tmp_path / "upper",
        {"dt": 0.1, "action_space": "l1_directive", "lower_checkpoint": "/runs/level0/latest"},
        sizes=(obs_dim(BucketCaps(rays=RAYS)), L1_ACTION_DIM),
    )
    goal_model(folder / LOWER_DIR)
    with pytest.raises(CoreModelError, match="level 0 alone"):
        load_players(folder, game_of(sim), exam_order=True)
    blind = save_model(tmp_path / "blind", {"dt": 0.1}, level="level0", sizes=PLAIN)
    with pytest.raises(CoreModelError, match="reads a directive"):
        load_players(blind, game_of(sim), exam_order=True)


def test_a_recording_with_the_order_of_the_exam_replays_only_with_it(
    sim: SimMap, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(core_players, "ROWS", 2)
    folder = goal_model(tmp_path / "latest")
    ordered = load_players(folder, game_of(sim), exam_order=True)
    brain = attacker_brain(sim, SEED, model=ordered)
    for step in range(3):
        turns(brain, 0.1 * step, [report(sim, 5, 0.1 * step)])
    recording = brain.recording()
    assert json.loads(recording)["exam_order"] is True
    assert replay_recording(recording, sim, ordered) == recorded_answers(recording)
    with pytest.raises(PolicyFormatError, match="exam_order"):
        replay_recording(recording, sim, load_players(folder, game_of(sim)))
