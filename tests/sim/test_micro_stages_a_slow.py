"""Consolidated micro-tests: stages a slow."""

from __future__ import annotations

import gc
import itertools
import json
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest
from flax import serialization

from mapgen.sim import aimstage, curriculum_run, grenadestage, level0tables, positionalstage, shootstage, trainer
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.curriculum import LEVEL0_AIM, LEVEL0_MOVEMENT
from mapgen.sim.curriculum_run import train_curriculum
from mapgen.sim.grenadestage import GrenadeEnvironment
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.positionalstage import PositionalEnvironment
from mapgen.sim.regions import RegionSource
from mapgen.sim.rehearsal import mix_episodes
from mapgen.sim.trainer import CRITIC_CONTEXT_FEATURES, TrainConfig, level0_checkpoint
from tests.conftest import trim_heap
from tests.sim import test_aimexam, test_grenadeexam, test_shootexam
from tests.sim.handover_sequence import gate_config
from tests.sim.level0_shared import quick_compiles
from tests.sim.support import stamp_export
from tests.sim.test_curriculum_run import CONFIG as _rehearsed_hand_over_CONFIG
from tests.sim.test_grenadeexam import FLOOR, WALL
from tests.sim.test_grenadeexam import _config as _grenade_config
from tests.sim.test_grenadeexam import _config as _stage_handover_grenade_config
from tests.sim.test_rehearsal import AIM_WEIGHTS, MOVEMENT_WEIGHTS, Source
from tests.sim.test_rehearsal import _config as _rehearsed_hand_over_config

# --- test_rehearsed_hand_over ---

YARD_AXIS = (0.0, 120.0, 250.0, 700.0, 1400.0, 2100.0)

YARD_SIDE = len(YARD_AXIS)

YARD_HALF = 50.0

YARD_RISE = 18.0

SMALL = (
    _rehearsed_hand_over_CONFIG.replace("ppo_iterations: 2", "ppo_iterations: 1")
    .replace("aim_iterations: 4", "aim_iterations: 1")
    .replace("exam_episodes: 8", "exam_episodes: 4")
    .replace("checkpoint_every: 3", "checkpoint_every: 1")
    + "force_pass: true\nrehearsal_share: 0.5\n"
)


def _stepped_yard(name: str) -> RegionSource:
    """A `YARD_SIDE` x `YARD_SIDE` grid of nav areas joined to their four neighbours, rising in steps and wide
    enough that a region holds a setup of every range."""
    from tests.sim.test_hull_clip import _box_mesh  # noqa: PLC0415

    half = YARD_HALF
    areas = []
    for i, (x, y) in enumerate(itertools.product(range(YARD_SIDE), range(YARD_SIDE))):
        cx, cy = (YARD_AXIS[x], YARD_AXIS[y])
        rise = YARD_RISE * (x + y)
        corners = (
            (cx - half, cy - half, rise),
            (cx + half, cy - half, rise),
            (cx + half, cy + half, rise),
            (cx - half, cy + half, rise),
        )
        areas.append(SimArea(i, (cx, cy, rise), 0, corners, None))
    edges = []
    for x, y in itertools.product(range(YARD_SIDE), range(YARD_SIDE)):
        for dx, dy in ((1, 0), (0, 1)):
            if x + dx < YARD_SIDE and y + dy < YARD_SIDE:
                a, b = (x * YARD_SIDE + y, (x + dx) * YARD_SIDE + y + dy)
                gap = YARD_AXIS[x + dx] - YARD_AXIS[x] + YARD_AXIS[y + dy] - YARD_AXIS[y]
                edges += [SimEdge(a, b, gap, 1.0, "walk"), SimEdge(b, a, gap, 1.0, "walk")]
    everyone = {a.id: [b.id for b in areas] for a in areas}
    nav = SimMap(name, None, tuple(areas), tuple(edges), visibility_matrix([a.id for a in areas], everyone), ())
    cuts = [-200.0, *((a + b) / 2 for a, b in itertools.pairwise(YARD_AXIS)), YARD_AXIS[-1] + 100.0]
    floor: list[tuple[float, ...]] = [
        (cuts[x], cuts[y], -20.0, cuts[x + 1], cuts[y + 1], YARD_RISE * (x + y))
        for x, y in itertools.product(range(YARD_SIDE), range(YARD_SIDE))
    ]
    return RegionSource(nav, _box_mesh(floor))


def _two_stages(config: TrainConfig, run_dir: Path) -> dict[str, object]:
    return {LEVEL0_MOVEMENT.name: MovementEnvironment(config, run_dir), LEVEL0_AIM.name: AimEnvironment(config)}


@pytest.fixture(scope="module")
def hand_over_run(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """One movement-then-aim run with rehearsal on the real gun model, shared by the tests of this file: each
    play compiles both stages and takes minutes, and every test here reads the same finished run. Movement and
    aim each build their own hull fields for their own regions, which differ in their areas while they share a
    name, and aim runs in its own gun mode; the mixed batch must still stack. The regions come from exported
    region files through the loading and cache code of a run."""
    from mapgen.sim.map import write_sim_map  # noqa: PLC0415
    from mapgen.sim.regions import STOCK_MAPS, write_mesh  # noqa: PLC0415

    tmp_path = tmp_path_factory.mktemp("hand_over")
    files = tmp_path / "regions"
    for name in STOCK_MAPS:
        source = _stepped_yard(name)
        assert source.mesh is not None
        write_sim_map(source.sim, files)
        write_mesh(files / f"{name}.simmesh.npz", source.mesh)
        stamp_export(files, name)
    run = tmp_path / "run"
    run.mkdir()
    (run / "source.yaml").write_text(
        SMALL.replace("aim_iterations: 1", "aim_iterations: 2") + f"region_files: {files}\nregion_count: 2\nrays: 0\n",
        encoding="utf-8",
    )
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(curriculum_run, "environments", _two_stages)
        train_curriculum(run, config=run / "source.yaml")
    yield run
    jax.clear_caches()
    gc.collect()
    trim_heap()


def test_aim_rehearses_movement_with_the_gun_tables_of_its_own_gun_mode(hand_over_run: Path) -> None:
    stages = json.loads((hand_over_run / "stages.json").read_text())["stages"]
    assert stages[LEVEL0_AIM.name]["rehearsal"]["stages"] == [LEVEL0_MOVEMENT.name]
    assert stages[LEVEL0_AIM.name]["checkpoints"]


def test_aim_rehearses_movement_on_regions_loaded_as_a_run_loads_them(hand_over_run: Path) -> None:
    stages = json.loads((hand_over_run / "stages.json").read_text())["stages"]
    assert stages[LEVEL0_AIM.name]["rehearsal"]["stages"] == [LEVEL0_MOVEMENT.name]
    assert max(stages[LEVEL0_AIM.name]["checkpoints"]) >= 2
    exams = json.loads((hand_over_run / "exams.json").read_text())
    assert any(r["stage"] == LEVEL0_MOVEMENT.name and r["during"] == LEVEL0_AIM.name for r in exams["retention"])


def test_stages_whose_regions_have_hull_fields_of_different_sizes_stack_in_one_mixed_batch() -> None:
    from tests.sim.test_hull_clip import _yard  # noqa: PLC0415

    sources = {"yard_coop": _yard("yard_coop")}

    def stage(weights: dict[str, float], areas: int) -> Source:
        return Source(
            _rehearsed_hand_over_config(
                weights, region_sources=sources, region_count=1, held_out=(), region_max_areas=areas, rays=0
            )
        )

    own, movement = (stage(AIM_WEIGHTS, 4), stage(MOVEMENT_WEIGHTS, 20))
    assert level0tables.hull_cells(own.config) != level0tables.hull_cells(movement.config)
    for first, second in ((own, movement), (movement, own)):
        state, obs, _ = mix_episodes(first, [second], 0.25, jax.random.key(3))
        assert state.step.shape[0] == obs.time.shape[0] == 8


# --- test_first_exam_marks ---

_first_exam_marks_CONFIG = (
    "seed: 3\n"
    "hidden: 8\n"
    "ppo_iterations: 20\n"
    "rollout_episodes: 4\n"
    "ppo_epochs: 2\n"
    "episode_seconds: 1.0\n"
    "checkpoint_every: 10\n"
    "log_every: 5\n"
    "exam_episodes: 4\n"
)

PARTS = ["first_exam_maps", "first_exam_tables", "first_exam_reset", "first_exam_step", "first_exam_rollout"]


@pytest.mark.xdist_group("heavy-sim-files")
def test_only_the_first_exam_logs_its_marks_with_memory(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text(_first_exam_marks_CONFIG, encoding="utf-8")
    assert trainer.train(tmp_path) == 20
    exams = json.loads((tmp_path / "exams.json").read_text(encoding="utf-8"))
    assert len(exams["exams"] if isinstance(exams, dict) else exams) >= 2
    lines = [json.loads(x) for x in (tmp_path / "timing.jsonl").read_text(encoding="utf-8").splitlines()]
    marks = [x for x in lines if x.get("phase") == "first_exam"]
    assert [x["part"] for x in marks] == PARTS
    assert all(x["seconds"] >= 0 and x["rss_bytes"] > 0 for x in marks)


@pytest.mark.xdist_group("heavy-sim-files")
def test_the_probe_compiles_the_reset_of_the_split_the_first_rollout_plays(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text(_first_exam_marks_CONFIG, encoding="utf-8")
    trainer.train(tmp_path)
    lines = [json.loads(x) for x in (tmp_path / "timing.jsonl").read_text(encoding="utf-8").splitlines()]
    reset = next(x for x in lines if x.get("part") == "first_exam_reset")
    plain = trainer.Trainer(tmp_path)._env(4)
    training = trainer.first_exam_program(replace(plain, holdout=False))
    holdout = trainer.first_exam_program(replace(plain, holdout=True))
    assert training != holdout
    assert reset["program"] == training


# --- test_stage_checkpoint ---

STEP_CONFIG = TrainConfig(
    hidden=8, rollout_episodes=8, exam_episodes=8, episode_seconds=1.0, ppo_iterations=2, ppo_epochs=1
)


@pytest.mark.parametrize(
    "environment",
    [test_aimexam._environment, test_shootexam._environment, test_grenadeexam._environment],
    ids=["aim", "shoot", "grenade"],
)
def test_a_saved_checkpoint_starts_the_next_run(environment: Callable[[], Any]) -> None:
    env = environment()
    state = env.step(env.start(None), 0)
    assert state.step == 1
    again = env.start(env.save(state))
    assert jax.tree.all(jax.tree.map(lambda a, b: bool(np.array_equal(a, b)), again.params, state.params))


@pytest.mark.parametrize(
    "environment", [aimstage.AimEnvironment, shootstage.MoveAndShootEnvironment, positionalstage.PositionalEnvironment]
)
def test_a_stage_makes_its_episodes_in_one_compiled_call(environment: Callable[[TrainConfig], Any]) -> None:
    env = environment(STEP_CONFIG)
    env.start(None)
    traced = jax.make_jaxpr(lambda k: mix_episodes(env, env.rehearsed, env.rehearsal_share, k))(jax.random.key(0))
    assert [e.primitive.name for e in traced.jaxpr.eqns] == ["jit"]


# --- test_stage_samples ---

_stage_samples_CONFIG = TrainConfig(
    hidden=8, rollout_episodes=8, exam_episodes=8, episode_seconds=1.0, ppo_iterations=2, ppo_epochs=1
)


@pytest.mark.parametrize(
    "environment", [aimstage.AimEnvironment, shootstage.MoveAndShootEnvironment, positionalstage.PositionalEnvironment]
)
def test_a_ppo_stage_reports_each_calls_samples_not_a_running_total(environment: Any) -> None:
    env = environment(_stage_samples_CONFIG)
    state = env.start(None)
    ceiling = env.train_config.batch * env.train_config.steps
    counted = []
    for step in range(3):
        state = env.step(state, step)
        counted.append(int(env.samples))
    assert all(0 < n <= ceiling for n in counted)


# --- test_stage_handover_widths ---

_stage_handover_widths_CONFIG = TrainConfig(
    hidden=8, rollout_episodes=8, exam_episodes=8, episode_seconds=1.0, ppo_iterations=2, ppo_epochs=1
)


def _first_critic_rows(checkpoint: bytes) -> list[int]:
    params = jax.tree_util.tree_leaves_with_path(serialization.msgpack_restore(level0_checkpoint(checkpoint))["params"])
    return sorted(
        (np.shape(leaf)[0] for path, leaf in params if "kernel" in jax.tree_util.keystr(path) and np.ndim(leaf) == 2)
    )


def test_the_curriculum_stages_hand_a_checkpoint_on_in_order(tmp_path: Path) -> None:
    movement = MovementEnvironment(_stage_handover_widths_CONFIG, tmp_path)
    saved = movement.save(movement.start(None))
    aim = aimstage.AimEnvironment(_stage_handover_widths_CONFIG)
    state = aim.step(aim.start(saved), 0)
    saved_aim = aim.save(state)
    assert max(_first_critic_rows(saved)) == max(_first_critic_rows(saved_aim)) + CRITIC_CONTEXT_FEATURES
    shoot = shootstage.MoveAndShootEnvironment(_stage_handover_widths_CONFIG)
    saved_shoot = shoot.save(shoot.start(saved_aim))
    positional = positionalstage.PositionalEnvironment(_stage_handover_widths_CONFIG)
    saved_positional = positional.save(positional.start(saved_shoot))
    grenade = grenadestage.GrenadeEnvironment(_stage_handover_widths_CONFIG)
    grenade.train_config = _grenade_config(FLOOR, WALL)
    grenade.start(saved_positional)


def test_a_movement_stage_starts_from_a_checkpoint_without_critic_inputs(tmp_path: Path) -> None:
    aim = aimstage.AimEnvironment(_stage_handover_widths_CONFIG)
    saved = aim.save(aim.start(None))
    movement = MovementEnvironment(_stage_handover_widths_CONFIG, tmp_path)
    params = movement.trainer.params_from_bytes(level0_checkpoint(saved))
    assert max(_first_critic_rows(saved)) + CRITIC_CONTEXT_FEATURES == max(
        np.shape(leaf)[0] for leaf in jax.tree_util.tree_leaves(params) if np.ndim(leaf) == 2
    )


# --- test_stage_handover_grenade ---


def _same(one: Any, two: Any) -> bool:
    a, b = (jax.tree.leaves(one), jax.tree.leaves(two))
    return len(a) == len(b) and all((np.array_equal(x, y) for x, y in zip(a, b, strict=True)))


def _check_hand_over(folder: Path) -> None:
    config = gate_config().model_copy(update={"rollout_episodes": 8, "exam_episodes": 8})
    envs = curriculum_run.environments(config, folder)
    before_it, env = (envs["level0-4-positional-primitives"], envs["level0-5-grenades"])
    assert isinstance(env, GrenadeEnvironment)
    assert isinstance(before_it, PositionalEnvironment)
    env.train_config = replace(_stage_handover_grenade_config(FLOOR, WALL), batch=config.rollout_episodes)
    given = before_it.save(before_it.start(None))
    carried = before_it.trainer.params_from_bytes(trainer.level0_checkpoint(given))
    state = env.start(given)
    assert _same(state.params["level0"], carried), "the load changes the network"
    stepped = env.step(state, 0)
    assert _same(stepped.params["level0"], carried), "a step of the throw moves the network"
    assert not _same(stepped.params["throw"], state.params["throw"]), "a step leaves the throw head as it was"
    exam = env.exam(stepped)
    assert set(exam) >= {"training", "holdout"}
    saved = env.save(stepped)
    assert _same(env.start(saved).params, stepped.params), "the stage cannot go on from its own checkpoint"
    assert _same(before_it.trainer.params_from_bytes(trainer.level0_checkpoint(saved)), carried)


def test_the_grenade_stage_takes_over_the_network_and_saves_one_to_go_on_from(tmp_path: Path) -> None:
    with quick_compiles():
        _check_hand_over(tmp_path)


def test_a_load_that_changes_the_network_is_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    start = GrenadeEnvironment.start

    def changed(self: GrenadeEnvironment, checkpoint: bytes | None) -> Any:
        state = start(self, checkpoint)
        level0 = jax.tree.map(lambda x: x * 1.01, state.params["level0"])
        return type(state)(state.params | {"level0": level0}, state.opt_state, state.step)

    monkeypatch.setattr(GrenadeEnvironment, "start", changed)
    with quick_compiles(), pytest.raises(AssertionError, match="the load changes the network"):
        _check_hand_over(tmp_path)
