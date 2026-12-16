"""The trainer's run folder: its files, resuming, and reading it without anything else."""

import dataclasses
import gc
import hashlib
import json
import os
import shutil
import subprocess
import weakref
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.report.dashboard import dashboard_html
from mapgen.sim import exam_replays, level0env, regions, trainer
from mapgen.sim.examcache import clear_shared_scores

# The three biggest files of their stage (2 to 3.5 GiB each) share one group, so no two run on the workers at once.
# Each test compiles its own programs; kept until the module ends they pile up past the stage memory budget.
pytestmark = [pytest.mark.xdist_group("heavy-sim-files"), pytest.mark.usefixtures("free_compiled_loops_each_test")]

CONFIG = """seed: 3
hidden: 8
ppo_iterations: 20
rollout_episodes: 4
ppo_epochs: 2
episode_seconds: 1.0
checkpoint_every: 10
log_every: 5
exam_episodes: 4
"""

# The aim stage still clones; its trainer is given the cloning, which the config no longer holds.
CLONING = trainer.Cloning(steps=10, episodes=4, batch=32)


def _run_dir(base: Path, name: str) -> Path:
    folder = base / name
    folder.mkdir()
    (folder / "config.yaml").write_text(CONFIG, encoding="utf-8")
    return folder


@pytest.fixture(scope="module")
def shared_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, int]:
    """One run of the default config, played once for the tests that only read its folder: the folder (alone in
    its parent folder) and the step that `trainer.train` returned. A test that writes to a run copies it first."""
    outer = tmp_path_factory.mktemp("outer")
    folder = _run_dir(outer, "run")
    return folder, trainer.train(folder)


def _copy(folder: Path, to: Path) -> Path:
    shutil.copytree(folder, to)
    return to


def _files(folder: Path, *, machine: bool = True) -> dict[str, bytes]:
    """Every file of the folder; `machine=False` leaves out the wall clock and the device."""
    skip = set() if machine else {"timing.jsonl", "run.json"}
    return {
        str(p.relative_to(folder)): p.read_bytes()
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name not in skip
    }


def test_run_writes_every_item_and_nothing_outside_the_folder(shared_run: tuple[Path, int]) -> None:
    folder, step = shared_run
    assert step == 20
    assert list(folder.parent.iterdir()) == [folder]
    names = set(_files(folder))
    assert names == {
        "config.yaml",
        "metrics.jsonl",
        "timing.jsonl",
        "run.json",
        "exams.json",
        "checkpoints/step-00000000.msgpack",
        "checkpoints/step-00000010.msgpack",
        "checkpoints/step-00000020.msgpack",
        "checkpoints/step-00000000.fingerprint.json",
        "checkpoints/step-00000010.fingerprint.json",
        "checkpoints/step-00000020.fingerprint.json",
        "replays/step-00000000.json",
        "replays/step-00000010.json",
        "replays/step-00000020.json",
        *(f"replays/step-{step:08d}.episode-{k}.light.json" for step in (0, 10, 20) for k in range(4)),
    }
    steps = [json.loads(line)["step"] for line in (folder / "metrics.jsonl").read_text().splitlines()]
    assert steps == [5, 10, 15, 20]


def test_training_improves_the_exam_over_the_start(tmp_path: Path) -> None:
    folder = _run_dir(tmp_path, "run")
    longer = CONFIG.replace("ppo_iterations: 20", "ppo_iterations: 40").replace(
        "rollout_episodes: 4", "rollout_episodes: 16"
    )
    (folder / "config.yaml").write_text(longer, encoding="utf-8")
    trainer.train(folder)
    exams = json.loads((folder / "exams.json").read_text())["exams"]
    assert [e["step"] for e in exams] == [0, 10, 20, 30, 40]
    start, last = exams[0], exams[-1]
    assert last["phase"] == "ppo"
    assert last["training"]["policy"]["path_error"] < start["training"]["policy"]["path_error"]
    assert start["improved_over_warm_start"] is None


def test_ppo_steps_log_the_training_curve(shared_run: tuple[Path, int]) -> None:
    folder, _step = shared_run
    lines = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    assert set(lines[-1]) == {
        "step",
        "stage",
        "phase",
        "return",
        "own_return",
        "policy_loss",
        "value_loss",
        "entropy",
        "kl",
        "clip_fraction",
        "explained_variance",
        "grad_norm",
        "learning_rate",
        "epochs",
        "episode_length",
        "episodes",
        "env_steps",
        "aim_paid",
        "aim_missed",
        "aim_skill",
    }
    assert lines[-1]["episodes"] == 20 * 4
    assert lines[-1]["env_steps"] == 20 * 4 * 10
    assert {line["phase"] for line in lines} == {"ppo"}


def test_a_stopped_and_resumed_run_equals_an_uninterrupted_one(tmp_path: Path, shared_run: tuple[Path, int]) -> None:
    whole, _step = shared_run
    split = _run_dir(tmp_path, "split")
    stopped = trainer.Trainer(split)
    assert stopped.run(stop_after_steps=7) == 7  # off the checkpoint schedule
    assert trainer.Trainer(split).run(stop_after_steps=3) == 10  # continues from step 7, not from the start
    assert trainer.Trainer(split).run(stop_after_steps=3) == 13  # a stop inside the PPO part
    assert trainer.train(split) == 20
    resumed = _files(split)
    assert resumed.pop("checkpoints/step-00000007.msgpack")  # the stops' own checkpoints stay
    assert resumed.pop("checkpoints/step-00000013.msgpack")
    assert resumed.pop("checkpoints/step-00000007.fingerprint.json")
    assert resumed.pop("checkpoints/step-00000013.fingerprint.json")
    assert {k: v for k, v in resumed.items() if k not in ("timing.jsonl", "run.json")} == _files(whole, machine=False)


def test_the_folder_alone_is_enough_to_read_the_run(tmp_path: Path, shared_run: tuple[Path, int]) -> None:
    folder = _copy(shared_run[0], tmp_path / "run")
    moved = tmp_path / "elsewhere" / "copy"
    shutil.copytree(folder, moved)
    shutil.rmtree(folder)
    exams = json.loads((moved / "exams.json").read_text())
    assert exams["schema"] == "trainer_exams"
    replay = json.loads((moved / "replays" / "step-00000020.json").read_text())
    assert np.asarray(replay["bot"]).shape == (4, 10, 3)  # exam episodes, steps of 0.1 s in 1 s, xyz
    assert [json.loads(line)["step"] for line in (moved / "metrics.jsonl").read_text().splitlines()][-1] == 20
    assert trainer.read_config(moved / "config.yaml").steps == 20
    assert set(exams["exams"][-1]["training"]) == {"policy", "scripted"}


def test_the_exam_replays_of_a_run_draw_as_videos(tmp_path: Path, shared_run: tuple[Path, int]) -> None:
    folder = _copy(shared_run[0], tmp_path / "run")
    videos = exam_replays.render_run(folder)
    assert [v.name for v in videos] == ["step-00000000.gif", "step-00000010.gif", "step-00000020.gif"]
    assert all(v.stat().st_size > 0 for v in videos)


def test_two_runs_give_the_same_bytes(tmp_path: Path, shared_run: tuple[Path, int]) -> None:
    first, _step = shared_run
    second = _run_dir(tmp_path, "b")
    # The second run plays its scripted exams again rather than reading the first run's scores.
    clear_shared_scores()
    trainer.train(second)
    assert _files(first, machine=False) == _files(second, machine=False)


def test_a_config_with_an_unknown_key_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("stepz: 3\n", encoding="utf-8")
    with pytest.raises(trainer.TrainerError):
        trainer.read_config(path)


def test_a_given_config_that_differs_from_the_runs_is_refused(tmp_path: Path) -> None:
    folder = _run_dir(tmp_path, "run")
    other = tmp_path / "other.yaml"
    other.write_text("steps: 5\n", encoding="utf-8")
    with pytest.raises(trainer.TrainerError):
        trainer.train(folder, config=other)


REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("name", ["config.yaml", "smoke.yaml"])
def test_the_shipped_configurations_are_valid(name: str) -> None:
    config = trainer.read_config(REPO / "trainer" / name)
    assert config.ppo_iterations >= 1


def test_run_sh_starts_the_trainer_with_the_given_configuration(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_uv = bin_dir / "uv"
    fake_uv.write_text('#!/bin/sh\necho "$@"\n', encoding="utf-8")
    fake_uv.chmod(0o755)
    config = REPO / "trainer" / "config.yaml"
    result = subprocess.run(
        ["bash", str(REPO / "trainer" / "run.sh"), str(config)],
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.split() == ["run", "mapgen", "sim", "train", "--config", str(config)]


def test_the_dashboard_lists_the_exams_of_a_trainer_run(shared_run: tuple[Path, int]) -> None:
    folder, _step = shared_run
    page = dashboard_html(folder)
    assert "No exam results yet." not in page
    for step in (0, 10, 20):
        assert f"step-{step:08d}" in page
    assert "training policy return" in page
    assert "holdout scripted return" in page


def _counted(owner: Any, name: str, calls: list[str]) -> None:
    """Record each call of the compiled function `owner.name` in `calls`, then run it."""
    compiled = getattr(owner, name)

    def call(*args: Any) -> Any:
        calls.append(name)
        return compiled(*args)

    setattr(owner, name, call)


def test_several_ppo_steps_take_one_device_call_and_no_implicit_transfer(tmp_path: Path) -> None:
    run = trainer.Trainer(_run_dir(tmp_path, "run"))
    base = jax.random.key(run.config.seed + 1)
    state, _, _ = run.train_steps(run._initial(), base, 1)  # the first iteration
    calls: list[str] = []
    for name in ("_ppo_steps", "_ppo_step", "_bc_steps", "_act"):
        _counted(run, name, calls)
    with jax.transfer_guard("disallow"):
        state, logged, played = run.train_steps(state, base, 6)
        jax.block_until_ready((state.params, logged))  # type: ignore[no-untyped-call]
    assert calls == ["_ppo_steps"]
    assert played == 6 * run.config.rollout_episodes
    assert state.step == 7


def test_steps_run_together_equal_the_same_steps_run_one_at_a_time(tmp_path: Path) -> None:
    folder = _run_dir(tmp_path, "run")
    # The reference below clones the teacher's own states only.
    run = trainer.Trainer(
        folder, trainer.read_config(folder / "config.yaml"), cloning=replace(CLONING, policy_rounds=0)
    )
    c = run.config
    steps = run.cloning.steps
    base = jax.random.key(c.seed + 1)
    together, logged, played = run.train_steps(run._initial(), base, steps + 4)
    assert played == 4 * c.rollout_episodes

    # The reference: every step by hand from its own key, as the trainer defines it.
    state = run._initial()
    params, opt_state = state.params, state.opt_state
    data = run._bc_data()
    for step in range(steps):
        params, opt_state, _ = jax.jit(run._bc)(params, opt_state, jax.random.fold_in(base, step), data)
    opt_state = run.ppo_optimizer.init(params)
    skill = jnp.float32(-1.0)  # the trainer's skill before its first PPO batch, carried from step to step
    for step in range(steps, steps + 4):
        k_reset, k_play = jax.random.split(jax.random.fold_in(base, step))
        env_state, obs = level0env.reset(k_reset, run.env)
        params, opt_state, expected = run._ppo_step(params, opt_state, env_state, obs, k_play, skill=skill)
        skill = expected["aim_skill"]

    assert together.step == steps + 4
    for got, want in zip(jax.tree.leaves(together.params), jax.tree.leaves(params), strict=True):
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-4, atol=1e-6)
    assert sorted(logged) == sorted(expected)
    np.testing.assert_allclose(float(logged["return"]), float(expected["return"]), rtol=1e-4)


def test_the_timing_lines_give_the_samples_per_second_of_the_ppo_steps(shared_run: tuple[Path, int]) -> None:
    folder, _step = shared_run
    lines = [json.loads(line) for line in (folder / "timing.jsonl").read_text().splitlines()]
    ppo = [line for line in lines if line["step"] > 10]
    assert [line["step"] for line in ppo] == [15, 20]
    assert all(line["samples_per_second"] > 0 for line in ppo)
    assert all("samples_per_second" not in line for line in lines if line["step"] <= 10)  # no episodes played


def test_the_recorded_trajectories_carry_one_return_per_episode(shared_run: tuple[Path, int]) -> None:
    folder, _step = shared_run
    exams = json.loads((folder / "exams.json").read_text(encoding="utf-8"))
    exams = exams["exams"] if isinstance(exams, dict) else exams
    for exam in exams:
        document = json.loads((folder / "replays" / f"step-{exam['step']:08d}.json").read_text(encoding="utf-8"))
        returns = document["returns"]
        assert len(returns) == len(document["bot"])
        assert abs(float(np.mean(returns)) - exam["training"]["policy"]["return"]) < 1e-3


def test_a_light_record_holds_every_ticks_height_as_the_replay_track_has_it(shared_run: tuple[Path, int]) -> None:
    folder, _step = shared_run
    replay = json.loads((folder / "replays/step-00000020.json").read_text())
    light = json.loads((folder / "replays/step-00000020.episode-1.light.json").read_text())
    assert len(light["heights"]) == len(light["actions"]) == len(replay["bot"][1])
    assert [h[0] for h in light["heights"]] == [p[2] for p in replay["bot"][1]]
    assert [h[1] for h in light["heights"]] == [p[2] for p in replay["target_track"][1]]


def test_a_light_record_says_where_each_episode_ended_and_the_bots_are_frozen_after_a_goal_end(
    shared_run: tuple[Path, int],
) -> None:
    folder, _step = shared_run
    for k in range(4):
        replay = json.loads((folder / "replays/step-00000020.json").read_text())
        light = json.loads((folder / f"replays/step-00000020.episode-{k}.light.json").read_text())
        end, track = light["end"], replay["bot"][k]
        assert end["kind"] in ("goal", "time")
        assert 0 <= end["tick"] < len(track)
        if end["kind"] == "goal":
            assert all(p == track[end["tick"]] for p in track[end["tick"] :])
            assert end["tick"] == 0 or track[end["tick"] - 1] != track[end["tick"]]
        else:
            assert end["tick"] == len(track) - 1


def test_an_aim_run_names_its_stage_as_the_curriculum_does(tmp_path: Path) -> None:
    run = trainer.Trainer(_run_dir(tmp_path, "run"))
    assert run.config.stage == "aim"
    assert run._stage_name() == "level0-2-aim"


@pytest.mark.parametrize("key", ["bc_steps", "bc_episodes", "bc_batch", "bc_policy_rounds", "bc_plateau_exams"])
def test_a_removed_cloning_key_is_refused_by_name(tmp_path: Path, key: str) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(f"{key}: 3\n", encoding="utf-8")
    with pytest.raises(trainer.TrainerError, match=key):
        trainer.read_config(path)


def test_a_run_trains_with_ppo_from_the_initialized_policy(tmp_path: Path) -> None:
    folder = _run_dir(tmp_path, "run")
    assert trainer.read_config(folder / "config.yaml").steps == 20
    trainer.train(folder)
    exams = json.loads((folder / "exams.json").read_text())["exams"]
    assert [e["step"] for e in exams] == [0, 10, 20]
    assert all(e["phase"] == "ppo" for e in exams[1:])


def test_the_cloning_data_is_freed_at_the_switch_to_ppo(tmp_path: Path) -> None:
    folder = _run_dir(tmp_path, "run")
    run = trainer.Trainer(folder, cloning=CLONING)
    state = run._initial()
    base = jax.random.key(0)
    state, _, _ = run.train_steps(state, base, 10)
    assert run._dataset is not None
    state, _, _ = run.train_steps(state, base, 1)
    assert run._dataset is None


def test_no_cloning_array_is_reachable_after_the_switch_to_ppo(tmp_path: Path) -> None:
    run = trainer.Trainer(_run_dir(tmp_path, "run"), cloning=CLONING)
    state = run._initial()
    base = jax.random.key(0)
    state, _, _ = run.train_steps(state, base, 10)
    assert run._dataset is not None
    watched = [weakref.ref(array) for array in run._dataset]
    state, _, _ = run.train_steps(state, base, 1)
    gc.collect()
    assert [ref() for ref in watched] == [None, None, None]


def test_a_trainer_alone_writes_each_setup_part_to_its_timing_log_as_soon_as_it_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mapgen.sim import setuptiming  # noqa: PLC0415

    folder = _run_dir(tmp_path, "run")
    (folder / "config.yaml").write_text(CONFIG + "region_files: regions\n", encoding="utf-8")
    seen: list[str] = []

    def loading(path: Path, names: Any = None) -> dict[str, Any]:
        setuptiming.record("hull_links_build", 4.0, "yard_coop")
        seen.append((folder / "timing.jsonl").read_text(encoding="utf-8"))
        setuptiming.record("hull_links_build", 5.0, "court_coop")
        return {}

    monkeypatch.setattr(regions, "load_exported_sources", loading)
    setuptiming.drain()
    trainer.Trainer(folder)
    (first,) = (json.loads(x) for x in seen[0].splitlines())
    assert (first["phase"], first["part"], first["map"], first["step"]) == ("setup", "hull_links_build", "yard_coop", 0)
    lines = [json.loads(x) for x in (folder / "timing.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(x["map"], x["seconds"]) for x in lines] == [("yard_coop", 4.0), ("court_coop", 5.0)]
    assert setuptiming.drain() == []


def test_the_switch_to_ppo_drops_the_cloning_program_and_keeps_the_others(tmp_path: Path) -> None:
    run = trainer.Trainer(_run_dir(tmp_path, "run"), cloning=CLONING)
    state = run._initial()
    base = jax.random.key(0)
    state, _, _ = run.train_steps(state, base, 10)
    assert run._bc_steps._cache_size() > 0  # type: ignore[attr-defined]
    assert run._act._cache_size() > 0  # type: ignore[attr-defined]
    state, _, _ = run.train_steps(state, base, 1)
    assert run._bc_steps._cache_size() == 0  # type: ignore[attr-defined]
    assert run._act._cache_size() > 0  # type: ignore[attr-defined]


def test_the_senses_switch_widens_the_network_input_and_the_default_keeps_it() -> None:
    played = level0env.rollout(
        jax.random.key(1),
        level0env.Level0Config(batch=2, episode_seconds=1.0, map_seeds=2),
        level0env.scripted_policy,
    )
    obs = jax.tree.map(lambda a: a[0], played.observations)
    assert trainer.features(obs).shape[-1] == trainer.feature_count() == trainer.FEATURES
    wide = trainer.features(obs, True)
    assert wide.shape[-1] == trainer.feature_count(True) == trainer.FEATURES + trainer.SENSE_FEATURES
    assert np.array_equal(np.asarray(wide[..., : trainer.FEATURES]), np.asarray(trainer.features(obs)))


def test_a_run_with_senses_trains_and_a_config_without_them_still_loads(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "config.yaml").write_text(CONFIG + "senses: true\n", encoding="utf-8")
    assert trainer.read_config(folder / "config.yaml").senses
    assert not trainer.read_config(_run_dir(tmp_path, "plain") / "config.yaml").senses
    trainer.Trainer(folder).run()
    assert (folder / "metrics.jsonl").exists()


@pytest.mark.parametrize("episodes", [2, 3])
def test_a_chunked_ppo_update_gives_the_full_batch_update(tmp_path: Path, episodes: int) -> None:
    folder = _run_dir(tmp_path, "run")
    base = trainer.read_config(folder / "config.yaml").model_copy(update={"value_clip": 0.5})
    results = []
    for size in (0, episodes):  # 4 episodes: chunks of 2 divide the batch, chunks of 3 need padding
        run = trainer.Trainer(folder, base.model_copy(update={"ppo_chunk_episodes": size}))
        state = run._initial()
        k_reset, k_play = jax.random.split(jax.random.key(3))
        env_state, obs = level0env.reset(k_reset, run.env)
        # One rollout for both sizes: the update is what the chunk size must not change.
        rollout = trainer.Trainer(folder, base)._collect(state.params, env_state, obs, k_play)
        results.append(
            run._update(
                state.params, state.opt_state, lengths=env_state.steps, rollout=rollout, iteration=0, steps=None
            )
        )
    (params, _, logged), (chunk_params, _, chunk_logged) = results
    for got, want in zip(jax.tree.leaves(chunk_params), jax.tree.leaves(params), strict=True):
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-3, atol=1e-6)
    for name, want in logged.items():
        np.testing.assert_allclose(float(chunk_logged[name]), float(want), rtol=1e-3, atol=1e-5, err_msg=name)


def _update_temp_bytes(folder: Path, episodes: int, chunk_episodes: int) -> int:
    """The compiled PPO update's scratch memory for a rollout of `episodes`, from abstract inputs."""
    config = trainer.read_config(folder / "config.yaml").model_copy(
        update={"rollout_episodes": episodes, "ppo_chunk_episodes": chunk_episodes}
    )
    run = trainer.Trainer(folder, config)
    params, opt_state = jax.eval_shape(lambda: (run._initial().params, run._initial().opt_state))
    key = jax.eval_shape(lambda: jax.random.key(0))
    env_state, obs = jax.eval_shape(lambda k: level0env.reset(k, run.env), key)
    rollout = jax.eval_shape(run._collect, params, env_state, obs, key)
    update = jax.jit(lambda p, o, lengths, r: run._update(p, o, lengths=lengths, rollout=r, iteration=0, steps=None))
    compiled = update.lower(params, opt_state, env_state.steps, rollout).compile()
    analysis = compiled.memory_analysis()
    assert analysis is not None
    return int(analysis.temp_size_in_bytes)


def test_the_update_scratch_memory_at_a_chunk_size_does_not_grow_with_the_episodes(tmp_path: Path) -> None:
    folder = _run_dir(tmp_path, "run")
    small, large = (_update_temp_bytes(folder, episodes, 8) for episodes in (32, 128))
    assert large <= 1.25 * small
    # Without chunks the scratch memory grows with the batch.
    whole_small, whole_large = (_update_temp_bytes(folder, episodes, 0) for episodes in (32, 128))
    assert whole_large > 2 * whole_small


def _one_update(folder: Path, **update: Any) -> tuple[Any, Any]:
    base = trainer.read_config(folder / "config.yaml").model_copy(
        update={"value_clip": 0.5, "target_kl": 0.5, "rollout_episodes": 4, **update}
    )
    run = trainer.Trainer(folder, base)
    state = run._initial()
    k_reset, k_play = jax.random.split(jax.random.key(3))
    env_state, obs = level0env.reset(k_reset, run.env)
    # The rollout is played whole for every setting: the update is what the chunk size must not change.
    rollout = trainer.Trainer(folder, base.model_copy(update={"ppo_chunk_episodes": 0}))._collect(
        state.params, env_state, obs, k_play
    )
    params, _, logged = run._update(
        state.params,
        state.opt_state,
        lengths=env_state.steps,
        rollout=rollout,
        iteration=0,
        steps=None,
        shuffle_key=jax.random.fold_in(k_play, trainer.SHUFFLE_STREAM) if base.ppo_minibatches > 1 else None,
    )
    return params, logged


def _digest(params: Any, logged: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for leaf in jax.tree.leaves(params):
        h.update(np.asarray(leaf).tobytes())
    for name in sorted(logged):
        h.update(np.asarray(logged[name]).tobytes())
    return h.hexdigest()


def _update_program(folder: Path, minibatches: int) -> str:
    """The traced PPO update (its jaxpr as text) for a small rollout."""
    config = trainer.read_config(folder / "config.yaml").model_copy(update={"ppo_minibatches": minibatches})
    run = trainer.Trainer(folder, config)
    params, opt_state = jax.eval_shape(lambda: (run._initial().params, run._initial().opt_state))
    key = jax.eval_shape(lambda: jax.random.key(0))
    env_state, obs = jax.eval_shape(lambda k: level0env.reset(k, run.env), key)
    rollout = jax.eval_shape(run._collect, params, env_state, obs, key)

    def update(p: Any, o: Any, lengths: Any, r: Any, k: Any) -> Any:
        return run._update(p, o, lengths=lengths, rollout=r, iteration=0, steps=None, shuffle_key=k)

    return str(jax.make_jaxpr(update)(params, opt_state, env_state.steps, rollout, key))


def test_one_minibatch_runs_the_full_batch_update_without_a_shuffle(tmp_path: Path) -> None:
    # Bytes of the old update differ between machines, so the check is on the program: the default has no
    # shuffle (random numbers, a permutation, a gather of episodes), and two minibatches have.
    folder = _run_dir(tmp_path, "run")
    shuffle = ("random_bits", "threefry2x32", "gather")
    default = _update_program(folder, 1)
    assert not [name for name in shuffle if name in default]
    assert [name for name in shuffle if name in _update_program(folder, 2)]


def test_minibatches_are_deterministic_and_differ_from_the_full_batch(tmp_path: Path) -> None:
    folder = _run_dir(tmp_path, "run")
    first = _digest(*_one_update(folder, ppo_minibatches=2))
    assert first == _digest(*_one_update(folder, ppo_minibatches=2))
    assert first != _digest(*_one_update(folder))


def test_minibatch_updates_take_one_step_per_minibatch(tmp_path: Path) -> None:
    folder = _run_dir(tmp_path, "run")
    full = _one_update(folder, ppo_epochs=1, target_kl=None)[1]
    split = _one_update(folder, ppo_epochs=1, target_kl=None, ppo_minibatches=4)[1]
    assert float(full["epochs"]) == float(split["epochs"]) == 1.0
    # Four steps from the same start move the parameters further than one: the grad norms differ.
    assert float(full["grad_norm"]) != float(split["grad_norm"])


def test_chunks_inside_minibatches_give_the_same_update(tmp_path: Path) -> None:
    folder = _run_dir(tmp_path, "run")
    whole, _ = _one_update(folder, ppo_minibatches=2)
    chunked, _ = _one_update(folder, ppo_minibatches=2, ppo_chunk_episodes=1)
    for got, want in zip(jax.tree.leaves(chunked), jax.tree.leaves(whole), strict=True):
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-3, atol=1e-6)


def test_minibatches_that_do_not_divide_the_episodes_are_refused() -> None:
    with pytest.raises(ValueError, match="ppo_minibatches"):
        trainer.TrainConfig(rollout_episodes=6, ppo_minibatches=4)


def _movement_run(tmp_path: Path) -> trainer.Trainer:
    folder = _run_dir(tmp_path, "movement")
    config = trainer.read_config(folder / "config.yaml").model_copy(update={"stage": "movement"})
    return trainer.Trainer(folder, config, cloning=CLONING)


def test_behaviour_cloning_data_stops_each_episode_at_its_own_step_limit(tmp_path: Path) -> None:
    run = _movement_run(tmp_path)
    c = run.config
    env_state, _ = level0env.reset(jax.random.split(jax.random.key(c.seed + 2))[0], run._bc_env())
    limits = np.asarray(env_state.steps)
    assert limits.sum() < limits.size * run.env.steps
    features, actions, returns = run._bc_data()
    assert features.shape[0] == actions.shape[0] == returns.shape[0] == int(limits.sum())


def test_policy_played_cloning_data_stops_each_episode_at_its_own_step_limit(tmp_path: Path) -> None:
    run = _movement_run(tmp_path)
    c = run.config

    def limits_of(round_: int) -> np.ndarray:
        k_reset, _ = jax.random.split(jax.random.fold_in(jax.random.key(c.seed + 3), round_))
        return np.asarray(level0env.reset(k_reset, run._bc_env())[0].steps)

    # The first round whose episodes are not all full length, so the cut is visible.
    round_ = next(r for r in range(1, 50) if limits_of(r).sum() < limits_of(r).size * run.env.steps)
    limits = limits_of(round_)
    features, actions, returns = run._policy_data(run._initial().params, round_)
    assert features.shape[0] == actions.shape[0] == returns.shape[0] == int(limits.sum())


def test_ppo_counts_only_each_episodes_own_steps_without_rehearsal(tmp_path: Path) -> None:
    run = _movement_run(tmp_path)
    state = run._initial()
    env_state, obs = level0env.reset(jax.random.key(5), run.env)
    short = env_state._replace(steps=jax.numpy.full_like(env_state.steps, 3))
    key = jax.random.key(6)
    _, _, logged = run._ppo_step(state.params, state.opt_state, short, obs, key)
    rewards = run._collect(state.params, short, obs, key)[4]
    assert rewards.shape[0] == run.env.steps > 3
    np.testing.assert_allclose(float(logged["return"]), float(rewards[:3].sum(axis=0).mean()), rtol=1e-4)


def _short_limit_step(run: trainer.Trainer, limit: int, key: int = 6) -> dict[str, Any]:
    state = run._initial()
    env_state, obs = level0env.reset(jax.random.key(5), run.env)
    short = env_state._replace(steps=jax.numpy.full_like(env_state.steps, limit))
    return run._ppo_step(state.params, state.opt_state, short, obs, jax.random.key(key))[2]  # type: ignore[no-any-return]


def test_ppo_logs_the_samples_and_episode_length_inside_each_episodes_limit(tmp_path: Path) -> None:
    run = _movement_run(tmp_path)
    logged = _short_limit_step(run, 3)
    assert int(logged["samples"]) == 3 * run.env.batch
    assert float(logged["episode_length"]) == 3.0


def test_entropy_and_explained_variance_ignore_the_steps_after_each_limit(tmp_path: Path) -> None:
    run = _movement_run(tmp_path)
    chunked_run = trainer.Trainer(run.run_dir, run.config.model_copy(update={"ppo_chunk_episodes": 2}))
    state = run._initial()
    env_state, obs = level0env.reset(jax.random.key(5), run.env)
    short = env_state._replace(steps=jax.numpy.full_like(env_state.steps, 3))
    # One rollout for both: the chunk size must change the update's numbers, not the episodes it learns from.
    rollout = run._collect(state.params, short, obs, jax.random.key(6), run.env.steps)
    logs = [
        t._update(
            state.params, state.opt_state, lengths=short.steps, rollout=rollout, iteration=0, steps=run.env.steps
        )[2]
        for t in (run, chunked_run)
    ]
    for name in ("entropy", "explained_variance"):
        np.testing.assert_allclose(float(logs[1][name]), float(logs[0][name]), rtol=1e-3, atol=1e-5, err_msg=name)


def test_the_choice_entropy_averages_over_the_counted_samples_only() -> None:
    logits = jax.numpy.asarray([[0.0, 0.0], [5.0, -5.0], [9.0, 9.0]])
    log_std = jax.numpy.zeros(1)
    counted = trainer._entropy(logits[:1], log_std)
    masked = trainer._entropy(logits, log_std, jax.numpy.asarray([1.0, 0.0, 0.0]))
    np.testing.assert_allclose(float(masked), float(counted), rtol=1e-6)


def test_the_weighted_variance_ignores_samples_without_weight() -> None:
    values = jax.numpy.asarray([1.0, 3.0, 100.0])
    got = trainer._weighted_variance(values, jax.numpy.asarray([1.0, 1.0, 0.0]))
    np.testing.assert_allclose(float(got), 1.0, rtol=1e-6)


def test_the_exam_return_sums_each_episode_over_its_own_steps_only() -> None:
    rewards = jax.numpy.asarray([[1.0, 10.0], [2.0, 20.0], [4.0, 40.0], [8.0, 80.0]])
    played = level0env.Rollout(None, None, rewards, None, jax.numpy.asarray([2, 3]))  # type: ignore[arg-type]
    np.testing.assert_allclose(trainer.episode_returns(played), [3.0, 70.0])
    whole = level0env.Rollout(None, None, rewards, None)  # type: ignore[arg-type]
    np.testing.assert_allclose(trainer.episode_returns(whole), [15.0, 150.0])


def test_samples_played_counts_only_the_last_call_and_adds_up_across_calls(tmp_path: Path) -> None:
    run = trainer.Trainer(_run_dir(tmp_path, "run"))
    c = run.config
    base = jax.random.key(c.seed + 1)
    start, _, _ = run.train_steps(run._initial(), base, 1)  # every step is PPO
    most = 3 * c.rollout_episodes * run.env.steps

    first, _, _ = run.train_steps(start, base, 3)
    first_samples = int(run.samples_played)
    _, _, _ = run.train_steps(first, base, 3)
    second_samples = int(run.samples_played)
    run.train_steps(start, base, 6)
    together = int(run.samples_played)

    assert first_samples + second_samples == together  # a running total would give more
    assert 0 < first_samples <= most
    assert 0 < second_samples <= most


def _ppo_temp_bytes(folder: Path, episodes: int, chunk_episodes: int, **config: Any) -> int:
    """The compiled PPO iteration's (rollout and update) scratch memory for `episodes`, from abstract inputs, on
    maps whose tables are padded to a real map's size (a step reads them per episode)."""
    base = trainer.read_config(folder / "config.yaml").model_copy(update={**config})
    run = trainer.Trainer(
        folder, base.model_copy(update={"rollout_episodes": episodes, "ppo_chunk_episodes": chunk_episodes})
    )
    run.env = dataclasses.replace(run.env, batch=episodes, min_areas=600, min_degree=12)
    params, opt_state = jax.eval_shape(lambda: (run._initial().params, run._initial().opt_state))
    key = jax.eval_shape(lambda: jax.random.key(0))
    env_state, obs = jax.eval_shape(lambda k: level0env.reset(k, run.env), key)
    step = jax.jit(run._ppo)
    analysis = step.lower(params, opt_state, env_state, obs, key).compile().memory_analysis()
    assert analysis is not None
    return int(analysis.temp_size_in_bytes)


def test_a_ppo_iteration_scratch_memory_does_not_grow_with_the_episodes_at_a_chunk_size(tmp_path: Path) -> None:
    folder = _run_dir(tmp_path, "run")
    extra = {"rays": 32, "ladder_training": True}
    small, large = (_ppo_temp_bytes(folder, episodes, 8, **extra) for episodes in (32, 128))
    assert large <= 1.5 * small
    # Without chunks the maps' per-episode copies make the scratch memory grow with the batch (by 2.3 times for
    # 4 times the episodes since the step reads the nav ground in groups).
    whole_small, whole_large = (_ppo_temp_bytes(folder, episodes, 0, **extra) for episodes in (32, 128))
    assert whole_large > 2 * whole_small


@pytest.mark.parametrize("episodes", [6, 7])  # 7 is prime: slices of 3 with the last one filled up
def test_a_sliced_rollout_plays_each_slice_with_its_own_key(tmp_path: Path, episodes: int) -> None:
    folder = _run_dir(tmp_path, "run")
    base = trainer.read_config(folder / "config.yaml").model_copy(update={"rollout_episodes": episodes})
    run = trainer.Trainer(folder, base.model_copy(update={"ppo_chunk_episodes": 3}))
    params = run._initial().params
    env_state, obs = level0env.reset(jax.random.key(1), run.env)
    key = jax.random.key(2)
    got = run._collect(params, env_state, obs, key)
    assert got[0].shape[1] == episodes
    for index in range(-(-episodes // 3)):
        pick = np.minimum(np.arange(index * 3, index * 3 + 3), episodes - 1)
        state = level0env.episode_leaves(lambda a, pick=pick: a[pick], env_state)
        seen = jax.tree.map(lambda a, pick=pick: a[pick], obs)
        slice_key = jax.random.fold_in(jax.random.fold_in(key, trainer.SLICE_STREAM), index)
        shuffle_key = jax.random.fold_in(key, trainer.SHUFFLE_STREAM)
        assert not np.array_equal(jax.random.key_data(slice_key), jax.random.key_data(shuffle_key))
        want = run._collect_whole(params, state, seen, slice_key, None)
        valid = min(3, episodes - index * 3)
        for have, expected in zip(got, want, strict=True):
            np.testing.assert_allclose(
                np.asarray(have[:, index * 3 : index * 3 + valid]),
                np.asarray(expected[:, :valid]),
                rtol=1e-5,
                atol=1e-5,
            )


def test_a_run_with_the_episode_loadout_trains_on_the_weapon_and_armour_stat_vectors(tmp_path: Path) -> None:
    from mapgen.sim import fingerprint, weapon_stats  # noqa: PLC0415

    folder = tmp_path / "run"
    folder.mkdir()
    config = CONFIG.replace("ppo_iterations: 20", "ppo_iterations: 1")
    (folder / "config.yaml").write_text(config + "episode_loadout: true\n", encoding="utf-8")
    run = trainer.Trainer(folder)
    state = run._initial()
    state, _, _ = run.train_steps(state, jax.random.key(0), 3)
    width = trainer.feature_count(episode_loadout=True)
    assert width == trainer.feature_count() + len(weapon_stats.LAYOUT) + len(weapon_stats.ARMOUR_LAYOUT)
    assert fingerprint.level0_input_width(state.params) == width
    document = fingerprint.level0_fingerprint(run.config, state.params)
    assert document["layout"]["observation"]["weapon_stats"] == weapon_stats.fingerprint(weapon_stats.load())


def test_ppo_calls_look_the_map_tables_up_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = trainer.Trainer(_run_dir(tmp_path, "run"))
    base = jax.random.key(run.config.seed + 1)
    state, _, _ = run.train_steps(run._initial(), base, 1)
    lookups: list[int] = []
    real = level0env.map_tables

    def counted(env: Any) -> Any:
        lookups.append(1)
        return real(env)

    monkeypatch.setattr(level0env, "map_tables", counted)
    for _ in range(3):
        state, _, _ = run.train_steps(state, base, 2)
    assert len(lookups) <= 1
