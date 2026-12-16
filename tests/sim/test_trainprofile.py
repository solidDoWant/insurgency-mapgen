"""The PPO step profile: one JSON line per batch size, with every part, the rates and nothing written."""

import contextlib
import json
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import jax
import pytest

from mapgen.cli import main
from mapgen.sim import level0env, trainprofile
from mapgen.sim.trainer import TrainConfig, Trainer
from mapgen.sim.trainprofile import TRACE_MAX_EPISODES

CONFIG = """seed: 3
hidden: 8
bc_steps: 2
bc_episodes: 4
bc_batch: 32
ppo_iterations: 2
rollout_episodes: 4
ppo_epochs: 2
episode_seconds: 1.0
exam_episodes: 4
"""


def test_the_profile_prints_each_part_and_rate_for_each_batch_size(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG, encoding="utf-8")
    assert main(["sim", "train-profile", "--config", str(config), "--steps", "2", "--rollout-episodes", "4"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["rollout_episodes"] for row in rows] == [4]
    for row in rows:
        assert set(row["seconds_per_part"]) == {
            "reset",
            "rollout",
            "advantages_and_updates",
            "log_pull",
            "checkpoint_bytes",
        }
        assert row["steps_per_second"] > 0
        assert row["one_call_per_step_steps_per_second"] == "skipped"
        assert row["samples_per_second"] == pytest.approx(
            row["steps_per_second"] * row["rollout_episodes"] * 10, rel=1e-2
        )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yaml"]


def test_the_profile_refuses_zero_steps(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG, encoding="utf-8")
    assert main(["sim", "train-profile", "--config", str(config), "--steps", "0"]) == 2


def test_a_fused_trace_holds_only_the_fused_training_calls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG, encoding="utf-8")
    tracing = [False]
    traced: list[str] = []

    @contextlib.contextmanager
    def trace(folder: str, **_: Any) -> Iterator[None]:
        tracing[0] = True
        yield
        tracing[0] = False

    def watched(name: str, call: Callable[..., Any]) -> Callable[..., Any]:
        def run(*args: Any, **kwargs: Any) -> Any:
            if tracing[0]:
                traced.append(name)
            return call(*args, **kwargs)

        return run

    monkeypatch.setattr(jax.profiler, "trace", trace)
    monkeypatch.setattr(Trainer, "train_steps", watched("train_steps", Trainer.train_steps))
    monkeypatch.setattr(Trainer, "_collect", watched("_collect", Trainer._collect))
    monkeypatch.setattr(level0env, "reset", watched("reset", level0env.reset))
    monkeypatch.setattr(trainprofile, "profile", watched("profile", trainprofile.profile))
    folder = tmp_path / "traces"
    assert (
        main(["sim", "train-profile", "--config", str(config), "--trace-fused", "3", "--trace-dir", str(folder)]) == 0
    )
    assert traced == ["train_steps"]
    row = json.loads(capsys.readouterr().out)
    assert (row["rollout_episodes"], row["traced_steps"]) == (4, 3)


def test_a_fused_trace_writes_the_device_trace(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG, encoding="utf-8")
    folder = tmp_path / "traces"
    assert (
        main(["sim", "train-profile", "--config", str(config), "--trace-fused", "1", "--trace-dir", str(folder)]) == 0
    )
    assert list((folder / "4").rglob("*.xplane.pb"))


@pytest.mark.parametrize(("episodes", "status"), [(TRACE_MAX_EPISODES, None), (TRACE_MAX_EPISODES + 1, 2)])
def test_a_fused_trace_refuses_more_than_its_episode_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, episodes: int, status: int | None
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG, encoding="utf-8")
    calls: list[int] = []

    def trace_fused(c: TrainConfig, steps: int, folder: Path) -> dict[str, Any]:
        calls.append(c.rollout_episodes)
        return {"ok": True}

    monkeypatch.setattr(trainprofile, "trace_fused", trace_fused)
    arguments = ["sim", "train-profile", "--config", str(config), "--rollout-episodes", str(episodes)]
    code = main([*arguments, "--trace-fused", "1", "--trace-dir", str(tmp_path / "t")])
    assert code == (status or 0)
    assert calls == ([] if status else [episodes])


def test_a_fused_trace_of_too_many_episodes_is_refused_before_it_runs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at most"):
        trainprofile.trace_fused(TrainConfig(rollout_episodes=TRACE_MAX_EPISODES + 1), 1, tmp_path / "u")
    assert not (tmp_path / "u").exists()


def test_a_fused_trace_needs_its_folder(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG, encoding="utf-8")
    assert main(["sim", "train-profile", "--config", str(config), "--trace-fused", "1"]) == 2
    assert main(["sim", "train-profile", "--config", str(config), "--trace-fused", "0", "--trace-dir", "t"]) == 2


def _live_bytes() -> int:
    return sum(a.nbytes for a in jax.live_arrays())  # type: ignore[no-untyped-call]


def test_the_profile_reads_the_region_cache_of_the_run_folder(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config = TrainConfig()
    assert trainprofile.region_cache_for(config, config_file, None) is None
    (tmp_path / "regions").mkdir()
    assert trainprofile.region_cache_for(config, config_file, None) == tmp_path / "regions"
    own = config.model_copy(update={"region_cache": str(tmp_path / "shared")})
    assert trainprofile.region_cache_for(own, config_file, None) == tmp_path / "shared"
    assert trainprofile.region_cache_for(own, config_file, tmp_path / "given") == tmp_path / "given"


def test_the_profile_command_passes_the_region_cache_to_the_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG, encoding="utf-8")
    (tmp_path / "regions").mkdir()
    caches: list[str | None] = []

    def profile(c: TrainConfig, steps: int, *, one_call_per_step: bool = False) -> dict[str, Any]:
        caches.append(c.region_cache)
        return {"ok": True}

    monkeypatch.setattr(trainprofile, "profile", profile)
    assert main(["sim", "train-profile", "--config", str(config)]) == 0
    assert caches == [str(tmp_path / "regions")]


def test_the_profile_logs_each_setup_phase_to_standard_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG, encoding="utf-8")
    assert main(["sim", "train-profile", "--config", str(config), "--steps", "2"]) == 0
    captured = capsys.readouterr()
    lines = captured.err.splitlines()
    for phase in (
        "trainer build",
        "warm start and compile step",
        "timing: steps in one call",
        "timing: rollout",
    ):
        assert any(line.startswith("train-profile: ") and phase in line and " done in " in line for line in lines)
    assert all(json.loads(line) for line in captured.out.splitlines())


def test_the_per_step_timing_runs_only_when_asked_for(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG, encoding="utf-8")
    assert main(["sim", "train-profile", "--config", str(config), "--steps", "2", "--one-call-per-step"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["one_call_per_step_steps_per_second"] > 0
    assert "timing: one call per step done" in captured.err


def test_the_profile_reads_the_region_cache_shared_by_the_runs(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "one"
    run.mkdir(parents=True)
    config_file = run / "config.yaml"
    assert trainprofile.region_cache_for(TrainConfig(), config_file, None) is None
    (tmp_path / "runs" / "regions").mkdir()
    assert trainprofile.region_cache_for(TrainConfig(), config_file, None) == tmp_path / "runs" / "regions"


def test_each_part_holds_one_batch_of_episodes_at_most_and_a_new_one_is_made_only_when_none_is_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episodes = 7  # a leading size no other array of the trainer has
    config = TrainConfig(seed=3, hidden=8, bc_steps=2, rollout_episodes=episodes, episode_seconds=1.0)
    with tempfile.TemporaryDirectory() as folder:
        trainer = Trainer(Path(folder), config.model_copy(update={"bc_steps": 1}))
    state = trainer._initial()
    env_state, obs = level0env.reset(jax.random.key(0), trainer.env)
    batch = sum(a.nbytes for a in jax.tree_util.tree_leaves((env_state, obs)))
    del env_state, obs
    jax.clear_caches()  # type: ignore[no-untyped-call]

    def batch_sized() -> list[Any]:
        return [a for a in jax.live_arrays() if a.shape[:1] == (episodes,)]  # type: ignore[no-untyped-call]

    # Live arrays belong to the whole test process: arrays that earlier tests keep alive are not the profile's
    # batches, so only arrays made after this point are counted.
    earlier = batch_sized()  # kept alive to the end, so no new array reuses one of their ids
    before = {id(a) for a in earlier}
    alive: list[int] = []
    seen: list[int] = []
    real_reset = level0env.reset
    real_seconds = trainprofile._seconds

    def watched_reset(key: Any, env: Any, *rest: Any) -> Any:
        alive.append(len([a for a in batch_sized() if id(a) not in before]))
        return real_reset(key, env, *rest)

    def watched_seconds(run: Callable[[], Any], repeat: int) -> float:
        jax.block_until_ready(run())  # type: ignore[no-untyped-call]
        seen.append(_live_bytes())
        return real_seconds(run, repeat)

    monkeypatch.setattr(level0env, "reset", watched_reset)
    monkeypatch.setattr(trainprofile, "_seconds", watched_seconds)
    trainprofile.profile(config, 1, one_call_per_step=True)
    state_bytes = sum(a.nbytes for a in jax.tree_util.tree_leaves((state.params, state.opt_state)))
    assert alive
    assert max(alive) == 0
    # seen: the whole-run rates, the per-step rate, then reset, rollout, iteration, log pull, checkpoint bytes.
    idle = seen[3]
    assert max(seen[4:6]) - idle <= batch  # the rollout and the iteration hold one batch of episodes
    assert max(seen[6:]) - idle <= state_bytes  # the parts after the iteration hold none


def test_a_per_step_timing_that_does_not_fit_is_reported_before_it_runs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = TrainConfig(seed=3, hidden=8, bc_steps=2, rollout_episodes=2, episode_seconds=0.5)
    monkeypatch.setattr(trainprofile, "_free_device_bytes", lambda: 1)
    row = trainprofile.profile(config, 1, one_call_per_step=True)
    assert row["one_call_per_step_steps_per_second"] == "out_of_memory"
    assert row["steps_per_second"] > 0
    err = capsys.readouterr().err
    assert "does not fit" in err
    assert "ran out of device memory" not in err  # it was known before the step ran


def test_the_profile_prints_one_row_for_each_batch_size_smallest_first(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG, encoding="utf-8")
    sized: list[int] = []

    def fake(config: TrainConfig, steps: int, *, one_call_per_step: bool = False) -> dict[str, Any]:
        sized.append(config.rollout_episodes)
        return {"rollout_episodes": config.rollout_episodes, "steps": steps}

    monkeypatch.setattr(trainprofile, "profile", fake)
    assert main(["sim", "train-profile", "--config", str(config), "--steps", "2", "--rollout-episodes", "8", "4"]) == 0
    assert sized == [4, 8]
    assert [json.loads(line)["rollout_episodes"] for line in capsys.readouterr().out.splitlines()] == [4, 8]
