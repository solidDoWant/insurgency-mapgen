"""Unit tests for unified-core NPC policy hooks, L0-L2 train_runner, and CLI backend wiring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen import cli
from mapgen.sim import level1run, level2stage, trainer
from mapgen.sim._trainer_config import TrainConfig
from mapgen.sim.core import (
    FLAT_ACTION_DIM,
    CoreLevel,
    CoreTrainConfig,
    CoreTrainResult,
    default_training_map_spec,
    make_level0_env_from_map_spec,
    make_level1_env_from_map_spec,
    make_level2_env_from_map_spec,
    scripted_sim_action,
    train_level0_core,
    train_level1_core,
    train_level2_core,
)


@pytest.fixture(scope="module")
def default_map_4() -> Any:
    return default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)


@pytest.mark.parametrize("level", ["level0", "level1", "level2"])
@pytest.mark.parametrize("use_jit", [False, True])
def test_npc_policy_hook_drives_non_controlled_agents_across_tiers(
    level: str,
    use_jit: bool,
    default_map_4: Any,
) -> None:
    """Non-controlled slots move when npc_policy=scripted_sim_action while controlled slot stays responsive."""
    spec = default_map_4
    batch_size = 2

    def _build(npc: Any) -> tuple[Any, Any, Any]:
        if level == "level0":
            return make_level0_env_from_map_spec(spec, batch_size=batch_size, controlled_agent=0, npc_policy=npc)
        if level == "level1":
            return make_level1_env_from_map_spec(
                spec, decision_stride=2, batch_size=batch_size, controlled_agent=0, npc_policy=npc
            )
        return make_level2_env_from_map_spec(
            spec, decision_stride=2, batch_size=batch_size, controlled_agent=0, npc_policy=npc
        )

    _, reset_idle, step_idle = _build(None)
    _, _reset_npc, step_npc = _build(scripted_sim_action)

    # Zero action for controlled agent 0; NPCs in slots 1..3 should diverge from idle when npc_policy is set.
    zero_action = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
    k_reset, k_step = jax.random.split(jax.random.key(7))

    if use_jit:
        state0, _ = jax.jit(reset_idle)(k_reset, spec.tables)
        next_idle, _ = jax.jit(step_idle)(k_step, state0, zero_action, spec.tables)
        next_npc, _ = jax.jit(step_npc)(k_step, state0, zero_action, spec.tables)
        vel_idle = next_idle.agents.vel[:, 1:, :2]
        vel_npc = next_npc.agents.vel[:, 1:, :2]
    else:
        with jax.disable_jit():
            state0, _ = reset_idle(k_reset, spec.tables)
            next_idle, _ = step_idle(k_step, state0, zero_action, spec.tables)
            next_npc, _ = step_npc(k_step, state0, zero_action, spec.tables)
            vel_idle = next_idle.agents.vel[:, 1:, :2]
            vel_npc = next_npc.agents.vel[:, 1:, :2]

    idle_np = np.asarray(vel_idle, dtype=np.float32)
    npc_np = np.asarray(vel_npc, dtype=np.float32)
    assert np.all(np.isfinite(npc_np))
    assert float(np.max(np.abs(npc_np - idle_np))) > 1e-3


@pytest.mark.parametrize("level", ["level0", "level1", "level2"])
def test_core_train_runner_executes_and_writes_artifacts(
    tmp_path: Path,
    level: str,
    default_map_4: Any,
) -> None:
    """Short L0/L1/L2 training runs complete on unified core and write run.json + metrics.jsonl."""
    run_dir = tmp_path / f"run_{level}"
    cfg = CoreTrainConfig(
        iterations=1,
        batch_size=2,
        horizon=2,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        decision_stride=1 if level == "level0" else 2,
        use_bf16=False,
        value_mode="popart",
        use_pfsp=(level == "level1"),
        use_her=(level == "level2"),
        seed=11,
    )
    if level == "level0":
        result = train_level0_core(default_map_4, run_dir, cfg)
    elif level == "level1":
        result = train_level1_core(default_map_4, run_dir, cfg)
    else:
        result = train_level2_core(default_map_4, run_dir, cfg)

    assert result.level == level
    assert result.steps_completed == 1
    assert result.run_info_path.is_file()
    assert result.metrics_path.is_file()

    run_info = json.loads(result.run_info_path.read_text(encoding="utf-8"))
    assert run_info["backend"] == "core"
    assert run_info["level"] == level
    assert run_info["npc_policy"] == "scripted_sim_action"

    lines = [json.loads(line) for line in result.metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[-1]["step"] == 1.0
    for key in ("policy_loss", "value_loss", "entropy", "mean_reward"):
        assert np.isfinite(lines[-1][key])
    if level == "level1":
        assert "pfsp_opponent_idx" in lines[-1]
    if level == "level2":
        assert "her_relabeled_frac" in lines[-1]


def test_train_config_sim_backend_field() -> None:
    """TrainConfig accepts core and legacy backends and defaults to legacy for backward compatibility."""
    assert TrainConfig().sim_backend == "legacy"
    assert TrainConfig(sim_backend="core").sim_backend == "core"
    assert TrainConfig(sim_backend="legacy").sim_backend == "legacy"


def test_cli_sim_calibrate_backend_parsing_and_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`mapgen sim calibrate` defaults to core GPU calibrator and supports --sim-backend legacy."""
    called: list[tuple[str, dict[str, Any]]] = []

    def fake_core_calibrate(map_specs: Any, engine_stats: Any, **kwargs: Any) -> dict[str, Any]:
        called.append(("core", kwargs))
        return {"elapsed_seconds": 0.1, "fit_maps": [], "held_out_maps": []}

    def fake_legacy_calibrate(inputs: Any, **kwargs: Any) -> dict[str, Any]:
        called.append(("legacy", kwargs))
        return {"suspect": False, "suspect_maps": []}

    from mapgen.sim.core import calibrator as core_cal  # noqa: PLC0415

    monkeypatch.setattr(core_cal, "discover_map_paths_from_cache", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(core_cal, "load_engine_dataset", lambda *args, **kwargs: {})
    monkeypatch.setattr(core_cal, "calibrate_maps_gpu", fake_core_calibrate)
    monkeypatch.setattr(cli, "load_inputs", lambda *_: [])
    monkeypatch.setattr(cli, "calibrate_maps", fake_legacy_calibrate)
    monkeypatch.setattr(cli, "write_report", lambda *_: None)
    monkeypatch.setattr(cli, "write_timing", lambda *_: None)
    monkeypatch.setattr(cli, "set_parallel_codegen", lambda: None)
    monkeypatch.setattr(cli, "set_command_buffers", lambda: None)

    engine = tmp_path / "engine"
    engine.mkdir()
    sim_cache = tmp_path / "cache"
    sim_cache.mkdir()
    out = tmp_path / "cal.json"

    # Default backend is core and forwards --fit-maps-at-once.
    rc_core = cli.main(
        ["sim", "calibrate", str(engine), "--sim-cache", str(sim_cache), "--fit-maps-at-once", "1", "--out", str(out)]
    )
    assert rc_core == 0
    assert called[-1][0] == "core"
    assert called[-1][1]["out_path"] == out
    assert called[-1][1]["fit_maps_at_once"] == 1

    # Explicit legacy backend routes to calibrate_maps.
    def fake_legacy_with_timing(inputs: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs["timing"]["fit_seconds"] = 0.0
        called.append(("legacy", kwargs))
        return {"suspect": False, "suspect_maps": []}

    monkeypatch.setattr(cli, "calibrate_maps", fake_legacy_with_timing)
    rc_legacy = cli.main(["sim", "calibrate", str(engine), "--sim-backend", "legacy", "--out", str(out)])
    assert rc_legacy == 0
    assert called[-1][0] == "legacy"


def test_cli_sim_train_backend_parsing_and_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`mapgen sim train` defaults to core train_runner and supports --sim-backend legacy."""
    dispatched: list[str] = []

    def _fake_result(level: CoreLevel, run_dir: Path) -> CoreTrainResult:
        return CoreTrainResult(
            level=level,
            run_dir=run_dir,
            steps_completed=1,
            final_metrics={"mean_reward": 0.0},
            run_info_path=run_dir / "run.json",
            metrics_path=run_dir / "metrics.jsonl",
            elapsed_seconds=0.01,
        )

    from mapgen.sim.core import train_runner  # noqa: PLC0415

    monkeypatch.setattr(
        train_runner,
        "train_level0_core",
        lambda maps, run_dir, cfg: dispatched.append("core:level0") or _fake_result("level0", run_dir),
    )
    monkeypatch.setattr(
        train_runner,
        "train_level1_core",
        lambda maps, run_dir, cfg: dispatched.append("core:level1") or _fake_result("level1", run_dir),
    )
    monkeypatch.setattr(
        train_runner,
        "train_level2_core",
        lambda maps, run_dir, cfg: dispatched.append("core:level2") or _fake_result("level2", run_dir),
    )
    monkeypatch.setattr(trainer, "train", lambda run_dir, config=None: dispatched.append("legacy:level0") or 1)
    monkeypatch.setattr(cli, "_require_checks", lambda run_dir, curriculum: None)

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("seed: 1\nppo_iterations: 1\nrollout_episodes: 2\n", encoding="utf-8")

    # Default backend is core (level 0).
    assert cli.main(["sim", "train", "--config", str(cfg_path), "--run-dir", str(tmp_path / "r0")]) == 0
    assert dispatched[-1] == "core:level0"

    # Legacy backend routes to trainer.train.
    legacy_cmd = [
        "sim",
        "train",
        "--sim-backend",
        "legacy",
        "--config",
        str(cfg_path),
        "--run-dir",
        str(tmp_path / "rl"),
    ]
    assert cli.main(legacy_cmd) == 0
    assert dispatched[-1] == "legacy:level0"

    # level1run and level2stage expose core backend hooks.
    l1_cfg = tmp_path / "l1.yaml"
    l1_cfg.write_text(
        "seed: 1\ncurriculum: level1\nppo_iterations: 1\nrollout_episodes: 2\nlevel1:\n  combat: false\n",
        encoding="utf-8",
    )
    res_l1 = level1run.train_level1(tmp_path / "l1_run", config=l1_cfg, sim_backend="core")
    assert not res_l1.stopped
    assert dispatched[-1] == "core:level1"

    res_l2 = level2stage.train_level2_stage(
        tmp_path / "l2_run", TrainConfig(seed=1, ppo_iterations=1, rollout_episodes=2), sim_backend="core"
    )
    assert res_l2.level == "level2"
    assert dispatched[-1] == "core:level2"


def test_train_runner_resolve_map_spec_passes_sim_cache_parent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Loading a SimMap from disk in train_runner passes sim_cache=path.parent to map_spec_from_simmap."""
    from mapgen.sim.core import train_runner  # noqa: PLC0415

    cache_dir = tmp_path / "sim_cache"
    cache_dir.mkdir()
    simmap_path = cache_dir / "demo.simmap.json"
    simmap_path.write_text("{}", encoding="utf-8")

    sentinel_map = object()
    captured: dict[str, Any] = {}

    def fake_read_sim_map(path: Path) -> Any:
        captured["read_path"] = path
        return sentinel_map

    def fake_map_spec_from_simmap(sim_map: Any, **kwargs: Any) -> Any:
        captured["sim_map"] = sim_map
        captured["kwargs"] = kwargs
        return default_training_map_spec(num_agents=kwargs["num_agents"], num_rays=kwargs["num_rays"])

    monkeypatch.setattr(train_runner, "read_sim_map", fake_read_sim_map)
    monkeypatch.setattr(train_runner, "map_spec_from_simmap", fake_map_spec_from_simmap)

    specs = train_runner._resolve_map_specs(simmap_path, num_agents=4, num_rays=8, enable_rays=True)
    assert len(specs) == 1
    assert captured["read_path"] == simmap_path
    assert captured["sim_map"] is sentinel_map
    assert captured["kwargs"]["sim_cache"] == cache_dir
    assert specs[0].map_name == "synthetic_arena"
