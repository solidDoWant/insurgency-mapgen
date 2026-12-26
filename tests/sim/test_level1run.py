"""`mapgen sim train` with `curriculum: level1`: the same files as calling the trainer directly, resume, and memory."""

from __future__ import annotations

import functools
import json
import os
import signal
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest
from flax import serialization

from mapgen.cli import main
from mapgen.geometry.collision import CollisionMesh, load_collision_mesh
from mapgen.report import dashboard, site
from mapgen.sim import explosives, heartbeat, level1exam, level1run, level1trainer, level2pin
from mapgen.sim import regions as regions_module
from mapgen.sim.curriculum import LEVEL1_1V1
from mapgen.sim.explosive_use import ExplosiveFeatures
from mapgen.sim.league import LeagueConfig
from mapgen.sim.level1env import Level1Config
from mapgen.sim.level1trainer import RESUME_FILE, Level1TrainConfig, train
from mapgen.sim.map import SimMap
from mapgen.sim.regions import RegionSource
from mapgen.sim.trainer import TrainerError, read_config
from tests.sim.support import load_world
from tests.sim.test_level1pinnedlevel0 import _checkpoint

pytestmark = [pytest.mark.slow_bench, pytest.mark.xdist_group("level1trainer")]

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
LEVEL1 = {"rounds": 2, "episode_seconds": 1.0, "area_rows": 6, "kit_stats": True}
TRAINER = {
    "seed": 5,
    "iterations": 2,
    "episodes_per_iteration": 2,
    "checkpoint_every": 1,
    "league": {"pool_size": 2},
}
MESH = load_collision_mesh(BSP)


@functools.cache
def _sim() -> SimMap:
    return load_world(BSP)


@functools.cache
def _source() -> RegionSource:
    return RegionSource(_sim(), MESH)


@pytest.fixture(autouse=True)
def _sources(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(level1run, "shared_sources", lambda *_a, **_k: {"fixture_checkpoint": _source()})


def _config(folder: Path, **extra: Any) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "config.yaml"
    document = {
        "curriculum": "level1",
        "region_files": str(folder),
        "region_count": 2,
        "level1": {**LEVEL1, **TRAINER},
        **extra,
    }
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _files(run: Path) -> dict[str, bytes]:
    skip = {
        "heartbeat.json",
        "starts.jsonl",
        "train.pid",
        "phase.json",
        "peak_memory.json",
        "timing.jsonl",
        "stages.json",
        "run.json",
    }
    return {
        p.relative_to(run).as_posix(): p.read_bytes()
        for p in sorted(run.rglob("*"))
        if p.is_file() and p.name not in skip and p.name != "config.yaml"
    }


def _direct(run: Path, config_path: Path) -> None:
    regions = level1run.training_regions(read_config(config_path), 5)
    tables = {id(sim): explosives.build_tables(sim, MESH) for sim, _ in regions}
    # The command draws the kits unless its config says otherwise.
    level1 = Level1Config(
        stage=LEVEL1_1V1.stage, rounds=2, episode_seconds=1.0, area_rows=6, kit_stats=True, drawn_kits=True
    )
    config = Level1TrainConfig(
        seed=5,
        iterations=2,
        episodes_per_iteration=2,
        checkpoint_every=1,
        league=LeagueConfig(pool_size=2),
    )
    train([sim for sim, _ in regions], level1, config, run, tables_for=lambda sim: tables[id(sim)])


def test_the_command_writes_the_files_of_a_direct_run(tmp_path: Path) -> None:
    config = _config(tmp_path / "cli")
    assert main(["sim", "train", "--sim-backend", "legacy", "--config", str(config)]) == 0
    _direct(tmp_path / "direct", config)
    cli, direct = _files(tmp_path / "cli"), _files(tmp_path / "direct")
    assert sorted(cli) == sorted(direct)
    assert "checkpoints/level1-00002.msgpack" in cli
    for name in cli:
        assert cli[name] == direct[name], name
    assert (tmp_path / "cli" / "train.pid").is_file()
    assert (tmp_path / "cli" / "heartbeat.json").is_file()


def test_the_command_resumes_a_stopped_run_to_the_bytes_of_an_unbroken_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unbroken = tmp_path / "unbroken"
    assert main(["sim", "train", "--sim-backend", "legacy", "--config", str(_config(unbroken))]) == 0
    broken = tmp_path / "broken"
    config = _config(broken)
    stop = threading.Event()
    real = level1trainer._update

    def update(net: Any, loss: Any, *args: Any) -> Any:
        if loss is level1trainer._ppo_loss:
            stop.set()  # the stop arrives during the first update
        return real(net, loss, *args)

    monkeypatch.setattr(level1trainer, "_update", update)
    first = level1run.train_level1(broken, config=config, stop=stop)
    assert first.stopped
    assert (broken / RESUME_FILE).is_file()
    assert main(["sim", "train", "--sim-backend", "legacy", "--config", str(config)]) == 0
    resumed, whole = _files(broken), _files(unbroken)
    assert sorted(resumed) == sorted(whole)
    for name in whole:
        assert resumed[name] == whole[name], name


def _fake_peak(monkeypatch: pytest.MonkeyPatch) -> None:
    peak = {"value": 100}
    real = level1trainer._update

    def update(net: Any, loss: Any, *args: Any) -> Any:
        if loss is level1trainer._ppo_loss:
            peak["value"] = 5000  # the peak rises only in the PPO update
        return real(net, loss, *args)

    monkeypatch.setattr(level1trainer, "_update", update)
    monkeypatch.setattr(level1run, "device_memory_stats", lambda: {"peak_bytes_in_use": peak["value"]})


def test_the_run_writes_the_peak_memory_read_after_the_update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_peak(monkeypatch)
    config = _config(tmp_path, memory_every=1)
    assert main(["sim", "train", "--sim-backend", "legacy", "--config", str(config)]) == 0
    peak = json.loads((tmp_path / "peak_memory.json").read_text())
    assert peak["schema"] == "level1_peak_memory"
    assert peak["iteration"] == 1
    assert peak["device"] == {"peak_bytes_in_use": 5000}
    lines = [json.loads(x) for x in (tmp_path / "timing.jsonl").read_text().splitlines()]
    memory = [x for x in lines if x.get("phase") == "memory"]
    assert [x["step"] for x in memory] == [0, 1]
    assert all(x["peak_bytes_in_use"] == 5000 for x in memory)


def test_a_config_can_turn_the_heads_on() -> None:
    level1, _ = level1run.settings_of({"kit_stats": True, "heads": True, "urgency": True, "contract": False})
    assert level1.heads
    assert level1.urgency


def test_an_unknown_level1_key_is_refused(tmp_path: Path) -> None:
    path = _config(tmp_path)
    document = json.loads(path.read_text())
    document["level1"]["bc_epoch"] = 3
    path.write_text(json.dumps(document))
    with pytest.raises(TrainerError, match=r"unknown keys.*bc_epoch"):
        level1run.settings_of(document["level1"])
    assert main(["sim", "train", "--sim-backend", "legacy", "--config", str(path)]) == 2


def test_level1_settings_need_the_level1_curriculum(tmp_path: Path) -> None:
    path = _config(tmp_path, curriculum="level0", fixed_weapon=True)
    with pytest.raises(TrainerError, match="curriculum: level1"):
        read_config(path)


def test_the_trainer_plays_sampled_regions_not_whole_maps(tmp_path: Path) -> None:
    config = read_config(_config(tmp_path, region_count=3))
    regions = level1run.training_regions(config, 5)
    assert len(regions) == 3
    for sim, source in regions:
        assert source is _source()
        assert sim.map_name.startswith(f"{_sim().map_name}@")  # a region of the map, named by its anchor
        assert {a.id for a in sim.areas} <= {a.id for a in _sim().areas}


def test_a_region_cache_keeps_the_sampled_regions(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    config = read_config(_config(tmp_path, region_cache=str(cache)))
    level1run.training_regions(config, 11)
    assert len(list(cache.glob("regions-*.json"))) == 1


def test_a_stage_without_explosives_builds_no_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[SimMap] = []
    real = explosives.build_tables

    def counting(sim: SimMap, mesh: CollisionMesh, targets: Any = None) -> explosives.ExplosiveTables:
        built.append(sim)
        return real(sim, mesh, targets)

    monkeypatch.setattr(level1run, "build_tables", counting)
    regions = [(_sim(), _source())]
    features = replace(LEVEL1_1V1.stage.features, explosives=ExplosiveFeatures(), flash=False)
    off = Level1Config(stage=replace(LEVEL1_1V1.stage, features=features), area_rows=6)
    assert level1run.explosive_tables_for(off, regions)(_sim()) is None
    assert built == []
    on = Level1Config(stage=LEVEL1_1V1.stage, area_rows=6)
    tables = level1run.explosive_tables_for(on, regions)
    assert tables(_sim()) is tables(_sim())
    assert built == [_sim()]  # built once for the region, on the first ask


def test_sigterm_stops_the_run_and_the_heartbeat_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = level1trainer._update

    def update(net: Any, loss: Any, *args: Any) -> Any:
        if loss is level1trainer._ppo_loss:
            os.kill(os.getpid(), signal.SIGTERM)
        return real(net, loss, *args)

    monkeypatch.setattr(level1trainer, "_update", update)
    result = level1run.train_level1(tmp_path, config=_config(tmp_path))
    assert result.stopped
    assert (tmp_path / RESUME_FILE).is_file()
    beat = json.loads((tmp_path / "heartbeat.json").read_text())
    assert beat["state"] == "stopped"
    assert beat["reason"] == level1run.STOPPED


def test_the_dashboard_of_a_level1_run_shows_its_metric_curves_and_league(tmp_path: Path) -> None:
    run = tmp_path / "run"
    assert main(["sim", "train", "--sim-backend", "legacy", "--config", str(_config(run))]) == 0
    page = dashboard.dashboard_html(run)
    for metric in ("policy_loss", "value_loss", "entropy"):
        assert f"<title>{metric}" in page or f">{metric}<" in page, metric
    summary = site.build_pages(site._load(run, tmp_path / "site"))
    stage_page = summary[f"stage-{site.slug(LEVEL1_1V1.name)}.html"]
    assert "Does the league cycle?" in stage_page
    # The opponents are drawn per episode, so which pool members a short run played is not fixed: the page lists
    # those the run recorded.
    played = {m for row in json.loads((run / "exams" / "league.json").read_text())["history"] for m in row["win_rate"]}
    assert played
    for member in played:
        assert f"<th>{member}</th>" in stage_page


def test_the_live_stage_list_shows_what_a_real_level1_run_does(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    name = LEVEL1_1V1.name
    seen: list[tuple[str, str, str | None]] = []
    real = heartbeat.Heartbeat.set_phase

    def record(self: heartbeat.Heartbeat, stage: str, phase: str, step: int, part: str | None = None) -> None:
        real(self, stage, phase, step, part)
        status = site.paused_status(tmp_path, json.loads((tmp_path / "stages.json").read_text()))
        entry = status["stages"][stage]
        seen.append((phase, entry["state"], entry.get("activity")))

    monkeypatch.setattr(heartbeat.Heartbeat, "set_phase", record)
    level1run.train_level1(tmp_path, config=_config(tmp_path))
    assert seen == [
        ("setup", "training", "setting up, 0 s"),
        ("training", "training", "training"),
        ("training", "training", "training"),
        ("training", "training", "training"),
    ]
    document = json.loads((tmp_path / "phase.json").read_text())
    assert (document["stage"], document["phase"], document["step"]) == (name, "training", 2)
    assert json.loads((tmp_path / "stages.json").read_text())["stages"] == {name: {"state": "passed"}}


def _stage_state(run: Path) -> dict[str, Any]:
    stages: dict[str, dict[str, Any]] = json.loads((run / "stages.json").read_text())["stages"]
    return stages[LEVEL1_1V1.name]


def test_a_training_run_that_fails_marks_the_stage_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise level1trainer.Level1TrainError("the run failed")

    monkeypatch.setattr(level1trainer, "run_league_training", fail)
    with pytest.raises(TrainerError, match="the run failed"):
        level1run.train_level1(tmp_path, config=_config(tmp_path))
    assert _stage_state(tmp_path) == {"state": "failed"}


@pytest.mark.parametrize("key", sorted(level1run.REMOVED_KEYS))
def test_a_removed_warm_start_key_is_refused_by_name(tmp_path: Path, key: str) -> None:
    path = _config(tmp_path)
    document = json.loads(path.read_text())
    document["level1"][key] = 2
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(TrainerError, match=rf"{key}.*warm start was removed"):
        level1run.train_level1(tmp_path, config=path)
    assert main(["sim", "train", "--sim-backend", "legacy", "--config", str(path)]) == 2


def test_the_removed_bullet_damage_key_is_refused_by_name(tmp_path: Path) -> None:
    path = _config(tmp_path)
    document = json.loads(path.read_text())
    document["level1"]["bullet_damage"] = True
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(TrainerError, match=r"removed key bullet_damage: bullet damage is always on with combat"):
        level1run.train_level1(tmp_path, config=path)


def test_a_run_without_removed_keys_writes_no_warm_start_checkpoint(tmp_path: Path) -> None:
    assert main(["sim", "train", "--sim-backend", "legacy", "--config", str(_config(tmp_path))]) == 0
    written = {p.name for p in (tmp_path / "checkpoints").iterdir()}
    assert not [n for n in written if "warm_start" in n]
    assert "level1-00002.msgpack" in written
    phases = {json.loads(x)["phase"] for x in (tmp_path / "metrics.jsonl").read_text().splitlines()}
    assert phases == {"ppo"}


def test_a_refused_configuration_does_not_mark_the_stage_failed(tmp_path: Path) -> None:
    path = _config(tmp_path)
    document = json.loads(path.read_text())
    document["level1"]["area_rows"] = 0
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(TrainerError, match="area_rows"):
        level1run.train_level1(tmp_path, config=path)
    assert _stage_state(tmp_path) == {"state": "training"}


def test_a_stopped_run_keeps_its_stage_training_at_the_step_it_reached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = threading.Event()
    real = level1trainer._update

    def update(net: Any, loss: Any, *args: Any) -> Any:
        if loss is level1trainer._ppo_loss:
            stop.set()
        return real(net, loss, *args)

    monkeypatch.setattr(level1trainer, "_update", update)
    assert level1run.train_level1(tmp_path, config=_config(tmp_path), stop=stop).stopped
    assert _stage_state(tmp_path) == {"state": "training"}
    document = json.loads((tmp_path / "stages.json").read_text())
    assert document["step"] == 1
    assert json.loads((tmp_path / "phase.json").read_text())["step"] == 1


def test_a_resumed_run_writes_its_resumed_step_before_the_first_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = threading.Event()
    real = level1trainer._update

    def update(net: Any, loss: Any, *args: Any) -> Any:
        if loss is level1trainer._ppo_loss:
            stop.set()
        return real(net, loss, *args)

    monkeypatch.setattr(level1trainer, "_update", update)
    config = _config(tmp_path)
    assert level1run.train_level1(tmp_path, config=config, stop=stop).stopped
    written: list[int] = []
    real_write = level1run._write_stage_state

    def record(run: Path, stage: str, state: str, step: int) -> None:
        written.append(step)
        real_write(run, stage, state, step)

    monkeypatch.setattr(level1run, "_write_stage_state", record)
    seen: list[tuple[str, int]] = []
    real_phase = heartbeat.Heartbeat.set_phase

    def phase(self: heartbeat.Heartbeat, stage: str, name: str, step: int, part: str | None = None) -> None:
        real_phase(self, stage, name, step, part)
        if not seen:
            document = json.loads((tmp_path / "phase.json").read_text())
            seen.append((document["phase"], document["step"]))

    monkeypatch.setattr(heartbeat.Heartbeat, "set_phase", phase)
    level1run.train_level1(tmp_path, config=config)
    assert seen == [("setup", 1)]  # before the first update
    assert written[0] == 1
    assert 0 not in written


def test_the_fire_settings_of_the_level1_mapping_reach_the_environment() -> None:
    environment, train_settings = level1run.settings_of(
        {"kit_stats": True, "fire_rows": True, "scripted_fire": False, "rounds": 2}
    )
    assert environment.fire_rows is True
    assert environment.scripted_fire is False
    assert train_settings == Level1TrainConfig()


def test_the_level_0_state_setting_of_the_level1_mapping_reaches_the_environment() -> None:
    environment, _ = level1run.settings_of({"kit_stats": True, "heads": True, "level0_state": True, "rounds": 2})
    assert environment.level0_state is True


def test_the_lives_and_team_count_settings_of_the_level1_mapping_reach_the_environment() -> None:
    environment, train_settings = level1run.settings_of(
        {"kit_stats": True, "respawn_lives": True, "team_counts": True, "rounds": 2}
    )
    assert environment.respawn_lives is True
    assert environment.team_counts is True
    assert train_settings == Level1TrainConfig()


def _small_exam(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real exam with fewer games, so a test finishes."""
    real = level1exam.run
    monkeypatch.setattr(level1exam, "run", lambda *a, **k: real(*a, **{**k, "episodes": 2, "elo_games": 2}))  # ty: ignore[invalid-argument-type]
    # The one fixture map is a training map; the exam plays its regions as hold-out ones.
    sampler = regions_module.sample_regions
    monkeypatch.setattr(regions_module, "sample_regions", lambda *a, **k: sampler(*a, **{**k, "holdout": False}))  # ty: ignore[invalid-argument-type]


def _trained_run(folder: Path) -> Path:
    config = _config(folder)
    assert main(["sim", "train", "--sim-backend", "legacy", "--config", str(config)]) == 0
    return sorted((folder / "checkpoints").glob("level1-*.msgpack"))[-1]


def test_the_exam_of_a_checkpoint_plays_the_scripted_level0_and_writes_its_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _small_exam(monkeypatch)
    checkpoint = _trained_run(tmp_path)
    level2pin.examine_level1(checkpoint)
    report = json.loads((tmp_path / "exams" / level1exam.RESULTS_NAME).read_text(encoding="utf-8"))
    for skill, entries in report["observations"].items():
        for name in ("misses", "grenade_landing", "intent_error"):
            assert "not_measured" not in entries[name], (skill, name)
    # The next checkpoint's exam reads this report as the earlier one.
    assert level2pin.previous_observations(tmp_path) == report["observations"]


def test_the_exam_of_a_checkpoint_plays_its_elo_games_in_workers_with_a_maker_for_every_player(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _small_exam(monkeypatch)
    monkeypatch.setenv("MAPGEN_WARM_WORKERS", "2")
    seen: dict[str, Any] = {}
    small = level1exam.run

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.update(workers=kwargs["elo_workers"], names=sorted(kwargs["elo_makers"]))
        seen["params"] = {n: m.args[0] for n, m in kwargs["elo_makers"].items() if hasattr(m, "args") and m.args}
        return small(*args, **kwargs)

    checkpoint = _trained_run(tmp_path)
    monkeypatch.setattr(level1exam, "run", spy)
    level2pin.examine_level1(checkpoint)
    assert (seen["workers"], seen["names"]) == (2, ["checkpoint", "initial_policy", "scripted_benchmark"])
    # The pool's initial policy is the seeded initialization, not the trained checkpoint.
    trained, initial = (jax.tree.leaves(seen["params"][n]) for n in ("checkpoint", "initial_policy"))
    assert len(trained) == len(initial)
    assert any(not np.array_equal(a, b) for a, b in zip(trained, initial, strict=True))
    report = json.loads((tmp_path / "exams" / level1exam.RESULTS_NAME).read_text(encoding="utf-8"))
    assert set(report["elo"]) == {"checkpoint", "scripted_benchmark", "initial_policy"}


def _pinned_level0_run(folder: Path, level0: Path) -> Path:
    """A level-1 run folder whose config pins a level-0 checkpoint (built by `_checkpoint` under `level0`) whose
    run's last level-0 exam gives the scripted controller a path error of 0, so any intent error is over the limit."""
    spec = _checkpoint(level0, 1.0, False)
    assert spec.path is not None
    exams = [{"stage": "movement", "step": 1, "holdout": {"scripted": {"path_error": 0.0}}}]
    (spec.path.parent.parent / "exams.json").write_text(json.dumps({"exams": exams}), encoding="utf-8")
    config = _config(folder)
    document = json.loads(config.read_text(encoding="utf-8"))
    document["level1"].update(level0={"path": str(spec.path), "sha256": spec.sha256})
    config.write_text(json.dumps(document), encoding="utf-8")
    return config


def test_the_exam_plays_the_run_s_pinned_level0_checkpoint(tmp_path: Path) -> None:
    spec = _checkpoint(tmp_path / "level0", 1.0, False)
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"level0": {"path": str(spec.path), "sha256": spec.sha256}}))
    live = level2pin._live_level0(run, [], [])
    assert serialization.to_bytes(live.plug.params) == serialization.to_bytes(
        serialization.msgpack_restore(spec.path.read_bytes())["params"]  # ty: ignore[missing-union-attribute]
    )
    (run / "run.json").write_text(json.dumps({"level0": {"path": str(spec.path), "sha256": "0" * 64}}))
    with pytest.raises(TrainerError, match="sha256"):
        level2pin._live_level0(run, [], [])


def test_the_exam_of_a_run_over_a_pinned_level0_raises_the_intent_alert_over_its_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _small_exam(monkeypatch)
    folder = tmp_path / "run"
    config = _pinned_level0_run(folder, tmp_path / "level0")
    assert main(["sim", "train", "--sim-backend", "legacy", "--config", str(config)]) == 0
    assert json.loads((folder / "run.json").read_text(encoding="utf-8"))["level0"]["check"] == "ok"
    checkpoint = sorted((folder / "checkpoints").glob("level1-*.msgpack"))[-1]
    level2pin.examine_level1(checkpoint)
    report = json.loads((folder / "exams" / level1exam.RESULTS_NAME).read_text(encoding="utf-8"))
    for skill, entries in report["observations"].items():
        intent = entries["intent_error"]
        assert "not_measured" not in intent, skill
        assert intent["over_limit"] == ["path_error"], (skill, intent)
        assert intent["alert"] is True


def test_the_exam_refuses_a_checkpoint_trained_over_another_level0_than_the_run_now_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _small_exam(monkeypatch)
    checkpoint = _trained_run(tmp_path)
    spec = _checkpoint(tmp_path / "level0", 1.0, False)
    # The run was trained over the scripted level 0; its run.json now names a learned one.
    info = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    info["level0"] = {"source": "checkpoint", "path": str(spec.path), "sha256": spec.sha256}
    (tmp_path / "run.json").write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(level2pin.Level2PinError, match="trained over the scripted level 0"):
        level2pin.examine_level1(checkpoint)
    assert not (tmp_path / "exams" / level1exam.RESULTS_NAME).exists()


def test_the_stage_key_selects_a_level1_stage_and_the_team_sizes_follow() -> None:
    default, _ = level1run.settings_of({"kit_stats": True, "learners": 3, "opponents_count": 2})
    assert default.team_sizes() == (1, 1)
    chosen, _ = level1run.settings_of(
        {"kit_stats": True, "stage": "level1-2-many-v-many", "learners": 3, "opponents_count": 2}
    )
    assert chosen.stage.name == "level1-2-many-v-many"
    assert chosen.team_sizes() == (3, 2)


@pytest.mark.parametrize("name", ["level1-9-nothing", "level0-1-anything", 3])
def test_an_unknown_stage_name_is_refused(name: object) -> None:
    with pytest.raises(TrainerError, match="unknown stage"):
        level1run.settings_of({"stage": name})
