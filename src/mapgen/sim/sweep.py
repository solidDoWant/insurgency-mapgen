"""The sweep space and the trial runner of per-stage tuning (`docs/dev/sim-sweep.md`).

`trainer/sweep_space.yaml` lists the settings a sweep may tune and their ranges. `distributions` turns the
settings of one stage into Optuna search-space types. A trial is one run folder with its own `config.yaml` that
runs only the stage being tuned, from a given start checkpoint; it stops at a checkpoint on SIGTERM and runs
again from there, as any curriculum run does.
"""

from __future__ import annotations

import json
import signal
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

from optuna.distributions import BaseDistribution, CategoricalDistribution, FloatDistribution, IntDistribution
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from mapgen.sim.curriculum import StageDeclaration
from mapgen.sim.curriculum_run import environments as level0_environments
from mapgen.sim.curriculum_run import stages_for
from mapgen.sim.curriculum_trainer import STAGES_NAME, CurriculumRun, CurriculumTrainer, StageEnvironment
from mapgen.sim.trainer import CONFIG_NAME, TrainConfig, TrainerError

SPACE_SCHEMA: Final = 1
TARGETS: Final = ("config", "stage", "reward")
KINDS: Final = ("float", "int", "choice")
# How a trial is measured or stopped; a search over these could win by measuring differently.
MEASUREMENT_SETTINGS: Final = ("checkpoint_every", "exam_episodes", "plateau_window")
DEFAULT_SPACE: Final = Path(__file__).resolve().parents[3] / "trainer" / "sweep_space.yaml"

EnvironmentFactory = Callable[[TrainConfig, Path], Mapping[str, StageEnvironment]]


class SweepError(Exception):
    """The sweep space or a trial cannot be used."""


@dataclass(frozen=True)
class Setting:
    """One tunable setting: where its value goes, its kind and its range."""

    name: str
    target: str
    kind: str
    stages: tuple[str, ...] | None  # None: every stage
    key: str
    low: float | None = None
    high: float | None = None
    log: bool = False
    step: int | None = None
    values: tuple[Any, ...] = ()

    def applies_to(self, stage: str) -> bool:
        return self.stages is None or stage in self.stages

    def distribution(self) -> BaseDistribution:
        if self.kind == "choice":
            return CategoricalDistribution(self.values)
        assert self.low is not None
        assert self.high is not None
        if self.kind == "int":
            return IntDistribution(int(self.low), int(self.high), log=self.log, step=self.step or 1)
        return FloatDistribution(float(self.low), float(self.high), log=self.log)

    def extremes(self) -> tuple[Any, ...]:
        """The values to check against the legal values: both ends of the range, or every choice."""
        if self.kind == "choice":
            return self.values
        assert self.low is not None
        assert self.high is not None
        return (int(self.low), int(self.high)) if self.kind == "int" else (float(self.low), float(self.high))


def _setting(name: str, raw: Mapping[str, Any]) -> Setting:
    target, kind = raw.get("target"), raw.get("kind")
    if target not in TARGETS or kind not in KINDS:
        raise SweepError(f"setting {name}: target must be one of {TARGETS} and kind one of {KINDS}")
    stages = raw.get("stages")
    if stages != "all" and not (isinstance(stages, list) and stages):
        raise SweepError(f"setting {name}: stages must be `all` or a list of stage names")
    values = tuple(raw.get("values", ()))
    if kind == "choice" and not values:
        raise SweepError(f"setting {name}: a choice needs values")
    if kind != "choice" and not ("low" in raw and "high" in raw and raw["low"] <= raw["high"]):
        raise SweepError(f"setting {name}: a range needs low <= high")
    return Setting(
        name,
        target,
        kind,
        None if stages == "all" else tuple(stages),
        str(raw.get("key", name)),
        raw.get("low"),
        raw.get("high"),
        bool(raw.get("log", False)),
        raw.get("step"),
        values,
    )


def load_space(path: Path = DEFAULT_SPACE) -> dict[str, Setting]:
    """The settings of a sweep space file, by name, sorted by name."""
    try:
        data = YAML(typ="safe", pure=True).load(path.read_text(encoding="utf-8"))
    except (OSError, YAMLError) as error:
        raise SweepError(f"{path}: {error}") from error
    if not isinstance(data, dict) or data.get("schema") != SPACE_SCHEMA or not isinstance(data.get("settings"), dict):
        raise SweepError(f"{path}: expected schema {SPACE_SCHEMA} and a `settings` map")
    fixed = sorted(set(data["settings"]) & set(MEASUREMENT_SETTINGS))
    if fixed:
        raise SweepError(f"{path}: {', '.join(fixed)} set how a trial is measured or stopped and may not be tuned")
    return {name: _setting(name, data["settings"][name]) for name in sorted(data["settings"])}


def settings_for(space: Mapping[str, Setting], stage: str) -> dict[str, Setting]:
    """The settings that apply to a stage."""
    return {name: s for name, s in space.items() if s.applies_to(stage)}


def distributions(space: Mapping[str, Setting], stage: str) -> dict[str, BaseDistribution]:
    """The Optuna search space of a stage, by setting name."""
    return {name: s.distribution() for name, s in settings_for(space, stage).items()}


def trial_config(
    base: Mapping[str, Any], space: Mapping[str, Setting], stage: str, values: Mapping[str, Any], seed: int
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
    """The run config of a trial, the stage fields to replace and the reward weights, from a setting.

    A value outside its range, or for a setting the stage does not tune, is an error.
    """
    allowed = settings_for(space, stage)
    config: dict[str, Any] = dict(base)
    stage_fields: dict[str, Any] = {}
    rewards: dict[str, float] = {}
    for name in sorted(values):
        setting = allowed.get(name)
        if setting is None:
            raise SweepError(f"{name} is not tuned in stage {stage}")
        value = values[name]
        if not _inside(setting, value):
            raise SweepError(f"{name}={value!r} is outside its range")
        if setting.target == "config":
            config[setting.key] = value
        elif setting.target == "stage":
            stage_fields[setting.key] = value
        else:
            rewards[setting.key] = float(value)
            config[f"reward_{setting.key}"] = float(value)
    config["seed"] = seed
    return config, stage_fields, rewards


def _inside(setting: Setting, value: Any) -> bool:
    if setting.kind == "choice":
        return value in setting.values
    assert setting.low is not None
    assert setting.high is not None
    return bool(setting.low <= value <= setting.high)


def trial_declaration(
    stage: str,
    base: Mapping[str, Any],
    values: Mapping[str, Any],
    seed: int,
    *,
    space: Mapping[str, Setting] | None = None,
    declaration: StageDeclaration | None = None,
) -> tuple[TrainConfig, dict[str, Any], StageDeclaration]:
    """The validated settings, the config dict and the stage declaration of a trial."""
    space = load_space() if space is None else space
    config, stage_fields, _ = trial_config(base, space, stage, values, seed)
    try:
        settings = TrainConfig.model_validate(config)
    except ValueError as error:
        raise SweepError(str(error)) from error
    found = [declaration] if declaration is not None else [d for d in stages_for(settings) if d.name == stage]
    if not found:
        raise SweepError(f"unknown stage {stage!r}")
    return settings, config, replace(found[0], starts_from=None, **stage_fields)


def run_trial(
    trial_dir: Path,
    *,
    stage: str,
    base: Mapping[str, Any],
    values: Mapping[str, Any],
    seed: int,
    checkpoint: Path | None = None,
    space: Mapping[str, Setting] | None = None,
    make_environments: EnvironmentFactory = level0_environments,
    stop_after_checkpoints: int | None = None,
    declaration: StageDeclaration | None = None,
    stop: threading.Event | None = None,
) -> CurriculumRun:
    """Run one trial in `trial_dir`: only `stage`, from `checkpoint`, with the settings `values` and `seed`.

    `declaration` replaces the stage declaration from the curriculum (a stage under test).
    A folder that already holds a trial continues it from its last checkpoint (its config must be the same).
    SIGTERM stops the trial at its next checkpoint; a caller that runs trials in threads passes `stop`, an event
    that does the same when set, and no signal handler is installed.
    """
    settings, config, decl = trial_declaration(stage, base, values, seed, space=space, declaration=declaration)
    trial_dir.mkdir(parents=True, exist_ok=True)
    text = _dump(config)
    target = trial_dir / CONFIG_NAME
    if target.exists() and target.read_text(encoding="utf-8") != text:
        raise TrainerError(f"{target} exists and differs from this trial's config; a trial keeps its config")
    target.write_text(text, encoding="utf-8")
    trainer = CurriculumTrainer(
        trial_dir,
        make_environments(settings, trial_dir),
        stages=(decl,),
        checkpoint_every=settings.checkpoint_every,
        run_to_cap=settings.run_to_cap,
        stop_after_checkpoints=stop_after_checkpoints,
        log_every=settings.log_every,
    )
    previous = None
    if stop is None:
        previous = signal.signal(signal.SIGTERM, lambda *_: trainer.stop.set())
    else:
        trainer.stop = stop
    try:
        if (trial_dir / STAGES_NAME).exists():
            return trainer.run()
        return trainer.run(start=stage, checkpoint=checkpoint)
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


def _dump(config: Mapping[str, Any]) -> str:
    """The config as sorted JSON (valid YAML), so the same trial writes the same bytes."""
    return json.dumps(dict(config), sort_keys=True, indent=2) + "\n"
