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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

from flax import serialization
from optuna.distributions import BaseDistribution, CategoricalDistribution, FloatDistribution, IntDistribution
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from mapgen.sim.curriculum import StageDeclaration
from mapgen.sim.curriculum_run import environments as level0_environments
from mapgen.sim.curriculum_run import stages_for
from mapgen.sim.curriculum_trainer import STAGES_NAME, CurriculumRun, CurriculumTrainer, StageEnvironment
from mapgen.sim.trainer import (
    CONFIG_NAME,
    TrainConfig,
    TrainerError,
    record_human_limits,
    stamp_human_limits,
    strip_human_limits,
)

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


def chosen_settings(space: Mapping[str, Setting], stage: str, names: Sequence[str]) -> dict[str, Setting]:
    """The settings of `space` named in `names`. A name the space lacks, or one that does not apply to `stage`,
    is an error; every setting left out keeps the base config's value."""
    applying = settings_for(space, stage)
    for name in names:
        if name not in space:
            raise SweepError(f"unknown setting {name!r}; the sweep space has: {', '.join(sorted(space))}")
        if name not in applying:
            raise SweepError(
                f"setting {name!r} does not apply to stage {stage!r}; it applies to: {', '.join(sorted(applying))}"
            )
    return {name: space[name] for name in sorted(set(names))}


Shape = tuple[
    int, int, bool
]  # the network's width, depth and layer norm: what decides which weights a checkpoint holds


def checkpoint_shape(data: bytes) -> Shape | None:
    """The (`hidden`, `depth`, `layer_norm`) of the network in a msgpack stage checkpoint, or None for any other
    bytes. The activation has no weights, so a checkpoint does not record it.

    The layers of a level-0 network are `Dense_0` upward in creation order: the actor's `depth` layers, the move
    and choice outputs, the critic's `depth` layers and the value: 2 x depth + 3 of them."""
    try:
        tree: Any = serialization.msgpack_restore(data)
    except Exception:  # not msgpack: the checkpoint of a stage that is not a trained network
        return None

    def network(node: Any) -> Shape | None:
        if not isinstance(node, dict):
            return None
        layer = node.get("Dense_0")
        if isinstance(layer, dict) and hasattr(layer.get("kernel"), "shape"):
            dense = sum(1 for key in node if str(key).startswith("Dense_"))
            return int(layer["kernel"].shape[-1]), max((dense - 3) // 2, 1), "LayerNorm_0" in node
        for key in sorted(node, key=str):
            found = network(node[key])
            if found is not None:
                return found
        return None

    return network(tree.get("params") if isinstance(tree, dict) else None)


def checkpoint_hidden(data: bytes) -> int | None:
    """The width of the network's hidden layers in a msgpack stage checkpoint, or None for any other bytes."""
    shape = checkpoint_shape(data)
    return None if shape is None else shape[0]


def _wanted(space: Mapping[str, Setting], stage: str, base: Mapping[str, Any], name: str) -> list[Any]:
    """Every value `name` can take in a sweep of `stage`: all its choices when tuned, else the base config's."""
    tuned = settings_for(space, stage).get(name)
    if tuned is not None:
        return sorted(set(tuned.extremes()))
    return [base.get(name, getattr(TrainConfig(), name))]


def _shape_text(hidden: int, depth: int, layer_norm: bool) -> str:
    return f"hidden={hidden}, depth={depth}, layer_norm={'on' if layer_norm else 'off'}"


def check_hidden_matches(space: Mapping[str, Setting], stage: str, base: Mapping[str, Any], checkpoint: Path) -> None:
    """Refuse a sweep whose network shape can differ from the start checkpoint's: the weights would not load
    (or would load into the wrong places). Checks the base `hidden`, `depth` and `layer_norm`, and every value
    of each that is tuned."""
    try:
        shape = checkpoint_shape(checkpoint.read_bytes())
    except OSError:
        return  # a missing checkpoint is reported where it is read
    if shape is None:
        return
    size, depth, layer_norm = shape
    other = sorted(int(v) for v in _wanted(space, stage, base, "hidden") if v != size)
    if other:
        raise SweepError(
            f"the start checkpoint's network has hidden={size}, but this sweep would run hidden={other}; "
            f"a checkpoint loads only into a network of its own size. Leave `hidden` out of --setting and "
            f"set it to {size} in the base config"
        )
    other = sorted(int(v) for v in _wanted(space, stage, base, "depth") if v != depth)
    if other:
        raise SweepError(
            f"the start checkpoint's network has depth={depth}, but this sweep would run depth={other}; "
            f"a checkpoint loads only into a network of its own depth. Leave `depth` out of --setting and "
            f"set it to {depth} in the base config"
        )
    other_norm = sorted(bool(v) for v in _wanted(space, stage, base, "layer_norm") if bool(v) != layer_norm)
    if other_norm:
        state = "on" if layer_norm else "off"
        raise SweepError(
            f"the start checkpoint's network has layer_norm={state}, but this sweep would run the other setting; "
            f"a checkpoint loads only into a network with its own layer norm. Leave `layer_norm` out of "
            f"--setting and set it to {state} in the base config"
        )


def checkpoints_by_size(
    space: Mapping[str, Setting], stage: str, base: Mapping[str, Any], checkpoints: Sequence[Path]
) -> dict[Shape, Path]:
    """The start checkpoint of each network shape (`hidden`, `depth`, `layer_norm`), from several checkpoints.

    Two checkpoints of one shape, a checkpoint whose shape cannot be read, and a shape the sweep can run
    (the base config's values, or every choice of a tuned one) that has no checkpoint are errors."""
    by_shape: dict[Shape, Path] = {}
    for path in checkpoints:
        try:
            shape = checkpoint_shape(path.read_bytes())
        except OSError as error:
            raise SweepError(f"cannot read the start checkpoint {path}: {error}") from error
        if shape is None:
            raise SweepError(f"{path} is not a network checkpoint, so its network size is unknown")
        if shape in by_shape:
            raise SweepError(f"two start checkpoints have {_shape_text(*shape)}: {by_shape[shape]} and {path}")
        by_shape[shape] = path
    sizes = {int(v) for v in _wanted(space, stage, base, "hidden")}
    missing = sorted(v for v in sizes if v not in {h for h, _, _ in by_shape})
    if missing:
        raise SweepError(f"this sweep would run hidden={missing}, but no start checkpoint has that network size")
    for hidden in sorted(sizes):
        for depth in sorted(int(v) for v in _wanted(space, stage, base, "depth")):
            for norm in sorted(bool(v) for v in _wanted(space, stage, base, "layer_norm")):
                if (hidden, depth, norm) not in by_shape:
                    raise SweepError(
                        f"this sweep would run {_shape_text(hidden, depth, norm)}, "
                        f"but no start checkpoint has that network shape"
                    )
    return by_shape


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
    if target.exists() and strip_human_limits(target.read_text(encoding="utf-8")) != strip_human_limits(text):
        raise TrainerError(f"{target} exists and differs from this trial's config; a trial keeps its config")
    record_human_limits(trial_dir)
    target.write_text(stamp_human_limits(text), encoding="utf-8")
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
