"""The lower-level checkpoints a level-2 run plays over: pinned by sha256, and checked against the current code first.

The `level2:` mapping of the config names each lower level, `level1` and `level0`, as `scripted` or a mapping with
`path` and `sha256`. Before anything plays, each named checkpoint is hashed (a different hash refuses) and its
fingerprint (`mapgen.sim.fingerprint`) is compared with that of the current code:

- a layout field differs: refuse, naming the field (the level needs a new checkpoint);
- only model versions differ: run that level's exams on the checkpoint, and continue only when they pass; otherwise
  stop with the failing rules and the suggested action (fine-tune from it, and retrain only if the fine-tune fails);
- nothing differs: continue.

The level-0 checkpoint is checked as under a level-1 run (`mapgen.sim.level1pin`). The level-1 checkpoint's own
fingerprint holds the level-0 fingerprint it was trained over as a model, so a level-0 change shows there too.

The current level-1 fingerprint is built from the switches the checkpoint's recorded layout names, so a change to the
code shows and a choice of the run does not (the team sizes are a choice of the run). Its input widths are read off
the checkpoint itself: the width the current code gives needs an observation of a real map, which a start check does
not build. A network with a wrong input width fails when it first plays.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from mapgen.analyze.output import dumps
from mapgen.sim import fingerprint
from mapgen.sim.level1env import Level1Config
from mapgen.sim.level1pin import (
    Level0PinError,
    Level0Spec,
    current_fingerprint,
    parse_spec,
    pin_checkpoint,
    pin_level0,
)
from mapgen.sim.perceptionsettings import read_perception
from mapgen.sim.settings import PositionNoise, SettingsError
from mapgen.sim.trainer import RUN_INFO_NAME, TrainerError

if TYPE_CHECKING:
    from mapgen.sim.level2lower import PlayedLower

KEYS: Final = ("level0", "level1")
# The switches of `Level2Config` that the `level2:` mapping may set beside the lower levels.
ENVIRONMENT_KEYS: Final = ("armour_classes", "choose_kits", "drawn_kits", "jumping", "kit_stats", "sights")
RETRAIN: Final = "retrain level 1"

# The failing rules of the level-1 exam on a checkpoint: empty when it passes.
Examiner = Callable[[Path], list[str]]


class Level2PinError(TrainerError):
    """A lower-level checkpoint cannot be used under this level-2 run; the run did not start. `record` is that of the
    refused checkpoint, `records` the records of both levels known so far (by `level1` and `level0`), for `run.json`."""

    def __init__(
        self, message: str, record: dict[str, Any] | None = None, records: dict[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.record = record
        self.records: dict[str, Any] = records or {}


@dataclass(frozen=True)
class LowerLevels:
    """The `level1` and `level0` keys of the `level2:` mapping."""

    level1: Level0Spec = field(default_factory=Level0Spec)
    level0: Level0Spec = field(default_factory=Level0Spec)

    def load(self) -> PlayedLower:
        """The levels, loaded from their files, once per process."""
        from mapgen.sim.level2load import load_lower  # noqa: PLC0415 - it imports this module

        return load_lower(self)


def parse_lower_levels(level2: Mapping[str, Any]) -> LowerLevels:
    """The lower levels the `level2:` mapping names; an unknown key or a wrong form is an error."""
    unknown = sorted(set(level2) - {*KEYS, *ENVIRONMENT_KEYS})
    if unknown:
        raise Level2PinError(f"level2: unknown keys: {', '.join(unknown)}")
    return LowerLevels(
        level1=parse_spec(level2.get("level1"), "level2: level1", Level2PinError),
        level0=parse_spec(level2.get("level0"), "level2: level0", Level2PinError),
    )


def environment_of(level2: Mapping[str, Any]) -> dict[str, Any]:
    """The `Level2Config` switches that the `level2:` mapping sets; a value that is not true or false is an error."""
    switches = {k: level2[k] for k in ENVIRONMENT_KEYS if k in level2}
    if wrong := sorted(k for k, v in switches.items() if not isinstance(v, bool)):
        raise Level2PinError(f"level2: {', '.join(wrong)} must be true or false")
    return switches


def _perception(stored: Mapping[str, Any]) -> dict[str, Any]:
    """The perception settings the stored models record. A checkpoint that records none, or in a form the current code
    cannot read, gets the defaults: its record then differs from the current one, so its exams run."""
    noisy = stored.get("layout", {}).get("observation", {}).get("enemy_uncertainty")
    defaults = {"position_noise": PositionNoise() if noisy else None}
    try:
        return {**defaults, **read_perception(stored.get("models", {}).get("perception", {}))}
    except SettingsError:
        return defaults


def _level1_config(stored: Mapping[str, Any]) -> Level1Config:
    """A level-1 config with the switches that the stored fingerprint records."""
    layout = stored.get("layout", {})
    observation, heads = layout.get("observation", {}), layout.get("action_heads", {})
    played = observation.get("kit_stats", {}) or {}
    named = set(heads.get("heads", {}))
    # The one switch of a stage that the layout names.
    stage = Level1Config().stage
    if observation.get("launcher_rows"):
        explosives = replace(stage.features.explosives, launcher=True)
        stage = replace(stage, features=replace(stage.features, explosives=explosives))
    return Level1Config(
        stage=stage,
        area_rows=observation.get("area_rows", 0),
        **_perception(stored),
        team_counts=observation.get("team_counts", False),
        live_grenades=observation.get("live_grenades", False),
        fire_rows=observation.get("fire_rows", False),
        footsteps=observation.get("footsteps", False),
        team_critic=observation.get("team_critic", False),
        respawn_lives=observation.get("respawn_lives", False),
        jumping=observation.get("jumping", False),
        secondary_gun="switch" in named,
        kit_stats=bool(played),
        armour_classes=observation.get("armour_classes", False),
        drawn_kits=observation.get("kits") == "drawn",
        heads=bool(named - {"urgency"}),
        urgency="urgency" in named,
        level0_state=observation.get("level0_state", False),
        contract="contract" in observation,
        player_slots=observation.get("player_slots", 0),
    )


def _current_level1(stored: Mapping[str, Any]) -> fingerprint.Fingerprint:
    """The fingerprint of the current code for a level-1 network with the switches `stored` records."""
    below = stored.get("models", {}).get("level0", "scripted")
    level0 = current_fingerprint(below, None) if isinstance(below, Mapping) else None
    current = fingerprint.level1_fingerprint(_level1_config(stored), level0)
    layout = current["layout"]
    # A choice of the run, not of the code.
    layout["observation"]["team_sizes"] = stored["layout"]["observation"]["team_sizes"]
    if "input_widths" in stored["layout"]:
        layout["input_widths"] = stored["layout"]["input_widths"]
    return current


def intent_limits(run_dir: Path) -> dict[str, dict[str, float]]:
    """The limits of the intent error for the level-1 run in `run_dir`: the scripted controller's `path_error` on the
    hold-out maps in the last exam of the level-0 run that holds the pinned checkpoint (its `exams.json`), the same
    value for every skill setting because that exam has one. That error is the distance to the route point that
    level 0 is graded against, the quantity the intent trace measures. A run with no level-0 checkpoint or no such
    exam has no limit, and `aim_error` has none anywhere, because no level-0 exam measures that angle."""
    from mapgen.sim.curriculum_trainer import EXAMS_NAME, read_exams_file  # noqa: PLC0415
    from mapgen.sim.level1exam import SETTINGS_SKILLS  # noqa: PLC0415

    try:
        record = json.loads((run_dir / RUN_INFO_NAME).read_text(encoding="utf-8"))["level0"]["path"]
        exams = read_exams_file(Path(record).parent.parent / EXAMS_NAME)["exams"]
        errors = [
            float(e["holdout"]["scripted"]["path_error"])
            for e in sorted(exams, key=lambda e: int(e["step"]))
            if "path_error" in e.get("holdout", {}).get("scripted", {})
        ]
    except (OSError, KeyError, TypeError, ValueError):
        return {}
    return {s: {"path_error": errors[-1]} for s in SETTINGS_SKILLS} if errors else {}


def previous_observations(run_dir: Path) -> dict[str, Any] | None:
    """The `observations` of the last level-1 exam of the run (`exams/level1_exam.json`), or None without one."""
    from mapgen.sim import level1exam  # noqa: PLC0415

    try:
        report = json.loads((run_dir / "exams" / level1exam.RESULTS_NAME).read_text(encoding="utf-8"))
        observations = report["observations"]
    except (OSError, KeyError, ValueError):
        return None
    return observations if isinstance(observations, dict) else None


def _live_level0(run_dir: Path, drawn: Sequence[Any], regions: Sequence[tuple[Any, Any]]) -> Any:
    """The level 0 that plays the policy's seat in the exam, with the hull field of each region: the pinned level-0
    checkpoint the run recorded in `run.json` (`level1pin.played_level0`), or the scripted level 0 when the run's
    level 0 is scripted."""
    from mapgen.sim.level0hook import scripted_level0  # noqa: PLC0415
    from mapgen.sim.level0tables import region_hull_field  # noqa: PLC0415
    from mapgen.sim.level1env import Level0Plug  # noqa: PLC0415
    from mapgen.sim.level1exam import LiveLevel0  # noqa: PLC0415
    from mapgen.sim.level1pin import played_level0  # noqa: PLC0415

    try:
        record = json.loads((run_dir / RUN_INFO_NAME).read_text(encoding="utf-8")).get("level0", {})
    except (OSError, ValueError):
        record = {}
    fields = {id(sim): region_hull_field(region, source) for region, (sim, source) in zip(drawn, regions, strict=True)}
    played = played_level0(record) if record.get("path") else LiveLevel0(Level0Plug(scripted_level0), _no_field)
    return played._replace(hull_field_for=lambda sim: fields.get(id(sim)))


def _the(value: Any) -> Any:
    return value


def _no_field(_sim: Any) -> None:
    return None


def examine_level1(checkpoint: Path) -> list[str]:
    """The level-1 exam, run on `checkpoint` (`RUN/checkpoints/level1-N.msgpack`) over the hold-out regions that the
    config of its run folder names. Returns the rules that fail, as text. The inference benchmark is not run here, so
    its rule reads 0 ms. Raises `Level2PinError` when the level 0 the run now pins (`run.json`) is not the one the
    checkpoint was trained over (its fingerprint file)."""
    import jax  # noqa: PLC0415

    from mapgen.sim import level1exam, startup  # noqa: PLC0415
    from mapgen.sim.elo import BENCHMARK_NAME  # noqa: PLC0415
    from mapgen.sim.league import INITIAL_POLICY_NAME  # noqa: PLC0415
    from mapgen.sim.level0tables import region_world  # noqa: PLC0415
    from mapgen.sim.level1areanet import AreaNet  # noqa: PLC0415
    from mapgen.sim.level1exam import CHECKPOINT_NAME  # noqa: PLC0415
    from mapgen.sim.level1run import explosive_tables_for, settings_of, training_sources  # noqa: PLC0415
    from mapgen.sim.level1trainer import (  # noqa: PLC0415
        checkpoint_level0,
        initial_params,
        level0_difference,
        level0_identity,
        load_params,
        policy_factory,
    )
    from mapgen.sim.regions import sample_regions  # noqa: PLC0415
    from mapgen.sim.trainer import read_config  # noqa: PLC0415

    run_dir = checkpoint.parent.parent
    try:
        settings = read_config(run_dir / "config.yaml")
        level1, trainer = settings_of(settings.level1)
        sources = training_sources(settings)
        drawn = sample_regions(sources, settings.region_count, trainer.seed, holdout=True)
        regions = [(region_world(r, sources[r.map_name]), sources[r.map_name]) for r in drawn]
        net = AreaNet(
            urgency=level1.urgency,
            action_heads=level1.heads,
            pickup=level1.heads and level1.contract,
            switch=level1.heads and level1.switches_guns,
            gun_orders=level1.heads and level1.contract,
            guns=level1.sees_guns,
            critic_width=level1.critic_width(),
        )
        level0 = _live_level0(run_dir, drawn, regions)
        difference = level0_difference(checkpoint_level0(checkpoint), level0_identity(level0))
        if difference is not None:
            raise Level2PinError(f"the level-1 exam cannot run on {checkpoint}: {difference}")
        sims = [sim for sim, _ in regions]
        tables_for = explosive_tables_for(level1, regions)
        params = jax.device_get(load_params(checkpoint))
        warm_params = jax.device_get(initial_params(sims, level1, net, trainer.seed, level0, tables_for))
        # A worker rebuilds each policy of the Elo pool from these; the benchmark is a plain function.
        makers = {
            CHECKPOINT_NAME: functools.partial(policy_factory, params, net),
            INITIAL_POLICY_NAME: functools.partial(policy_factory, warm_params, net),
            BENCHMARK_NAME: functools.partial(_the, level1exam.scripted_benchmark),
        }
        report = level1exam.run(
            policy_factory(params, net),
            warm_start=policy_factory(warm_params, net),
            regions=sims,
            inference_p99_ms=0.0,
            config=level1,
            tables_for=tables_for,
            intent_limits=intent_limits(run_dir),
            previous_observations=previous_observations(run_dir),
            level0=level0,
            elo_workers=startup.auto_workers(),
            elo_makers=makers,
        )
        level1exam.write(report, run_dir)
    except Level2PinError:
        raise
    except (OSError, ValueError, TrainerError) as error:
        raise Level2PinError(
            f"the level-1 exam cannot run on {checkpoint}: its run folder needs config.yaml ({error})"
        ) from error
    return [f"{name}" for name, held in sorted(report["rules"].items()) if not held]


def pin_level1(spec: Level0Spec, *, examiner: Examiner = examine_level1) -> dict[str, Any]:
    """Check the level-1 checkpoint of `spec` and return its record for `run.json` (`pin_checkpoint`). The error
    that a refusal raises carries the record of the refused checkpoint."""
    try:
        return pin_checkpoint(
            spec,
            level="level 1",
            error=Level0PinError,
            examiner=examiner,
            current=lambda stored, params: _current_level1(stored),
        ).record
    except Level0PinError as error:
        raise Level2PinError(str(error), error.record) from error


def pin_lower_levels(
    lower: LowerLevels,
    *,
    level1_examiner: Examiner = examine_level1,
    level0_examiner: Callable[[Path], list[str]] | None = None,
) -> dict[str, Any]:
    """Check both lower levels and return the `level1` and `level0` records for `run.json`. A refusal raises
    `Level2PinError` whose `records` holds the records known so far, the refused level's with its reason. The
    level-1 checkpoint must have been trained over the pinned level 0: its stored level-0 model is the sidecar of
    the level-0 checkpoint, or `scripted`."""
    records: dict[str, Any] = {}
    try:
        pinned = (
            pin_level0(lower.level0) if level0_examiner is None else pin_level0(lower.level0, examiner=level0_examiner)
        )
    except Level0PinError as error:
        raise Level2PinError(str(error), error.record, {"level0": error.record}) from error
    records["level0"] = pinned.record
    try:
        records["level1"] = pin_level1(lower.level1, examiner=level1_examiner)
    except Level2PinError as error:
        error.records = {**records, **({"level1": error.record} if error.record else {})}
        raise
    if lower.level1.path is not None:
        below = records["level1"]["fingerprint"].get("models", {}).get("level0")
        expected = pinned.record.get("fingerprint", "scripted") if lower.level0.path is not None else "scripted"
        if below != expected:
            records["level1"] = {**records["level1"], "check": "retrain", "reason": "trained over another level 0"}
            raise Level2PinError(
                f"level1 checkpoint {lower.level1.path} was trained over a different level 0 than the one pinned "
                "(its stored level-0 model differs from the pinned level-0 fingerprint, or `scripted`); "
                "fine-tune level 1 over the pinned level 0",
                records["level1"],
                records,
            )
    return records


def record_lower_levels(run_dir: Path, records: Mapping[str, Any]) -> None:
    """Merge the records of both lower levels into the run's `run.json`."""
    path = run_dir / RUN_INFO_NAME
    info: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    info.update(records)
    path.write_bytes(dumps(info))


__all__ = [
    "Level2PinError",
    "LowerLevels",
    "environment_of",
    "examine_level1",
    "intent_limits",
    "parse_lower_levels",
    "pin_level1",
    "pin_lower_levels",
    "previous_observations",
    "record_lower_levels",
]
