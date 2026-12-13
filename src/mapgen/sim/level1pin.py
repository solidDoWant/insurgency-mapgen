"""The level-0 checkpoint a level-1 run plays over: pinned by sha256, and checked against the current code first.

The `level0` key of the `level1:` config is `scripted`, or a mapping with `path` and `sha256`. `pin_level0` hashes
the file and refuses a different hash. It then compares the fingerprint beside the checkpoint with the fingerprint
of the current code (`mapgen.sim.fingerprint`):

- a layout field differs: refuse, naming the field (retrain level 0);
- only model versions differ: run the level-0 exams on the checkpoint, and continue only when every stage still
  retains its result; otherwise stop with the failing rules and the suggested action (fine-tune from it, and retrain
  only if the fine-tune fails);
- nothing differs: continue.

The current fingerprint is that of a freshly built network of the checkpoint's own switches, so its input width is the
width the current code gives, not the width the checkpoint has. The checkpoint's switches (senses, rays and the rest)
are read back from its recorded layout: a change to the code shows, a choice of the run does not.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from flax import serialization

from mapgen.analyze.output import dumps
from mapgen.sim import fingerprint
from mapgen.sim.trainer import RUN_INFO_NAME, TrainConfig, TrainerError

SCRIPTED: Final = "scripted"
FINE_TUNE: Final = (
    "fine-tune level 0 from this checkpoint on the new simulator, "
    "and retrain it from scratch only if the fine-tune fails"
)
RETRAIN: Final = "retrain level 0"


class Level0PinError(TrainerError):
    """The level-0 checkpoint cannot be used under this level-1 run; the run did not start."""


@dataclass(frozen=True)
class Level0Spec:
    """The `level0` key: no `path` means the scripted level 0."""

    path: Path | None = None
    sha256: str | None = None


@dataclass(frozen=True)
class PinnedLevel0:
    """What the run plays over. `record` is what `run.json` keeps; `params` are the network's parameters (None for the
    scripted level 0)."""

    record: dict[str, Any]
    params: Any = None


# The failing rules of the level-0 exams on a checkpoint: empty when every stage still retains its result.
Examiner = Callable[[Path], list[str]]


def parse_level0(value: Any) -> Level0Spec:
    """The spec of a `level0` value; anything else than `scripted` or a mapping of `path` and `sha256` is an error."""
    if value is None or value == SCRIPTED:
        return Level0Spec()
    if not isinstance(value, Mapping) or set(value) != {"path", "sha256"}:
        raise Level0PinError("level1: level0 must be `scripted` or a mapping with `path` and `sha256`")
    path, digest = value["path"], value["sha256"]
    if not isinstance(path, str) or not isinstance(digest, str):
        raise Level0PinError("level1: level0 path and sha256 must be text")
    return Level0Spec(Path(path), digest.lower())


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _current_fingerprint(stored: Mapping[str, Any], params: Any, checkpoint: Path) -> fingerprint.Fingerprint:
    """The fingerprint of the current code for a network with the switches `stored` records."""
    from mapgen.sim.trainer import Trainer  # noqa: PLC0415 - builds the network

    layout = stored.get("layout", {})
    observation, ring = layout.get("observation", {}), layout.get("rays", {})
    config = TrainConfig(
        senses=observation.get("senses", False),
        weapon_lowering=observation.get("weapon_lowering", False),
        episode_loadout=observation.get("episode_loadout", False),
        urgency=observation.get("urgency", False),
        ladder_training=observation.get("ladder_training", False),
        rays=ring.get("rays", 0),
        ray_step=ring.get("step", TrainConfig().ray_step),
        ray_refresh=ring.get("refresh", TrainConfig().ray_refresh),
        ray_crouch=ring.get("crouch", False),
        ring_encoder=ring.get("ring_encoder", "concat"),
    )
    throw_head = "throw" in layout.get("action_heads", {})
    fresh = Trainer(checkpoint.parent, config)._initial().params
    if throw_head:
        # The throw head's width is not rebuilt: its feature count is in the action heads already.
        fresh = {"level0": fresh, "throw": params["throw"]}
    return fingerprint.level0_fingerprint(config, fresh, throw_head=throw_head)


def examine_checkpoint(checkpoint: Path) -> list[str]:
    """The level-0 exams of the run folder that holds `checkpoint` (`RUN/checkpoints/step-N.msgpack`), run on it. Each
    stage's own exams and rules come from the run's `exams.json`. Returns the rules that no longer hold, as text."""
    from mapgen.sim.curriculum_run import environments, stages_for  # noqa: PLC0415 - imports the stage environments
    from mapgen.sim.curriculum_trainer import EXAMS_NAME, read_exams_file, retention_entry  # noqa: PLC0415
    from mapgen.sim.trainer import level0_checkpoint, read_config  # noqa: PLC0415

    run_dir = checkpoint.parent.parent
    try:
        config = read_config(run_dir / "config.yaml")
        exams = read_exams_file(run_dir / EXAMS_NAME)["exams"]
    except (OSError, ValueError, TrainerError) as error:
        raise Level0PinError(
            f"the level-0 exams cannot run on {checkpoint}: its run folder needs config.yaml and exams.json ({error})"
        ) from error
    data = level0_checkpoint(checkpoint.read_bytes())
    envs = environments(config, run_dir)
    failing: list[str] = []
    for stage in stages_for(config):
        own = [e for e in exams if e["stage"] == stage.name]
        examine = getattr(envs.get(stage.name), "examine", None)
        if examine is None or not own:
            continue
        entry = retention_entry(stage, {**examine(data), "stage": stage.name, "step": 0}, own)
        if not entry["retained"]:
            rules = [f"{r['metric']} on {r['split']}" for r in entry["rules"] if not r["retained"]]
            failing.append(f"{stage.name}: {', '.join(rules) or 'the stage no longer passes'}")
    return failing


def pin_level0(spec: Level0Spec, *, examiner: Examiner = examine_checkpoint) -> PinnedLevel0:
    """Check the level-0 checkpoint of `spec` and return what the run needs. Raises `Level0PinError` before anything
    plays when the hash differs, the layout differs, or the exams on a model change fail."""
    if spec.path is None:
        return PinnedLevel0({"source": SCRIPTED})
    path = spec.path
    try:
        digest = file_sha256(path)
    except OSError as error:
        raise Level0PinError(f"level0 checkpoint {path} cannot be read: {error}") from error
    if digest != spec.sha256:
        raise Level0PinError(f"level0 checkpoint {path} has sha256 {digest}, but the config pins {spec.sha256}")
    try:
        stored = fingerprint.read_sidecar(path)
        params = serialization.msgpack_restore(path.read_bytes())["params"]
        verdict = fingerprint.compare(stored, _current_fingerprint(stored, params, path) if stored else {})
    except (ValueError, KeyError, TypeError) as error:
        raise Level0PinError(f"level0 checkpoint {path} is not a usable level-0 checkpoint: {error}") from error
    record: dict[str, Any] = {
        "source": "checkpoint",
        "path": str(path),
        "sha256": digest,
        "fingerprint": stored,
        "check": verdict.action,
    }
    if verdict.action == "retrain":
        raise Level0PinError(
            f"level0 checkpoint {path} cannot be used: its layout field `{verdict.fields[0]}` differs from the "
            f"current code; {RETRAIN}"
        )
    if verdict.action == "reexamine":
        failing = examiner(path)
        record["models_changed"] = list(verdict.fields)
        if failing:
            raise Level0PinError(
                f"level0 checkpoint {path} fails the level-0 exams after a change of {', '.join(verdict.fields)}: "
                f"{'; '.join(failing)}; suggested action: {FINE_TUNE}"
            )
        record["check"] = "reexamined"
    return PinnedLevel0(record, params)


def record_level0(run_dir: Path, pinned: PinnedLevel0) -> None:
    """Merge the level-0 record into the run's `run.json`."""
    path = run_dir / RUN_INFO_NAME
    info: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    info["level0"] = pinned.record
    path.write_bytes(dumps(info))


__all__ = [
    "Level0PinError",
    "Level0Spec",
    "PinnedLevel0",
    "examine_checkpoint",
    "file_sha256",
    "parse_level0",
    "pin_level0",
    "record_level0",
]
