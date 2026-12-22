"""Re-simulation of a recorded exam episode, with full instrumentation, from its light record.

The trainer writes `replays/step-N.episode-K.light.json` (`mapgen.report.episode_schema`) and records nothing
per tick. `resimulate(run_dir, step, episode)` rebuilds the episode on demand: it resets the exam batch from
the recorded seed, plays episode K with the recorded action codes forced (so a re-run on the CPU follows the
trajectory that a GPU exam played), and records, for each tick and bot, the fields the curriculum stage
declares. The policy fields (value, top action probabilities and entropy) are recomputed from the checkpoint
at the recorded step. The positions of both bots are checked against the keyframes: past `TOLERANCE` units
the result says `drifted` instead of passing a wrong replay off as the real one. With the checkpoint missing
the episode `can't be rebuilt`.

The result is cached as `replays/step-N.episode-K.full.json`, keyed by the hash of the light record, so a
changed record is run again.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.report.episode_schema import FULL_SCHEMA, EpisodeSchemaError, validate_full, validate_light
from mapgen.sim import episode_record, level0env
from mapgen.sim.curriculum import CURRICULUM, LEVEL0_MOVE_AND_SHOOT, LEVEL0_MOVEMENT, LEVEL0_STAGE
from mapgen.sim.level0env import LEARNER, TARGET
from mapgen.sim.settings import EXAM_LIGHT
from mapgen.sim.trainer import REPLAY_DIR, Trainer, TrainerError, to_intent

FULL_SUFFIX: Final = ".full.json"
# The most a re-run may differ from a keyframe, in Hammer units. A GPU and a CPU round differently, and
# the keyframes are stored to 0.01.
TOLERANCE: Final = 2.0

Status = Literal["ok", "drifted", "cannot-rebuild"]


class ResimError(ValueError):
    """The light record is missing or unusable."""


@dataclass(frozen=True)
class Resimulation:
    """The outcome: `status`, a message for the page and, unless the episode can't be rebuilt, the
    instrumented document (`episode-full/1`). `cached` is true when it was read from the run folder."""

    status: Status
    message: str
    document: dict[str, Any] | None
    cached: bool = False


def light_path(run_dir: Path, step: int, episode: int) -> Path:
    return run_dir / REPLAY_DIR / f"step-{step:08d}.episode-{episode}.light.json"


def full_path(run_dir: Path, step: int, episode: int) -> Path:
    return run_dir / REPLAY_DIR / f"step-{step:08d}.episode-{episode}{FULL_SUFFIX}"


def _message(status: Status, error: float) -> str:
    if status == "drifted":
        return f"This re-run drifted: it is {error:.1f} units from a recorded position (the limit is {TOLERANCE:g})."
    return "ok"


def _cached(path: Path, source: str, declared: tuple[str, ...]) -> Resimulation | None:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        validate_full(document, declared)
    except (OSError, ValueError, EpisodeSchemaError):
        return None
    if document["resim"].get("source_sha256") != source:
        return None
    status: Status = document["resim"]["status"]
    return Resimulation(status, _message(status, document["resim"]["max_keyframe_error"]), document, cached=True)


def resimulate(run_dir: Path, step: int, episode: int) -> Resimulation:
    """Re-run exam episode `episode` of the checkpoint at `step`. Raises `ResimError` for a missing light record."""
    path = light_path(run_dir, step, episode)
    try:
        raw = path.read_bytes()
        record = json.loads(raw)
        validate_light(record)
    except (OSError, ValueError, EpisodeSchemaError) as error:
        raise ResimError(f"{path}: {error}") from error
    if record["bots"] != 2 or record["checkpoint_step"] != step or record.get("episode") != episode:
        raise ResimError(f"{path}: not the record of episode {episode} at step {step} with two bots")
    source = hashlib.sha256(raw).hexdigest()
    trainer = Trainer(run_dir)
    stage = trainer.env.stage
    declared = tuple(_declared_fields(stage.name))
    cached = _cached(full_path(run_dir, step, episode), source, declared)
    if cached is not None:
        return cached
    try:
        params = trainer.load_params(step)
    except TrainerError as error:
        return Resimulation("cannot-rebuild", f"This replay can't be rebuilt: {error}.", None)
    document = _run(trainer, params, record, source, stage.name, declared)
    out = full_path(run_dir, step, episode)
    out.write_bytes(dumps(document))
    status: Status = document["resim"]["status"]
    return Resimulation(status, _message(status, document["resim"]["max_keyframe_error"]), document)


def _declared_fields(stage_name: str) -> tuple[str, ...]:
    if stage_name in (LEVEL0_STAGE.name, LEVEL0_MOVEMENT.name):
        # The trainer's environment plays every level-0 skill at once, so it records the combined sub-stage's fields.
        # The movement stage's environment names its own stage only to pick its exam maps; it plays the same skills.
        return LEVEL0_MOVE_AND_SHOOT.fields
    for declaration in CURRICULUM:
        if declaration.stage.name == stage_name:
            return declaration.fields
    raise ResimError(f"no stage {stage_name} in the curriculum")


def _point(p: Any) -> list[float]:
    return [round(float(c), 2) for c in np.asarray(p)]


def _run(  # noqa: PLR0917
    trainer: Trainer, params: Any, record: dict[str, Any], source: str, stage: str, declared: tuple[str, ...]
) -> dict[str, Any]:
    episode = int(record["episode"])
    # The exam batch is reset whole: an episode's draws depend on its place in the batch.
    k_reset, _ = jax.random.split(jax.random.key(int(record["seed"])))
    state, obs = level0env.reset(k_reset, _exam_env(trainer))
    state = level0env.episode_leaves(lambda a: a[episode : episode + 1], state)
    obs = jax.tree.map(lambda a: a[episode : episode + 1], obs)
    ticks: list[list[dict[str, Any]]] = []
    events: list[dict[str, Any]] = []
    positions: list[list[list[float]]] = []
    for t, codes in enumerate(record["actions"]):
        offset, view, fire = episode_record.decode(int(codes[LEARNER]))
        # The light record holds no primitive: peek, pie corner and side stay off.
        action = jnp.asarray([[*offset, *view, float(fire), 0.0, 0.0, 0.0]], jnp.float32)
        result = level0env.step(state, to_intent(obs, action))
        policy = trainer.policy_outputs(params, obs, state)
        learner = jax.tree.map(lambda a: a[0, LEARNER], state.motors)
        target = jax.tree.map(lambda a: a[0, TARGET], state.motors)
        positions.append([_point(learner.position), _point(target.position)])
        facts: dict[str, Any] = {
            "position": positions[-1][LEARNER],
            "aim": [round(float(learner.yaw), 2), round(float(learner.pitch), 2)],
            "target": TARGET,
            "action": int(codes[LEARNER]),
            "policy_value": round(policy["value"], 4),
            "policy_top_actions": policy["top_actions"],
            "policy_entropy": round(policy["entropy"], 4),
        }
        passive: dict[str, Any] = dict.fromkeys(declared)
        passive["position"] = positions[-1][TARGET]
        passive["aim"] = [round(float(target.yaw), 2), round(float(target.pitch), 2)]
        passive["action"] = int(codes[TARGET])
        ticks.append([{k: facts[k] for k in declared}, passive])
        if bool(result.state.motors.fired[0, LEARNER]):
            events.append({"type": "shot", "tick": t, "bot": LEARNER})
        if bool(result.info.hit[0]):
            events.append({"type": "hit", "tick": t, "bot": LEARNER})
        state, obs = result.state, result.observation
    error = max(
        (
            float(np.linalg.norm(np.asarray(positions[frame["tick"]][bot]) - np.asarray(frame["positions"][bot])))
            for frame in record["keyframes"]
            for bot in range(record["bots"])
        ),
        default=0.0,
    )
    document = {
        "schema": FULL_SCHEMA,
        "stage": stage,
        "fields": list(declared),
        "ticks": ticks,
        "events": events,
        "resim": {
            "status": "ok" if error <= TOLERANCE else "drifted",
            "max_keyframe_error": round(error, 4),
            "tolerance": TOLERANCE,
            "source_sha256": source,
        },
    }
    validate_full(document, declared)
    return document


def _exam_env(trainer: Trainer) -> level0env.Level0Config:
    return replace(trainer.env, batch=trainer.config.exam_episodes, holdout=False, low_light_strength=EXAM_LIGHT)
