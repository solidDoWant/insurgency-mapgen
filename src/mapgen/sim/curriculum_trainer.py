"""The curriculum trainer: runs the stages of the curriculum definition in order, in one run folder.

Each stage trains in its own environment (a `StageEnvironment`, looked up by the stage's name). A stage
starts from the best hold-out checkpoint of the stage it `starts_from` (the previous stage), or, for the
first stage of a run, from a new policy or a checkpoint given to the run. Every `checkpoint_every` steps of
a stage the trainer saves a checkpoint and examines it. The steps count on one axis across the stages.

A stage is done when its exam has passed and plateaued, or when it reaches its step cap:

- passed: the best checkpoint of the stage meets every pass rule of the stage (`StageDeclaration.passes`).
  The reference of a `warm_start` rule is the stage's first exam.
- plateaued: over the last `plateau_window` checkpoints of the stage, every declared metric on the hold-out
  maps stays within the exam's own run-to-run spread (the largest `holdout.spread[metric]` of those exams).
- best: the checkpoint with the largest pass margin (the earliest on a tie). The next stage starts from it.

A stage that passed and plateaued, or passed and hit its cap ("capped, not plateaued"), advances. A stage
that hit its cap without passing has failed and the run stops. The run also stops before a stage that has
no environment yet, with a message saying so.

The run folder (`mapgen sim dashboard` reads it):

    curriculum.json        the curriculum definition
    stages.json            per stage: state, passed, plateaued, plateau_from and plateau_to, capped, best checkpoint
    exams.json             every exam, with its stage
    checkpoints/step-N.msgpack   the bytes the stage environment saves

Nothing in the folder depends on the wall clock, so the same environments and settings give the same bytes.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

from mapgen.analyze.output import dumps
from mapgen.sim.curriculum import CURRICULUM, StageDeclaration, curriculum_json, exam_score

CURRICULUM_NAME: Final = "curriculum.json"
STAGES_NAME: Final = "stages.json"
STAGES_SCHEMA: Final = 1
EXAMS_NAME: Final = "exams.json"
EXAMS_SCHEMA: Final = "trainer_exams"
EXAMS_VERSION: Final = 2
CHECKPOINT_DIR: Final = "checkpoints"


class CurriculumError(Exception):
    """The run cannot start: an unknown stage, or a checkpoint that cannot be read."""


class StageEnvironment(Protocol):
    """How one stage trains and examines a policy. Every result must depend on its inputs only."""

    def start(self, checkpoint: bytes | None) -> Any:
        """The training state from a checkpoint's bytes, or a new policy."""

    def step(self, state: Any, step: int) -> Any:
        """The state after one training step; `step` is the step on the run's axis."""

    def save(self, state: Any) -> bytes:
        """The checkpoint bytes of the state."""

    def exam(self, state: Any) -> dict[str, Any]:
        """The exam: `{split: {"policy": {...}, "scripted": {...}, "spread": {...}}}` for both splits."""


@dataclass(frozen=True)
class StageResult:
    """What a stage ended with."""

    name: str
    passed: bool
    plateaued: bool
    capped: bool
    best: int | None
    window: tuple[int, int] | None

    @property
    def advances(self) -> bool:
        return self.passed and (self.plateaued or self.capped)


@dataclass(frozen=True)
class CurriculumRun:
    """The end of a run: the last step, each finished stage, and why the run stopped (None: every stage ran)."""

    step: int
    results: tuple[StageResult, ...]
    stopped: str | None


def checkpoint_path(run_dir: Path, step: int) -> Path:
    return run_dir / CHECKPOINT_DIR / f"step-{step:08d}.msgpack"


def _plateau(decl: StageDeclaration, exams: list[dict[str, Any]]) -> tuple[int, int] | None:
    """The first and last step of the plateau window, when the last exams are inside the spread."""
    window = exams[-decl.plateau_window :]
    if len(window) < decl.plateau_window or not decl.metrics:
        return None
    for metric in decl.metrics:
        values = [exam_score(e, "holdout", "policy", metric.key) for e in window]
        if any(v is None for v in values):
            return None
        band = max((exam_score(e, "holdout", "spread", metric.key) or 0.0) for e in window)
        found = [v for v in values if v is not None]
        if max(found) - min(found) > band:
            return None
    return int(window[0]["step"]), int(window[-1]["step"])


def _best(decl: StageDeclaration, exams: list[dict[str, Any]]) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    best_margin = 0.0
    for exam in exams:
        margin = decl.margin(exam, exams[0])
        if margin is None:
            continue
        if best is None or margin > best_margin:
            best, best_margin = exam, margin
    return best if best is not None else (exams[-1] if exams else None)


class CurriculumTrainer:
    """One curriculum run in one folder."""

    def __init__(
        self,
        run_dir: Path,
        environments: Mapping[str, StageEnvironment],
        *,
        stages: tuple[StageDeclaration, ...] = CURRICULUM,
        checkpoint_every: int = 50,
    ) -> None:
        if checkpoint_every < 1:
            raise CurriculumError("checkpoint_every must be at least 1")
        self.run_dir = run_dir
        self.environments = environments
        self.stages = stages
        self.checkpoint_every = checkpoint_every
        self.exams: list[dict[str, Any]] = []
        self.status: dict[str, dict[str, Any]] = {}

    def _write(self, current: str | None, step: int) -> None:
        stages = {"schema": STAGES_SCHEMA, "current": current, "step": step, "stages": self.status}
        (self.run_dir / STAGES_NAME).write_bytes(dumps(stages))
        exams = {"schema": EXAMS_SCHEMA, "version": EXAMS_VERSION, "exams": self.exams}
        (self.run_dir / EXAMS_NAME).write_bytes(dumps(exams))

    def _save(self, env: StageEnvironment, state: Any, step: int) -> None:
        path = checkpoint_path(self.run_dir, step)
        path.parent.mkdir(exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(env.save(state))
        temporary.replace(path)

    def _train(
        self, decl: StageDeclaration, env: StageEnvironment, start: bytes | None, step: int, origin: int | None
    ) -> tuple[StageResult, int]:
        state = env.start(start)
        exams: list[dict[str, Any]] = []
        entry: dict[str, Any] = {"state": "training", "starts_from_checkpoint": origin}
        self.status[decl.name] = entry
        local = 0
        while True:
            state = env.step(state, step)
            step += 1
            local += 1
            capped = local >= decl.step_cap
            if local % self.checkpoint_every and not capped:
                continue
            self._save(env, state, step)
            exam = {**env.exam(state), "stage": decl.name, "step": step}
            exams.append(exam)
            self.exams.append(exam)
            best = _best(decl, exams)
            passed = best is not None and decl.passes(best, exams[0])
            window = _plateau(decl, exams)
            result = StageResult(
                decl.name, passed, window is not None, capped, None if best is None else int(best["step"]), window
            )
            margin = None if best is None else decl.margin(best, exams[0])
            entry.update(
                {
                    "passed": passed,
                    "plateaued": result.plateaued,
                    "plateau_from": None if window is None else window[0],
                    "plateau_to": None if window is None else window[1],
                    "capped": capped,
                    "checkpoint": result.best,
                    "best_checkpoint": result.best,
                    "margin": None if margin is None else round(margin, 6),
                    "checkpoints": [int(e["step"]) for e in exams],
                }
            )
            if result.advances:
                entry["state"] = "passed"
                entry["result"] = "passed, plateaued" if result.plateaued else "capped, not plateaued"
            elif capped:
                entry["state"] = "failed"
                entry["result"] = "failed, plateaued" if result.plateaued else "failed, capped, not plateaued"
            self._write(decl.name, step)
            if result.advances or capped:
                return result, step

    def run(self, *, start: str | None = None, checkpoint: Path | None = None) -> CurriculumRun:
        """Run the stages in order from `start` (the first stage by default), from `checkpoint` if given."""
        names = [s.name for s in self.stages]
        if start is not None and start not in names:
            raise CurriculumError(f"unknown stage {start!r}; the stages are {names}")
        first = names.index(start) if start is not None else 0
        data: bytes | None = None
        step = 0
        origin: int | None = None
        if checkpoint is not None:
            try:
                data = checkpoint.read_bytes()
            except OSError as error:
                raise CurriculumError(f"{checkpoint}: {error}") from error
            found = re.fullmatch(r"step-(\d+)\.msgpack", checkpoint.name)
            step = int(found.group(1)) if found else 0
            origin = step
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / CURRICULUM_NAME).write_bytes(dumps(curriculum_json(self.stages)))
        results: list[StageResult] = []
        for decl in self.stages[first:]:
            env = self.environments.get(decl.name)
            if env is None:
                stopped = f"stage {decl.name!r} has no environment yet; the run stops before it"
                self._write(decl.name, step)
                return CurriculumRun(step, tuple(results), stopped)
            source = next((r for r in results if r.name == decl.starts_from), results[-1] if results else None)
            if source is not None:
                assert source.best is not None
                origin = source.best
                data = checkpoint_path(self.run_dir, origin).read_bytes()
            result, step = self._train(decl, env, data, step, origin)
            results.append(result)
            if not result.advances:
                self._write(decl.name, step)
                return CurriculumRun(step, tuple(results), f"stage {decl.name!r} did not pass its exam; the run stops")
        self._write(None, step)
        return CurriculumRun(step, tuple(results), None)
