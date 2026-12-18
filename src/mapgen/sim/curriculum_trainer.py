"""The curriculum trainer: runs the stages of the curriculum definition in order, in one run folder.

Each stage trains in its own environment (a `StageEnvironment`, looked up by the stage's name). A stage
starts from the best hold-out checkpoint of the stage it `starts_from` (the previous stage), or, for the
first stage of a run, from a new policy or a checkpoint given to the run. Every `checkpoint_every` steps of
a stage the trainer saves a checkpoint and examines it. The steps count on one axis across the stages.

A stage is done when its exam has passed and plateaued, or when it reaches its step cap:

- passed: the best checkpoint of the stage meets every pass rule of the stage (`StageDeclaration.passes`).
  The reference of a `warm_start` rule is the stage's first exam.
- plateaued: over the last `plateau_window` checkpoints of the stage, every declared metric on the hold-out
  maps stays within the exam's own run-to-run spread (the largest `holdout.spread[metric]` of those exams) or
  within `PLATEAU_RELATIVE` of its own value, whichever is larger. A metric with no value in the window is skipped.
  A stage that has not passed also plateaus when its best checkpoint (by rank) is older than the window, whatever
  the metrics that already pass do. Such a stage ends there, failed; it does not run on to its step cap.
- best: the checkpoint with the largest rank (`StageDeclaration.rank`: the smallest margin over the rules that
  have a value; the earliest on a tie). The next stage starts from it.
- collapsed: the last `collapse_window` exams are all more than `collapse_drop` below the best one, after the
  behaviour-cloning steps (`collapse_after`) and only when the best one has a positive rank. The stage ends
  there, on its best checkpoint, and advances if that checkpoint passed.

With `run_to_cap`, neither the plateau nor the collapse ends a stage: it trains to its step cap (a comparison
run that shows the whole curve), and its best checkpoint is still the one the next stage starts from.

Retention during a stage: every `retest_every` checkpoints (4 by default) the trainer runs the exam of each earlier
stage on that checkpoint and records the result in the `retention` list of `exams.json`, with the step and the
stage being trained (`during`). A checkpoint that forgot an earlier stage is not eligible as the stage's best one,
so the next stage starts from a checkpoint that keeps every skill. When the best checkpoint has not been tested yet,
it is tested before the stage ends, and the next best takes its place if it forgot.

Retention at the end: when a stage is done on a checkpoint that passed, the trainer also runs the exam of every earlier
stage of the run (`RetainingEnvironment.examine`) on that checkpoint. An earlier stage is retained when the
checkpoint still passes its rules, or when its main metric is within the exam's noise band of the earlier
stage's own best exam. A stage that forgot an earlier stage has not passed: it fails, "forgot" with the stage
names. The checkpoint a run ends on is the last stage's best one, so it is examined on every stage.

A stage that ends without a pass and goes on (`advance_on_fail`) has its best checkpoint tested too; that result is
recorded and does not gate.

A stage that passed and plateaued, or passed and hit its cap ("capped, not plateaued"), advances. A stage
that ended without passing (cap, collapse, plateau, or forgot an earlier stage) has failed and the run stops.
With `advance_on_fail` the run goes on from the best checkpoint of a failed stage instead: the stage stays
`failed` in `stages.json`, with `continued` set, and the verdict of the run (`CurriculumRun.passed`) is still
fail. A resumed run does the same. `continue_after_cap` is narrower: it only goes on past a stage at its cap.
The run also stops before a stage that has no environment yet, with a message saying so.

The run folder (`mapgen sim dashboard` reads it):

    curriculum.json        the curriculum definition
    stages.json            per stage: state, passed, plateaued, plateau_from and plateau_to,
                           plateau_flat (how many of the latest `plateau_window` exams are flat together),
                           plateau_window, capped, best checkpoint,
                           rule_results (each rule's verdict on the best checkpoint)
    exams.json             every exam, with its stage
    checkpoints/step-N.msgpack   the bytes the stage environment saves
    checkpoints/step-N.fingerprint.json   the layout and model versions beside it (level-0 and level-2 stages)
    metrics.jsonl, timing.jsonl  one line per logged step, tagged with the stage (when `log_every` is set)
    run.json               the commit, the device and the resume command

Nothing in the folder depends on the wall clock, so the same environments and settings give the same bytes.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Protocol, runtime_checkable

from mapgen.analyze.output import dumps
from mapgen.atomic import write_bytes_atomic
from mapgen.memory import device_memory_stats, process_memory_bytes
from mapgen.sim import aimexam, fingerprint, level0env, positionalexam, setuptiming
from mapgen.sim.curriculum import (
    CURRICULUM,
    FIRE_RATE_ALERT_SHARE,
    PLATEAU_RELATIVE,
    RELOAD_SHARE_ALERT_FACTOR,
    StageDeclaration,
    below_warm_start,
    curriculum_json,
    exam_score,
    fires_too_little,
    noise_band,
    reloads_too_much,
)
from mapgen.sim.heartbeat import Heartbeat
from mapgen.sim.jaxcache import compiles_so_far
from mapgen.sim.level0draw import GROUPS, DrawConfig, adapted_shares
from mapgen.sim.rehearsal import Rehearsing
from mapgen.sim.settings import HUMAN_LIMITS_VERSION_OFFSET
from mapgen.sim.skillsources import LEVEL0_SOURCES, SkillSource, rehearsed_sources, source_of_stage
from mapgen.sim.trainer import (
    TIMING_NAME,
    Trainer,
    add_counts,
    device_usage,
    release_compiled_memory,
    trim_heap,
    write_log_line,
)
from mapgen.sim.urgencyexam import EXAMS_KEY as URGENCIES_KEY
from mapgen.sim.urgencyexam import exam_at_urgencies
from mapgen.sim.weaponexam import CLASSES_KEY, exam_on_classes, exam_on_weapons
from mapgen.sim.weaponexam import EXAMS_KEY as WEAPONS_KEY

CURRICULUM_NAME: Final = "curriculum.json"
STAGES_NAME: Final = "stages.json"
STAGES_SCHEMA: Final = 1
EXAMS_NAME: Final = "exams.json"
EXAMS_SCHEMA: Final = "trainer_exams"
EXAMS_VERSION: Final = 10
# The version of a run whose exams also judge each urgency (`mapgen.sim.urgencyexam`) or each held-out weapon; a
# reader tells them apart by the exam's keys (`URGENCIES_KEY`, `WEAPONS_KEY`).
EXAMS_URGENCY_VERSION: Final = 11
CHECKPOINT_DIR: Final = "checkpoints"
END_STAGE_NAME: Final = "end_stage.json"


EXAM_KEY_PREFIX: Final = "exam_"


class _Stopped(Exception):
    """The run was asked to stop at a checkpoint."""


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


@runtime_checkable
class FingerprintedEnvironment(StageEnvironment, Protocol):
    """A stage environment whose checkpoint has a fingerprint (`mapgen.sim.fingerprint`)."""

    def fingerprint(self, state: Any) -> dict[str, Any]:
        """What the checkpoint of `state` was trained against, written beside the checkpoint."""


class RetainingEnvironment(StageEnvironment, Protocol):
    """A stage environment that can also examine a checkpoint of a later stage, without training it."""

    def examine(self, checkpoint: bytes) -> dict[str, Any]:
        """This stage's exam of the network in `checkpoint` (any stage's bytes), in the shape of `exam`."""


@dataclass(frozen=True)
class StageResult:
    """What a stage ended with."""

    name: str
    passed: bool
    plateaued: bool
    capped: bool
    best: int | None
    window: tuple[int, int] | None
    collapsed: bool = False

    @property
    def advances(self) -> bool:
        return self.passed and (self.plateaued or self.capped or self.collapsed)


@dataclass(frozen=True)
class CurriculumRun:
    """The end of a run: the last step, each finished stage, and why the run stopped (None: every stage ran)."""

    step: int
    results: tuple[StageResult, ...]
    stopped: str | None

    @property
    def failed(self) -> tuple[str, ...]:
        """The stages that ended without a pass, in order (a run that went on past them still failed)."""
        return tuple(r.name for r in self.results if not r.advances)

    @property
    def passed(self) -> bool:
        """The verdict: every stage ran and none failed."""
        return self.stopped is None and not self.failed


def _progress(
    decl: StageDeclaration,
    exams: list[dict[str, Any]],
    best: dict[str, Any] | None,
    result: StageResult,
    window: tuple[int, int] | None,
    *,
    forgotten: frozenset[int] | set[int] = frozenset(),
) -> dict[str, Any]:
    """The status entry's fields after an exam: the pass, the plateau, the best checkpoint and what was not measured."""
    margin = None if best is None else decl.rank(best, exams[0])
    return {
        "passed": result.passed,
        "plateaued": result.plateaued,
        "plateau_from": None if window is None else window[0],
        "plateau_to": None if window is None else window[1],
        "plateau_flat": _plateau_flat(decl, exams, forgotten),
        "plateau_window": decl.plateau_window,
        "rule_results": [] if best is None else decl.rule_results(best, exams[0]),
        **(
            {}
            if best is None or URGENCIES_KEY not in best
            else {"urgency_margins": decl.urgency_margins(best, exams[0])}
        ),
        **({} if best is None or WEAPONS_KEY not in best else {"weapon_rows": decl.weapon_rows(best, exams[0])}),
        **({} if best is None or CLASSES_KEY not in best else {"class_rows": decl.class_rows(best, exams[0])}),
        "not_passed_reason": None if best is None else decl.not_passed_reason(best, exams[0]),
        "benchmark_flaws": [] if best is None else decl.benchmark_flaws(best),
        "capped": result.capped,
        "collapsed": result.collapsed,
        "checkpoint": result.best,
        "best_checkpoint": result.best,
        "margin": None if margin is None else round(margin, 6),
        "learning": _learning(decl, exams, best),
        "not_measured": [] if best is None else decl.not_measured(best, exams[0]),
        "not_used": decl.not_used(),
        "checkpoints": [int(e["step"]) for e in exams],
    }


EXAM_SEED_STRIDE: Final = 1000  # exams alternate between the configured exam seed and one this far from it


def _seed_of(env: StageEnvironment, index: int) -> int | None:
    """The seed exam number `index` of a stage plays with: the configured one on even exams, else shifted."""
    base = getattr(getattr(env, "config", None), "exam_seed", None)
    return None if not isinstance(base, int) else base + EXAM_SEED_STRIDE * (index % 2)


@contextmanager
def _exam_seed(env: StageEnvironment, seed: int | None) -> Iterator[None]:
    """Play the exam with `seed` (from `_seed_of`) and put the configured config back after."""
    config = getattr(env, "config", None)
    if config is None or seed is None or seed == config.exam_seed:
        yield
        return
    try:
        env.config = config.model_copy(update={"exam_seed": seed})  # type: ignore[attr-defined]
    except AttributeError:  # an environment that does not take a new config plays with its own seed
        yield
        return
    try:
        yield
    finally:
        env.config = config  # type: ignore[attr-defined]


@contextmanager
def _timed(parts: dict[str, float], name: str) -> Iterator[None]:
    """Add the seconds the block takes to `parts[name]`."""
    began = time.monotonic()
    try:
        yield
    finally:
        parts[name] = parts.get(name, 0.0) + time.monotonic() - began


def request_end_stage(run_dir: Path, stage: str | None = None) -> Path:
    """Ask the trainer of `run_dir` to end the current stage (or `stage`, when it is the current one) at its next
    checkpoint, as if it reached its cap."""
    path = run_dir / END_STAGE_NAME
    write_bytes_atomic(path, dumps({"stage": stage}))
    return path


def checkpoint_path(run_dir: Path, step: int) -> Path:
    return run_dir / CHECKPOINT_DIR / f"step-{step:08d}.msgpack"


def _flat(decl: StageDeclaration, window: list[dict[str, Any]]) -> bool:
    """Whether every declared metric on the hold-out maps stays inside the plateau band over these exams."""
    for metric in decl.metrics:
        values = [exam_score(e, "holdout", "policy", metric.key) for e in window]
        if any(v is None for v in values):
            continue
        band = max((exam_score(e, "holdout", "spread", metric.key) or 0.0) for e in window)
        found = [v for v in values if v is not None]
        band = max(band, PLATEAU_RELATIVE * max(abs(v) for v in found))
        if max(found) - min(found) > band:
            return False
    return True


def _improved(
    decl: StageDeclaration,
    exams: list[dict[str, Any]],
    window: list[dict[str, Any]],
    forgotten: frozenset[int] | set[int] = frozenset(),
) -> bool:
    """Whether an exam of `window` ranks above every exam before it, by the ranking that picks the best checkpoint
    (checkpoints that forgot an earlier stage are not eligible there either)."""
    earlier = exams[: len(exams) - len(window)]
    best = best_exam(decl, exams, forgotten)
    if best is None:
        return False
    if not earlier:
        return True
    return any(int(e["step"]) == int(best["step"]) for e in window)


def _stalled(
    decl: StageDeclaration,
    exams: list[dict[str, Any]],
    window: list[dict[str, Any]],
    forgotten: frozenset[int] | set[int] = frozenset(),
) -> bool:
    """Whether a stage that has not passed made no progress in `window`: its best checkpoint, by the ranking that
    picks it (without the `forgotten` steps), is older than the window. A metric that already passes cannot keep
    such a stage running."""
    best = best_exam(decl, exams, forgotten)
    if best is None or decl.passes(best, exams[0]):
        return False
    return not _improved(decl, exams, window, forgotten)


def _two_passes(decl: StageDeclaration, exams: list[dict[str, Any]]) -> tuple[int, int] | None:
    """The steps of the last two exams when every rule passes on both and they used different seeds, else None.

    A stage advances on two such exams in a row: one pass can be luck. An exam that records no seed counts as
    having its own (the trainer gives each exam its own seed)."""
    if len(exams) < 2 or not decl.metrics:
        return None
    first, second = exams[-2], exams[-1]
    if first.get("exam_seed") is not None and first.get("exam_seed") == second.get("exam_seed"):
        return None
    if not (decl.passes(first, exams[0]) and decl.passes(second, exams[0])):
        return None
    return int(first["step"]), int(second["step"])


def _plateau_state(
    decl: StageDeclaration, exams: list[dict[str, Any]], forgotten: frozenset[int] | set[int] = frozenset()
) -> tuple[tuple[int, int] | None, bool]:
    """The plateau window (see `_plateau`) and whether it is there because the stage stalled."""
    window = exams[-decl.plateau_window :]
    if len(window) < decl.plateau_window or len(exams) < decl.min_exams or not decl.metrics:
        return None, False
    stalled = _stalled(decl, exams, window, forgotten)
    if not stalled and not _flat(decl, window):
        return None, False
    return (int(window[0]["step"]), int(window[-1]["step"])), stalled


def _plateau(
    decl: StageDeclaration, exams: list[dict[str, Any]], forgotten: frozenset[int] | set[int] = frozenset()
) -> tuple[int, int] | None:
    """The first and last step of the plateau window, when the last exams are inside the spread or, for a stage that
    has not passed, the best checkpoint did not improve within them."""
    return _plateau_state(decl, exams, forgotten)[0]


def _plateau_flat(
    decl: StageDeclaration, exams: list[dict[str, Any]], forgotten: frozenset[int] | set[int] = frozenset()
) -> int:
    """How many of the latest exams, at most `plateau_window`, are flat together or stalled:
    `plateau_window` when `_plateau` finds a window, fewer otherwise (also when the stage has too few exams)."""
    if _plateau(decl, exams, forgotten) is not None:
        return decl.plateau_window
    top = min(decl.plateau_window, len(exams))
    if len(exams) < decl.min_exams or not decl.metrics:
        top = min(top, decl.plateau_window - 1)
    for count in range(top, 0, -1):
        if _flat(decl, exams[-count:]) or _stalled(decl, exams, exams[-count:], forgotten):
            return count
    return 0


def _learning(
    decl: StageDeclaration, exams: list[dict[str, Any]], best: dict[str, Any] | None
) -> dict[str, Any] | None:
    """The main metric at the warm start, at the best checkpoint and for the scripted benchmark."""
    if decl.main_metric is None or best is None or not exams:
        return None
    key = decl.main_metric
    values = {
        "warm_start": exam_score(exams[0], "holdout", "policy", key),
        "best": exam_score(best, "holdout", "policy", key),
        "scripted": exam_score(best, "holdout", "scripted", key),
    }
    return {"metric": key, **{k: None if v is None else round(v, 6) for k, v in values.items()}}


def read_exams_file(path: Path) -> dict[str, Any]:
    """The exams document at `path`."""
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return document


def best_exam(
    decl: StageDeclaration, exams: list[dict[str, Any]], forgotten: frozenset[int] | set[int] = frozenset()
) -> dict[str, Any] | None:
    """The exam with the largest rank (the earliest on a tie); the last exam when none can be ranked.

    Checkpoints at the steps in `forgotten` (they lost an earlier stage) are not eligible. When none is left, they
    all are: the stage then fails on the forgetting instead of having no best checkpoint."""
    # Only a forgotten checkpoint needs its step read: with none forgotten, every exam is eligible.
    eligible = ([e for e in exams if int(e["step"]) not in forgotten] or exams) if forgotten else exams
    best: dict[str, Any] | None = None
    best_rank = 0.0
    for exam in eligible:
        rank = decl.rank(exam, exams[0])
        if rank is None:
            continue
        if best is None or rank > best_rank:
            best, best_rank = exam, rank
    return best if best is not None else (eligible[-1] if eligible else None)


def _collapsed(decl: StageDeclaration, exams: list[dict[str, Any]], best: dict[str, Any] | None, local: int) -> bool:
    """Whether the last `collapse_window` exams all sit clearly below the best exam.

    "Clearly below" is, for a stage with a main metric, a drop of that metric beyond the exam's noise band
    (`noise_band`, the same band the dashboard's stall alerts use); for another stage, a rank more than
    `collapse_drop` below the best one.

    A stage cannot collapse while it clones the scripted controller (`local`, its steps so far, is within
    `collapse_after`), nor before its best exam has a positive rank: a stage that never passed is still learning.
    """
    if best is None or len(exams) < decl.collapse_window or local <= decl.collapse_after:
        return False
    top = decl.rank(best, exams[0])
    if top is None or top <= 0:
        return False
    main = next((m for m in decl.metrics if m.key == decl.main_metric), None)
    top_value = None if main is None else exam_score(best, "holdout", "policy", main.key)
    for exam in exams[-decl.collapse_window :]:
        if main is not None and top_value is not None:
            # The main metric must be worse than the best by more than the exam's noise band.
            value = exam_score(exam, "holdout", "policy", main.key)
            sign = 1.0 if main.better == "higher" else -1.0
            if value is None or sign * (top_value - value) <= noise_band(exam, "holdout", main.key, top_value):
                return False
            continue
        rank = decl.rank(exam, exams[0])
        if rank is None or rank >= top - decl.collapse_drop:
            return False
    return True


# How far a retained rule's value may fall from the stage's own best, as a share of that value.
RETENTION_SKIPPED_SPLIT: Final = "training"  # rules on this split are not part of retention


def retention_entry(decl: StageDeclaration, exam: dict[str, Any], exams: list[dict[str, Any]]) -> dict[str, Any]:
    """How an earlier stage's exam of a later checkpoint compares with the stage's own result, rule by rule.

    `exams` are the earlier stage's own exams: the first is its warm start, the best is its own passing result.
    Every measured gating rule of the stage is re-judged on the checkpoint with the stage's pass rule (not
    significantly worse than the reference); there is no separate tolerance. Rules on the training split (the return,
    which moves between stages for reasons other than forgetting) are not re-judged.
    The stage is retained only when every such rule is, so one metric cannot hide a loss on another."""
    own = best_exam(decl, exams)
    passes = decl.passes(exam, exams[0])
    checked = {(r["metric"], r["split"]): r for r in decl.rule_results(exam, exams[0])}
    rules: list[dict[str, Any]] = []
    for rule in decl.rules:
        result = checked[(rule.metric, rule.split)]
        if not rule.gate or result["status"] != "measured" or rule.split == RETENTION_SKIPPED_SPLIT:
            continue
        value = exam_score(exam, rule.split, "policy", rule.metric)
        reference = exam_score(own, rule.split, "policy", rule.metric)
        band = None
        within = False
        rules.append(
            {
                "metric": rule.metric,
                "split": rule.split,
                "value": value,
                "own_best": reference,
                "band": band,
                "ok": bool(result["ok"]),
                "within_noise_band": within,
                "retained": bool(result["ok"]),
            }
        )
    metric, value, reference, band = decl.main_metric, None, None, None
    main = next((r for r in rules if r["metric"] == metric and r["split"] == "holdout"), None)
    if main is None:
        mm = next((m for m in decl.metrics if m.key == metric), None)
        if mm is not None and own is not None:
            value = exam_score(exam, "holdout", "policy", mm.key)
            reference = exam_score(own, "holdout", "policy", mm.key)
    else:
        value, reference, band = main["value"], main["own_best"], main["band"]
    retained = all(r["retained"] for r in rules) if rules else passes
    return {
        "stage": decl.name,
        "passes": passes,
        "benchmark_flaws": decl.benchmark_flaws(exam),
        "within_noise_band": retained and not all(r["ok"] for r in rules) if rules else False,
        "retained": retained,
        "metric": metric,
        "value": value,
        "own_best": reference,
        "band": band,
        "rules": rules,
        "step": int(exam["step"]),
    }


def release_exam_programs() -> None:
    """Drops the exams' compiled reset programs (and the maps they close over), then returns the freed memory. An
    exam compiles them again at its next checkpoint, with the same results."""
    aimexam._RESETS.clear()
    positionalexam._RESETS.clear()
    level0env._RESETS.clear()
    trim_heap()


class CurriculumTrainer:
    """One curriculum run in one folder."""

    def __init__(
        self,
        run_dir: Path,
        environments: Mapping[str, StageEnvironment],
        *,
        stages: tuple[StageDeclaration, ...] = CURRICULUM,
        checkpoint_every: int = 50,
        continue_after_cap: bool = False,
        advance_on_fail: bool = False,
        run_to_cap: bool = False,
        stop_on_collapse: bool = False,
        stop_after_checkpoints: int | None = None,
        log_every: int | None = None,
        memory_every: int = 0,
        free_exam_programs: bool = False,
        rehearsal_share: float = 0.0,
        force_pass: bool = False,
        retest_every: int = 4,
        fire_rate_alert_share: float = FIRE_RATE_ALERT_SHARE,
        adapt_draw_shares: bool = False,
        skill_sources: tuple[SkillSource, ...] = LEVEL0_SOURCES,
    ) -> None:
        if checkpoint_every < 1:
            raise CurriculumError("checkpoint_every must be at least 1")
        if retest_every < 1:
            raise CurriculumError("retest_every must be at least 1")
        # Every this many checkpoints of a stage, each earlier stage's exam runs on the checkpoint.
        self.retest_every = retest_every
        self.fire_rate_alert_share = fire_rate_alert_share
        # Move each stage's weapon-draw shares after each per-class exam (`_adapt_draw_shares`).
        self.adapt_draw_shares = adapt_draw_shares
        self.run_dir = run_dir
        self.environments = environments
        self.stages = stages
        self.checkpoint_every = checkpoint_every
        # A stage that hit its cap without passing normally ends the run; with this it still hands its best
        # checkpoint to the next stage (a smoke run that checks the plumbing, not the exam).
        self.continue_after_cap = continue_after_cap
        # A stage that failed for any reason still hands its best checkpoint to the next stage. The stage
        # stays failed and the run's verdict stays fail; the option only lets the run reach the later stages.
        self.advance_on_fail = advance_on_fail
        # Train every stage to its step cap: the plateau and the collapse do not end a stage.
        self.run_to_cap = run_to_cap
        # End a stage as failed ("collapsed") when the collapse alert fires (`below_warm_start`).
        self.stop_on_collapse = stop_on_collapse
        # Stop at a checkpoint when `stop` is set (SIGTERM) or after this many checkpoints of this call.
        self.stop = threading.Event()
        self.heartbeat: Heartbeat | None = None  # told the phase and step at each log line
        self.stop_after_checkpoints = stop_after_checkpoints
        # Write a `metrics.jsonl` and `timing.jsonl` line every this many steps (None: the environments log
        # themselves). The line holds what the environment kept of its last step in `logged`, if anything.
        self.log_every = log_every
        # Every this many steps (0: off) a `memory` line is written; the steps run in calls that end there.
        self.memory_every = memory_every
        # Drop the exams' compiled programs after each checkpoint: less memory held, and a compile at the next one.
        self.free_exam_programs = free_exam_programs
        # The share of each training batch that comes from the earlier stages that passed (see `_rehearse`).
        if not 0.0 <= rehearsal_share < 1.0:
            raise CurriculumError("rehearsal_share must be at least 0 and below 1")
        self.rehearsal_share = rehearsal_share
        # The skill sources the stages train, which decide what a stage rehearses (`_rehearse`).
        self.skill_sources = skill_sources
        # A smoke run: every stage counts as passed, so the hand-over (and the rehearsal that follows a pass) runs.
        self.force_pass = force_pass
        self._saved = 0
        self._after_checkpoint = False  # the next steps are the first after a checkpoint
        self._episodes = 0
        # Environment steps since the last logged line and its time, for the line's samples per second.
        self._samples = 0
        self._since = time.monotonic()
        self.exams: list[dict[str, Any]] = []
        # The retention exams: an earlier stage's exam of a checkpoint, with the stage being trained (`during`).
        self._requested = False
        self.retention: list[dict[str, Any]] = []
        self.status: dict[str, dict[str, Any]] = {}

    def _write(self, current: str | None, step: int, *, unbuilt: str | None = None) -> None:
        """Write the stage and exam files; `unbuilt` is the stage the run stopped before for lack of an environment."""
        stages: dict[str, Any] = {"schema": STAGES_SCHEMA, "current": current, "step": step, "stages": self.status}
        if unbuilt is not None:
            stages["stopped_unbuilt"] = unbuilt
        write_bytes_atomic(self.run_dir / STAGES_NAME, dumps(stages))
        judged = any(URGENCIES_KEY in e or WEAPONS_KEY in e or CLASSES_KEY in e for e in self.exams)
        exams = {
            "schema": EXAMS_SCHEMA,
            "version": (EXAMS_URGENCY_VERSION if judged else EXAMS_VERSION) + HUMAN_LIMITS_VERSION_OFFSET,
            "exams": self.exams,
        }
        if self.retention:
            exams["retention"] = self.retention
        write_bytes_atomic(self.run_dir / EXAMS_NAME, dumps(exams))

    def _log(
        self,
        decl: StageDeclaration,
        env: StageEnvironment,
        step: int,
        local: int,
        exam: dict[str, Any] | None = None,
        *,
        rate: float | None = None,
    ) -> None:
        logged = getattr(env, "logged", None) or {}
        # The update the step was: the loss it logged says it. An environment that logs neither falls back to the
        # first `collapse_after` steps of a stage that clones the scripted controller.
        if "bc_loss" in logged:
            phase = "bc"
        elif "policy_loss" in logged:
            phase = "ppo"
        else:
            phase = "bc" if local <= decl.collapse_after else "ppo"
        line: dict[str, Any] = {"step": step, "stage": decl.name, "phase": phase}
        if self._episodes:
            line["episodes"] = int(self._episodes)
        line.update({name: round(float(value), 6) for name, value in logged.items() if name != "samples"})
        # The exam's training-split scores of the declared metrics, so the stage page can draw them. They get their
        # own keys: the exam plays the greedy policy, so its numbers must never replace the training rollout's.
        for metric in decl.metrics:
            score = exam_score(exam, "training", "policy", metric.key)
            if score is not None:
                line[EXAM_KEY_PREFIX + metric.key] = round(score, 6)
        # The fire rate is no declared metric (the plateau test reads every declared one), so it is added here.
        fire_rate = exam_score(exam, "training", "policy", "fire_rate")
        if fire_rate is not None:
            line[EXAM_KEY_PREFIX + "fire_rate"] = round(fire_rate, 6)
        reload_share = exam_score(exam, "training", "policy", "reload_share")
        if reload_share is not None:
            line[EXAM_KEY_PREFIX + "reload_share"] = round(reload_share, 6)
        timing = device_usage()
        # The sample count may be a device array (`add_counts` skips the transfer while it adds); the log line is JSON.
        samples = float(self._samples)
        if samples:
            timing["samples_per_second"] = self._rate() if rate is None else rate
        write_log_line(self.run_dir, line, timing)
        self._log_memory(decl, step, "step")
        if self.heartbeat is not None:
            self.heartbeat.update(phase, step)
        self._samples, self._since = 0, time.monotonic()

    def _rate(self) -> float:
        """Environment steps per second since the last reset of the window, in the training steps only."""
        return round(float(self._samples) / max(time.monotonic() - self._since, 1e-9), 1)

    def _phase(self, decl: StageDeclaration, phase: str, step: int, part: str | None = None) -> None:
        if self.heartbeat is not None:
            self.heartbeat.set_phase(decl.name, phase, step, part)

    def _stop_if_asked(self, decl: StageDeclaration, step: int) -> None:
        """End the run at this checkpoint when a stop was requested or the checkpoint limit is reached."""
        limit = self.stop_after_checkpoints
        if self.stop.is_set() or (limit is not None and self._saved >= limit):
            self._phase(decl, "stopping", step)
            raise _Stopped

    def _log_timing(self, decl: StageDeclaration, step: int, phase: str, **parts: float | str) -> None:
        """Append the seconds of each part of a checkpoint (`phase` "checkpoint") or of the steps right after it
        (`after_checkpoint`) to `timing.jsonl`, when the run logs steps. The readers of the logged steps skip them."""
        if self.log_every is None:
            return
        line = {"phase": phase, "stage": decl.name, "step": step, "time": round(time.time(), 3)}
        line.update({k: round(v, 3) if isinstance(v, float) else v for k, v in parts.items()})
        with (self.run_dir / TIMING_NAME).open("a", encoding="utf-8") as out:
            out.write(json.dumps(line, sort_keys=True) + "\n")

    def _free_after_checkpoint(self, env: StageEnvironment, exams: list[dict[str, Any]]) -> None:
        """Return memory after a checkpoint. After a stage's first one the compiler's freed memory (from the exam
        and retention programs) is trimmed; with `free_exam_programs` the exams' programs are dropped at each."""
        if self.free_exam_programs:
            # A record rollout on the writer thread may be reading the programs about to be dropped.
            self._flush_replays(env)
            release_exam_programs()
        elif len(exams) == 1:
            trim_heap()

    def _log_after_first_step(self, decl: StageDeclaration, step: int) -> None:
        """The first step compiles the stage's programs; the compiler's freed memory stays in the allocator until it
        is trimmed. Trims, then writes the `after_first_step` memory line."""
        trim_heap()
        self._log_memory(decl, step, "after_first_step")

    def _log_between(self, decl: StageDeclaration, env: StageEnvironment, step: int, local: int) -> None:
        """The log line of a step that is no checkpoint: the logged steps write their own `step` memory line, and
        a step of `memory_every` that is not logged writes only that."""
        if self.log_every is None:
            return
        if local % self.log_every == 0:
            self._log(decl, env, step, local)
        elif self.memory_every and local % self.memory_every == 0:
            self._log_memory(decl, step, "step")

    def _log_memory(self, decl: StageDeclaration, step: int, part: str) -> None:
        """Append the process's resident memory at `part` of a stage (one `memory` line of `timing.jsonl`) with the
        compiles so far and the device's memory counters, when the run logs steps. Part `step` is written at every
        logged step, to show where memory grows. The readers of the logged steps skip it."""
        self._log_timing(
            decl,
            step,
            "memory",
            part=part,
            **process_memory_bytes(),
            compiles_total=compiles_so_far(),
            **device_memory_stats(),
        )

    def _log_setup(self, decl: StageDeclaration, step: int, seconds: float) -> None:
        """Append the parts of the setup (`mapgen.sim.setuptiming`) as `setup` lines with a `part` key to
        `timing.jsonl`, and, when the run logs steps, the stage's own total (the readers of the log steps skip them)."""
        parts = [{"phase": "setup", "stage": decl.name, "step": step, **p} for p in setuptiming.drain()]
        if self.log_every is not None:
            parts.append({"phase": "setup", "stage": decl.name, "step": step, "setup_seconds": round(seconds, 3)})
        if not parts:
            return
        with (self.run_dir / TIMING_NAME).open("a", encoding="utf-8") as out:
            for line in parts:
                out.write(json.dumps({**line, "time": round(time.time(), 3)}, sort_keys=True) + "\n")

    def _save(self, env: StageEnvironment, state: Any, step: int) -> None:
        path = checkpoint_path(self.run_dir, step)
        path.parent.mkdir(exist_ok=True)
        write_bytes_atomic(path, env.save(state))
        # Only an environment that says what its checkpoint was trained against (a `FingerprintedEnvironment`:
        # level 0 and level 2) gets a sidecar.
        if isinstance(env, FingerprintedEnvironment):
            fingerprint.write_sidecar(path, env.fingerprint(state))

    def _advance(
        self, decl: StageDeclaration, env: StageEnvironment, state: Any, step: int, local: int
    ) -> tuple[Any, int]:
        """The state after the next steps and their count: one step, or, when the environment runs several
        in one call, every step up to the next logged step, checkpoint or the cap. Counts their episodes."""
        began = time.monotonic()
        if hasattr(env, "steps"):
            ahead = [self.checkpoint_every - local % self.checkpoint_every, decl.step_cap - local]
            if self.log_every is not None:
                ahead.append(self.log_every - local % self.log_every)
            if self.log_every is not None and self.memory_every:
                ahead.append(self.memory_every - local % self.memory_every)
            count = max(1, min(ahead))
            state = env.steps(state, step, count)
        else:
            count, state = 1, env.step(state, step)
        if self._after_checkpoint:
            self._log_timing(decl, step + count, "after_checkpoint", seconds=time.monotonic() - began, steps=count)
            self._after_checkpoint = False
        self._episodes += getattr(env, "episodes", 0)
        self._samples = add_counts(self._samples, getattr(env, "samples", 0))
        return state, count

    def _begin(
        self,
        decl: StageDeclaration,
        env: StageEnvironment,
        start: bytes | None,
        step: int,
        *,
        origin: int | None,
        begun: int | None,
    ) -> tuple[Any, list[dict[str, Any]], dict[str, Any], int]:
        """The state a stage starts or resumes from, the exams it has, its status entry and its steps so far."""
        if begun is None:
            entry: dict[str, Any] = {"state": "training", "starts_from_checkpoint": origin}
            state = env.start(start)
            self.status[decl.name] = entry
            # The stage shows as training from its start, not from its first checkpoint.
            self._write(decl.name, step)
            return state, [], entry, 0
        exams = [e for e in self.exams if e["stage"] == decl.name]
        state = env.start(checkpoint_path(self.run_dir, step).read_bytes())
        return state, exams, self.status[decl.name], step - begun

    def _rehearsable(self, name: str) -> bool:
        """Whether an earlier stage is rehearsed: it passed, or (with `advance_on_fail`) it failed and the run went
        on from its best checkpoint."""
        entry = self.status.get(name, {})
        if entry.get("passed"):
            return True
        return bool(self.advance_on_fail and entry.get("state") == "failed" and entry.get("best_checkpoint"))

    def _rehearse(self, decl: StageDeclaration, env: StageEnvironment, entry: dict[str, Any]) -> None:
        """Make the stage's batches a mix: `rehearsal_share` of each batch comes from the earlier stages that
        passed (or failed and were advanced past with `advance_on_fail`), split evenly. Only stages whose
        environment draws episodes (`draw_episodes`) can be rehearsed. A stage that trains a skill source
        rehearses only the stages of the sources it draws (`skillsources.rehearsed_sources`): the finished
        aggregates and single stages, and the finished skills of its own group.
        The stage's status entry names the share, the stages and their episodes per batch (nothing when none)."""
        setter = getattr(env, "rehearse_with", None)
        if setter is None:
            return
        names = [s.name for s in self.stages]
        earlier = [
            (s.name, self.environments[s.name])
            for s in self.stages[: names.index(decl.name)]
            if s.name in self.environments
            and self._rehearsable(s.name)
            and hasattr(self.environments[s.name], "draw_episodes")
        ]
        current = source_of_stage(decl.name, self.skill_sources)
        if current is not None:
            finished = {
                source.name: name
                for name, _ in earlier
                if (source := source_of_stage(name, self.skill_sources)) is not None
            }
            drawn = {finished[n] for n in rehearsed_sources(current.name, finished, self.skill_sources)}
            earlier = [(n, e) for n, e in earlier if n in drawn]
        setter(self.rehearsal_share, [e for _, e in earlier])
        counts = env.episode_counts(env.episode_config().batch) if earlier else []  # type: ignore[attr-defined]
        entry.pop("rehearsal", None)
        if counts:
            entry["rehearsal"] = {
                "share": self.rehearsal_share,
                "stages": [n for n, _ in earlier],
                "episodes": dict(zip((n for n, _ in earlier), counts, strict=True)),
            }

    def _set_up(
        self,
        decl: StageDeclaration,
        env: StageEnvironment,
        start: bytes | None,
        step: int,
        *,
        origin: int | None,
        begun: int | None,
    ) -> tuple[Any, list[dict[str, Any]], dict[str, Any], int]:
        """The stage's setup, with each finished part written to the run's timing file and shown as the phase."""
        self._phase(decl, "setup", step)

        def shown(part: str) -> None:
            self._phase(decl, "setup", step, part)

        setuptiming.listeners.append(shown)
        try:
            # Each part of the setup (a map's hull links) is written when it ends, so a stopped setup still shows it.
            with setuptiming.written_to(self.run_dir / TIMING_NAME, phase="setup", stage=decl.name, step=step):
                state, exams, entry, local = self._begin(decl, env, start, step, origin=origin, begun=begun)
                self._log_memory(decl, step, "after_start")
                self._rehearse(decl, env, entry)
        finally:
            setuptiming.listeners.remove(shown)
        self._phase(decl, "training", step)
        return state, exams, entry, local

    def _train(
        self,
        decl: StageDeclaration,
        env: StageEnvironment,
        start: bytes | None,
        step: int,
        origin: int | None,
        *,
        begun: int | None = None,
    ) -> tuple[StageResult, int]:
        """Train a stage (`_train_stage`); whatever ends it (done, a stop, an error), its last record is on disk
        before the run goes on."""
        try:
            return self._train_stage(decl, env, start, step, origin, begun=begun)
        finally:
            self._flush_replays(env)
            # A later stage rehearses this one's episodes at the pool's own shares.
            if isinstance(env, Rehearsing):
                env.draw_shares = None

    def _train_stage(  # noqa: PLR0915 - the loop of one stage
        self,
        decl: StageDeclaration,
        env: StageEnvironment,
        start: bytes | None,
        step: int,
        origin: int | None,
        *,
        begun: int | None = None,
    ) -> tuple[StageResult, int]:
        """Train a stage from `start`; `begun` is the step the stage began at when this call resumes it."""
        began = time.monotonic()
        self._log_memory(decl, step, "stage_start")
        state, exams, entry, local = self._set_up(decl, env, start, step, origin=origin, begun=begun)
        # A resumed stage trains on at the shares its last exam set.
        last = next((e["draw_shares"] for e in reversed(exams) if "draw_shares" in e), None)
        if self.adapt_draw_shares and isinstance(env, Rehearsing):
            env.draw_shares = None if last is None else tuple(float(last[g]) for g in GROUPS)
        self._log_setup(decl, step, time.monotonic() - began)
        # Setup and cloning are not training: the rate window starts here.
        self._samples, self._since = 0, time.monotonic()
        after_checkpoint = False
        first_step = True
        while True:
            advanced = time.monotonic()
            state, count = self._advance(decl, env, state, step, local)
            if first_step:
                self._log_after_first_step(decl, step + count)
                first_step = False
            if after_checkpoint:
                self._log_timing(
                    decl, step + count, "after_checkpoint", seconds=time.monotonic() - advanced, steps=count
                )
                after_checkpoint = False
            step += count
            local += count
            capped = self._at_cap(decl, entry, local)
            # A stop request checkpoints at the current step, on or off the checkpoint grid; a resume starts there.
            asked = self.stop.is_set()
            if asked:
                print(f"stop requested at step {step}; stopping after this iteration", file=sys.stderr)
            checkpoint = local % self.checkpoint_every == 0 or capped or asked
            if not checkpoint:
                self._log_between(decl, env, step, local)
                continue
            parts: dict[str, float] = {}
            self._phase(decl, "exam", step)
            exam = self._checkpoint(decl, env, state, step, local, parts=parts)
            # Which rule an exam fails, with the learner's value, the benchmark's and the noise band.
            exam["rule_results"] = decl.rule_results(exam, exams[0] if exams else exam)
            exams.append(exam)
            self.exams.append(exam)
            self._adapt_draw_shares(decl, env, exams, step)
            if len(exams) % self.retest_every == 0:
                self._phase(decl, "retention", step)
                with _timed(parts, "retention_seconds"):
                    self._retest(decl, step)
            with _timed(parts, "retention_seconds"):
                result, done, best = self._decide(
                    decl, exams, capped, local, collapse=bool(self._alert_collapse(decl, exams, step))
                )
            entry.update(_progress(decl, exams, best, result, result.window, forgotten=self._forgotten(decl)))
            if done:
                with _timed(parts, "retention_seconds"):
                    result = self._finish(decl, exams, result, entry)
            with _timed(parts, "write_seconds"):
                self._write(decl.name, step)
            self._log_timing(decl, step, "checkpoint", **parts)
            self._phase(decl, "training", step)
            self._free_after_checkpoint(env, exams)
            # The next window starts after everything the checkpoint ran (save, exam, record, retention exams,
            # decision and writes), so only training steps count.
            self._since = time.monotonic()
            if done:
                return self._ended(env, result, step)
            self._after_checkpoint = True
            self._saved += 1
            self._stop_if_asked(decl, step)

    def _adapt_draw_shares(
        self, decl: StageDeclaration, env: StageEnvironment, exams: list[dict[str, Any]], step: int
    ) -> None:
        """With `adapt_draw_shares`, set the stage's training draw to the shares `level0draw.adapted_shares` gives
        for the newest exam's per-class margins, record them in that exam as `draw_shares` and log them on stderr.
        An exam with no per-class part (the draw off, a stage with no gun) changes nothing."""
        exam = exams[-1]
        if not self.adapt_draw_shares or CLASSES_KEY not in exam or not isinstance(env, Rehearsing):
            return
        shares = adapted_shares(DrawConfig().shares(), decl.class_margins(exam, exams[0]))
        exam["draw_shares"] = shares
        env.draw_shares = tuple(shares[g] for g in GROUPS)
        listed = ", ".join(f"{g} {shares[g]:.3f}" for g in GROUPS)
        print(f"mapgen: stage {decl.name} step {step}: weapon draw shares {listed}", file=sys.stderr)

    def _at_cap(self, decl: StageDeclaration, entry: dict[str, Any], local: int) -> bool:
        """Whether the stage is at its cap, or a request to end it is waiting and this step is a checkpoint."""
        self._requested = False
        return local >= decl.step_cap or (local % self.checkpoint_every == 0 and self._take_end_request(decl, entry))

    def _take_end_request(self, decl: StageDeclaration, entry: dict[str, Any]) -> bool:
        """Whether a request file asks to end this stage now; the file is removed when it does.

        A request that names another stage stays for that stage."""
        path = self.run_dir / END_STAGE_NAME
        try:
            wanted = json.loads(path.read_text(encoding="utf-8")).get("stage")
        except (OSError, ValueError, AttributeError):
            return False
        if wanted is not None and wanted != decl.name:
            return False
        path.unlink(missing_ok=True)
        entry["ended_by_request"] = True
        self._requested = True
        return True

    @staticmethod
    def _flush_replays(env: StageEnvironment) -> None:
        """Wait for the record rollout and replay files the stage's writer thread still has; its error is raised."""
        trainer = getattr(env, "trainer", None)
        if isinstance(trainer, Trainer):
            trainer.flush_writes()

    def _ended(self, env: StageEnvironment, result: StageResult, step: int) -> tuple[StageResult, int]:
        """The end of a stage, once the replay files it still writes are on disk."""
        self._flush_replays(env)
        return result, step

    def _decide(
        self, decl: StageDeclaration, exams: list[dict[str, Any]], capped: bool, local: int, *, collapse: bool = False
    ) -> tuple[StageResult, bool, dict[str, Any] | None]:
        """The stage's best exam among the checkpoints that kept the earlier stages, its result and whether it is done.

        A best checkpoint that is about to end the stage is examined on the earlier stages first; when it forgot
        one, the next best eligible checkpoint takes its place. `collapse` (the collapse alert fired) ends the stage
        when `stop_on_collapse` is set: failed, unless the best checkpoint passed before the collapse."""
        best = best_exam(decl, exams, self._forgotten(decl))
        result, done = self._judge(decl, exams, best, capped, local)
        if collapse and self.stop_on_collapse and not done:
            return replace(result, collapsed=True), True, best
        while done and result.advances and best is not None:
            if not any(not r["retained"] for r in self._retention(decl, int(best["step"]))):
                break
            forgotten = self._forgotten(decl)
            following = best_exam(decl, exams, forgotten)
            if following is best or all(int(e["step"]) in forgotten for e in exams):
                break
            best = following
            result, done = self._judge(decl, exams, best, capped, local)
        return result, done, best

    def _finish(
        self, decl: StageDeclaration, exams: list[dict[str, Any]], result: StageResult, entry: dict[str, Any]
    ) -> StageResult:
        """End the stage: record its retention and set its state and result text."""
        if result.advances:
            result = self._forget(decl, result, entry)
        elif lost := self._lost(decl, exams):
            # The checkpoints that passed all forgot an earlier stage.
            entry["forgot"] = lost
            top = best_exam(decl, exams)
            entry["retention"] = [] if top is None else self._retention(decl, int(top["step"]))
        elif self.advance_on_fail and result.best is not None:
            entry["retention"] = self._retention(decl, result.best)
        self._label(entry, result, result.collapsed)
        if not result.advances and result.best is not None:
            best_exam_at = next((e for e in exams if int(e["step"]) == result.best), None)
            reasons = [] if best_exam_at is None else decl.unmeasured_required_reasons(best_exam_at)
            if reasons:
                entry["result"] += ", " + ", ".join(reasons)
        return result

    def _judge(
        self,
        decl: StageDeclaration,
        exams: list[dict[str, Any]],
        best: dict[str, Any] | None,
        capped: bool,
        local: int,
    ) -> tuple[StageResult, bool]:
        """The stage's result with `best` as its best exam, and whether the stage is done."""
        passed = best is not None and (self.force_pass or decl.passes(best, exams[0]))
        window = _two_passes(decl, exams)
        collapsed = _collapsed(decl, exams, best, local)
        if capped and window is None and not (self.run_to_cap or self.force_pass or collapsed or self._requested):
            # A stage that reaches its cap without two passing exams in a row failed, whatever its best exam did.
            passed = False
        result = StageResult(
            decl.name,
            passed,
            window is not None,
            capped,
            None if best is None else int(best["step"]),
            window,
            collapsed,
        )
        return result, capped or (not self.run_to_cap and (result.advances or collapsed))

    def _forgotten(self, decl: StageDeclaration) -> set[int]:
        """The steps of this stage's checkpoints that a retention exam found to have forgotten an earlier stage."""
        return {int(r["step"]) for r in self.retention if r["during"] == decl.name and not r["retained"]}

    def _lost(self, decl: StageDeclaration, exams: list[dict[str, Any]]) -> list[str]:
        """The earlier stages that the stage's best checkpoint forgot, when it passes its own rules but is not
        eligible for that reason; empty otherwise."""
        top = best_exam(decl, exams)
        if top is None or int(top["step"]) not in self._forgotten(decl) or not decl.passes(top, exams[0]):
            return []
        return [r["stage"] for r in self._retention(decl, int(top["step"])) if not r["retained"]]

    def _retest(self, decl: StageDeclaration, step: int) -> None:
        self._retention(decl, step)

    def _checkpoint(
        self,
        decl: StageDeclaration,
        env: StageEnvironment,
        state: Any,
        step: int,
        local: int,
        *,
        parts: dict[str, float],
    ) -> dict[str, Any]:
        """Save the checkpoint, run its exam and write its replay records and log line; the seconds of each go
        to `parts`. The samples per second are taken before the save and the exam, so only training counts."""
        rate = self._rate()
        with _timed(parts, "save_seconds"):
            self._save(env, state, step)
        index = sum(1 for e in self.exams if e["stage"] == decl.name)
        seed = _seed_of(env, index)
        with _timed(parts, "exam_seconds"), _exam_seed(env, seed):
            exam = {
                **exam_at_urgencies(env, env.exam, state),
                **exam_on_weapons(env, env.exam, state),
                **exam_on_classes(env, env.exam, state),
                "stage": decl.name,
                "step": step,
                "exam_seed": seed,
            }
            exam["benchmark_flaws"] = decl.benchmark_flaws(exam)
            self._alert_fire_rate(decl, exam, step)
            self._alert_reloads(decl, exam, step)
        # The record plays the exam again and compiles; it goes before the log line, so the line holds the
        # compiles of its own checkpoint.
        if hasattr(env, "record"):
            trainer = getattr(env, "trainer", None)
            with _timed(parts, "record_seconds"):
                if isinstance(trainer, Trainer):
                    # The writer thread takes the jobs one after the other; training never waits for it. The
                    # stage's end flushes the queue and raises a write error.
                    trainer.background_writes = True
                env.record(state, step, self.run_dir)
        if self.log_every is not None:
            self._log(decl, env, step, local, exam, rate=rate)
        return exam

    def _alert_collapse(self, decl: StageDeclaration, exams: list[dict[str, Any]], step: int) -> list[str]:
        """Mark `collapse` in the newest exam and warn on stderr when the policy is under its warm start on the main
        metric (or far under the scripted fire rate) on two exams in a row. With `stop_on_collapse` the stage then
        ends as failed, so a broken reward costs a few exams, not the whole run."""
        reasons = below_warm_start(decl, exams, self.fire_rate_alert_share)
        if reasons:
            exams[-1]["collapse"] = reasons
            print(f"mapgen: warning: collapse: stage {decl.name} step {step}: {'; '.join(reasons)}", file=sys.stderr)
        return reasons

    def _alert_fire_rate(self, decl: StageDeclaration, exam: dict[str, Any], step: int) -> None:
        """Mark `fires_too_little` in the exam and warn on stderr (the run log) when the learner fires far less than
        the scripted shooter. An exam with no fire rates to compare gets no mark. It never changes a pass rule."""
        flag = fires_too_little(exam, self.fire_rate_alert_share)
        if flag is None:
            return
        exam["fires_too_little"] = flag
        if flag:
            print(
                f"mapgen: warning: stage {decl.name} step {step}: the policy fires less than "
                f"{self.fire_rate_alert_share:.0%} of the scripted shooter's rate in sight",
                file=sys.stderr,
            )

    @staticmethod
    def _alert_reloads(decl: StageDeclaration, exam: dict[str, Any], step: int) -> None:
        """Mark `reloads_too_much` in the exam and warn on stderr when the learner spends far more of its time in
        sight reloading than the scripted shooter. An exam with no shares to compare gets no mark. It never changes
        a pass rule."""
        flag = reloads_too_much(exam)
        if flag is None:
            return
        exam["reloads_too_much"] = flag
        if flag:
            print(
                f"mapgen: warning: stage {decl.name} step {step}: the policy reloads in sight more than "
                f"{RELOAD_SHARE_ALERT_FACTOR:g} times as often as the scripted shooter",
                file=sys.stderr,
            )

    @staticmethod
    def _label(entry: dict[str, Any], result: StageResult, collapsed: bool) -> None:
        """Set the final state and the result text of a stage that has ended."""
        by_request = ", ended by request" if entry.get("ended_by_request") else ""
        if entry.get("forgot"):
            entry["state"] = "failed"
            entry["result"] = "failed, forgot " + ", ".join(entry["forgot"])
        elif result.advances:
            entry["state"] = "passed"
            entry["result"] = (
                "passed, plateaued"
                if result.plateaued
                else "passed, stopped at best checkpoint after collapse"
                if collapsed
                else "capped, not plateaued" + by_request
            )
        else:
            entry["state"] = "failed"
            entry["result"] = (
                "failed, collapsed"
                if collapsed
                else "failed, plateaued"
                if result.plateaued
                else "failed, capped, not plateaued" + by_request
            )

    def _forget(self, decl: StageDeclaration, result: StageResult, entry: dict[str, Any]) -> StageResult:
        """Record the retention exams of a stage that advances; a stage that forgot an earlier one has not passed."""
        assert result.best is not None
        entry["retention"] = self._retention(decl, result.best)
        forgot = [r["stage"] for r in entry["retention"] if not r["retained"]]
        if not forgot:
            return result
        entry["forgot"] = forgot
        entry["passed"] = False
        return replace(result, passed=False)

    def _retention(self, decl: StageDeclaration, step: int) -> list[dict[str, Any]]:
        """The exam of each earlier stage on the checkpoint at `step`, in the order of the stages.

        Each is run once and kept in `self.retention`; a later call for the same step reads it back."""
        known = {r["stage"]: r for r in self.retention if r["during"] == decl.name and int(r["step"]) == step}
        data: bytes | None = None
        found: list[dict[str, Any]] = []
        for earlier in self.stages[: [s.name for s in self.stages].index(decl.name)]:
            if earlier.name in known:
                found.append({k: v for k, v in known[earlier.name].items() if k != "during"})
                continue
            env = self.environments.get(earlier.name)
            exams = [e for e in self.exams if e["stage"] == earlier.name]
            examine = getattr(env, "examine", None)
            if examine is None or not exams:
                continue
            if data is None:
                data = checkpoint_path(self.run_dir, step).read_bytes()
            exam = {**examine(data), "stage": earlier.name, "step": step}
            entry = retention_entry(earlier, exam, exams)
            self.retention.append({**entry, "during": decl.name})
            found.append(entry)
        return found

    def _logged_episodes(self) -> int:
        """The episodes of the last logged step of the run folder, so a resumed run keeps counting from there."""
        try:
            lines = (self.run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            return int(json.loads(lines[-1]).get("episodes", 0))
        except (OSError, ValueError, IndexError, AttributeError):
            return 0

    def _goes_on(self, result: StageResult) -> bool:
        """Whether the run continues after this finished stage."""
        if result.advances or (self.continue_after_cap and result.capped):
            return True
        return self.advance_on_fail and result.best is not None

    def _mark_continued(self, *results: StageResult) -> None:
        """Record that the run went on past these failed stages."""
        for result in results:
            entry = self.status.get(result.name)
            if entry is not None and entry.get("state") == "failed" and self.advance_on_fail:
                entry["continued"] = True

    def _resume(self) -> tuple[list[StageResult], int, str | None] | None:
        """The finished stages, the last step and the stage to resume, read from the run folder; None: a new run."""
        try:
            saved = json.loads((self.run_dir / STAGES_NAME).read_text(encoding="utf-8"))
            exams = read_exams_file(self.run_dir / EXAMS_NAME)
        except (OSError, ValueError):
            return None
        self.status = saved["stages"]
        self.exams = exams["exams"]
        self.retention = exams.get("retention", [])
        results: list[StageResult] = []
        for decl in self.stages:
            entry = self.status.get(decl.name)
            if entry is None:
                break
            if entry["state"] == "training":
                return results, int(saved["step"]), decl.name
            window = None if entry["plateau_from"] is None else (entry["plateau_from"], entry["plateau_to"])
            results.append(
                StageResult(
                    decl.name,
                    entry["passed"],
                    entry["plateaued"],
                    entry["capped"],
                    entry["best_checkpoint"],
                    window,
                    entry.get("collapsed", False),
                )
            )
        return results, int(saved["step"]), None

    def _refuse_unfit(self, stage: str, checkpoint: Path) -> None:
        """Raise `CurriculumError` when the level-0 run of `stage` cannot start from `checkpoint` (it was trained on
        another order interface)."""
        config = getattr(self.environments.get(stage), "config", None)
        refusal = None if config is None else fingerprint.order_interface_refusal(checkpoint, config)
        if refusal is not None:
            raise CurriculumError(refusal)

    def _read_start(self, stage: str, checkpoint: Path) -> tuple[bytes, int]:
        """The bytes of the checkpoint a run starts from and its step on the run's axis (0 when the name has none)."""
        self._refuse_unfit(stage, checkpoint)
        try:
            data = checkpoint.read_bytes()
        except OSError as error:
            raise CurriculumError(f"{checkpoint}: {error}") from error
        found = re.fullmatch(r"step-(\d+)\.msgpack", checkpoint.name)
        return data, int(found.group(1)) if found else 0

    def run(self, *, start: str | None = None, checkpoint: Path | None = None) -> CurriculumRun:
        """Run the stages in order from `start` (the first stage by default), from `checkpoint` if given.

        A run folder that already holds a run continues it: finished stages are kept and the stage that was
        stopped at a checkpoint resumes from its last one. `start` and `checkpoint` begin a new run instead.
        """
        names = [s.name for s in self.stages]
        if start is not None and start not in names:
            raise CurriculumError(f"unknown stage {start!r}; the stages are {names}")
        first = names.index(start) if start is not None else 0
        data: bytes | None = None
        step = 0
        origin: int | None = None
        if checkpoint is not None:
            data, step = self._read_start(self.stages[first].name, checkpoint)
            origin = step
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / CURRICULUM_NAME).write_bytes(dumps(curriculum_json(self.stages)))
        results: list[StageResult] = []
        resuming: str | None = None
        resumed = self._resume() if start is None and checkpoint is None else None
        if resumed is not None:
            results, step, resuming = resumed
            self._episodes = self._logged_episodes()
            first = len(results)
            self._mark_continued(*results)
            if results and not self._goes_on(results[-1]):
                return CurriculumRun(
                    step, tuple(results), f"stage {results[-1].name!r} did not pass its exam; the run stops"
                )
        for decl in self.stages[first:]:
            env = self.environments.get(decl.name)
            if env is None:
                stopped = f"stage {decl.name!r} has no environment yet; the run stops before it"
                self._write(decl.name, step, unbuilt=decl.name)
                return CurriculumRun(step, tuple(results), stopped)
            source = next((r for r in results if r.name == decl.starts_from), results[-1] if results else None)
            if source is not None:
                assert source.best is not None
                origin = source.best
                data = checkpoint_path(self.run_dir, origin).read_bytes()
            try:
                if decl.name == resuming:
                    previous = self.status.get(results[-1].name) if results else None
                    began = (
                        previous["checkpoints"][-1]
                        if previous is not None
                        else self.status[decl.name]["starts_from_checkpoint"] or 0
                    )
                    result, step = self._train(decl, env, data, step, origin, begun=began)
                else:
                    result, step = self._train(decl, env, data, step, origin)
            except _Stopped:
                return CurriculumRun(
                    self.exams[-1]["step"], tuple(results), "stopped at a checkpoint; run again to resume"
                )
            results.append(result)
            # The stage's compiled programs are no use to the next stage; held, they add up across stages.
            release_compiled_memory()
            self._mark_continued(result)
            if not self._goes_on(result):
                self._write(decl.name, step)
                return CurriculumRun(step, tuple(results), f"stage {decl.name!r} did not pass its exam; the run stops")
        self._write(None, step)
        return CurriculumRun(step, tuple(results), None)
