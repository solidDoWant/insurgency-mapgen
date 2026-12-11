"""The resumable sweep driver: an Optuna study over the trials of one stage (`docs/dev/sim-sweep.md`).

The study lives in a journal file in the sweep folder, so finished and pruned trials survive any stop. A trial
runs the setting with each seed in its own run folder (`trials/trial-NNNN/seed-S`), one checkpoint at a time in
lock step, and reports the median exam rank of the seeds after each round to the pruner. A stop (SIGTERM, the
pause file, the time window) ends each running trial at its next checkpoint and leaves it running in the
study; the next call of `SweepDriver.run` resumes every such trial from its checkpoints under its own number
before it starts a new one. The sampler is re-seeded from the trial number at each draw, so the study does
not depend on where it was stopped.
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
import warnings
from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Final

import optuna
from optuna.importance import PedAnovaImportanceEvaluator, get_param_importances
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import FrozenTrial, Trial, TrialState

from mapgen.sim.curriculum_run import environments as level0_environments
from mapgen.sim.curriculum_trainer import EXAMS_NAME, STAGES_NAME, best_exam
from mapgen.sim.sweep import (
    EnvironmentFactory,
    Setting,
    Shape,
    SweepError,
    check_hidden_matches,
    checkpoints_by_size,
    chosen_settings,
    load_space,
    run_trial,
    settings_for,
    trial_declaration,
)
from mapgen.sim.sweep_choice import choose
from mapgen.sim.sweep_stats import trial_stats
from mapgen.sim.trainer import TrainConfig

STATUS_SCHEMA: Final = 1
CONFIG_NAME: Final = "sweep.json"
STATUS_NAME: Final = "status.json"
PAUSE_NAME: Final = "pause"
STUDY_NAME: Final = "study.journal"
STUDY: Final = "sweep"
UNRANKED: Final = -1.0e9  # the rank of a checkpoint with no rule that has a value
SLOWDOWN_LIMIT: Final = 1.5
MIN_IMPORTANCE_TRIALS: Final = 4
SIZE_SETTINGS: Final = ("bc_steps", "rollout_episodes")  # what makes a trial long
WSL_NVIDIA_SMI: Final = Path("/usr/lib/wsl/lib/nvidia-smi")  # on WSL the tool is not on PATH


@dataclass(frozen=True)
class SweepConfig:
    """What a sweep is. It is written once to `sweep.json`; a start command that differs from it is refused."""

    stage: str
    base: dict[str, Any]
    trials: int = 24
    seeds: tuple[int, ...] = (1, 2, 3)
    sampler_seed: int = 0
    startup_trials: int = 12
    parallel: int = 1
    trial_memory_mb: int | None = None
    checkpoint: str | None = None
    checkpoints: tuple[str, ...] | None = None  # one start checkpoint per network size (`hidden`)
    space: str | None = None
    window: tuple[str, str] | None = None  # no trials between these local times ("18:00", "23:00")
    smoke: bool = False  # keep the base config's run sizes (`SIZE_SETTINGS`) instead of sampling them
    settings: tuple[str, ...] | None = None  # the only settings tuned; None: every setting of the stage

    def to_json(self) -> str:
        data = {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}
        if self.checkpoints is None:
            del data["checkpoints"]  # a sweep with one checkpoint keeps its earlier file bytes
        return json.dumps(data, sort_keys=True, indent=2) + "\n"

    @staticmethod
    def from_json(text: str) -> SweepConfig:
        data = json.loads(text)
        data["seeds"] = tuple(data["seeds"])
        data["window"] = None if data.get("window") is None else tuple(data["window"])
        data["settings"] = None if data.get("settings") is None else tuple(data["settings"])
        data["checkpoints"] = None if data.get("checkpoints") is None else tuple(data["checkpoints"])
        return SweepConfig(**data)


def choose_parallel(seconds_by_running: Mapping[int, float], limit: float = SLOWDOWN_LIMIT) -> int:
    """The largest number of runs at once whose per-checkpoint time is under `limit` times the single run's.

    `seconds_by_running` maps the number of runs at once to the measured seconds of one checkpoint. Without a
    single-run measurement the answer is 1.
    """
    solo = seconds_by_running.get(1)
    if solo is None or solo <= 0:
        return 1
    fit = [n for n, seconds in seconds_by_running.items() if seconds / solo < limit]
    return max(fit) if fit else 1


def _jax_memory() -> tuple[int, int] | None:
    """Used and total device memory in MB from the first JAX device that reports it, or None."""
    try:
        import jax  # noqa: PLC0415

        stats = jax.devices()[0].memory_stats()
    except Exception:  # any failure of the backend means no figure
        return None
    if not stats or "bytes_limit" not in stats:
        return None
    return int(stats.get("bytes_in_use", 0)) // 2**20, int(stats["bytes_limit"]) // 2**20


def gpu_state(
    wsl_tool: Path = WSL_NVIDIA_SMI, jax_memory: Callable[[], tuple[int, int] | None] = _jax_memory
) -> dict[str, Any]:
    """Device memory in use and utilisation from `nvidia-smi` (on PATH, or at the WSL path), else from JAX.

    Without either, `unknown`. JAX gives memory only, so `utilisation` stays `null` then.
    """
    unknown: dict[str, Any] = {"state": "unknown", "memory_used_mb": None, "memory_total_mb": None, "utilisation": None}
    tool = shutil.which("nvidia-smi") or (str(wsl_tool) if wsl_tool.is_file() else None)
    if tool is not None:
        try:
            out = subprocess.run(
                [tool, "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            ).stdout.splitlines()[0]
            used, total, util = (int(part.strip()) for part in out.split(","))
            return {"state": "ok", "memory_used_mb": used, "memory_total_mb": total, "utilisation": util}
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass
    found = jax_memory()
    if found is None:
        return unknown
    return {"state": "ok", "memory_used_mb": found[0], "memory_total_mb": found[1], "utilisation": None}


def in_window(window: tuple[str, str] | None, now: datetime) -> bool:
    """Whether the local time is inside the no-trials window (it may span midnight)."""
    if window is None:
        return False
    start, end = window
    here = now.strftime("%H:%M")
    return start <= here < end if start <= end else here >= start or here < end


def _rank(decl: Any, exams: list[dict[str, Any]]) -> float:
    best = best_exam(decl, exams)
    if best is None:
        return UNRANKED
    value = decl.rank(best, exams[0])
    return UNRANKED if value is None else float(value)


def _write_atomic(path: Path, text: str) -> None:
    # Each write gets its own temporary name, so threads writing the same file never move each other's temporary.
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        temporary.chmod(0o644)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


@dataclass
class SweepDriver:
    """Runs (or continues) the sweep in `directory`. `run` returns when the sweep is done or stopped."""

    directory: Path
    config: SweepConfig
    make_environments: EnvironmentFactory = level0_environments
    declaration: Any = None
    gpu: Callable[[], dict[str, Any]] = gpu_state
    clock: Callable[[], datetime] = datetime.now
    poll_seconds: float = 0.2
    stop: threading.Event = field(default_factory=threading.Event)
    stopped_because: str | None = None

    def __post_init__(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        config_path = self.directory / CONFIG_NAME
        if config_path.exists():
            if SweepConfig.from_json(config_path.read_text(encoding="utf-8")) != self.config:
                raise SweepError(f"{config_path} differs from this sweep's settings; a sweep keeps its settings")
        else:
            _write_atomic(config_path, self.config.to_json())
        space = load_space(Path(self.config.space)) if self.config.space else load_space()
        self.space: dict[str, Setting] = (
            {n: s for n, s in space.items() if n not in SIZE_SETTINGS} if self.config.smoke else space
        )
        if self.config.settings is not None:
            self.space = chosen_settings(self.space, self.config.stage, self.config.settings)
        if self.config.checkpoint is not None and self.config.checkpoints is not None:
            raise SweepError("a sweep takes one start checkpoint or one for each network size, not both")
        self.by_size: dict[Shape, Path] | None = None
        if self.config.checkpoint is not None:
            check_hidden_matches(self.space, self.config.stage, self.config.base, Path(self.config.checkpoint))
        elif self.config.checkpoints is not None:
            self.by_size = checkpoints_by_size(
                self.space, self.config.stage, self.config.base, [Path(c) for c in self.config.checkpoints]
            )
        self.lock = threading.Lock()
        self.study = optuna.create_study(
            study_name=STUDY,
            storage=JournalStorage(
                JournalFileBackend(
                    str(self.directory / STUDY_NAME), lock_obj=JournalFileOpenLock(str(self.directory / STUDY_NAME))
                )
            ),
            direction="maximize",
            pruner=optuna.pruners.SuccessiveHalvingPruner(),
            load_if_exists=True,
        )
        self.active: dict[int, str] = {}
        self._importance_cache: tuple[int, dict[str, float]] = (-1, {})
        self.seconds: dict[int, list[float]] = {}
        self.parallel = max(1, self.config.parallel)
        previous = self.directory / STATUS_NAME
        self.elapsed_before = 0.0
        if previous.exists():
            self.elapsed_before = float(json.loads(previous.read_text(encoding="utf-8")).get("elapsed_seconds", 0.0))
        self.began = time.monotonic()
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    # -- paths

    def trial_dir(self, number: int) -> Path:
        return self.directory / "trials" / f"trial-{number:04d}"

    def paused(self) -> str | None:
        if (self.directory / PAUSE_NAME).exists():
            return "pause file"
        if in_window(self.config.window, self.clock()):
            return "time window"
        return None

    # -- the loop

    def run(self) -> bool:
        """Run until every trial is finished (True) or a stop asks to end (False)."""
        import signal  # noqa: PLC0415

        previous = None
        if threading.current_thread() is threading.main_thread():
            previous = signal.signal(signal.SIGTERM, lambda *_: self._request_stop("SIGTERM"))
        try:
            return self._loop()
        finally:
            if previous is not None:
                signal.signal(signal.SIGTERM, previous)
            self.write_status()

    def _request_stop(self, why: str) -> None:
        self.stopped_because = self.stopped_because or why
        self.stop.set()

    def _next_trial(self) -> Trial | None:
        """A trial left running by an earlier stop, else a new one while the budget lasts."""
        for frozen in self.study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
            if frozen.number not in self.active:
                return Trial(self.study, frozen._trial_id)
        if len(self.study.get_trials(deepcopy=False)) >= self.config.trials:
            return None
        count = len(self.study.get_trials(deepcopy=False))
        self.study.sampler = TPESampler(
            seed=self.config.sampler_seed * 100003 + count, n_startup_trials=self.config.startup_trials
        )
        return self.study.ask()

    def _fits(self) -> bool:
        need = self.config.trial_memory_mb
        if need is None:
            return True
        state = self.gpu()
        if state["state"] != "ok":
            return True
        return bool(state["memory_total_mb"] - state["memory_used_mb"] >= need)

    def _loop(self) -> bool:
        pool = ThreadPoolExecutor(max_workers=max(1, self.config.parallel))
        futures: dict[Future[str], int] = {}
        try:
            while True:
                if not self.stop.is_set():
                    why = self.paused()
                    if why:
                        self._request_stop(why)
                while not self.stop.is_set() and len(futures) < self.parallel and self._fits():
                    trial = self._next_trial()
                    if trial is None:
                        break
                    self.active[trial.number] = "running"
                    futures[pool.submit(self._work, trial)] = trial.number
                    self.write_status()
                if not futures:
                    break
                done, _ = wait(futures, timeout=self.poll_seconds, return_when=FIRST_COMPLETED)
                for future in done:
                    number = futures.pop(future)
                    self.active.pop(number, None)
                    if future.exception() is not None:
                        self._fail(number, future.exception())
                    self._tune_parallel()
                    self.write_status()
        finally:
            pool.shutdown(wait=True)
        return not self.stop.is_set() and not self.study.get_trials(deepcopy=False, states=(TrialState.RUNNING,))

    def _tune_parallel(self) -> None:
        measured = {n: statistics.mean(v) for n, v in self.seconds.items() if v}
        if 1 in measured and len(measured) > 1:
            self.parallel = min(self.config.parallel, choose_parallel(measured))

    def _fail(self, number: int, error: BaseException | None) -> None:
        with self.lock:
            trial = Trial(self.study, self.study.get_trials(deepcopy=False)[number]._trial_id)
            trial.set_user_attr("failed", f"{type(error).__name__}: {error}")
            self.study.tell(number, state=TrialState.FAIL)

    # -- one trial

    def _values(self, trial: Trial) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for name, setting in settings_for(self.space, self.config.stage).items():
            assert setting.kind == "choice" or (setting.low is not None and setting.high is not None)
            if setting.kind == "choice":
                values[name] = trial.suggest_categorical(name, list(setting.values))
            elif setting.kind == "int":
                values[name] = trial.suggest_int(
                    name, int(setting.low or 0), int(setting.high or 0), step=setting.step or 1, log=setting.log
                )
            else:
                values[name] = trial.suggest_float(
                    name, float(setting.low or 0), float(setting.high or 0), log=setting.log
                )
        return values

    def _shape(self, values: Mapping[str, Any]) -> Shape:
        """The network shape a trial runs: its sampled values, else the base config's, else the default."""

        def pick(name: str) -> Any:
            return values.get(name, self.config.base.get(name, getattr(TrainConfig(), name)))

        return int(pick("hidden")), int(pick("depth")), bool(pick("layer_norm"))

    def _work(self, trial: Trial) -> str:
        values = self._values(trial)
        number = trial.number
        checkpoint = None if self.config.checkpoint is None else Path(self.config.checkpoint)
        if self.by_size is not None:
            checkpoint = self.by_size[self._shape(values)]
        seeds = self.config.seeds
        decl = trial_declaration(
            self.config.stage, self.config.base, values, seeds[0], space=self.space, declaration=self.declaration
        )[2]
        finished: dict[int, bool] = dict.fromkeys(seeds, False)
        ranks: dict[int, float] = {}
        rung = 0
        while True:
            rung += 1
            for seed in seeds:
                if finished[seed]:
                    continue
                folder = self.trial_dir(number) / f"seed-{seed}"
                have = self._exam_count(folder)
                if have >= rung:
                    continue
                began = time.monotonic()
                with self.lock:
                    running = len(self.active)
                try:
                    result = run_trial(
                        folder,
                        stage=self.config.stage,
                        base=self.config.base,
                        values=values,
                        seed=seed,
                        checkpoint=checkpoint,
                        space=self.space,
                        make_environments=self.make_environments,
                        stop_after_checkpoints=rung - have,
                        declaration=self.declaration,
                        stop=self.stop,
                    )
                except Exception:
                    # A seed that raises has no score; the trial fails and its other seeds keep what they have.
                    with self.lock:
                        trial.set_user_attr("seed_scores", [None if s == seed else ranks.get(s) for s in seeds])
                    raise
                took = time.monotonic() - began
                self.seconds.setdefault(running, []).append(took / max(1, rung - have))
                self._add_seconds(trial, took)
                if result.stopped is not None and self.stop.is_set():
                    self.write_status()
                    return "stopped"
                finished[seed] = self._stage_ended(folder)
            for seed in seeds:
                folder = self.trial_dir(number) / f"seed-{seed}"
                exams = self._exams(folder)
                ranks[seed] = _rank(decl, exams) if exams else UNRANKED
            score = float(statistics.median(ranks.values()))
            with self.lock:
                trial.set_user_attr("seed_scores", [ranks[s] for s in seeds])
            if all(finished.values()):
                with self.lock:
                    self.study.tell(trial, score)
                return "done"
            if rung not in trial.study.get_trials(deepcopy=False)[number].intermediate_values:
                trial.report(score, rung)
            if trial.should_prune():
                with self.lock:
                    trial.set_user_attr("pruned_at_rung", rung)
                    self.study.tell(trial, state=TrialState.PRUNED)
                return "pruned"
            self.write_status()

    def _add_seconds(self, trial: Trial, took: float) -> None:
        with self.lock:
            total = float(self.study.get_trials(deepcopy=False)[trial.number].user_attrs.get("seconds", 0.0)) + took
            trial.set_user_attr("seconds", total)

    def _stage_ended(self, folder: Path) -> bool:
        """Whether the stage of a trial folder passed or failed, so it has no further checkpoint."""
        try:
            saved = json.loads((folder / STAGES_NAME).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return bool(saved["stages"].get(self.config.stage, {}).get("state") in ("passed", "failed"))

    def _exam_count(self, folder: Path) -> int:
        return len(self._exams(folder))

    def _exams(self, folder: Path) -> list[dict[str, Any]]:
        path = folder / EXAMS_NAME
        if not path.exists():
            return []
        exams = json.loads(path.read_text(encoding="utf-8"))["exams"]
        return [e for e in exams if e.get("stage") == self.config.stage]

    # -- the status file

    def status(self) -> dict[str, Any]:
        with self.lock:
            frozen = self.study.get_trials(deepcopy=True)
        rows = [self._row(t) for t in frozen]
        done = [t for t in frozen if t.state == TrialState.COMPLETE]
        choice = choose(rows)
        elapsed = self.elapsed_before + time.monotonic() - self.began
        spent = [
            float(t.user_attrs.get("seconds", 0.0))
            for t in frozen
            if t.state in (TrialState.COMPLETE, TrialState.PRUNED)
        ]
        left = max(0, self.config.trials - len(spent))
        remaining = None if not spent else statistics.mean(spent) * left / max(1, self.parallel)
        return {
            "schema": "sweep_status",
            "schema_version": STATUS_SCHEMA,
            "stage": self.config.stage,
            "trials_planned": self.config.trials,
            "seeds": list(self.config.seeds),
            "stopped_because": self.stopped_because,
            "trials": rows,
            "best": choice["chosen"],
            "top": choice["top"],
            "choice_reason": choice["reason"],
            "elapsed_seconds": round(elapsed, 3),
            "remaining_seconds": None if remaining is None else round(remaining, 3),
            "gpu": self.gpu(),
            "importance": self._importance(done),
        }

    def _importance(self, done: list[FrozenTrial]) -> dict[str, float]:
        """How much each setting explains the score (Optuna's PED-ANOVA); kept until a trial finishes.

        Empty with fewer than four finished trials, where the estimate says nothing.
        """
        if len(done) < MIN_IMPORTANCE_TRIALS:
            return {}
        if self._importance_cache[0] != len(done):
            with self.lock, warnings.catch_warnings():
                warnings.simplefilter("ignore")  # the evaluator is marked experimental
                try:
                    found = get_param_importances(self.study, evaluator=PedAnovaImportanceEvaluator())
                except (ValueError, RuntimeError):
                    found = {}
            self._importance_cache = (len(done), {k: round(float(v), 6) for k, v in sorted(found.items())})
        return self._importance_cache[1]

    def _row(self, t: FrozenTrial) -> dict[str, Any]:
        state = {
            TrialState.COMPLETE: "done",
            TrialState.PRUNED: "pruned",
            TrialState.FAIL: "failed",
        }.get(t.state, "running")
        scores = t.user_attrs.get("seed_scores", [])
        numbers = [x for x in scores if x is not None]
        reason = None
        if state == "pruned":
            reason = f"behind the other trials at checkpoint {t.user_attrs.get('pruned_at_rung')}"
        elif state == "failed":
            reason = t.user_attrs.get("failed")
        score = t.value
        if state == "failed":
            score = None
        elif score is None and t.intermediate_values:
            score = t.intermediate_values[max(t.intermediate_values)]
        return {
            "number": t.number,
            "settings": {k: t.params[k] for k in sorted(t.params)},
            "seeds": list(self.config.seeds),
            "status": state,
            "reason": reason,
            "score": score,
            "seed_scores": scores,
            "seed_spread": None if not numbers else [min(numbers), max(numbers)],
            "ppo_stats": trial_stats(
                [self.trial_dir(t.number) / f"seed-{seed}" for seed in self.config.seeds], self.config.stage
            ),
            "seconds": round(float(t.user_attrs.get("seconds", 0.0)), 3),
            "run": f"trials/trial-{t.number:04d}",
        }

    def write_status(self) -> None:
        _write_atomic(self.directory / STATUS_NAME, json.dumps(self.status(), sort_keys=True, indent=2) + "\n")


def pause(directory: Path) -> None:
    """Ask a running sweep to stop at the next checkpoint of each trial and start no trial."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / PAUSE_NAME).write_text("", encoding="utf-8")


def clear_pause(directory: Path) -> None:
    (directory / PAUSE_NAME).unlink(missing_ok=True)
