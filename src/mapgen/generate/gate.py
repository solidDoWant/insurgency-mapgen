"""The gate: run the generate loop on briefs from consecutive seeds and keep the streak in `<out>/streak.json`.

The streak counts passing maps in seed order and falls to 0 on any failure; the gate passes at `TARGET`.
It records what produced the maps (git commit, prompt versions, model, Claude Code version, builder image tag
and baseline set). When any of those differs from the current value, the old results are dropped and a new
streak starts, because a change to the code or prompts makes the old maps say nothing about the new ones.
The exploit search (shadow mode) records its findings in each map's folder and never changes an outcome.
An `error` outcome stops the gate and records nothing, so that seed runs again when the gate resumes.
"""

import hashlib
import json
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mapgen.analyze.output import dumps
from mapgen.build.vmf import BuiltMap
from mapgen.generate.brief import Brief, new_brief
from mapgen.generate.llm import LLM, MODEL, USAGE_KEYS, sum_usage
from mapgen.generate.loop import BuildOutcome, BuildRunner, GenerateError, RunResult, SimMode, generate
from mapgen.generate.prompt import prompt_versions
from mapgen.sim.exploit import ExploitSearch
from mapgen.sim.screen import SIM_VERSION, SimScreen

STREAK_SCHEMA = {"name": "gate-streak", "version": 1}
STREAK_FILE = "streak.json"
TARGET = 20
_ENVIRONMENT_KEYS = (
    "git_commit",
    "prompt_versions",
    "model",
    "claude_version",
    "builder_tag",
    "baselines_sha256",
    "sim_mode",
    "sim_version",
    "sim_thresholds_sha256",
)


class _TagRunner:
    """Passes builds on to the real runner and remembers the builder image tag of the latest one."""

    def __init__(self, runner: BuildRunner) -> None:
        self.runner = runner
        self.tag: str | None = None

    def compile(self, built: BuiltMap, folder: Path) -> Path:
        return self.runner.compile(built, folder)

    def build(self, built: BuiltMap, folder: Path) -> BuildOutcome:
        outcome = self.runner.build(built, folder)
        tag = outcome.summary.get("builder_tag")
        if isinstance(tag, str):
            self.tag = tag
        return outcome


def git_commit() -> str | None:
    """The commit of the checkout the running code comes from, or `None` when it is not in a git checkout.

    Git runs in the code's own folder, so the answer does not depend on the working directory.
    """
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None


def baselines_sha256(baselines: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(baselines, sort_keys=True).encode("utf-8")).hexdigest()


def streak_length(maps: Sequence[Mapping[str, Any]]) -> int:
    """Passing maps at the end of the results, counted in seed order.

    A result counts only when every lower seed (from the first one on) has a result: it is held until then.
    """
    ordered = sorted(maps, key=lambda m: int(m["seed"]))
    contiguous: list[Mapping[str, Any]] = []
    for item in ordered:
        if contiguous and int(item["seed"]) != int(contiguous[-1]["seed"]) + 1:
            break
        contiguous.append(item)
    count = 0
    for item in reversed(contiguous):
        if item["outcome"] != "passed":
            break
        count += 1
    return count


def _totals(maps: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def total(key: str) -> int | float | None:
        counts = [m["tokens"][key] for m in maps if m["tokens"].get(key) is not None]
        return sum_usage(key, counts) if counts else None

    return {
        "maps": len(maps),
        "revisions": sum(int(m["revisions"]) for m in maps),
        "wall_seconds": round(sum(float(m["wall_seconds"]) for m in maps), 3),
        **{key: total(key) for key in USAGE_KEYS},
    }


def streak_document(environment: Mapping[str, Any], maps: Sequence[Mapping[str, Any]], target: int) -> dict[str, Any]:
    ordered = sorted((dict(m) for m in maps), key=lambda m: int(m["seed"]))
    length = streak_length(ordered)
    return {
        "schema": STREAK_SCHEMA,
        "environment": dict(environment),
        "target": target,
        "streak": length,
        "passed": length >= target,
        "maps": ordered,
        "totals": _totals(ordered),
    }


def read_streak(path: Path) -> dict[str, Any] | None:
    """The saved streak, or `None` when there is none."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise GenerateError(f"{path}: {error}") from error
    if (
        not isinstance(data, dict)
        or data.get("schema") != STREAK_SCHEMA
        or not isinstance(data.get("maps"), list)
        or not isinstance(data.get("environment"), dict)
    ):
        raise GenerateError(f"{path} is not a {STREAK_SCHEMA['name']} version {STREAK_SCHEMA['version']} file")
    return data


@dataclass(frozen=True)
class GateResult:
    document: dict[str, Any]
    stopped: str | None = None  # why the gate stopped on an error; `None` when it ended normally


def run_gate(
    llm: LLM,
    runner: BuildRunner,
    out: Path,
    *,
    from_seed: int | None = None,
    target: int = TARGET,
    max_maps: int = 100,
    max_revisions: int = 3,
    baselines: Sequence[Mapping[str, Any]] = (),
    model: str = MODEL,
    claude_version: str | None = None,
    commit: str | None = None,
    brief_for: Callable[[int], Brief] = new_brief,
    clock: Callable[[], float] = time.monotonic,
    progress: Callable[[str], None] = lambda _message: None,
    sim_mode: SimMode = "off",
    screen: SimScreen | None = None,
    parallel: int = 1,
    exploit: ExploitSearch | None = None,
) -> GateResult:
    """Run briefs from consecutive seeds until the streak reaches `target`, `max_maps` ran, or an error.

    Up to `parallel` seeds run at once. Results are recorded in seed order, so `streak.json` does not depend on
    which seed finishes first. After a failure no new seed starts until the running ones are done. After an
    error nothing new starts, the running seeds below the error seed are recorded, and the seeds above it are
    dropped and run again with the next call.
    """
    if target < 1 or max_maps < 1 or parallel < 1:
        raise GenerateError("target, max_maps and parallel must be at least 1")
    path = out / STREAK_FILE
    current: dict[str, Any] = {
        "git_commit": commit,
        "prompt_versions": prompt_versions(),
        "model": model,
        "claude_version": claude_version,
        "builder_tag": None,
        "baselines_sha256": baselines_sha256(baselines),
        "sim_mode": sim_mode if screen is not None else None,
        "sim_version": SIM_VERSION if screen is not None else None,
        "sim_thresholds_sha256": screen.thresholds_sha256 if screen is not None else None,
    }
    saved = read_streak(path)
    environment = dict(current)
    maps: list[dict[str, Any]] = []
    if saved is not None and commit is None:
        # Two unknown commits are not equal: without a commit the gate cannot tell that the code is unchanged.
        progress("the commit of the code is unknown: starting a new streak")
    elif saved is not None:
        recorded = saved["environment"]
        if all(recorded.get(k) == current[k] for k in _ENVIRONMENT_KEYS if k != "builder_tag"):
            environment["builder_tag"] = recorded.get("builder_tag")
            maps = list(saved["maps"])
        else:
            progress("the code, prompts, model or baselines changed: starting a new streak")
    seed = from_seed if from_seed is not None else max((int(m["seed"]) for m in maps), default=0) + 1
    # Starting at a seed drops the results from that seed up; a jump ahead drops the older ones too, as the
    # run before it ended in a reset.
    maps = [m for m in maps if int(m["seed"]) < seed]
    if maps and int(max(m["seed"] for m in maps)) + 1 != seed:
        maps = []
    pool = _SeedPool(
        run_seed=lambda seed, brief, tagged: generate(
            brief,
            llm,
            tagged,
            out,
            max_revisions=max_revisions,
            force=True,
            baselines=baselines,
            model=model,
            claude_version=claude_version,
            clock=clock,
            progress=progress,
            sim_mode=sim_mode,
            screen=screen,
            exploit=exploit,
        ),
        runner=runner,
        brief_for=brief_for,
        progress=progress,
        sim_mode=sim_mode,
        environment=environment,
        maps=maps,
        target=target,
        max_maps=max_maps,
        parallel=parallel,
        save=lambda: _save(path, out, environment, maps, target),
    )
    stopped = pool.run(seed)
    return GateResult(_save(path, out, environment, maps, target), stopped)


def _save(
    path: Path, out: Path, environment: Mapping[str, Any], maps: Sequence[Mapping[str, Any]], target: int
) -> dict[str, Any]:
    document = streak_document(environment, maps, target)
    out.mkdir(parents=True, exist_ok=True)
    path.write_bytes(dumps(document))
    return document


class _SeedPool:
    """Runs seeds on worker threads and records their results in seed order.

    Seeds finish in any order, but a result waits for every lower seed before it is recorded. Each seed gets its own
    `_TagRunner`, so the builder tag recorded for a seed is the one its own builds used.
    """

    def __init__(
        self,
        *,
        run_seed: Callable[[int, Brief, _TagRunner], RunResult],
        runner: BuildRunner,
        brief_for: Callable[[int], Brief],
        progress: Callable[[str], None],
        sim_mode: SimMode,
        environment: dict[str, Any],
        maps: list[dict[str, Any]],
        target: int,
        max_maps: int,
        parallel: int,
        save: Callable[[], object],
    ) -> None:
        self.run_seed = run_seed
        self.runner = runner
        self.brief_for = brief_for
        self.progress = progress
        self.sim_mode = sim_mode
        self.environment = environment
        self.maps = maps
        self.target = target
        self.max_maps = max_maps
        self.parallel = parallel
        self.save = save
        self.running: dict[Future[RunResult], int] = {}
        self.briefs: dict[int, Brief] = {}
        self.taggers: dict[int, _TagRunner] = {}
        self.finished: dict[int, RunResult] = {}
        self.next_seed = 0
        self.next_record = 0
        self.started = 0
        self.stopped: str | None = None
        self.halted = False  # a seed ended in an error: start nothing new, even while a lower seed still runs
        self.paused = False  # a seed failed: start nothing new until the running seeds are done

    def may_start(self) -> bool:
        if self.stopped is not None or self.halted or self.paused:
            return False
        if self.started >= self.max_maps or len(self.running) >= self.parallel:
            return False
        # Stop once the streak could reach the target from the seeds already started.
        return streak_length(self.maps) + (self.next_seed - self.next_record) < self.target

    def run(self, first_seed: int) -> str | None:
        """Run seeds from `first_seed`; return why the gate stopped on an error, or `None`."""
        self.next_seed = self.next_record = first_seed
        with ThreadPoolExecutor(max_workers=self.parallel) as pool:
            while True:
                while self.may_start():
                    seed = self.next_seed
                    self.briefs[seed] = self.brief_for(seed)
                    self.taggers[seed] = _TagRunner(self.runner)
                    self.progress(f"seed {seed}: {self.briefs[seed].map_name}")
                    self.running[pool.submit(self.run_seed, seed, self.briefs[seed], self.taggers[seed])] = seed
                    self.next_seed += 1
                    self.started += 1
                if not self.running:
                    break
                done, _ = wait(self.running, return_when=FIRST_COMPLETED)
                for future in sorted(done, key=lambda f: self.running[f]):
                    self.finished[self.running.pop(future)] = future.result()
                outcomes = {result.outcome for result in self.finished.values()}
                self.halted = self.halted or "error" in outcomes
                self.paused = self.paused or "failed" in outcomes
                self.record_finished()
                if not self.running:
                    self.paused = False
        if self.finished:
            self.progress(f"seeds {sorted(self.finished)} finished behind an error and run again next time")
        return self.stopped

    def record_finished(self) -> None:
        while self.stopped is None and self.next_record in self.finished:
            seed = self.next_record
            result = self.finished.pop(seed)
            self.next_record += 1
            if result.outcome == "error":
                self.stopped = f"seed {seed}: {result.error}"
                break
            tag = self.taggers[seed].tag
            if tag is not None:
                recorded_tag = self.environment["builder_tag"]
                if recorded_tag is not None and recorded_tag != tag:
                    self.progress("the builder image changed: starting a new streak")
                    self.maps.clear()
                self.environment["builder_tag"] = tag
            self.maps.append(
                {
                    **({"sim": result.run["sim"]["revisions"]} if self.sim_mode != "off" else {}),
                    "seed": seed,
                    "map": self.briefs[seed].map_name,
                    "outcome": result.outcome,
                    "revisions": result.revisions,
                    "wall_seconds": result.run["wall_seconds"],
                    "tokens": result.run["tokens"],
                }
            )
            self.progress(
                f"seed {seed}: {result.outcome} after {result.revisions} revisions; streak {streak_length(self.maps)}"
            )
            self.save()
