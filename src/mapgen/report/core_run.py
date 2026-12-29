"""Reading a unified-core training run (`run.json` with schema `core_train_run`).

The run folder holds `run.json`, `metrics.jsonl` and `checkpoints/step_NNNNNN/`, and may hold `stages.json`,
`heartbeat.json` and `exams.json`. The schema of `run.json` alone says that a folder is a core run: other files
beside it (a `curriculum.json` or `phase.json` of a side script) are not read. A run is written while the page
is drawn, so every reader here skips what it cannot read instead of failing.

A stage is shown as passed only when an exam result in `exams.json` says so.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from mapgen.sim import heartbeat

SCHEMA: Final = "core_train_run"
_MAX_FILE_BYTES: Final = 256 * 1024 * 1024
_SCHEMA_TEXT: Final = re.compile(r'"schema"\s*:\s*"core_train_run"')
_CHECKPOINT: Final = re.compile(r"step_(\d+)")
LEVELS: Final = {"level0": 0, "level1": 1, "level2": 2}

# The states a stage of a core run is shown in, with the badge class of each.
BADGES: Final = {
    "training": "training",
    "stopped": "capped",
    "failed": "failed",
    "finished, no exam": "pending",
    "passed": "passed",
    "not passed": "failed",
    "not started": "not-started",
    "no state recorded": "not-started",
}


def is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _text(path: Path) -> str | None:
    """The file's text, or None when it is missing, too large or cannot be read."""
    try:
        if not path.is_file() or path.stat().st_size > _MAX_FILE_BYTES:
            return None
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _document(path: Path) -> Any:
    """The JSON document of the file, or None."""
    text = _text(path)
    if text is None:
        return None
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None


def is_core_run(folder: Path) -> bool:
    """Whether `run.json` says that this is a core run; a `run.json` that is half written still counts."""
    text = _text(folder / "run.json")
    if text is None:
        return False
    try:
        document = json.loads(text)
    except (ValueError, RecursionError):
        return _SCHEMA_TEXT.search(text) is not None
    return isinstance(document, dict) and document.get("schema") == SCHEMA


def run_info(folder: Path) -> dict[str, Any]:
    document = _document(folder / "run.json")
    return document if isinstance(document, dict) else {}


@dataclass(frozen=True)
class Metrics:
    rows: list[dict[str, Any]]  # one per step, in step order; of a step logged twice, the later line
    unreadable: int  # lines that are not a row: cut off while written, or with no step


def read_metrics(folder: Path) -> Metrics:
    """The rows of `metrics.jsonl`. A line cut off by a stopped run stays in the file, and a resumed run writes
    on after it, so a bad line may be anywhere. A row may hold NaN or Infinity; `is_number` leaves those out."""
    by_step: dict[float, dict[str, Any]] = {}
    unreadable = 0
    for line in (_text(folder / "metrics.jsonl") or "").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            row = None
        if isinstance(row, dict) and is_number(row.get("step")):
            by_step[float(row["step"])] = row
        else:
            unreadable += 1
    return Metrics([by_step[step] for step in sorted(by_step)], unreadable)


def metric_keys(rows: list[dict[str, Any]]) -> list[str]:
    """Every key that some row holds a number under, finite or not."""
    return sorted(
        {
            key
            for row in rows
            for key, value in row.items()
            if key not in ("step", "map_idx") and isinstance(value, int | float) and not isinstance(value, bool)
        }
    )


@dataclass(frozen=True)
class Exam:
    checkpoint: str
    stage: str
    passed: bool | None
    summary: str
    elo: float | None
    scores: dict[str, Any]


# Other names of a score, and the name the pages use. A baseline's score has one of the prefixes.
_ALIASES: Final = {
    "aim_yaw_error_deg": "aim_yaw_deg",
    "aim_pitch_error_deg": "aim_pitch_deg",
    "kills": "kills_per_episode",
    "team_kills": "team_kills_per_episode",
    "objectives": "objectives_per_round",
}
_PREFIXES: Final = tuple(
    f"{p}{who}{s}" for who in ("scripted", "random", "idle") for p, s in (("", "_"), ("baseline.", "."))
)


def _scores(entry: dict[str, Any]) -> dict[str, Any]:
    """The scores of one result under the names the pages use, with the rating and gate score of the result."""
    found = entry.get("scores")
    scores = dict(found) if isinstance(found, dict) else {}
    for key in list(scores):
        prefix = next((p for p in _PREFIXES if key.startswith(p)), "")
        name = _ALIASES.get(key[len(prefix) :])
        if name is not None:
            scores.setdefault(prefix + name, scores.pop(key))
    for key in ("elo", "gate_score"):
        if is_number(entry.get(key)):
            scores[key] = entry[key]
    return scores


def _raw_exams(document: Any) -> list[dict[str, Any]]:
    """The results of `exams_raw.json` in the form of `exams.json`. It records no pass verdict."""
    entries = document.get("exams") if isinstance(document, dict) else None
    found = []
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict) or not isinstance(entry.get("policy"), dict):
            continue
        scores = dict(entry["policy"])
        baselines = entry.get("baselines")
        for who, values in baselines.items() if isinstance(baselines, dict) else ():
            if isinstance(values, dict):
                scores.update({f"baseline.{who}.{k}": v for k, v in values.items()})
        step = _whole(entry.get("step"))
        checkpoint = "" if step is None else f"step_{step:06d}"
        rated = {k: entry[k] for k in ("stage", "elo", "gate_score") if k in entry}
        found.append({**rated, "checkpoint": checkpoint, "scores": scores})
    return found


def read_exams(folder: Path) -> list[Exam]:
    """The results in `exams.json`, oldest first; in a folder without that file, those of `exams_raw.json`.
    This is the one place that knows the files' formats. `exams.json` has that of `run_core_exam` in
    `mapgen.sim.core.exams`: one result, a list of them, or `{"exams": [...]}`."""
    document = _document(folder / "exams.json")
    if not (folder / "exams.json").exists():
        document = _raw_exams(_document(folder / "exams_raw.json"))
    entries = document.get("exams", [document]) if isinstance(document, dict) else document
    if not isinstance(entries, list):
        return []
    exams = []
    for entry in entries:
        if not isinstance(entry, dict) or not ({"passed", "scores"} & entry.keys()):
            continue
        scores = _scores(entry)
        passed = entry.get("passed")
        elo = scores.get("elo")
        exams.append(
            Exam(
                checkpoint=Path(str(entry.get("checkpoint", ""))).name,  # some exam scripts write the whole path
                stage=str(entry.get("stage", "")),
                passed=passed if isinstance(passed, bool) else None,
                summary=str(entry.get("summary", "")),
                elo=float(elo) if isinstance(elo, int | float) and is_number(elo) else None,
                scores=scores,
            )
        )
    return exams


@dataclass(frozen=True)
class Checkpoint:
    name: str
    step: int


def checkpoints(folder: Path) -> list[Checkpoint]:
    try:
        found = [
            Checkpoint(path.name, int(match.group(1)))
            for path in (folder / "checkpoints").iterdir()
            if path.is_dir() and (match := _CHECKPOINT.fullmatch(path.name))
        ]
    except OSError:
        return []
    return sorted(found, key=lambda c: c.step)


@dataclass(frozen=True)
class Stage:
    name: str
    state: str  # a key of BADGES
    step: int | None
    target_steps: int | None
    exam: Exam | None  # the newest exam result of this stage
    recorded: str | None  # the state `stages.json` holds, which does not decide whether a stage passed


def _whole(value: object) -> int | None:
    return int(value) if isinstance(value, int | float) and is_number(value) else None


def _state(recorded: object, beat: str | None, exam: Exam | None, stepped: bool) -> str:
    """One state from what `stages.json` records, the heartbeat and the exam. Running wins over everything.
    "passed" in `stages.json` only says that the iterations are done: an exam alone says that a stage passed."""
    if beat == "training" or (beat is None and recorded == "training"):
        return "training"
    if exam is not None and exam.passed is not None:
        return "passed" if exam.passed else "not passed"
    if recorded in ("passed", "finished", "exam pending") or beat == "finished":
        return "finished, no exam"
    other = {"failed": "failed", "paused": "stopped", "training": "stopped", "not started": "not started"}
    fallback = "no state recorded" if stepped else "not started"
    return "stopped" if beat == "paused" and recorded != "failed" else other.get(str(recorded), fallback)


def stages(folder: Path, now: float, rows: list[dict[str, Any]] | None = None) -> list[Stage]:
    """The stages of the run. A core run trains one level; `stages.json` may name it, or several of them."""
    rows = read_metrics(folder).rows if rows is None else rows
    document = _document(folder / "stages.json")
    document = document if isinstance(document, dict) else {}
    records = document.get("stages")
    records = {str(k): v for k, v in records.items() if isinstance(v, dict)} if isinstance(records, dict) else {}
    level = str(run_info(folder).get("level") or "training")
    names = list(records) or [level]
    current = document.get("current")
    current = current if current in names else names[-1]
    beat = heartbeat.run_state(folder, now)
    exams = read_exams(folder)
    last_step = int(rows[-1]["step"]) if rows else None
    found = []
    for name in names:
        record = records.get(name, {})
        # A run of one level has one stage, so every exam in its folder is that stage's.
        own = [e for e in exams if len(names) == 1 or e.stage == name]
        exam = own[-1] if own else None
        step = last_step if name == current and last_step is not None else _whole(record.get("step"))
        found.append(
            Stage(
                name=name,
                state=_state(
                    record.get("state"),
                    beat["state"] if beat and name == current else None,
                    exam,
                    step is not None,
                ),
                step=step,
                target_steps=_whole(record.get("target_steps")),
                exam=exam,
                recorded=str(record["state"]) if "state" in record else None,
            )
        )
    return found


def last_sign(folder: Path) -> tuple[str, float] | None:
    """What last showed that the trainer ran, and when: its heartbeat, else its last write of the metrics."""
    beat = _document(folder / "heartbeat.json")
    if isinstance(beat, dict) and is_number(beat.get("time")):
        return "heartbeat", float(beat["time"])
    try:
        return "metrics written", (folder / "metrics.jsonl").stat().st_mtime
    except OSError:
        return None
