"""The trainer's heartbeat: a small file in the run folder that says whether the trainer is running.

While a trainer runs, a background thread rewrites `heartbeat.json` every few seconds (time, process id, phase,
step). A clean stop writes the final state (`stopped`, with a reason: `finished`, `interrupted` or an error).
`run_state` reads the file, so a dashboard can tell a run that trains from one that was stopped, whatever the
trainer was doing (a long compile or an exam does not stop the thread). Each start is also appended to
`starts.jsonl`, which is the resume history of the run. An operator can leave a note in `paused.json` with
`write_pause_note`; starting the trainer removes it.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from types import TracebackType
from typing import Any, Final

HEARTBEAT_NAME: Final = "heartbeat.json"
STARTS_NAME: Final = "starts.jsonl"
PAUSE_NAME: Final = "paused.json"
PHASE_NAME: Final = "phase.json"
SCHEMA: Final = 1
INTERVAL_SECONDS: Final = 5.0
FRESH_SECONDS: Final = 60.0  # a heartbeat older than this means the trainer is not running
FINISHED: Final = "finished"
PHASE_WORDS: Final = {
    "setup": "setting up",
    "training": "training",
    "exam": "exam",
    "retention": "retention exam",
    "stopping": "stopping",
}


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write a file so a reader sees the old or the new content, never a half-written one."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _write(path: Path, document: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(document, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read(path: Path) -> dict[str, Any] | None:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def _number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


class Heartbeat:
    """Context manager: beats while the block runs, then records why the trainer stopped."""

    def __init__(self, folder: Path, interval: float = INTERVAL_SECONDS, clock: Any = time.time) -> None:
        self.folder = folder
        self.interval = interval
        self.clock = clock
        self.phase = "starting"
        self.step = 0
        self.reason: str | None = None
        self._phase_key: tuple[str, str, float] = ("", "", 0.0)
        self.step_of_phase = 0
        self._done = threading.Event()
        self._lock = threading.RLock()  # a stop signal can arrive while the main thread holds it
        self._thread = threading.Thread(target=self._loop, name="heartbeat", daemon=True)

    def update(self, phase: str | None = None, step: int | None = None) -> None:
        """Record what the trainer is doing; the next beat carries it."""
        with self._lock:
            if phase is not None:
                self.phase = phase
            if step is not None:
                self.step = step

    def set_phase(self, stage: str, phase: str, step: int, part: str | None = None) -> None:
        """Write what the trainer does now to `phase.json` at once (`setup`, `training`, `exam` or `retention`);
        `part` is the last finished part of a setup. The file changes only when the phase does."""
        with self._lock:
            if self._phase_key[0] == "stopping" and phase != "stopping":
                return  # a stop request stays shown until the trainer exits
            started = self.clock()
            if phase == self._phase_key[0] and stage == self._phase_key[1]:
                started = self._phase_key[2]
            self._phase_key = (phase, stage, started)
            self.step_of_phase = step
            _write(
                self.folder / PHASE_NAME,
                {"schema": SCHEMA, "stage": stage, "phase": phase, "part": part, "step": step, "started_at": started},
            )

    def stopping(self) -> None:
        """Show that the trainer got a stop request and ends at its next checkpoint (keeps the stage and step)."""
        with self._lock:
            if self._phase_key[1]:
                self.set_phase(self._phase_key[1], "stopping", self.step_of_phase)

    def stop_reason(self, reason: str) -> None:
        """Set why the trainer stops; `finished` means the curriculum ended."""
        self.reason = reason

    def _beat(self, state: str) -> None:
        with self._lock:
            document = {
                "schema": SCHEMA,
                "state": state,
                "time": self.clock(),
                "pid": os.getpid(),
                "phase": self.phase,
                "step": self.step,
                "reason": self.reason if state == "stopped" else None,
            }
            _write(self.folder / HEARTBEAT_NAME, document)

    def _loop(self) -> None:
        while not self._done.wait(self.interval):
            self._beat("running")

    def __enter__(self) -> Heartbeat:
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / PAUSE_NAME).unlink(missing_ok=True)
        with (self.folder / STARTS_NAME).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"time": self.clock(), "pid": os.getpid()}, sort_keys=True) + "\n")
        self._beat("running")
        self._thread.start()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self._done.set()
        self._thread.join()
        if error is not None:
            self.reason = f"error: {kind.__name__ if kind else 'unknown'}"
        elif self.reason is None:
            self.reason = "interrupted"
        self._beat("stopped")


def write_pause_note(folder: Path, reason: str, now: float | None = None) -> None:
    """Leave a note that the run is paused on purpose; the dashboard shows it until the trainer starts again."""
    _write(folder / PAUSE_NAME, {"schema": SCHEMA, "time": time.time() if now is None else now, "reason": reason})


def clear_pause_note(folder: Path) -> None:
    (folder / PAUSE_NAME).unlink(missing_ok=True)


def current_phase(folder: Path, now: float) -> dict[str, Any] | None:
    """What the running trainer does now (`stage`, `phase`, `part`, `step`, `started_at`), or None when the trainer
    is not running (no fresh heartbeat) or the folder has no phase file."""
    state = run_state(folder, now)
    if state is None or state["state"] != "training":
        return None
    document = _read(folder / PHASE_NAME)
    if (
        document is None
        or not isinstance(document.get("stage"), str)
        or document.get("phase") not in PHASE_WORDS
        or not _number(document.get("started_at"))
    ):
        return None
    part = document.get("part")
    step = document.get("step")
    return {
        "stage": document["stage"],
        "phase": document["phase"],
        "part": part if isinstance(part, str) else None,
        "step": int(step) if isinstance(step, int | float) and not isinstance(step, bool) else 0,
        "started_at": float(document["started_at"]),
    }


def _elapsed(seconds: float) -> str:
    whole = max(int(seconds), 0)
    return f"{whole} s" if whole < 60 else f"{whole // 60} min {whole % 60:02d} s"


def phase_text(phase: dict[str, Any], now: float | None = None) -> str:
    """The phase in words, for a stage's page header and the overview. A setup also says how long it has run,
    counted from `now` (the time the page is made)."""
    kind = phase["phase"]
    if kind == "setup":
        text = f"setting up (after {phase['part']})" if phase["part"] else "setting up"
        return text if now is None else f"{text}, {_elapsed(now - phase['started_at'])}"
    if kind == "exam":
        return f"exam at checkpoint {phase['step']}"
    return PHASE_WORDS[kind]


def _last_checkpoint(folder: Path) -> int | None:
    steps = [
        int(p.name.removeprefix("step-").split(".")[0])
        for p in (folder / "checkpoints").glob("step-*")
        if p.name.removeprefix("step-").split(".")[0].isdigit()
    ]
    return max(steps) if steps else None


def run_state(folder: Path, now: float) -> dict[str, Any] | None:
    """The state of the trainer from its files, or None for a folder with no heartbeat (an older run).

    `state` is `training` (fresh heartbeat), `finished` (the curriculum ended) or `paused` (stopped, or the
    heartbeat is stale). The document also has `stopped_at`, `reason`, `note` (the pause note, if any),
    `last_checkpoint` and `resumes` (the times the trainer started again).
    """
    beat = _read(folder / HEARTBEAT_NAME)
    if beat is None or not _number(beat.get("time")):
        return None
    when = float(beat["time"])
    reason = beat.get("reason") if isinstance(beat.get("reason"), str) else None
    if beat.get("state") == "stopped":
        state = "finished" if reason == FINISHED else "paused"
    else:
        state = "training" if now - when <= FRESH_SECONDS else "paused"
        reason = "no heartbeat" if state == "paused" else None
    note = _read(folder / PAUSE_NAME)
    note_text = note.get("reason") if note and isinstance(note.get("reason"), str) else None
    starts: list[float] = []
    try:
        for line in (folder / STARTS_NAME).read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and _number(row.get("time")):
                starts.append(float(row["time"]))
    except OSError:
        pass
    return {
        "state": state,
        "stopped_at": when if state != "training" else None,
        "reason": reason,
        "note": note_text if state == "paused" else None,
        "phase": beat.get("phase") if isinstance(beat.get("phase"), str) else None,
        "step": int(beat["step"]) if _number(beat.get("step")) else None,
        "last_checkpoint": _last_checkpoint(folder),
        "resumes": starts[1:],
    }
