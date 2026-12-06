"""Replay videos of the exam trajectories in a training run folder: `mapgen sim exam-replays`.

The trainer writes `replays/step-N.json` for each checkpoint: the exam's micro-scenarios, each a point
agent walking to a target. This module turns the first scenarios of each file into the record arrays that
`mapgen.sim.render` draws, on a one-area map that covers them, and writes `replays/step-N.gif` beside the
file. The picture code is the renderer's own; nothing is drawn here.

The videos are GIFs because Pillow writes them without a clock or encoder version in the bytes, so the
same trajectories give the same bytes. It reads only the run folder and writes only `replays/` in it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import numpy as np

from mapgen.sim import render
from mapgen.sim.map import SimArea, SimMap, visibility_matrix
from mapgen.sim.record import ANGLE_STEPS
from mapgen.sim.sanity import FLAGS
from mapgen.sim.workload import WorkloadError

REPLAY_DIR: Final = "replays"
VIDEO_SUFFIX: Final = ".gif"
SCENARIOS_SHOWN: Final = 4  # the first scenarios of the exam, drawn one after the other
UNITS: Final = 1000.0  # trajectory units to map units, so the sight cone and the dots have the renderer's scale
HIT_RADIUS: Final = 0.1  # the agent has reached the target (a hit) inside this distance, in trajectory units
SIZE: Final = 512
MAX_FILE_BYTES: Final = 256 * 1024 * 1024
LEARNER, TARGET = 0, 1


def replay_files(run_dir: Path) -> list[Path]:
    return sorted((run_dir / REPLAY_DIR).glob("step-????????.json"))


def _load(path: Path) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], float]:
    """The targets (N x 2), the positions (N x T x 2) and the time step of a trajectory file."""
    if path.stat().st_size > MAX_FILE_BYTES:
        raise WorkloadError(f"{path} is too large")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        targets = np.asarray(document["targets"], dtype=np.float64)
        positions = np.asarray(document["positions"], dtype=np.float64)
        time_step = float(document["time_step"])
    except (ValueError, KeyError, TypeError, UnicodeDecodeError) as error:
        raise WorkloadError(f"{path}: not a usable trajectory file: {error}") from error
    ok = (
        targets.ndim == 2
        and targets.shape[1] == 2
        and positions.ndim == 3
        and positions.shape[0] == targets.shape[0] > 0
        and positions.shape[1] > 0
        and positions.shape[2] == 2
        and np.isfinite(targets).all()
        and np.isfinite(positions).all()
        and time_step > 0
    )
    if not ok:
        raise WorkloadError(f"{path}: the trajectories have the wrong shape")
    return targets, positions, time_step


def _map(low: np.ndarray[Any, Any], high: np.ndarray[Any, Any]) -> SimMap:
    """One area that covers the drawn trajectories, with a margin."""
    margin = 0.1 * UNITS
    x0, y0 = (low * UNITS - margin).tolist()
    x1, y1 = (high * UNITS + margin).tolist()
    corners = ((x0, y1, 0.0), (x1, y1, 0.0), (x1, y0, 0.0), (x0, y0, 0.0))
    area = SimArea(1, ((x0 + x1) / 2, (y0 + y1) / 2, 0.0), 0, corners, None)
    return SimMap("exam", 0, (area,), (), visibility_matrix([1], {}), ())


def _record(index: int, target: np.ndarray[Any, Any], path: np.ndarray[Any, Any], time_step: float) -> dict[str, Any]:
    """The record of one scenario: the learner (team 0) and the target (team 1, not moving).

    The learner faces its heading (toward the target when it stands still) and aims at the target while
    it is within `HIT_RADIUS`.
    """
    ticks = path.shape[0]
    heading = np.diff(path, axis=0, prepend=path[:1])
    degrees = np.degrees(np.arctan2(heading[:, 1], heading[:, 0]))
    to_target = np.degrees(np.arctan2(target[1] - path[:, 1], target[0] - path[:, 0]))
    still = np.hypot(heading[:, 0], heading[:, 1]) < 1e-9
    degrees = np.where(still, to_target, degrees)
    facing = np.zeros((ticks, 2), dtype=np.uint16)
    facing[:, LEARNER] = np.round(np.mod(degrees, 360.0) / 360.0 * ANGLE_STEPS).astype(np.int64) % ANGLE_STEPS
    positions = np.empty((ticks, 2, 2), dtype=np.float32)
    positions[:, LEARNER] = path * UNITS
    positions[:, TARGET] = target * UNITS
    aim = np.full((ticks, 2), -1, dtype=np.int8)
    aim[np.hypot(*(path - target).T) <= HIT_RADIUS, LEARNER] = TARGET
    return {
        "round": np.asarray(index, dtype=np.int32),
        "tick_seconds": np.asarray(time_step, dtype=np.float32),
        "team": np.asarray([0, 1], dtype=np.int8),
        "attacking_team": np.asarray(0, dtype=np.int8),
        "alive": np.ones((ticks, 2), dtype=np.bool_),
        "stage": np.zeros(ticks, dtype=np.int32),
        "progress": np.zeros(ticks, dtype=np.float32),
        "positions": positions,
        "facing": facing,
        "aim": aim,
        "flags": np.zeros(len(FLAGS), dtype=np.bool_),
    }


def render_replay(trajectories: Path, video: Path) -> int:
    """Draw the first scenarios of one trajectory file into `video`; the number of frames."""
    targets, positions, time_step = _load(trajectories)
    shown = min(SCENARIOS_SHOWN, targets.shape[0])
    everything = np.concatenate([positions[:shown].reshape(-1, 2), targets[:shown]])
    sim_map = _map(everything.min(axis=0), everything.max(axis=0))
    records = [_record(i, targets[i], positions[i], time_step) for i in range(shown)]

    def frames() -> Any:
        for record in records:
            yield from render.iter_frames(sim_map, record, size=SIZE, step=1)

    return render.write_video(frames(), video)


def render_run(run_dir: Path) -> list[Path]:
    """One video in `replays/` for each trajectory file there; the videos written, in order."""
    if not run_dir.is_dir():
        raise WorkloadError(f"{run_dir} is not a folder")
    files = replay_files(run_dir)
    if not files:
        raise WorkloadError(f"no trajectory files (replays/step-N.json) in {run_dir}")
    videos = []
    for path in files:
        video = path.with_suffix(VIDEO_SUFFIX)
        render_replay(path, video)
        videos.append(video)
    return videos
