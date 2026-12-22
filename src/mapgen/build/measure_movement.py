"""The movement lines of a measurement run: how a player's speed follows its inputs.

The plugin's movement tries (``docs/dev/puppet-protocol.md``, "Measurement lines") hold keys in one or more
phases. Every command of a try gives a ``move`` line: the position and the velocity after the game ran the
command, the stance (0 stand, 1 crouch, 2 prone), whether the sights are up and a reload runs, and the clip.
A ``move_end`` line ends a try that played all its phases. A try without it failed or was cut by the end of the
round, so its lines are left out.

``Movement.sections`` gives one row per weapon, case and phase. For each number of ``METRICS`` a row has its value
in every try in log order, null where the thing did not happen, and the median of the others. A phase starts
from the last command before it, so its times and distances begin at the change of the keys; the first phase of
a try starts at its own first command.

- ``start_speed``, ``low_speed`` and ``end_speed``: the horizontal speed at the start, the lowest of the phase, and
  the median of its last ``END_TICKS`` commands.
- ``seconds`` and ``distance``: the time and the path until the speed stays within ``SETTLED`` units a second of
  ``end_speed``. Null when it was still changing in the last ``END_TICKS`` commands.
- ``turn_seconds``: the time until nothing is left of the velocity along its direction at the start. Null for a
  phase that starts at a stand.
- ``prone_seconds``: the time until the game says prone. Null for a phase that starts prone.
- ``shot_seconds`` and ``shot_speed``: the time of the first round gone from the clip, and the speed then.
- ``sights`` and ``reload``: 1 when the sights were up, or a reload ran, in all of the last ``END_TICKS`` commands,
  so ``end_speed`` is the speed of that state.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from mapgen.stats import median

STEP = "movement"
KINDS = ("move", "move_end")
# The phases of each case, in the order of its rows. A bullet of the hit case that hit another part of the body
# than the planned one begins the phase stray.
PHASES: dict[str, tuple[str, ...]] = {
    "sights": ("sights",),
    "reload": ("reload",),
    "stop": ("run", "release"),
    "reversal": ("left", "right"),
    "sprint_release": ("sprint", "run"),
    "sprint_side": ("sprint_side",),
    "sprint_back": ("sprint_back",),
    "prone": ("run", "prone"),
    "crawl_fire": ("crawl", "fire"),
    "hit": ("run", "leg", "chest", "stray"),
}
_TRY = frozenset({"map", "uid", "weapon", "case", "try"})
_FLAGS = ("sights", "reload")
FIELDS: dict[str, frozenset[str]] = {
    "move": _TRY | {"phase", "t", "x", "y", "z", "vx", "vy", "vz", "stance", "clip", *_FLAGS},
    "move_end": _TRY,
}
METRICS = (
    "start_speed",
    "low_speed",
    "end_speed",
    "seconds",
    "distance",
    "turn_seconds",
    "prone_seconds",
    "shot_seconds",
    "shot_speed",
    *_FLAGS,
)
# The commands at the end of a phase that give its steady speed (a quarter of a second at 64 a second), and how
# near to that speed a player has reached it, in units a second.
END_TICKS = 16
SETTLED = 1.0
PRONE = 2
MAX_TRY = 100
# The plugin ends a try after 180 game seconds.
MAX_SECONDS = 180.0
MAX_TICKS = 25_000
MAX_COORD = 32768.0
MAX_SPEED = 5000.0
MAX_CLIP = 1000


class MovementError(ValueError):
    """A movement line that is not valid."""


@dataclass(frozen=True)
class _Tick:
    phase: str
    t: float
    at: tuple[float, float]
    velocity: tuple[float, float]
    stance: int
    clip: int
    flags: tuple[int, int]

    @property
    def speed(self) -> float:
        return math.hypot(*self.velocity)


def _number(fields: Mapping[str, str], key: str, low: float, high: float) -> float:
    try:
        value = float(fields[key])
    except ValueError as exc:
        raise MovementError(f"{key} is not a number: {fields[key]!r}") from exc
    if not math.isfinite(value) or not low <= value <= high:
        raise MovementError(f"{key} must be from {low:g} to {high:g}: {fields[key]!r}")
    return value


def _whole(fields: Mapping[str, str], key: str, low: int, high: int) -> int:
    value = _number(fields, key, low, high)
    if not value.is_integer():
        raise MovementError(f"{key} must be a whole number: {fields[key]!r}")
    return int(value)


def _tick(fields: Mapping[str, str]) -> _Tick:
    case, phase = fields["case"], fields["phase"]
    if phase not in PHASES[case]:
        raise MovementError(f"a phase of {case} must be one of {list(PHASES[case])}: {phase!r}")
    x, y, _ = (_number(fields, key, -MAX_COORD, MAX_COORD) for key in ("x", "y", "z"))
    vx, vy, _ = (_number(fields, key, -MAX_SPEED, MAX_SPEED) for key in ("vx", "vy", "vz"))
    return _Tick(
        phase=phase,
        t=_number(fields, "t", 0.0, MAX_SECONDS),
        at=(x, y),
        velocity=(vx, vy),
        stance=_whole(fields, "stance", 0, PRONE),
        clip=_whole(fields, "clip", -1, MAX_CLIP),
        flags=(_whole(fields, "sights", 0, 1), _whole(fields, "reload", 0, 1)),
    )


def _measure(start: _Tick, ticks: Sequence[_Tick]) -> dict[str, float | None]:
    """The numbers of one phase, whose commands are ``ticks`` and whose keys changed after ``start``."""

    def since(tick: _Tick | None) -> float | None:
        return None if tick is None else round(tick.t - start.t, 4)

    tail = ticks[-END_TICKS:]
    end = median(tick.speed for tick in tail)
    assert end is not None
    settled = len(ticks)
    while settled > 0 and abs(ticks[settled - 1].speed - end) <= SETTLED:
        settled -= 1
    steady = settled <= len(ticks) - len(tail)
    path = [start, *ticks[: settled + 1]]
    turned = None
    if start.speed > SETTLED:
        turned = next(
            (t for t in ticks if t.velocity[0] * start.velocity[0] + t.velocity[1] * start.velocity[1] <= 0), None
        )
    prone = next((t for t in ticks if t.stance == PRONE), None) if start.stance != PRONE else None
    shot = next((t for t in ticks if 0 <= t.clip < start.clip), None)
    return {
        "start_speed": round(start.speed, 2),
        "low_speed": round(min(tick.speed for tick in ticks), 2),
        "end_speed": round(end, 2),
        "seconds": since(ticks[settled]) if steady else None,
        "distance": round(sum(math.dist(a.at, b.at) for a, b in itertools.pairwise(path)), 2) if steady else None,
        "turn_seconds": since(turned),
        "prone_seconds": since(prone),
        "shot_seconds": since(shot),
        "shot_speed": None if shot is None else round(shot.speed, 2),
        **{name: min(tick.flags[i] for tick in tail) for i, name in enumerate(_FLAGS)},
    }


@dataclass
class Movement:
    """The movement lines read so far: the commands of the tries that still run, and the numbers of each phase."""

    running: dict[tuple[str, str, int], list[_Tick]] = field(default_factory=dict)
    phases: dict[tuple[str, str, str], list[dict[str, float | None]]] = field(default_factory=dict)

    def add(self, kind: str, fields: Mapping[str, str]) -> None:
        if set(fields) != FIELDS[kind]:
            raise MovementError(f"a {kind} line needs the fields {sorted(FIELDS[kind])}, got {sorted(fields)}")
        weapon, case = fields["weapon"], fields["case"]
        if case not in PHASES:
            raise MovementError(f"case must be one of {list(PHASES)}: {case!r}")
        key = (weapon, case, _whole(fields, "try", 0, MAX_TRY))
        if kind == "move_end":
            self._end(weapon, case, self.running.pop(key, []))
            return
        tick = _tick(fields)
        ticks = self.running.setdefault(key, [])
        if ticks and tick.t < ticks[-1].t:
            # The round ended in the try and the next round began the step again.
            ticks.clear()
        if len(ticks) >= MAX_TICKS:
            raise MovementError(f"a try has more than {MAX_TICKS} move lines")
        ticks.append(tick)

    def _end(self, weapon: str, case: str, ticks: list[_Tick]) -> None:
        if not ticks:
            raise MovementError("a move_end line without move lines")
        first = 0
        for i in range(1, len(ticks) + 1):
            if i < len(ticks) and ticks[i].phase == ticks[first].phase:
                continue
            numbers = _measure(ticks[max(first - 1, 0)], ticks[first:i])
            self.phases.setdefault((weapon, case, ticks[first].phase), []).append(numbers)
            first = i

    def rows(self) -> list[dict[str, object]]:
        cases = list(PHASES)
        order = sorted(self.phases, key=lambda key: (key[0], cases.index(key[1]), PHASES[key[1]].index(key[2])))
        out: list[dict[str, object]] = []
        for key in order:
            tries = self.phases[key]
            row: dict[str, object] = dict(zip(("weapon", "case", "phase"), key, strict=True))
            row["tries"] = len(tries)
            for name in METRICS:
                values = [one[name] for one in tries]
                row[name] = {"values": values, "median": median(v for v in values if v is not None)}
            out.append(row)
        return out

    def sections(self) -> dict[str, object]:
        """The rows, when at least one try ended."""
        return {STEP: self.rows()} if self.phases else {}
