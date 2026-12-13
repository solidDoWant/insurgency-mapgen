"""Measure how fast and how well people turn, aim and react, from human traces.

The measurement feeds the level-0 knobs (`mapgen.sim.settings.Level0Knobs`). It only describes the
players; it copies no behaviour. Only people count (bots are skipped). The output is a JSON-ready
dictionary with a schema version; the same traces in any order give the same numbers.

- **Turn rate**: the speed of the view on its faster axis between two samples of one life, in degrees
  per second. A sample counts as a flick above `FLICK_DEG_PER_S`, as a track between `MOVING_DEG_PER_S`
  and that, and as still below.
- **Aim error**: at a shot that hit an enemy (a `damage` event by the shooter within `HIT_WINDOW` after
  the `shot`), the angle between the shooter's view and the line from the eye to the enemy's chest. The
  traces hold no body model: the eye and the chest come from the stance (`EYE_HEIGHT`, `CHEST_RATIO`),
  and the enemy needs samples (a bot with no samples gives none).
- **Reaction time**: the time from an enemy becoming visible to the first shot or the first turn
  toward it, within `REACTION_WINDOW`. A trace has no map, so the caller gives the sight test (`Visible`).
  Without one, the reaction time is not measured.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from mapgen.sim.limits import AIM_ERROR_DEG, MIN_REACTION, TURN_RATE
from mapgen.sim.settings import DEFAULT_KNOBS
from mapgen_trace.v2 import HumanTrace, Life, Player, Sample

SCHEMA: Final = "human-limits"
SCHEMA_VERSION: Final = 1
PERCENTILES: Final = (50, 90, 99)
# Degrees per second of the view: above FLICK a sample is a flick, from MOVING up to it a track.
MOVING_DEG_PER_S: Final = 5.0
FLICK_DEG_PER_S: Final = 180.0
# Seconds after a shot in which a damage event of the same shooter counts as its hit.
HIT_WINDOW: Final = 0.25
# Seconds in which an enemy must be answered for the answer to count as a reaction.
REACTION_WINDOW: Final = 2.0
# An enemy must have been out of sight this long before coming into sight to count as new.
HIDDEN_BEFORE: Final = 0.5
# Enemies farther than this are not looked at.
SIGHT_RANGE: Final = 2000.0
# A turn toward the enemy of at least this many degrees is the answer, as is a shot.
TURN_ANSWER_DEG: Final = 5.0
# The eye height by stance (stand, crouch, prone, slide, ladder); the chest is this share of it.
EYE_HEIGHT: Final = (64.0, 46.0, 20.0, 46.0, 64.0)
CHEST_RATIO: Final = 0.75
NEAR_RANGE: Final = 500.0
FIRE_BUTTON: Final = 1

Point = tuple[float, float, float]
Visible = Callable[[Point, Point], bool]

# Weapon name prefixes by class; a weapon that matches none is "other".
_CLASSES: Final = (
    ("shotgun", ("weapon_m590", "weapon_m1014", "weapon_toz", "weapon_mossberg", "weapon_ithaca")),
    ("sniper", ("weapon_m40", "weapon_mosin", "weapon_sks", "weapon_m14", "weapon_l96", "weapon_svd")),
    ("lmg", ("weapon_m249", "weapon_m240", "weapon_rpk", "weapon_pkm", "weapon_mg")),
    ("smg", ("weapon_mp", "weapon_ump", "weapon_mac", "weapon_uzi", "weapon_vector", "weapon_aks74u", "weapon_bizon")),
    ("pistol", ("weapon_m9", "weapon_m45", "weapon_makarov", "weapon_glock", "weapon_revolver", "weapon_1911")),
    (
        "rifle",
        (
            "weapon_m4",
            "weapon_m16",
            "weapon_ak",
            "weapon_fal",
            "weapon_galil",
            "weapon_g3",
            "weapon_mk18",
            "weapon_l1a1",
        ),
    ),
)


def weapon_class(weapon: str) -> str:
    """The class of a weapon item name: rifle, smg, lmg, sniper, shotgun, pistol or other."""
    for name, prefixes in _CLASSES:
        if weapon.startswith(prefixes):
            return name
    return "other"


def _angle_difference(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def _stats(values: Sequence[float]) -> dict[str, float | int]:
    """The count, the mean, the standard deviation and the percentiles of `values`, to 4 places."""
    out: dict[str, float | int] = {"n": len(values)}
    if not values:
        return out
    array = np.sort(np.asarray(values, dtype=np.float64))
    out["mean"] = round(float(array.mean()), 4)
    out["std"] = round(float(array.std()), 4)
    for percentile in PERCENTILES:
        out[f"p{percentile}"] = round(float(np.percentile(array, percentile)), 4)
    return out


def _eye(sample: Sample) -> Point:
    return sample.x, sample.y, sample.z + EYE_HEIGHT[sample.stance]


def _chest(sample: Sample) -> Point:
    return sample.x, sample.y, sample.z + CHEST_RATIO * EYE_HEIGHT[sample.stance]


def _look(origin: Point, target: Point) -> tuple[float, float, float]:
    """The yaw and the pitch (negative is up) of the line from `origin` to `target`, and its length."""
    dx, dy, dz = target[0] - origin[0], target[1] - origin[1], target[2] - origin[2]
    flat = math.hypot(dx, dy)
    return math.degrees(math.atan2(dy, dx)), -math.degrees(math.atan2(dz, flat)), math.hypot(flat, dz)


def _off(sample: Sample, yaw: float, pitch: float) -> float:
    """The angle in degrees between the view of `sample` and the direction (yaw, pitch)."""

    def unit(y: float, p: float) -> tuple[float, float, float]:
        y, p = math.radians(y), math.radians(p)
        return math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)

    a, b = unit(sample.yaw, sample.pitch), unit(yaw, pitch)
    dot = max(-1.0, min(1.0, sum(i * j for i, j in zip(a, b, strict=True))))
    return math.degrees(math.acos(dot))


def _at(life: Life, rate: float, t: float) -> Sample | None:
    """The sample of `life` nearest to `t`, or None when the life has none there."""
    if not life.samples or t < life.start - 0.5 / rate or t > life.start + (len(life.samples) - 0.5) / rate:
        return None
    return life.samples[min(max(round((t - life.start) * rate), 0), len(life.samples) - 1)]


def _life_at(player: Player, t: float) -> Life | None:
    return next((life for life in player.lives if life.start <= t <= life.end), None)


@dataclass
class _Pools:
    """The measured values, grouped by weapon class and by the name of the quantity."""

    values: dict[str, dict[str, list[float]]]

    def add(self, weapon: str, name: str, value: float) -> None:
        self.values[weapon_class(weapon)][name].append(value)
        self.values["all"][name].append(value)


def _turn_rates(trace: HumanTrace, pools: _Pools, counts: dict[str, int]) -> None:
    rate = float(trace.rate_hz)
    for player in trace.players:
        if player.bot:
            continue
        for life in player.lives:
            for before, after in zip(life.samples, life.samples[1:], strict=False):
                speed = rate * max(
                    abs(_angle_difference(after.yaw, before.yaw)), abs(_angle_difference(after.pitch, before.pitch))
                )
                pools.add(after.weapon, "turn_rate", speed)
                kind = "flick" if speed > FLICK_DEG_PER_S else "track" if speed >= MOVING_DEG_PER_S else "still"
                counts[kind] += 1
                counts["total"] += 1


def _aim_errors(trace: HumanTrace, pools: _Pools) -> None:
    by_id = {p.id: p for p in trace.players}
    hits = [e for e in trace.events if e.type == "damage"]
    for shot in (e for e in trace.events if e.type == "shot"):
        shooter = by_id.get(shot.player or "")
        if shooter is None or shooter.bot:
            continue
        hit = next(
            (
                h
                for h in hits
                if h.attacker == shot.player and shot.t <= h.t <= shot.t + HIT_WINDOW and h.victim in by_id
            ),
            None,
        )
        if hit is None or hit.victim is None:
            continue
        victim = by_id[hit.victim]
        if victim.team == shooter.team:
            continue
        life, victim_life = _life_at(shooter, shot.t), _life_at(victim, shot.t)
        if life is None or victim_life is None:
            continue
        mine = _at(life, trace.rate_hz, shot.t)
        theirs = _at(victim_life, trace.bot_rate_hz if victim.bot else trace.rate_hz, shot.t)
        if mine is None or theirs is None:
            continue
        yaw, pitch, distance = _look(_eye(mine), _chest(theirs))
        error = _off(mine, yaw, pitch)
        name = "aim_error_near" if distance <= NEAR_RANGE else "aim_error_far"
        pools.add(shot.weapon or mine.weapon, name, error)


def _answer_time(life: Life, enemies: Sequence[Sample | None], start: int, rate: float) -> float | None:
    """Seconds from sample `start` to the first shot or turn toward the enemy, or None within the window."""
    first, target = life.samples[start], enemies[start]
    assert target is not None
    start_off = _off(first, *_look(_eye(first), _chest(target))[:2])
    last = min(start + round(REACTION_WINDOW * rate) + 1, len(life.samples))
    for j in range(start, last):
        enemy_now = enemies[j]
        if enemy_now is None:
            return None
        current = life.samples[j]
        off = _off(current, *_look(_eye(current), _chest(enemy_now))[:2])
        if current.buttons & FIRE_BUTTON or start_off - off >= TURN_ANSWER_DEG:
            return (j - start) / rate
    return None


def _reaction_times(trace: HumanTrace, visible: Visible, pools: _Pools, counts: dict[str, int]) -> None:
    rate = float(trace.rate_hz)
    hidden_steps = max(1, round(HIDDEN_BEFORE * rate))
    for me in trace.players:
        if me.bot:
            continue
        for life in me.lives:
            for enemy in (p for p in trace.players if p.team != me.team):
                enemy_rate = trace.bot_rate_hz if enemy.bot else trace.rate_hz
                seen = [False] * len(life.samples)
                enemies: list[Sample | None] = []
                for i, mine in enumerate(life.samples):
                    other_life = _life_at(enemy, life.start + i / rate)
                    theirs = _at(other_life, enemy_rate, life.start + i / rate) if other_life else None
                    enemies.append(theirs)
                    if theirs is not None and _look(_eye(mine), _chest(theirs))[2] <= SIGHT_RANGE:
                        seen[i] = visible(_eye(mine), _chest(theirs))
                for i in range(hidden_steps, len(seen)):
                    if not seen[i] or any(seen[i - hidden_steps : i]):
                        continue
                    answer = _answer_time(life, enemies, i, rate)
                    counts["onsets"] += 1
                    if answer is None:
                        counts["unanswered"] += 1
                    else:
                        pools.add(life.samples[i].weapon, "reaction_time", answer)


def measure(traces: Iterable[HumanTrace], visible: Visible | None = None) -> dict[str, Any]:
    """The human limits of `traces`, with the simulator's and the puppet's current values beside them.

    `visible(eye, target)` says whether `eye` sees `target` (both points in Hammer units); without it
    no reaction time is measured.
    """
    pools = _Pools(defaultdict(lambda: defaultdict(list)))
    counts: dict[str, int] = defaultdict(int)
    rounds = 0
    for trace in sorted(traces, key=lambda t: t.round):
        rounds += 1
        _turn_rates(trace, pools, counts)
        _aim_errors(trace, pools)
        if visible is not None:
            _reaction_times(trace, visible, pools, counts)
    measured: dict[str, dict[str, dict[str, float | int]]] = {}
    for weapon in sorted(pools.values):
        measured[weapon] = {name: _stats(values) for name, values in sorted(pools.values[weapon].items())}
    total = counts["total"]
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "rounds": rounds,
        "reaction_measured": visible is not None,
        "measured": measured,
        "turn_kinds": {kind: round(counts[kind] / total, 4) if total else 0.0 for kind in ("flick", "track", "still")},
        "reaction_onsets": counts["onsets"],
        "reaction_unanswered": counts["unanswered"],
        "current": {
            "simulator": {
                "reaction_time": MIN_REACTION,
                "aim_spread": AIM_ERROR_DEG,
                "tracking_lag": DEFAULT_KNOBS.tracking_lag,
                "turn_rate": TURN_RATE,
            },
            "puppet_defaults": DEFAULT_KNOBS.as_dict(),
        },
        "method": {
            "flick_deg_per_s": FLICK_DEG_PER_S,
            "moving_deg_per_s": MOVING_DEG_PER_S,
            "hit_window_s": HIT_WINDOW,
            "reaction_window_s": REACTION_WINDOW,
            "near_range": NEAR_RANGE,
        },
    }
