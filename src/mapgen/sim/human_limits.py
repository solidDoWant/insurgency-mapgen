"""Measure how fast and how well people turn, aim and react, from human traces.

The measurement feeds the level-0 knobs (`mapgen.sim.settings.Level0Knobs`). It only describes the
players; it copies no behaviour. Only people count (bots are skipped). The output is a JSON-ready
dictionary with a schema version; the same traces in any order give the same numbers.

Samples before the `round_start` event (the freeze) are skipped.

- **Turn rate**: the speed of the view on its faster axis between two samples of one life, in degrees
  per second. A sample counts as a flick above `FLICK_DEG_PER_S`, as a track between `MOVING_DEG_PER_S`
  and that, and as still below.
- **Aim error**: for each hit (a `damage` event paired with the nearest earlier `shot` of the same
  shooter and weapon within `HIT_WINDOW`; one hit per shot and victim), the angle between the shooter's
  view at the shot and the line from the shot's recorded origin to the victim's chest. The view and the
  victim's position are interpolated to the shot time, each at its own sample rate. The traces hold no
  body model: the chest comes from the victim's stance (`EYE_HEIGHT`, `CHEST_RATIO`).
- **Shot miss**: for every shot of a person, hits and misses alike, the enemy nearest to the line of the
  bullet (the shot's recorded `origin` and `dir`) inside a cone (`MISS_CONES_DEG`), and how far the bullet
  passes from that enemy's chest, as a sideways distance and a vertical distance in units, by range
  (`MISS_BANDS`). The target is a guess: the trace has no aim target, and no map, so an enemy behind a wall
  counts. A cone cuts off the largest misses, so the distribution is given for several cones; the wider
  the cone, the less the choice of target limits it. `hit_*` pools hold the shots that also have a
  `damage` event (same rule as the aim error). `dir` is where the game fired the bullet, so the miss
  includes recoil and sway. Only enemies with samples can be targets (a bot has none when `bot_rate_hz` is 0).
- **Reaction time**: the time from an enemy coming into sight (in the field of view, `FOV_HALF_DEG`, and
  visible, after `HIDDEN_BEFORE` without it) to the first shot at it or the first turn toward it, within
  `REACTION_WINDOW`. Fire already held at that moment is not a reaction. A trace has no map, so the
  caller gives the sight test (`Visible`). Without one, the reaction time is not measured.
"""

from __future__ import annotations

import math
from array import array
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np

from mapgen.build.theater import Theater, resolve_imports
from mapgen.model.spawnsafety import EYE_HEIGHT as STAND_FLOOR_TO_EYE
from mapgen.sim.limits import AIM_ERROR_DEG, MIN_REACTION, TURN_RATE
from mapgen.sim.loadout import ENGAGEMENT_CLASS
from mapgen.sim.settings import DEFAULT_KNOBS
from mapgen.sim.tracereport import _life_at
from mapgen_trace.v2 import Event, HumanTrace, Life, Sample

SCHEMA: Final = "human-limits"
SCHEMA_VERSION: Final = 5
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
EYE_HEIGHT: Final = (STAND_FLOOR_TO_EYE, 46.0, 20.0, 46.0, STAND_FLOOR_TO_EYE)
CHEST_RATIO: Final = 0.75
NEAR_RANGE: Final = 500.0
# Half the field of view, degrees: an enemy farther off the view than this is not in sight.
FOV_HALF_DEG: Final = 45.0
# A shot counts as a shot at the enemy when the view is this close to it, degrees.
FIRE_AT_DEG: Final = 10.0
FIRE_BUTTON: Final = 1
# Cones around the bullet line (half angle, degrees) inside which the nearest enemy is taken as the target.
MISS_CONES_DEG: Final = (10, 20, 40)
# Range bands of a shot's miss: name and upper bound in units. The far band ends at the sight range, because
# the target search skips enemies beyond it.
MISS_BANDS: Final = (("near", NEAR_RANGE), ("mid", 1000.0), ("far", SIGHT_RANGE))

Point = tuple[float, float, float]
Visible = Callable[[Point, Point], bool]


# The class of every other item a player can carry, by item name (names only, from the theater records).
# The kit primaries come from `ENGAGEMENT_CLASS`.
EXTRA_CLASS: Final[dict[str, str]] = {
    **dict.fromkeys(("weapon_ak74", "weapon_galil", "weapon_galil_sar", "weapon_l1a1"), "rifle"),
    **dict.fromkeys(("weapon_mini14",), "marksman"),
    **dict.fromkeys(("weapon_m1911", "weapon_m45", "weapon_m9", "weapon_makarov", "weapon_model10"), "pistol"),
    **dict.fromkeys(("weapon_kabar", "weapon_gurkha"), "melee"),
    **dict.fromkeys(
        ("weapon_f1", "weapon_m67", "weapon_m84", "weapon_m18", "weapon_molotov", "weapon_anm14"), "grenade"
    ),
    **dict.fromkeys(
        (
            "weapon_at4",
            "weapon_rpg7",
            "weapon_gp25_he",
            "weapon_gp25_smoke",
            "weapon_m203_he",
            "weapon_m203_smoke",
            "weapon_p2a1",
        ),
        "launcher",
    ),
    **dict.fromkeys(("weapon_c4_clicker", "weapon_c4_ied"), "explosive"),
}


# The class of each value of a theater weapon's `weapon_class` key. The key is read from the server's theater
# at run time (`--theater`); only the rule from its value to a class is written here.
THEATER_CLASS: Final[dict[str, str]] = {
    "rifle_automatic_fire": "rifle",
    "rifle_controlled_fire": "rifle",
    "smg": "smg",
    "lmg": "machine_gun",
    "sniper_rifle": "sniper",
    "shotgun": "shotgun",
    "pistol": "pistol",
    "melee": "melee",
    "launcher": "launcher",
    "grenade_frag": "grenade",
    "grenade_smoke": "grenade",
    "grenade_incendiary": "grenade",
    "grenade_flash": "grenade",
    "other_explosive": "explosive",
}


def theater_weapon_classes(theater: Theater) -> dict[str, str]:
    """The engagement class of each weapon of `theater` whose `weapon_class` value `THEATER_CLASS` knows."""
    out: dict[str, str] = {}
    section = theater.root.child("weapons")
    if section is None or section.value is not None:
        return out
    # An `IsBase` weapon is one no class hands out, but a trace can still name it (an upgrade round, a rocket).
    for definition in resolve_imports(section, include_base=True):
        value = (definition.leaf("weapon_class") or "").lower()
        if value in THEATER_CLASS:
            out[definition.name.lower()] = THEATER_CLASS[value]
    return out


def weapon_class(weapon: str, theater_classes: Mapping[str, str] | None = None) -> str:
    """The class of a weapon item name: the bots' engagement class, or the class of another carried item.

    Names match case-insensitively: the trace writes some as `weapon_M107`.
    A name in neither table takes its class from `theater_classes` (`theater_weapon_classes`) when given.
    "other" for a name in none of them; `measure` lists those names under `weapons`.
    """
    weapon = weapon.lower()
    known = ENGAGEMENT_CLASS.get(weapon) or EXTRA_CLASS.get(weapon)
    if known is not None:
        return known
    return (theater_classes or {}).get(weapon, "other")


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


def _at(life: Life, rate: float, t: float) -> Sample | None:
    """The sample of `life` nearest to `t`, or None when the life has none there."""
    if not life.samples or t < life.start - 0.5 / rate or t > life.start + (len(life.samples) - 0.5) / rate:
        return None
    return life.samples[min(max(round((t - life.start) * rate), 0), len(life.samples) - 1)]


@dataclass
class _Pools:
    """The measured values, grouped by weapon class and by the name of the quantity.

    Each pool is a packed array of doubles (8 bytes a value): a turn rate is kept for every sample pair of every
    round.
    """

    values: dict[str, dict[str, array[float]]]
    theater_classes: Mapping[str, str] | None = None
    # Values of each quantity by the item name of the weapon, so the classes can be checked against the names.
    by_weapon: dict[str, dict[str, int]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(int)))

    def add(self, weapon: str, name: str, value: float) -> None:
        self.by_weapon[name][weapon] += 1
        self.values[weapon_class(weapon, self.theater_classes)][name].append(value)
        self.values["all"][name].append(value)


def _zero(trace: HumanTrace) -> float:
    """The time of the `round_start` event: samples before it are the freeze and are not measured."""
    return next((event.t for event in trace.events if event.type == "round_start"), 0.0)


def _turn_rates(trace: HumanTrace, pools: _Pools, counts: dict[str, int]) -> None:
    rate = float(trace.rate_hz)
    zero = _zero(trace)
    for player in trace.players:
        if player.bot:
            continue
        for life in player.lives:
            for i, (before, after) in enumerate(zip(life.samples, life.samples[1:], strict=False), start=1):
                if life.start + (i - 1) / rate < zero:
                    continue
                speed = rate * max(
                    abs(_angle_difference(after.yaw, before.yaw)), abs(_angle_difference(after.pitch, before.pitch))
                )
                pools.add(after.weapon, "turn_rate", speed)
                kind = "flick" if speed > FLICK_DEG_PER_S else "track" if speed >= MOVING_DEG_PER_S else "still"
                counts[kind] += 1
                counts["total"] += 1


def _interpolate(life: Life, rate: float, t: float) -> tuple[Point, float, float, int] | None:
    """The position, yaw, pitch and stance of `life` at time `t`, linear between the two samples around it.

    The yaw takes the short way round. None when `t` is outside the samples of the life.
    """
    if not life.samples:
        return None
    position = (t - life.start) * rate
    if position < -1e-9 or position > len(life.samples) - 1 + 1e-9:
        return None
    low = min(math.floor(position + 1e-9), len(life.samples) - 1)
    high = min(low + 1, len(life.samples) - 1)
    k = min(max(position - low, 0.0), 1.0)
    a, b = life.samples[low], life.samples[high]
    yaw = a.yaw + k * _angle_difference(b.yaw, a.yaw)
    point = (a.x + k * (b.x - a.x), a.y + k * (b.y - a.y), a.z + k * (b.z - a.z))
    return point, (yaw + 180.0) % 360.0 - 180.0, a.pitch + k * (b.pitch - a.pitch), (a if k < 0.5 else b).stance


def _direction(yaw: float, pitch: float) -> tuple[float, float, float]:
    y, p = math.radians(yaw), math.radians(pitch)
    return math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)


def _angle_between(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    dot = max(-1.0, min(1.0, sum(i * j for i, j in zip(a, b, strict=True))))
    return math.degrees(math.acos(dot))


def _paired_hits(trace: HumanTrace) -> list[tuple[Event, Event]]:
    """Each hit as (shot, damage): the damage is paired with the nearest earlier shot of the same shooter and
    weapon within `HIT_WINDOW`, and a shot counts once for each victim (the pellets of one shot are one hit)."""
    shots = [e for e in trace.events if e.type == "shot"]
    pairs: dict[tuple[int, str | None], tuple[Event, Event]] = {}
    for damage in (e for e in trace.events if e.type == "damage"):
        candidates = [
            (i, shot)
            for i, shot in enumerate(shots)
            if shot.player == damage.attacker
            and shot.weapon == damage.weapon
            and shot.t <= damage.t <= shot.t + HIT_WINDOW
        ]
        if candidates:
            i, shot = max(candidates, key=lambda c: (c[1].t, c[0]))
            pairs.setdefault((i, damage.victim), (shot, damage))
    return [pairs[key] for key in sorted(pairs, key=lambda k: (k[0], k[1] or ""))]


def _aim_errors(trace: HumanTrace, pools: _Pools) -> None:
    by_id = {p.id: p for p in trace.players}
    zero = _zero(trace)
    for shot, hit in _paired_hits(trace):
        shooter, victim = by_id.get(shot.player or ""), by_id.get(hit.victim or "")
        if shooter is None or victim is None or shooter.bot or victim.team == shooter.team:
            continue
        if shot.origin is None or shot.t < zero:
            continue
        life, victim_life = _life_at(shooter, shot.t), _life_at(victim, shot.t)
        if life is None or victim_life is None:
            continue
        mine = _interpolate(life, float(trace.rate_hz), shot.t)
        theirs = _interpolate(victim_life, float(trace.bot_rate_hz if victim.bot else trace.rate_hz), shot.t)
        if mine is None or theirs is None:
            continue
        (fx, fy, fz), stance = theirs[0], theirs[3]
        chest = (fx, fy, fz + CHEST_RATIO * EYE_HEIGHT[stance])
        eye = shot.origin
        yaw, pitch, distance = _look(eye, chest)
        error = _angle_between(_direction(mine[1], mine[2]), _direction(yaw, pitch))
        name = "aim_error_near" if distance <= NEAR_RANGE else "aim_error_far"
        pools.add(shot.weapon or "", name, error)
        if distance > NEAR_RANGE:
            # The far hits by distance, so the aim model's fall-off with distance can be fitted.
            band = "aim_error_far_500_1000" if distance <= 1000.0 else "aim_error_far_over_1000"
            pools.add(shot.weapon or "", band, error)


def _band(distance: float) -> str:
    return next(name for name, limit in MISS_BANDS if distance <= limit)


def _shot_misses(trace: HumanTrace, pools: _Pools, counts: dict[str, int]) -> None:
    """The sideways and vertical miss of every shot of a person, at the enemy nearest the bullet line."""
    by_id = {p.id: p for p in trace.players}
    zero = _zero(trace)
    hit_shots = {id(shot) for shot, _ in _paired_hits(trace)}
    for shot in (e for e in trace.events if e.type == "shot"):
        shooter = by_id.get(shot.player or "")
        if shooter is None or shooter.bot or shot.origin is None or shot.dir is None or shot.t < zero:
            continue
        bullet = _direction(shot.dir[0], shot.dir[1])
        # The horizontal perpendicular of the bullet (to its left) and the perpendicular above it.
        flat = math.hypot(bullet[0], bullet[1])
        if flat < 1e-9:
            continue
        left = (-bullet[1] / flat, bullet[0] / flat, 0.0)
        up = (
            bullet[1] * left[2] - bullet[2] * left[1],
            bullet[2] * left[0] - bullet[0] * left[2],
            bullet[0] * left[1] - bullet[1] * left[0],
        )
        best: tuple[float, float, float, float] | None = None  # angle, side, up, distance
        for enemy in trace.players:
            if enemy.team == shooter.team:
                continue
            life = _life_at(enemy, shot.t)
            rate = float(trace.bot_rate_hz if enemy.bot else trace.rate_hz)
            found = _interpolate(life, rate, shot.t) if life else None
            if found is None:
                continue
            (x, y, z), stance = found[0], found[3]
            d = (x - shot.origin[0], y - shot.origin[1], z + CHEST_RATIO * EYE_HEIGHT[stance] - shot.origin[2])
            distance = math.hypot(d[0], d[1], d[2])
            if distance < 1.0 or distance > SIGHT_RANGE:
                continue
            angle = _angle_between(bullet, (d[0] / distance, d[1] / distance, d[2] / distance))
            if best is None or angle < best[0]:
                side = sum(a * b for a, b in zip(d, left, strict=True))
                vertical = sum(a * b for a, b in zip(d, up, strict=True))
                best = (angle, side, vertical, distance)
        if best is None or best[0] > max(MISS_CONES_DEG):
            counts["shots_without_target"] += 1
            continue
        counts["shots_measured"] += 1
        hit = id(shot) in hit_shots
        counts["shots_hit"] += hit
        band = _band(best[3])
        for cone in MISS_CONES_DEG:
            if best[0] > cone:
                continue
            for prefix in ("shot", "hit") if hit else ("shot",):
                pools.add(shot.weapon or "", f"{prefix}_side_c{cone}_{band}", abs(best[1]))
                pools.add(shot.weapon or "", f"{prefix}_up_c{cone}_{band}", best[2])


def _off(sample: Sample, target: Sample, view: Sample | None = None) -> float:
    """The angle in degrees between a view and the line from the eye of `sample` to `target`.

    The view is the one of `sample`, or the one of `view` when given (to turn it against one target position).
    """
    yaw, pitch, _ = _look(_eye(sample), _chest(target))
    held = sample if view is None else view
    return _angle_between(_direction(held.yaw, held.pitch), _direction(yaw, pitch))


def _answer_time(life: Life, enemies: Sequence[Sample | None], start: int, rate: float) -> float | None:
    """Seconds from sample `start` to the first shot at the enemy or turn toward it, or None within the window."""
    first = life.samples[start]
    last = min(start + round(REACTION_WINDOW * rate) + 1, len(life.samples))
    for j in range(start + 1, last):
        enemy_now = enemies[j]
        if enemy_now is None:
            return None
        current = life.samples[j]
        off = _off(current, enemy_now)
        # The turn is measured against one position of the enemy, so a moving enemy is not a turn.
        turned = _off(current, enemy_now, view=first) - off
        if (current.buttons & FIRE_BUTTON and off <= FIRE_AT_DEG) or turned >= TURN_ANSWER_DEG:
            return (j - start) / rate
    return None


def _reaction_times(trace: HumanTrace, visible: Visible, pools: _Pools, counts: dict[str, int]) -> None:
    rate = float(trace.rate_hz)
    zero = _zero(trace)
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
                    t = life.start + i / rate
                    other_life = _life_at(enemy, t)
                    theirs = _at(other_life, enemy_rate, t) if other_life else None
                    enemies.append(theirs)
                    if theirs is None or _look(_eye(mine), _chest(theirs))[2] > SIGHT_RANGE:
                        continue
                    seen[i] = _off(mine, theirs) <= FOV_HALF_DEG and visible(_eye(mine), _chest(theirs))
                for i in range(hidden_steps, len(seen)):
                    if life.start + i / rate < zero or not seen[i] or any(seen[i - hidden_steps : i]):
                        continue
                    if life.samples[i].buttons & FIRE_BUTTON:
                        counts["fire_held"] += 1
                        continue
                    answer = _answer_time(life, enemies, i, rate)
                    counts["onsets"] += 1
                    if answer is None:
                        counts["unanswered"] += 1
                    else:
                        pools.add(life.samples[i].weapon, "reaction_time", answer)


def measure(
    traces: Iterable[HumanTrace], visible: Visible | None = None, theater_classes: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """The human limits of `traces`, with the simulator's and the puppet's current values beside them.

    `visible(eye, target)` says whether `eye` sees `target` (both points in Hammer units); without it
    no reaction time is measured. `theater_classes` names the classes of the
    weapons the tables lack. The traces are read one at a time and never held together; the
    result does not depend on their order, because `_stats` sorts each pool and the counts are sums.
    """
    pools = _Pools(defaultdict(lambda: defaultdict(lambda: array("d"))), theater_classes)
    counts: dict[str, int] = defaultdict(int)
    rounds = 0
    per_round: dict[str, list[int]] = defaultdict(list)
    seen_rounds: set[str] = set()
    for trace in traces:
        # A round that is given twice (two copies of one file) counts once.
        if trace.round in seen_rounds:
            counts["duplicate_rounds"] += 1
            continue
        seen_rounds.add(trace.round)
        rounds += 1
        before = counts["total"]
        _turn_rates(trace, pools, counts)
        per_round[f"{trace.mode}, {trace.stages} stage(s)"].append(counts["total"] - before)
        _aim_errors(trace, pools)
        _shot_misses(trace, pools, counts)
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
        "duplicate_rounds": counts["duplicate_rounds"],
        "round_samples": {
            kind: {"rounds": len(n), "samples": sum(n), "median_per_round": float(np.median(n))}
            for kind, n in sorted(per_round.items())
        },
        "weapons": {q: dict(sorted(names.items())) for q, names in sorted(pools.by_weapon.items())},
        "reaction_measured": visible is not None,
        "theater_classes": theater_classes is not None,
        "measured": measured,
        "turn_kinds": {kind: round(counts[kind] / total, 4) if total else 0.0 for kind in ("flick", "track", "still")},
        "shots_measured": counts["shots_measured"],
        "shots_hit": counts["shots_hit"],
        "shots_without_target": counts["shots_without_target"],
        "reaction_onsets": counts["onsets"],
        "reaction_unanswered": counts["unanswered"],
        "reaction_fire_held": counts["fire_held"],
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
            "miss_cones_deg": list(MISS_CONES_DEG),
            "miss_bands": dict(MISS_BANDS),
        },
    }
