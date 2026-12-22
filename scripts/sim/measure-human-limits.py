"""Measures the human limits of the bots from recorded player rounds and writes totals over many players only.

Usage: measure-human-limits.py TRACES MESHES [MESHES...] --work DIR --out human_limits.json [--processes N] [--reuse]

TRACES is a folder of version 2 human traces (`docs/dev/human-trace.md`). MESHES are the folders of map exports
(`mapgen.sim.regions.export_sources`): `<map>.simmesh.npz` and `<map>.simmap.json`. The first folder with the map wins.
A round of a map with no mesh gives only the turn rate and the empty guns. DIR gets one table for each round: delete it
afterwards. The output has no ids, no round, no map and no single player, and the script refuses fewer than
`MIN_ROUNDS` rounds or `MIN_CONNECTIONS` connections. `docs/dev/human-trace.md` says what each number means and what it cannot show.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Final, NamedTuple

import numpy as np
from scipy import optimize, stats

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.explosive_use import DEFAULT_SMOKE_RADIUS, DEFAULT_SMOKE_SECONDS, SMOKE_GROW_SECONDS, SMOKE_START_RADIUS
from mapgen.sim.human_limits import CHEST_RATIO, EYE_HEIGHT

Array = np.ndarray[Any, Any]

MIN_ROUNDS: Final = 100
MIN_CONNECTIONS: Final = 100
RESAMPLES: Final = 60
SIGHT_RANGE: Final = 4000.0
EYES: Final = np.array(EYE_HEIGHT)
FIRE, AIM, RELOAD = 1, 2, 4
# An enemy is new when the line to it was closed for this long, at any angle of the view.
CLOSED_SECONDS: Final = 1.5
WATCH_SECONDS: Final = 3.0
# A shot answers an enemy when the view is this close to it.
ANSWER_DEG: Final = 8.0
# A shot this long after the one before is the first of a burst: no recoil of an earlier round is in it.
BURST_GAP: Final = 0.5
MISS_CONE: Final = 10.0
# First rounds of one connection that count when each connection gets about the same weight.
SHOTS_EACH: Final = 20
MISS_BANDS: Final = ((100.0, 500.0), (500.0, 1000.0), (1000.0, 2000.0))
# Units of smoke on the line.
SMOKE_SIGHT_BANDS: Final = ((0.0, 50.0), (50.0, 150.0), (150.0, 300.0), (300.0, 500.0), (500.0, 2000.0))
SMOKE_AIM_BANDS: Final = ((100.0, 300.0), (300.0, 600.0), (600.0, 2000.0))
# Words in the names of the items a player fires bullets one at a time with, and of those the measures leave out.
NOT_GUNS: Final = ("m203", "gp25", "m79", "rpg", "at4", "law", "m18", "m84", "m67", "m26", "f1", "molotov", "anm14")
NOT_GUNS_EXACT: Final = ("weapon_kabar", "weapon_gurkha", "weapon_defib", "weapon_healthkit", "weapon_c4_clicker", "")
PELLETS: Final = ("saiga12", "ksg", "m500", "toz", "m590", "m1014")


class Life(NamedTuple):
    player: str
    bot: bool
    team: int
    start: float
    rate: float
    # x, y, z, yaw, pitch, vx, vy, vz, stance, lean, sprint, buttons, clip, health
    samples: Array
    weapons: list[str]


def is_gun(weapon: str) -> bool:
    name = weapon.lower()
    return name not in NOT_GUNS_EXACT and not any(name.startswith(f"weapon_{w}") for w in (*NOT_GUNS, *PELLETS))


def wrap(angle: Any) -> Any:
    return (angle + 180.0) % 360.0 - 180.0


def bearing(eye: Array, target: Array) -> tuple[Array, Array, Array]:
    d = target - eye
    flat = np.hypot(d[..., 0], d[..., 1])
    yaw = np.degrees(np.arctan2(d[..., 1], d[..., 0]))
    return yaw, -np.degrees(np.arctan2(d[..., 2], flat)), np.sqrt((d**2).sum(-1))


def angle_between(yaw_a: Any, pitch_a: Any, yaw_b: Any, pitch_b: Any) -> Any:
    ya, pa, yb, pb = (np.radians(v) for v in (yaw_a, pitch_a, yaw_b, pitch_b))
    cosine = np.cos(pa) * np.cos(pb) * np.cos(ya - yb) + np.sin(pa) * np.sin(pb)
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def place_at(life: Life, times: Array) -> tuple[Array, Array, Array, Array]:
    """Position, velocity, stance and whether the life has samples there, linear between two samples."""
    at = (times - life.start) * life.rate
    count = len(life.samples)
    inside = (at >= 0) & (at <= count - 1)
    at = np.clip(at, 0, count - 1)
    low = np.minimum(at.astype(int), count - 2)
    share = (at - low)[:, None]
    a, b = life.samples[low, :3], life.samples[low + 1, :3]
    return (
        a * (1 - share) + b * share,
        (b - a) * life.rate,
        life.samples[np.rint(at).astype(int), 8].astype(int),
        inside,
    )


def lives_of(trace: dict[str, Any]) -> list[Life]:
    out = []
    for player in trace["players"]:
        rate = float(trace["bot_rate_hz"] if player["bot"] else trace["rate_hz"])
        for life in player["lives"]:
            rows = life["samples"]
            if len(rows) >= 2:
                values = np.array([r[:12] + r[13:] for r in rows], float)
                names = [r[12] for r in rows]
                out.append(Life(player["id"], player["bot"], player["team"], life["start"], rate, values, names))
    return out


class Geometry:
    """The sight test, the light and the smoke of one round's map."""

    def __init__(self, folders: Sequence[Path], name: str, events: list[dict[str, Any]]) -> None:
        found = next((f for f in folders if (f / f"{name}.simmesh.npz").exists()), None)
        self.mesh: CollisionMesh | None = None
        if found is None:
            return
        # Read here and not with `read_mesh`: an older export lacks marks that the sight test does not use.
        with np.load(found / f"{name}.simmesh.npz", allow_pickle=False) as held:
            marks = {k: held[k] for k in ("prop_faces", "clip_faces", "sheet_faces") if k in held.files}
            self.mesh = CollisionMesh(held["vertices"], held["faces"], **marks)
        areas = json.loads((found / f"{name}.simmap.json").read_text())["areas"]
        self.centers = np.array([a["center"] for a in areas], float)
        self.lights = np.array([a.get("light", 0.0) for a in areas], float)
        self.smoke = [(e["t"], np.array(e["pos"])) for e in events if e["type"] == "detonate" and "m18" in e["weapon"]]

    def open(self, eyes: Array, chests: Array, heads: Array) -> Array:
        """Whether the line from each eye to the chest or to the head is clear."""
        assert self.mesh is not None
        clear = np.asarray(self.mesh.visible_many(np.stack([eyes, chests], 1))).copy()
        rest = np.flatnonzero(~clear)
        if len(rest):
            clear[rest] = self.mesh.visible_many(np.stack([eyes[rest], heads[rest]], 1))
        return clear

    def light(self, feet: Array) -> float:
        return float(self.lights[np.argmin(((self.centers - feet) ** 2).sum(1))])

    def smoke_depth(self, eye: Array, target: Array, t: float) -> float:
        """The length of the line inside the smoke clouds, as the simulator's concealment counts it."""
        line = target - eye
        length = float(np.linalg.norm(line))
        depth = 0.0
        for start, center in self.smoke:
            left = min(t - start, start + DEFAULT_SMOKE_SECONDS - t)
            if left <= 0:
                continue
            grown = min(left / SMOKE_GROW_SECONDS, 1.0)
            radius = SMOKE_START_RADIUS + (DEFAULT_SMOKE_RADIUS - SMOKE_START_RADIUS) * grown
            offset = center - eye
            along = float(offset @ line) / length
            half = radius**2 - (float(offset @ offset) - along**2)
            if half > 0:
                depth += max(0.0, min(along + math.sqrt(half), length) - max(along - math.sqrt(half), 0.0))
        return depth


def crossing_rate(eye: Array, target: Array, velocity: Array) -> Array:
    """Degrees per second at which the target's own movement turns the line to it."""
    d = target - eye
    flat = np.maximum(d[..., 0] ** 2 + d[..., 1] ** 2, 1.0)
    return np.degrees((d[..., 0] * velocity[..., 1] - d[..., 1] * velocity[..., 0]) / flat)


def body(feet: Array, stance: Array) -> tuple[Array, Array]:
    chest, head = feet.copy(), feet.copy()
    chest[:, 2] += CHEST_RATIO * EYES[stance]
    head[:, 2] += EYES[stance]
    return chest, head


def empty_guns(me: Life, zero: float) -> list[tuple[float, ...]]:
    """Each magazine shot empty: how long the trigger stayed down, then seconds to the next pull and to the reload."""
    clip, buttons = me.samples[:, 12], me.samples[:, 11].astype(int)
    out = []
    for i in np.flatnonzero((clip[1:] == 0) & (clip[:-1] > 0)) + 1:
        name = me.weapons[i]
        if not is_gun(name) or name != me.weapons[i - 1] or me.start + i / me.rate < zero:
            continue
        released = i
        while released < len(clip) and buttons[released] & FIRE:
            released += 1
        pull = reload = -1.0
        for k in range(released, min(released + int(5 * me.rate), len(clip))):
            if me.weapons[k] != name or clip[k] != 0:
                break
            if buttons[k] & FIRE:
                pull = (k - released) / me.rate
                break
            if buttons[k] & RELOAD:
                reload = (k - released) / me.rate
                break
        size = clip[max(0, i - int(120 * me.rate)) : i].max()
        if size >= 8:
            out.append(((released - i) / me.rate, pull, reload, size))
    return out


def sights_and_tracking(
    me: Life, enemies: list[Life], ground: Geometry, zero: float, shots: Array
) -> tuple[list[tuple[float, ...]], list[tuple[float, ...]]]:
    a, count, hz = me.samples, len(me.samples), int(me.rate)
    times = me.start + np.arange(count) / me.rate
    eye = a[:, :3].copy()
    eye[:, 2] += EYES[a[:, 8].astype(int)]
    buttons = a[:, 11].astype(int)
    fire, aim = (buttons & FIRE) > 0, (buttons & AIM) > 0
    seen: list[tuple[Array, ...]] = []
    near = np.zeros(count, int)
    for enemy in enemies:
        feet, velocity, stance, inside = place_at(enemy, times)
        chest, head = body(feet, stance)
        yaw, pitch, away = bearing(eye, chest)
        off = angle_between(a[:, 3], a[:, 4], yaw, pitch)
        ask = np.flatnonzero(inside & (away < SIGHT_RANGE) & (off < 60))
        if len(ask) == 0:
            continue
        clear = np.zeros(count, bool)
        clear[ask] = ground.open(eye[ask], chest[ask], head[ask])
        near += clear & (off < 45)
        seen.append((clear, chest, head, velocity, yaw, pitch, away, off, inside))
    sights: list[tuple[float, ...]] = []
    tracks: list[tuple[float, ...]] = []
    turned = np.degrees(np.unwrap(np.radians(a[:, 3])))
    rate = np.zeros(count)
    rate[4:-4] = (turned[8:] - turned[:-8]) * me.rate / 8
    still = np.hypot(a[:, 5], a[:, 6]) < 5
    recent = np.abs(times[:, None] - shots[None]).min(1) < 0.5 if len(shots) else np.zeros(count, bool)
    offs = np.array([np.where(s[0], s[7], 99.0) for s in seen]).reshape(len(seen), count)
    closed = int(CLOSED_SECONDS * hz)
    for number, (clear, chest, head, velocity, yaw, pitch, away, off, inside) in enumerate(seen):
        shown = clear & (off <= 45)
        for i in np.flatnonzero(shown[1:] & ~shown[:-1]) + 1:
            if times[i] < zero + 2 or i < 64 or i + WATCH_SECONDS * hz >= count or a[i, 9] != 0:
                continue
            if fire[i - hz // 2 : i + 1].any() or not is_gun(me.weapons[i]) or shown[i - hz : i].any():
                continue
            back = np.arange(i - closed, i)
            if (ground.open(eye[back], chest[back], head[back]) & inside[back]).any():
                continue
            stay = clear[i : i + int(WATCH_SECONDS * hz)]
            lasts = len(stay) if stay.all() else int(np.argmin(stay))
            shot = np.flatnonzero(fire[i : i + lasts] & (off[i : i + lasts] < ANSWER_DEG))
            along = range(i, i + min(lasts, closed), 8)
            depth = float(np.mean([ground.smoke_depth(eye[k], chest[k], float(times[k])) for k in along]))
            moved = turned[i - hz // 2 : i + hz + 1] - turned[i]
            toward = float(np.sign(wrap(yaw[i] - a[i, 3])))
            sights.append(
                (
                    off[i],
                    away[i],
                    lasts / hz,
                    shot[0] / hz if len(shot) else -1.0,
                    ground.light(chest[i] - (0.0, 0.0, 40.0)),
                    depth,
                    float(np.hypot(a[i, 5], a[i, 6])),
                    float(np.hypot(velocity[i, 0], velocity[i, 1])),
                    float(aim[i]),
                    float(near[i - hz : i].max()),
                    # Degrees turned toward the enemy in the half second before it is in sight, and in the one after.
                    -toward * moved[0],
                    toward * moved[hz],
                )
            )
        others = np.delete(offs, number, 0).min(0) if len(seen) > 1 else np.full(count, 99.0)
        picked = clear & still & (off < ANSWER_DEG) & recent & (away > 200) & (times >= zero) & (others > off + 4)
        crossing = crossing_rate(eye, chest, velocity)
        for i in np.flatnonzero(picked)[::2]:
            tracks.append((wrap(a[i, 3] - yaw[i]), crossing[i], rate[i]))
    return sights, tracks


def shot_misses(
    me: Life, enemies: list[Life], ground: Geometry, zero: float, fired: list[dict[str, Any]], hits: dict[str, Array]
) -> list[tuple[float, ...]]:
    """Each round of a person with the visible enemy nearest its line."""
    end = me.start + (len(me.samples) - 1) / me.rate
    fired = [e for e in fired if max(me.start, zero) <= e["t"] <= end and is_gun(e["weapon"])]
    if not fired:
        return []
    times = np.array([e["t"] for e in fired])
    origin = np.array([e["origin"] for e in fired], float)
    way = np.array([e["dir"] for e in fired], float)
    gap = np.diff(times, prepend=-9.0)
    speed = np.hypot(*me.samples[np.rint((times - me.start) * me.rate).astype(int)][:, 5:7].T)
    best = np.full(len(times), 2 * MISS_CONE)
    rows = np.zeros((len(times), 7))
    targets = np.zeros((len(times), 3))
    for enemy in enemies:
        feet, velocity, stance, inside = place_at(enemy, times)
        chest, head = body(feet, stance)
        yaw, pitch, away = bearing(origin, chest)
        off = angle_between(way[:, 0], way[:, 1], yaw, pitch)
        ask = np.flatnonzero(inside & (away > 30) & (away < SIGHT_RANGE) & (off < best))
        if len(ask) == 0:
            continue
        ask = ask[ground.open(origin[ask], chest[ask], head[ask])]
        hurt = hits.get(enemy.player, np.zeros(0))
        crossing = crossing_rate(origin, chest, velocity)
        for j in ask:
            hit = bool(((hurt >= times[j] - 1e-3) & (hurt <= times[j] + 0.1)).any())
            best[j] = off[j]
            targets[j] = chest[j]
            rows[j] = (wrap(way[j, 0] - yaw[j]), way[j, 1] - pitch[j], away[j], crossing[j], hit, gap[j], speed[j])
    out = []
    for j in np.flatnonzero(best < 2 * MISS_CONE):
        first = gap[j] > BURST_GAP
        light = ground.light(targets[j] - (0.0, 0.0, 40.0)) if first else 0.0
        depth = ground.smoke_depth(origin[j], targets[j], float(times[j])) if first else 0.0
        out.append((*rows[j], light, depth))
    return out


TABLES: Final = {"sights": 12, "tracks": 3, "shots": 10, "empty": 4}


def read_round(work: Path, folders: Sequence[Path], numbered: tuple[int, Path]) -> None:
    number, path = numbered
    with gzip.open(path) as file:
        trace = json.load(file)
    events = trace["events"]
    zero = next((e["t"] for e in events if e["type"] == "round_start"), None)
    if trace["mode"] != "checkpoint" or zero is None:
        return
    lives = lives_of(trace)
    ground = Geometry(folders, trace["map"], events)
    fired, hurt = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for e in events:
        if e["type"] == "shot" and e.get("origin") and e.get("dir"):
            fired[e["player"]].append(e)
        elif e["type"] == "damage" and e.get("attacker"):
            hurt[e["attacker"]][e["victim"]].append(e["t"])
    tables: dict[str, list[tuple[float, ...]]] = {name: [] for name in TABLES}
    turns: dict[int, Array] = defaultdict(lambda: np.zeros(4000, np.int64))
    for me in lives:
        if me.bot:
            continue
        a = me.samples
        playing = me.start + np.arange(len(a) - 1) / me.rate >= zero
        speed = me.rate * np.maximum(np.abs(wrap(np.diff(a[:, 3]))), np.abs(np.diff(a[:, 4])))
        who = int(me.player[:10], 16)
        turns[who] += np.bincount(np.minimum(speed[playing], 3999).astype(int), minlength=4000)
        tables["empty"] += empty_guns(me, zero)
        if ground.mesh is None or len(a) < 100:
            continue
        end = me.start + len(a) / me.rate
        enemies = [e for e in lives if e.team != me.team and e.bot and e.start < end]
        mine = fired[me.player]
        sights, tracks = sights_and_tracking(me, enemies, ground, zero, np.array([e["t"] for e in mine]))
        tables["sights"] += sights
        tables["tracks"] += tracks
        hits = {victim: np.array(times) for victim, times in hurt[me.player].items()}
        tables["shots"] += [(*shot, who) for shot in shot_misses(me, enemies, ground, zero, mine, hits)]
    arrays = {name: np.array(rows, float).reshape(-1, TABLES[name]) for name, rows in tables.items()}
    run = int(trace["session"][:8], 16)
    np.savez(
        work / f"{number}.npz",
        **arrays,
        turns=np.array(list(turns.values()), np.int64).reshape(-1, 4000),
        turn_who=np.array(list(turns), float),
        run=run,
        map_run_players=sum(not p["bot"] for p in trace["players"]),
    )


# --- Totals ---------------------------------------------------------------------------------------------------------

Rows = dict[str, Array]


class Data:
    """All tables, with the map run of each row. A resample draws whole map runs, because the rows of one are alike."""

    def __init__(self, work: Path) -> None:
        held: list[Rows] = []
        for path in sorted(work.glob("*.npz"), key=lambda p: int(p.stem)):
            with np.load(path) as tables:
                held.append({name: tables[name] for name in tables.files})
        self.rounds = len(held)
        self.players = sum(int(h["map_run_players"]) for h in held)
        runs = [int(h["run"]) for h in held]
        self.runs = np.unique(runs)
        self.tables: Rows = {}
        self.where: dict[str, dict[int, Array]] = {}
        for name in TABLES:
            self.tables[name] = np.concatenate([h[name] for h in held])
            of = np.concatenate([np.full(len(h[name]), r) for h, r in zip(held, runs, strict=True)])
            self.where[name] = {int(r): np.flatnonzero(of == r) for r in self.runs}
        self.tables["turns"] = np.concatenate([h["turns"] for h in held])
        self.tables["turn_who"] = np.concatenate([h["turn_who"] for h in held])
        self.connections = len(np.unique(self.tables["turn_who"]))
        of = np.concatenate([np.full(len(h["turns"]), r) for h, r in zip(held, runs, strict=True)])
        self.where["turns"] = self.where["turn_who"] = {int(r): np.flatnonzero(of == r) for r in self.runs}

    def pick(self, runs: Array) -> Rows:
        rows = {n: t[np.concatenate([self.where[n][int(r)] for r in runs])] for n, t in self.tables.items()}
        # A map run drawn twice counts as two, so its connections get other keys the second time.
        for name, key in (("turn_who", np.s_[:]), ("shots", np.s_[:, -1])):
            sizes = [len(self.where[name][int(r)]) for r in runs]
            rows[name][key] += np.repeat(np.arange(len(runs)), sizes) * 2.0**41
        return rows


def quantiles_of(values: Array, shares: Sequence[float]) -> list[float]:
    return [float(v) for v in np.percentile(values, [100 * s for s in shares])]


def turn_rate(rows: Rows) -> list[float]:
    total = np.cumsum(rows["turns"].sum(0))
    return [float(np.searchsorted(total, s * total[-1])) for s in (0.5, 0.9, 0.99)]


def turn_rate_by_connection(rows: Rows) -> list[float]:
    """`turn_rate` with the same weight for each connection of at least a minute."""
    who, at = np.unique(rows["turn_who"], return_inverse=True)
    each = np.zeros((len(who), 4000))
    np.add.at(each, at, rows["turns"])
    each = each[each.sum(1) >= 60 * 32]
    share = np.cumsum((each / each.sum(1, keepdims=True)).mean(0))
    return [float(np.searchsorted(share, s)) for s in (0.5, 0.9, 0.99)]


def few_shots_each(rows: Rows) -> Rows:
    """The rows with at most `SHOTS_EACH` first rounds of each connection, drawn at random."""
    shots = rows["shots"]
    shots = np.random.default_rng(1).permutation(shots[shots[:, 5] > BURST_GAP])
    shots = shots[np.argsort(shots[:, -1], kind="stable")]
    _, starts, counts = np.unique(shots[:, -1], return_index=True, return_counts=True)
    rank = np.arange(len(shots)) - np.repeat(starts, counts)
    return {**rows, "shots": shots[rank < SHOTS_EACH]}


def slope(x: Array, y: Array) -> float:
    """The slope of the line with the smallest summed distance (not squared), so a wrong target weighs little."""
    design, weight = np.c_[x, np.ones(len(x))], np.ones(len(x))
    out = np.zeros(2)
    for _ in range(25):
        weighted = design * weight[:, None]
        out = np.linalg.solve(weighted.T @ design + 1e-9 * np.eye(2), weighted.T @ y)
        weight = 1 / np.maximum(np.abs(y - design @ out), 0.05)
    return float(out[0])


def lags(rows: Rows) -> list[float]:
    """Seconds: the view behind the target, what the server takes back for a hit, and the rest; by a line, by a median."""
    t, s = rows["tracks"], rows["shots"]
    moving = (np.abs(t[:, 1]) > 2) & (np.abs(t[:, 1]) < 40) & (np.abs(t[:, 0]) < 6)
    ratio = t[:, 2] / np.where(t[:, 1] == 0, 1, t[:, 1])
    t = t[moving & (ratio > 0.5) & (ratio < 1.5)]
    hit = (s[:, 4] == 1) & (np.abs(s[:, 3]) > 2) & (np.abs(s[:, 3]) < 40) & (np.abs(s[:, 0]) < 6)
    s = s[hit & (s[:, 6] < 20) & (s[:, 2] > 200)]
    view, back = slope(t[:, 1], -t[:, 0]), slope(s[:, 3], -s[:, 0])
    view_mid, back_mid = float(np.median(-t[:, 0] / t[:, 1])), float(np.median(-s[:, 0] / s[:, 3]))
    return [view, back, view - back, view_mid, back_mid, view_mid - back_mid]


def first_shots(rows: Rows, lag: float) -> tuple[Array, Array, Array]:
    """The first rounds of bursts, with the sideways and vertical miss (degrees) from where the target was `lag` ago."""
    s = rows["shots"]
    s = s[(s[:, 5] > BURST_GAP) & (s[:, 2] > MISS_BANDS[0][0])]
    return s, s[:, 0] + lag * np.clip(s[:, 3], -60, 60), s[:, 1]


def miss_bands(rows: Rows, lag: float) -> list[float]:
    """For each range band: the middle distance, then p50 and p90 of the miss sideways and vertically, in units.

    The nearest visible enemy is not always the target. Shots at something else spread evenly over the ring outside
    the cone, so that ring gives their number, and their part is taken off the distribution inside the cone."""
    s, side, up = first_shots(rows, lag)
    radius = np.hypot(side, up)
    line = np.linspace(-MISS_CONE, MISS_CONE, 201)
    disc = np.array(np.meshgrid(line, line)).reshape(2, -1)
    disc = disc[0][np.hypot(*disc) < MISS_CONE]
    out = []
    for low, high in MISS_BANDS:
        band = (s[:, 2] >= low) & (s[:, 2] < high)
        inside = band & (radius < MISS_CONE)
        count, wrong = inside.sum(), (band & (radius >= MISS_CONE) & (radius < 2 * MISS_CONE)).sum() / 3
        middle = float(np.median(s[inside, 2]))
        out.append(middle)
        grid = np.linspace(0, middle * math.tan(math.radians(MISS_CONE)), 3000)
        by_chance = np.sort(np.abs(np.tan(np.radians(disc)) * middle))
        chance = np.searchsorted(by_chance, grid) / len(by_chance)
        for angle in (side, up):
            units = np.tan(np.radians(angle[inside])) * s[inside, 2]
            size = np.sort(np.abs(units - (np.median(units) if angle is up else 0.0)))
            clean = (np.searchsorted(size, grid) - wrong * chance) / (count - wrong)
            out += [float(np.interp(q, np.maximum.accumulate(clean), grid)) for q in (0.5, 0.9)]
    return out


def aim_model(bands: Sequence[float]) -> list[float]:
    """The angle (degrees) and offset (units) sideways, the same vertically, and the degrees of freedom of both, with
    the smallest largest relative error over the twelve sizes of `miss_bands`; that error comes last."""
    table = np.array(bands).reshape(len(MISS_BANDS), 5)

    def worst(x: Array) -> float:
        tail = stats.t.ppf([0.75, 0.95], max(x[4], 1.5))
        errors = [
            np.hypot(table[:, 0] * np.tan(np.radians(x[2 * k])), x[2 * k + 1])[:, None]
            * tail
            / table[:, 1 + 2 * k : 3 + 2 * k]
            - 1
            for k in (0, 1)
        ]
        return float(np.abs(errors).max())

    best: Any = None
    for freedom in (3.0, 4.0, 6.0):
        found: Any = np.array([1.4, 15.0, 0.8, 12.0, freedom])
        for _ in range(2):
            result = optimize.minimize(
                worst, found, method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-4, "fatol": 1e-6}
            )
            found = result.x
        if best is None or result.fun < best.fun:
            best = result
    return [*(float(v) for v in best.x), float(best.fun)]


def able_to_fire(sights: Array, window: float) -> float:
    """Seconds after the sight at which half the players can answer, or not a number.

    The rate of first shots climbs from a level that needs no sight (a guess) to a plateau. The climb is taken as a
    normal distribution of the moment a player can fire."""
    step = 1 / 32
    starts = np.arange(0, window, step)
    t = np.where(sights[:, 3] >= 0, sights[:, 3], 9.0)
    left = np.array([(t >= s - 1e-9).sum() for s in starts])
    shot = left - np.array([(t >= s + step - 1e-9).sum() for s in starts])

    def loss(x: Array) -> float:
        rate = np.exp(x[0]) + np.exp(x[1]) * stats.norm.cdf((starts + step / 2 - x[2]) / np.exp(x[3]))
        p = np.clip(1 - np.exp(-rate * step), 1e-9, 1 - 1e-9)
        prior = 50 * max(0.0, -x[2]) ** 2 + (x[3] - math.log(0.12)) ** 2
        return float(-(shot * np.log(p) + (left - shot) * np.log(1 - p)).sum() + prior)

    fits = [
        optimize.minimize(loss, [-1.2, -0.5, m, math.log(0.12)], method="Nelder-Mead", options={"maxiter": 3000})
        for m in (0.2, 0.35, 0.5)
    ]
    return float(min(fits, key=lambda f: f.fun).x[2])


def reaction(rows: Rows) -> list[float]:
    """First shot at an enemy that appears within 3 degrees of the view (p25, p50, p75 of those within 1.5 s), the
    moment half can fire read over 0.75 s and over 1 s, and the mean turn toward an enemy 20 to 42 degrees off in the
    half second before it is in sight and in the second after."""
    s = rows["sights"]
    s = s[(s[:, 5] == 0) & (s[:, 1] < 3000)]
    ahead = s[(s[:, 0] < 3) & (s[:, 2] >= 1)]
    shot = ahead[(ahead[:, 2] >= 1.5) & (ahead[:, 3] >= 0) & (ahead[:, 3] < 1.5), 3]
    aside = s[(s[:, 0] > 20) & (s[:, 0] < 42)]
    turned = [float(np.median(aside[:, 10])), float(np.median(aside[:, 11]))]
    return [*quantiles_of(shot, (0.25, 0.5, 0.75)), able_to_fire(ahead, 0.75), able_to_fire(ahead, 1.0), *turned]


def logistic(design: Array, answer: Array) -> Array:
    out = np.zeros(design.shape[1])
    for _ in range(12):
        p = 1 / (1 + np.exp(-design @ out))
        weight = p * (1 - p) + 1e-6
        curve = (design * weight[:, None]).T @ design + 1e-3 * np.eye(len(out))
        out += np.linalg.solve(curve, design.T @ (answer - p) - 1e-3 * out)
    return out


def sights_that_last(rows: Rows) -> Array:
    s = rows["sights"]
    return s[(s[:, 0] < 40) & (s[:, 1] < 3000) & (s[:, 2] >= CLOSED_SECONDS)]


def in_bands(depth: Array, bands: Sequence[tuple[float, float]]) -> list[Array]:
    return [(depth > low) & (depth <= high) for low, high in bands]


def sight_factors(rows: Rows, full_light: float = 300.0) -> list[float]:
    """The factor on the rate of first shots at an enemy that stays in sight: in total darkness against full light, and
    for each band of smoke depth on the line against no smoke. Then the mean depth of each band and the share of the
    enemies behind smoke that move. Held equal: range, angle, both speeds, the sights and the enemies seen before."""
    s = sights_that_last(rows)
    t = np.where(s[:, 3] >= 0, s[:, 3], 9.0)
    bands = in_bands(s[:, 5], SMOKE_SIGHT_BANDS)
    asked = np.column_stack([np.clip(1 - s[:, 4] / full_light, 0, 1), *bands]).astype(float)
    held = np.c_[np.log(s[:, 1] / 800), s[:, 0] / 20, s[:, 6] / 170, s[:, 7] / 170, s[:, 8], np.minimum(s[:, 9], 4)]
    parts, answers = [], []
    steps = np.arange(0, WATCH_SECONDS, 0.25)
    for k, start in enumerate(steps):
        there = np.flatnonzero((np.minimum(t, s[:, 2]) >= start) & ((s[:, 2] >= start + 0.25) | (t < start + 0.25)))
        when = np.zeros((len(there), len(steps)))
        when[:, k] = 1
        parts.append(np.c_[asked[there], when, held[there]])
        answers.append(t[there] < start + 0.25)
    found = logistic(np.concatenate(parts), np.concatenate(answers).astype(float))
    factors = [float(v) for v in np.exp(found[: asked.shape[1]])]
    return [*factors, *(float(s[b, 5].mean()) for b in bands), float((s[s[:, 5] > 0, 7] > 5).mean())]


def hidden_aim(rows: Rows, lag: float) -> list[float]:
    """The middle sideways miss of first rounds (units) at 500 to 2,000 units: in full light and in total darkness
    (under 10). Then for each band of smoke depth: the miss, that with no smoke at the same range, and the standard
    deviation that explains the difference, for each unit of depth."""
    s, side, _ = first_shots(rows, lag)
    near = (s[:, 2] > 500) & (s[:, 2] < 2000) & (np.abs(side) < MISS_CONE)
    s, units = s[near], np.abs(np.tan(np.radians(side[near])) * s[near, 2])
    clear, light = s[:, 8] == 0, s[:, 7]
    out = [float(np.median(units[clear & g])) for g in (light >= 300, light < 10)]
    for band in in_bands(s[:, 8], SMOKE_AIM_BANDS):
        alike = clear & (np.abs(s[:, 2] / np.median(s[band, 2]) - 1) < 0.25)
        smoked, bare = float(np.median(units[band])), float(np.median(units[alike]))
        extra = math.sqrt(max(smoked**2 - bare**2, 0.0)) / stats.norm.ppf(0.75)
        out += [smoked, bare, extra / float(s[band, 8].mean())]
    return out


def pulls_on_empty(rows: Rows) -> list[float]:
    """Of the people who let go with the last round: the share that pulls again before a reload, later than 0.2, 0.3
    and 0.5 s after the release. The earlier pulls may be the rhythm of the shots."""
    e = rows["empty"]
    e = e[e[:, 0] <= 0.13]
    out = []
    for cut in (0.2, 0.3, 0.5):
        late = ((e[:, 1] >= cut) | (e[:, 2] >= 0)) & ~((e[:, 1] >= 0) & (e[:, 1] < cut))
        out.append(float((e[late, 1] >= 0).mean()))
    return out


def measured(data: Data, names: Sequence[str], measure: Callable[[Rows], list[float]], n: int) -> dict[str, Any]:
    """The values of `measure` on all rounds, on two halves of the map runs, and the 95% range over resamples."""
    rng = np.random.default_rng(0)
    halves = [data.runs[data.runs // 7 % 2 == k] for k in (0, 1)]
    whole, first, second = (measure(data.pick(r)) for r in (data.runs, *halves))
    spread = [measure(data.pick(rng.choice(data.runs, len(data.runs)))) for _ in range(RESAMPLES)]
    low, high = np.nanpercentile(spread, [2.5, 97.5], axis=0)
    values = {
        name: {
            "value": round(v, 4),
            "range": [round(float(lo), 4), round(float(hi), 4)],
            "halves": [round(a, 4), round(b, 4)],
        }
        for name, v, lo, hi, a, b in zip(names, whole, low, high, first, second, strict=True)
    }
    return {"n": int(n), "values": values}


def summarise(data: Data) -> dict[str, Any]:
    if data.rounds < MIN_ROUNDS:
        raise SystemExit(f"only {data.rounds} rounds: too few to publish totals")
    if data.connections < MIN_CONNECTIONS:
        raise SystemExit(f"only {data.connections} connections: too few to publish totals")
    lag = lags(data.tables)[0]
    bands = [
        f"{k}_{b}" for b in ("near", "mid", "far") for k in ("distance", "side_p50", "side_p90", "up_p50", "up_p90")
    ]
    t = data.tables
    counts = {n: len(t[n]) for n in TABLES}
    firsts = int((t["shots"][:, 5] > BURST_GAP).sum())
    model = ("side_degrees", "side_units", "up_degrees", "up_units", "freedom", "largest_error")
    lag_names = ("view", "taken_back", "lag", "view_by_median", "taken_back_by_median", "lag_by_median")
    reaction_names = ("shot_p25", "shot_p50", "shot_p75", "able_0.75", "able_1", "turn_before", "turn_after")
    smoke = [f"{int(low)}_{int(high)}" for low, high in SMOKE_SIGHT_BANDS]
    sight_names = (
        "darkness_factor",
        *(f"smoke_factor_{b}" for b in smoke),
        *(f"depth_{b}" for b in smoke),
        "moving_share",
    )
    hidden_names = ["lit", "dark"]
    for low, high in SMOKE_AIM_BANDS:
        hidden_names += [f"{name}_{int(low)}_{int(high)}" for name in ("smoke", "no_smoke", "error_per_depth")]
    return {
        "schema": "human-limits-fixture",
        "schema_version": 1,
        "rounds": data.rounds,
        "map_runs": len(data.runs),
        "player_entries": data.players,
        "connections": data.connections,
        "turn_rate": measured(data, ("p50", "p90", "p99"), turn_rate, int(t["turns"].sum())),
        "tracking_lag": measured(data, lag_names, lags, counts["tracks"]),
        "aim_miss": measured(data, bands, partial(miss_bands, lag=lag), firsts),
        "aim_model": measured(data, model, lambda rows: aim_model(miss_bands(rows, lag)), firsts),
        "turn_rate_by_connection": measured(
            data, ("p50", "p90", "p99"), turn_rate_by_connection, int(t["turns"].sum())
        ),
        "aim_model_by_connection": measured(
            data,
            model,
            lambda rows: aim_model(miss_bands(few_shots_each(rows), lag)),
            len(few_shots_each(t)["shots"]),
        ),
        "reaction": measured(data, reaction_names, reaction, counts["sights"]),
        "sight": measured(data, sight_names, sight_factors, len(sights_that_last(t))),
        "hidden_aim": measured(data, hidden_names, partial(hidden_aim, lag=lag), firsts),
        "empty_gun": measured(data, ("pull_0.2", "pull_0.3", "pull_0.5"), pulls_on_empty, counts["empty"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("traces", type=Path)
    parser.add_argument("meshes", type=Path, nargs="+")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--processes", type=int, default=3)
    parser.add_argument("--reuse", action="store_true", help="use the tables that are in --work")
    args = parser.parse_args()
    if not args.reuse:
        args.work.mkdir(parents=True)
        files = list(enumerate(sorted(args.traces.rglob("*.trace.json.gz"))))
        with Pool(args.processes, maxtasksperchild=20) as pool:
            for _ in pool.imap_unordered(partial(read_round, args.work, args.meshes), files):
                pass
    args.out.write_text(json.dumps(summarise(Data(args.work)), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
