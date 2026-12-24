"""Compares the floor of each map's mesh with where the players of recorded games stood, and prints the tables.

Usage: floor-check.py MAPS RECORDINGS [RECORDINGS...] [--map NAME] [--corpus CORPUS] [--save DIR] [--compare DIR]

MAPS is a folder of exported maps (`<map>.simmesh.npz`, `<map>.simmap.json`), RECORDINGS one or more folders with
`*.trace.json.gz` files (searched with their subfolders). With `--corpus` the mesh is built from the game's own
`<map>/<map>.bsp` instead, with the code of this tree: the way to measure a change of the map builder before the maps
are built again. `--save` keeps each map's result, `--compare` says which samples changed against a kept one.

Only totals over many samples are printed: no player, round or time. What is measured and left out is described in
`docs/dev/human-trace.md`, "Floor check".
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mapgen.corpus.roles import STOCK_MAPS
from mapgen.sim import floorcheck
from mapgen.sim.trace import load_trace

MAP_KEY = re.compile(rb'"map"\s*:\s*"([A-Za-z0-9_.-]+)"')
# At most this many samples of a map are measured, drawn with a fixed seed.
MOST_SAMPLES = 400_000
# One life counts a place once: samples within the same box of this size (x, y, z) are one.
ONCE = np.array([8.0, 8.0, 4.0])
# The size of a "place" (x, y, z) in the list of the worst ones.
PLACE = np.array([32.0, 32.0, 48.0])
# A place of the list of causes: samples off by more than this, in squares that touch.
BAD = 4.0
SHARE = 0.001


def map_of(path: Path) -> str | None:
    """The map of a recording, without loading it: its key may come after all the events."""
    kept = b""
    with gzip.open(path, "rb") as stream:
        while chunk := stream.read(1 << 20):
            kept = kept[-256:] + chunk
            if found := MAP_KEY.search(kept):
                return found.group(1).decode()
    return None


def round_samples(path: Path) -> tuple[NDArray[np.float64], NDArray[np.int64], int]:
    """The foot positions of one round that show a player on the ground, the life each is of, and how many were left
    out because the player stood on another player."""
    trace = load_trace(path)
    began = next((e.t for e in trace.events if e.type == "round_start"), 0.0)
    rows: list[NDArray[np.float64]] = []
    lives: list[NDArray[np.int64]] = []
    everybody: list[NDArray[np.float64]] = []  # quarter second, player, x, y, z
    chosen: list[NDArray[np.float64]] = []  # quarter second, player
    for number, player in enumerate(trace.players):
        rate = float(trace.bot_rate_hz if player.bot else trace.rate_hz)
        for life in player.lives:
            if not life.samples or rate <= 0:
                continue
            values = np.array([(s.x, s.y, s.z, s.vz, s.stance) for s in life.samples])
            times = life.start + np.arange(len(values)) / rate
            quarter = np.round(times * 4)
            everybody.append(np.column_stack([quarter, np.full(len(values), number), values[:, :3]]))
            mask = floorcheck.grounded(values[:, 3], values[:, 4].astype(np.int64), rate) & (times >= began)
            index = np.flatnonzero(mask)
            if not len(index):
                continue
            _, first = np.unique(np.round(values[index, :3] / ONCE), axis=0, return_index=True)
            index = index[np.sort(first)]
            rows.append(values[index, :3])
            lives.append(np.full(len(index), len(lives)))
            chosen.append(np.column_stack([quarter[index], np.full(len(index), number)]))
    if not rows:
        return np.zeros((0, 3)), np.zeros(0, np.int64), 0
    feet, of, who = np.concatenate(rows), np.concatenate(lives), np.concatenate(chosen)
    heads = np.concatenate(everybody)
    heads = heads[np.argsort(heads[:, 0], kind="stable")]
    on_player = np.zeros(len(feet), dtype=np.bool_)
    order = np.argsort(who[:, 0], kind="stable")
    quarters, starts = np.unique(who[order, 0], return_index=True)
    for quarter, mine in zip(quarters, np.split(order, starts[1:]), strict=True):
        low, high = np.searchsorted(heads[:, 0], [quarter, quarter + 1])
        other = heads[low:high]
        apart = feet[mine, None] - other[None, :, 2:]
        on_player[mine] = (
            (np.abs(apart[..., 0]) < 32)
            & (np.abs(apart[..., 1]) < 32)
            & (apart[..., 2] > 30)
            & (apart[..., 2] < 80)
            & (who[mine, None, 1] != other[None, :, 1])
        ).any(axis=1)
    return feet[~on_player], of[~on_player], int(on_player.sum())


def in_water(feet: NDArray[np.float64], boxes: list[Any]) -> NDArray[np.bool_]:
    """Which of `feet` lie in one of the map file's water boxes, more than a unit under its surface."""
    wet = np.zeros(len(feet), dtype=np.bool_)
    for box in boxes:
        wet |= ((feet > box["mins"]) & (feet < np.array(box["maxs"]) - [0.0, 0.0, 1.0])).all(axis=1)
    return wet


def shares(diff: NDArray[np.float64]) -> str:
    if not len(diff):
        return "| 0 | | | | | | | | | |"
    cells = [f"{len(diff):,}"]
    cells += [f"{np.mean(np.abs(diff) > limit):.2%}" for limit in (1, 2, 4, 18)]
    finite = diff[np.isfinite(diff)]
    cells.append(f"{np.median(finite):+.2f}" if len(finite) else "")
    cells += [f"{np.mean((diff > 1) & np.isfinite(diff)):.2%}", f"{np.mean((diff < -1) & np.isfinite(diff)):.2%}"]
    cells += [f"{np.mean(diff == np.inf):.2%}", f"{np.mean(diff == -np.inf):.2%}"]
    return "| " + " | ".join(cells) + " |"


HEADER = (
    "| surface | samples | off > 1 | > 2 | > 4 | > 18 | median | ours high | ours low | in our solid | no floor |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|"
)


def places(
    feet: NDArray[np.float64], diff: NDArray[np.float64], kind: NDArray[np.int8], rounds: NDArray[np.int64]
) -> list[str]:
    """The ten places with the largest difference that samples of different rounds agree on."""
    keys, group = np.unique(np.floor(feet / PLACE), axis=0, return_inverse=True)
    order = np.argsort(group.ravel(), kind="stable")
    found = []
    several = min(2, len(np.unique(rounds)))
    for rows in np.split(order, np.cumsum(np.bincount(group.ravel()))[:-1]):
        if len(rows) < 3 or len(np.unique(rounds[rows])) < several:
            continue
        finite = rows[np.isfinite(diff[rows])]
        if len(finite) < 3 or len(finite) < len(rows) / 2:
            continue
        middle = float(np.median(diff[finite]))
        if abs(middle) <= 1 or np.mean(diff[finite] * np.sign(middle) > abs(middle) / 2) < 0.75:
            continue
        found.append((abs(middle), len(rows), middle, rows))
    lines = []
    for _, count, middle, rows in sorted(found, key=lambda f: (-f[0], -f[1]))[:10]:
        x, y, z = np.median(feet[rows], axis=0)
        name = floorcheck.KINDS[np.bincount(kind[rows]).argmax()]
        rounds_here = len(np.unique(rounds[rows]))
        lines.append(f"- ({x:.0f}, {y:.0f}, {z:.0f}): {middle:+.1f}, {count} samples of {rounds_here} rounds, {name}")
    return lines


def causes(
    feet: NDArray[np.float64], diff: NDArray[np.float64], kind: NDArray[np.int8], rounds: NDArray[np.int64]
) -> list[str]:
    """The connected places off by more than `BAD` that hold more than `SHARE` of the map's samples."""
    bad = np.flatnonzero(np.abs(diff) > BAD)
    if not len(bad):
        return []
    keys, group = np.unique(np.floor(feet[bad] / PLACE).astype(np.int64), axis=0, return_inverse=True)
    index = {tuple(k): i for i, k in enumerate(keys.tolist())}
    root = list(range(len(keys)))

    def find(i: int) -> int:
        while root[i] != i:
            root[i] = i = root[root[i]]
        return i

    near = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    for (x, y, z), i in index.items():
        for dx, dy, dz in near:
            j = index.get((x + dx, y + dy, z + dz))
            if j is not None:
                root[find(i)] = find(j)
    cluster = np.array([find(i) for i in range(len(keys))])[group.ravel()]
    lines = []
    for label, count in sorted(collections.Counter(cluster.tolist()).items(), key=lambda c: -c[1]):
        if count <= SHARE * len(diff):
            break
        rows = bad[cluster == label]
        off = diff[rows]
        finite = off[np.isfinite(off)]
        how = f"in our solid {np.sum(off == np.inf)}, no floor {np.sum(off == -np.inf)}"
        if len(finite):
            how += f", else median {np.median(finite):+.1f}"
        low, high = feet[rows].min(axis=0), feet[rows].max(axis=0)
        middle = np.median(feet[rows], axis=0)
        names = ", ".join(f"{floorcheck.KINDS[k]} {n}" for k, n in collections.Counter(kind[rows].tolist()).items())
        lines.append(
            f"- {count / len(diff):.2%} ({count} samples of {len(np.unique(rounds[rows]))} rounds): around "
            f"({middle[0]:.0f}, {middle[1]:.0f}, {middle[2]:.0f}), x {low[0]:.0f}..{high[0]:.0f}, "
            f"y {low[1]:.0f}..{high[1]:.0f}, z {low[2]:.0f}..{high[2]:.0f}; {how}; {names}"
        )
    return lines


def changes(
    name: str, folder: Path, feet: NDArray[np.float64], diff: NDArray[np.float64], kind: NDArray[np.int8]
) -> str:
    with np.load(folder / f"{name}.npz", allow_pickle=False) as held:
        if not np.array_equal(held["feet"], feet):
            raise SystemExit(f"{name}: the kept result is of other samples")
        old, old_kind = held["diff"], held["kind"]
    with np.errstate(invalid="ignore"):
        changed = (old != diff) & ~(np.abs(old - diff) <= 0.05)
    size = np.minimum(np.abs(diff), 1000.0) - np.minimum(np.abs(old), 1000.0)
    ground = (kind == floorcheck.DISPLACEMENT) | (old_kind == floorcheck.DISPLACEMENT)
    return (
        f"changed against the kept result: {changed.sum()} samples; better {np.sum(changed & (size < -0.05))}, "
        f"worse {np.sum(changed & (size > 0.05))}; on no displacement before or after: {np.sum(changed & ~ground)}; "
        f"off by over 1: {np.sum(np.abs(old) > 1)} before, {np.sum(np.abs(diff) > 1)} now; "
        f"over 4: {np.sum(np.abs(old) > 4)} before, {np.sum(np.abs(diff) > 4)} now; "
        f"over 18: {np.sum(np.abs(old) > 18)} before, {np.sum(np.abs(diff) > 18)} now"
    )


def measure(name: str, files: list[Path], args: argparse.Namespace) -> None:
    feet_of, round_of, on_player, unread = [], [], 0, 0
    for number, path in enumerate(files):
        try:
            feet, _, dropped = round_samples(path)
        except ValueError as error:  # a file the reader refuses; its message names a field, never a value
            unread += 1
            print(f"skipped a recording: {type(error).__name__}", file=sys.stderr)
            continue
        feet_of.append(feet)
        round_of.append(np.full(len(feet), number))
        on_player += dropped
    feet = np.concatenate(feet_of) if feet_of else np.zeros((0, 3))
    rounds = np.concatenate(round_of) if round_of else np.zeros(0, np.int64)
    print(f"\n## {name}\n", flush=True)
    if not len(feet):
        print(f"no samples ({len(files)} recordings, {unread} not readable)")
        return
    sim = json.loads((args.maps / f"{name}.simmap.json").read_text())
    wet = in_water(feet, sim.get("water", []))
    feet, rounds = feet[~wet], rounds[~wet]
    total = len(feet)
    if total > MOST_SAMPLES:
        keep = np.sort(np.random.default_rng(0).choice(total, MOST_SAMPLES, replace=False))
        feet, rounds = feet[keep], rounds[keep]
    if args.corpus is None:
        from mapgen.sim.regions import read_mesh  # noqa: PLC0415 - heavy, and only needed here

        mesh = read_mesh(args.maps / f"{name}.simmesh.npz")
    else:
        from mapgen.geometry.collision import load_collision_mesh  # noqa: PLC0415 - needs the game's files
        from mapgen.sim.map import models_folder  # noqa: PLC0415

        bsp = args.corpus / name / f"{name}.bsp"
        mesh = load_collision_mesh(bsp, models_folder(bsp), player_clip=True)
    rest = floorcheck.Floors(mesh).rest(feet)
    diff = floorcheck.differences(feet, rest)
    print(
        f"{len(files)} recordings ({unread} not readable); {total:,} samples on the ground, {len(feet):,} measured; "
        f"left out: {int(wet.sum())} in water, {on_player} on another player. Mesh: "
        f"{'the map folder' if args.corpus is None else 'built from the BSP'}.\n"
    )
    print(HEADER)
    for index, kind_name in enumerate(floorcheck.KINDS):
        print(f"| {kind_name} " + shares(diff[rest.kind == index]))
    print("| all " + shares(diff))
    print("| (check: flat brush floor) " + shares(diff[rest.flat]))
    flat = diff[rest.flat]
    if len(flat):
        print(
            f"\nflat brush floor: median {np.median(flat):+.3f}, 1% to 99% {np.percentile(flat, 1):+.2f} to "
            f"{np.percentile(flat, 99):+.2f}, within 0.15 units: {np.mean(np.abs(flat) <= 0.15):.2%}"
        )
    print("\nWorst places (ours less the game's):")
    print("\n".join(places(feet, diff, rest.kind, rounds)) or "- none")
    print(f"\nPlaces off by over {BAD:g} with more than {SHARE:.1%} of the samples:")
    print("\n".join(causes(feet, diff, rest.kind, rounds)) or "- none")
    if args.compare is not None:
        print("\n" + changes(name, args.compare, feet, diff, rest.kind))
    if args.save is not None:
        args.save.mkdir(parents=True, exist_ok=True)
        np.savez(args.save / f"{name}.npz", feet=feet, diff=diff, kind=rest.kind, rounds=rounds)
    sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("maps", type=Path)
    parser.add_argument("recordings", type=Path, nargs="+")
    parser.add_argument("--map", action="append", help="only this map (may be given again)")
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    names = args.map or list(STOCK_MAPS)
    of_map: dict[str, list[Path]] = collections.defaultdict(list)
    for folder in args.recordings:
        for path in sorted(folder.rglob("*.trace.json.gz")):
            of_map[map_of(path) or ""].append(path)
    for name in names:
        measure(name, of_map.get(name, []), args)


if __name__ == "__main__":
    main()
