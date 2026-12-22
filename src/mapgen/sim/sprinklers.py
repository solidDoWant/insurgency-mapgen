"""The sprinklers on the ceilings of a map (`prop_sprinkler`), which put out fires.

Static read of `CINSSprinkler` (`server_srv.so`). Any damage starts one that is off, and it runs for `RUN_SECONDS`.
Damage that is not from fire counts: the second such hit breaks it for good. While it runs it looks once a second, the
first time one second after its start, for a molotov or an incendiary that burns up to `REACH` units to each side of it
(a square) and between it and the floor below. It puts that fire out `OUT_SECONDS` later, and one of a grenade that can
be cooked after `COOKED_OUT_SECONDS`.

The map export holds no sprinklers, so they are in a file of their own beside it, `MAP` + `SUFFIX`: a point and the
height of the floor below it for each. `python -m mapgen.sim.sprinklers CORPUS OUT` writes one for each map with
sprinklers, from the map's .bsp and .nav. `learn` reads the files of a folder. A map whose file nobody read has none.
A new process has read none either: `shared` gives it those of this one.

Simplified: a blast or a fire reaches a sprinkler of its own storey by distance alone, also around a wall. Bullets do
not start one.
"""

from __future__ import annotations

import functools
import json
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import jax.numpy as jnp
import numpy as np

from mapgen.hashing import file_sha256
from mapgen.sim.constants import TICK

SUFFIX: Final = ".simsprinklers.json"
SCHEMA_VERSION: Final = 1
RUN_SECONDS: Final = 30.0
REACH: Final = 112.0
LOOK_SECONDS: Final = 1.0
OUT_SECONDS: Final = 2.0
COOKED_OUT_SECONDS: Final = 4.0
# How far over the floor's height a thing may lie below the floor point: areas slope.
_FLOOR_SLACK: Final = 32.0
# A map with fewer sprinklers has as many places as this, so that batches of most maps have the same shapes.
LEAST_PLACES: Final = 16
# The stock maps that have sprinklers, and how many.
KNOWN: Final = {"embassy_coop": 41, "ministry_coop": 42}

_LOG = logging.getLogger(__name__)
# Each map's sprinklers (S x 4: the point and the floor's height), by the map's name.
_LEARNED: dict[str, np.ndarray[Any, Any]] = {}


class SprinklerError(ValueError):
    """A sprinkler file that this version does not read."""


def parse(document: dict[str, Any]) -> np.ndarray[Any, Any]:
    """The sprinklers (S x 4) of one file."""
    if document.get("schema_version") != SCHEMA_VERSION:
        raise SprinklerError(f"sprinkler file: schema version {document.get('schema_version')!r}, not {SCHEMA_VERSION}")
    return np.asarray(document["sprinklers"], np.float32).reshape(-1, 4)


def learn(folder: Path, names: Sequence[str]) -> None:
    """Read the files of the maps `names` beside their exports in `folder`. Warns for a stock map that must have one."""
    for name in names:
        path = folder / f"{name}{SUFFIX}"
        if path.exists():
            _LEARNED[name] = parse(json.loads(path.read_text(encoding="utf-8")))
        elif name in KNOWN:
            _LOG.warning("%s has %d sprinklers, but %s is missing: no fire goes out there", name, KNOWN[name], path)


def _start(learned: Mapping[str, np.ndarray[Any, Any]], initializer: Callable[..., None], *args: Any) -> None:
    _LEARNED.update(learned)
    initializer(*args)


def shared(initializer: Callable[..., None]) -> Callable[..., None]:
    """`initializer` of a pool of processes that play rounds. Each then starts with the sprinklers that this process has
    read."""
    return functools.partial(_start, dict(_LEARNED), initializer)


def of_map(name: str, low: Any = None, high: Any = None) -> np.ndarray[Any, Any]:
    """The sprinklers of a map as a table (S x 4) padded with places that nothing reaches: all, or those that reach into
    the rectangle from `low` to `high` (x and y). `name` may be that of a region of the map, `MAP@ANCHOR`
    (`regions.Region.name`), as level 1 plays."""
    rows = _LEARNED.get(name.partition("@")[0], np.zeros((0, 4), np.float32))
    if low is not None and high is not None:
        rows = rows[((rows[:, :2] >= np.asarray(low) - REACH) & (rows[:, :2] <= np.asarray(high) + REACH)).all(axis=1)]
    size = LEAST_PLACES
    while size < len(rows):
        size *= 2
    table = np.full((size, 4), np.inf, np.float32)
    table[: len(rows)] = rows
    return table


def start_state(rounds: int, table: Any) -> dict[str, np.ndarray[Any, Any]]:
    """`sprinkler_from`: the tick each sprinkler started (-1: off). `sprinkler_hits`: its hits that were not fire."""
    shape = (rounds, len(table))
    return {"sprinkler_from": np.full(shape, -1, np.int32), "sprinkler_hits": np.zeros(shape, np.int32)}


def reached(table: Any, points: Any, radius: Any) -> Any:
    """P x S: whether what happens at `points` (P x 3) with `radius` (P) damages each sprinkler."""
    storey = (points[:, None, 2] > table[:, 3] - _FLOOR_SLACK) & (points[:, None, 2] < table[:, 2])
    # The places of no sprinkler are at infinity, where a distance has no value.
    at = jnp.where(jnp.isfinite(table[:, :3]), table[:, :3], 1e9)
    return storey & (jnp.linalg.norm(points[:, None] - at, axis=-1) < radius[:, None])


def hit(start: Any, hits: Any, burnt: Any, struck: Any, tick: Any) -> tuple[Any, Any]:
    """The state after this tick's damage: `burnt` and `struck` (S) say who took fire damage and other damage."""
    runs = (start >= 0) & (tick - start < round(RUN_SECONDS / TICK))
    broken = struck & (hits > 0)
    begins = (burnt | struck) & ~runs & (hits < 2)
    start = jnp.where(begins, tick, jnp.where(runs, start, -1))
    return jnp.where(broken, -1, start).astype(jnp.int32), (hits + (struck & (hits < 2))).astype(jnp.int32)


def looks_at(table: Any, start: Any, fires: Any, tick: Any) -> Any:
    """Whether a running sprinkler looks this tick and finds each fire at `fires` (... x 3)."""
    since, every = tick - start, round(LOOK_SECONDS / TICK)
    looks = (start >= 0) & (since > 0) & (since % every == 0)
    near = (jnp.abs(fires[..., None, :2] - jnp.where(jnp.isfinite(table[:, :2]), table[:, :2], 1e9)) <= REACH).all(-1)
    height = fires[..., None, 2]
    return (looks & near & (height > table[:, 3] - _FLOOR_SLACK) & (height < table[:, 2])).any(axis=-1)


def read(bsp: Path, nav: Path) -> list[list[float]]:
    """The sprinklers of a map: the point of each and the height of the highest nav area below it."""
    from mapgen.model.bsp_file import open_bsp  # noqa: PLC0415 - only the command reads game files
    from mapgen.model.nav import load_nav  # noqa: PLC0415

    areas = [
        (np.minimum(a.north_west, a.south_east), np.maximum(a.north_west, a.south_east)) for a in load_nav(nav).areas
    ]
    rows = []
    for entity in open_bsp(bsp).ents.entities:
        if entity["classname"].lower() != "prop_sprinkler":
            continue
        point = [float(x) for x in entity["origin"].split()]
        # An area whose edge is near counts too: areas stop short of walls.
        below = [
            float(low[2])
            for low, high in areas
            if all(low[k] - 32.0 <= point[k] <= high[k] + 32.0 for k in (0, 1)) and low[2] < point[2]
        ]
        # With no area below, the height of a storey.
        rows.append([*point, max(below, default=point[2] - 200.0)])
    return rows


def main(argv: Sequence[str]) -> int:
    corpus, out = Path(argv[0]), Path(argv[1])
    for bsp in sorted(corpus.glob("*/*.bsp")):
        rows = read(bsp, bsp.with_suffix(".nav"))
        if rows:
            document = {"schema_version": SCHEMA_VERSION, "map": bsp.stem, "bsp_sha256": file_sha256(bsp)}
            text = json.dumps({**document, "sprinklers": rows}) + "\n"
            (out / f"{bsp.stem}{SUFFIX}").write_text(text, encoding="utf-8")
        print(bsp.stem, len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


__all__ = [
    "KNOWN",
    "SUFFIX",
    "SprinklerError",
    "hit",
    "learn",
    "looks_at",
    "of_map",
    "parse",
    "reached",
    "shared",
    "start_state",
]
