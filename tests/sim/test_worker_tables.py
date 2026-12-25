"""A process that a pool starts has what this one has read of the maps.

A spawned process imports the modules anew, so a table that this process filled is empty there, and whoever reads it
finds nothing and says nothing."""

from __future__ import annotations

import ast
import pickle
import re
from pathlib import Path
from typing import Final

import numpy as np

import mapgen
from mapgen.sim import breakage, foliage
from mapgen.sim.breakage import Fact
from mapgen.sim.level0tables import map_world
from tests.sim import parity_world as world
from tests.sim.test_foliage import _plant

ROOT = Path(mapgen.__file__).parent

# What a table is to a process of a pool.
SHARED: Final = "handed over: `sprinklers.shared` wraps the start of the pool"
IN_MAP: Final = "read only to build the `SimMap`, which holds the result and is sent"
REBUILT: Final = "a cache: whoever misses an entry makes it again from what was sent, or reads the file"
WORKER: Final = "filled by the start of the process itself"
NO_MAP: Final = "holds nothing of a map"

TABLES: Final[dict[str, str]] = {
    "analyze/cache.py _imports_seen": NO_MAP,
    "geometry/collision.py _SKY_CACHE": REBUILT,
    "sim/aimexam.py _RESETS": NO_MAP,
    "sim/breakage.py _FACTS": IN_MAP,
    "sim/climbs.py _STOCK_BOT_POLICIES": NO_MAP,
    "sim/countedareas.py _COUNTED": REBUILT,
    "sim/examcache.py _memo": REBUILT,
    "sim/foliage.py _KNOWN": IN_MAP,
    "sim/grenadeenv.py _MEMO": REBUILT,
    "sim/jaxbatch.py _joined_tables": REBUILT,
    "sim/jaxbatch.py _loops": REBUILT,
    "sim/jaxbatch.py _map_tables": REBUILT,
    "sim/jaxbatch.py _map_tables_owner": REBUILT,
    "sim/jaxbatch.py _stacked_inputs": REBUILT,
    "sim/jaxbatch.py _steps": REBUILT,
    "sim/jaxbullets.py _SHARED": REBUILT,
    "sim/jaxcache.py _compiled": NO_MAP,
    "sim/jaxplay.py _ray_maps": REBUILT,
    "sim/jaxstock.py _tables_kept": REBUILT,
    "sim/kit_device.py _shared": REBUILT,
    "sim/ledger.py WRITTEN_NOT_PLAYED": NO_MAP,
    "sim/level0env.py _RESETS": NO_MAP,
    "sim/level0tables.py _COVERED_SIGHT": REBUILT,
    "sim/level0tables.py _FIELDS": REBUILT,
    "sim/level0tables.py _PASSABLE": REBUILT,
    "sim/level0tables.py _TABLES": REBUILT,
    "sim/level0tables.py _TRIANGLES": REBUILT,
    "sim/level1areas.py _MAPS": REBUILT,
    "sim/level1exam.py _WORKER": WORKER,
    "sim/level1team.py _worker": WORKER,
    "sim/level2commanders.py _ROW_SHAPES": REBUILT,
    "sim/level2env.py _MAP_TABLES": REBUILT,
    "sim/level2exam.py _WORKER": WORKER,
    "sim/level2stage.py _WORKER": WORKER,
    "sim/mapshare.py _BY_MAP": REBUILT,
    # Without its group a map plays on arrays of its own, with the same result.
    "sim/mapshare.py _groups": REBUILT,
    "sim/mapshare.py _kept": REBUILT,
    "sim/parallel.py _installed": WORKER,
    "sim/positionalexam.py _RESETS": NO_MAP,
    "sim/regions.py _MEMO": REBUILT,
    "sim/regions.py _SOURCES": REBUILT,
    "sim/rehearsal.py _JOINED": REBUILT,
    "sim/setuptiming.py _PARTS": NO_MAP,
    "sim/setuptiming.py _SINKS": NO_MAP,
    "sim/setuptiming.py listeners": NO_MAP,
    "sim/sightfield.py _PLATES": REBUILT,
    "sim/skillexam.py _RESETS": NO_MAP,
    "sim/spawnplaces.py _UNDER": REBUILT,
    "sim/sprinklers.py _LEARNED": SHARED,
    "sim/weapon_stats.py _CHECKED": REBUILT,
    "spec/sightline.py _CACHE": NO_MAP,
}

# How many pools of each file start spawned processes that play rounds with maps of this process.
SHARING: Final = {"sim/level1exam.py": 2, "sim/level1team.py": 1, "sim/level2exam.py": 1}
# The others: a rollout worker of level 2 reads the maps itself, and the rest play no rounds.
OTHERS: Final = {"sim/hullroutes.py", "sim/level2stage.py", "sim/regions.py", "sim/render.py", "sim/tracereport.py"}

_CONTAINERS: Final = frozenset({
    "Counter", "OrderedDict", "WeakKeyDictionary", "WeakValueDictionary", "defaultdict", "deque", "dict", "list", "set",
})  # fmt: skip


def _starts_empty(value: ast.expr, filled: bool) -> bool:
    if isinstance(value, ast.Dict):
        return not value.keys
    if isinstance(value, ast.List):
        return not value.elts
    if isinstance(value, ast.Call):
        return ast.unparse(value.func).split(".")[-1] in _CONTAINERS and not (value.args or value.keywords)
    return filled and isinstance(value, ast.Constant) and value.value is None


def _tables() -> set[str]:
    """`FILE NAME` of every name of a module that starts as an empty container, or as None and is set by a function."""
    found = set()
    for path in ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        filled = {name for node in ast.walk(tree) if isinstance(node, ast.Global) for name in node.names}
        for node in tree.body:
            targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
            value = getattr(node, "value", None)
            for target in targets:
                if isinstance(target, ast.Name) and value is not None and _starts_empty(value, target.id in filled):
                    found.add(f"{path.relative_to(ROOT).as_posix()} {target.id}")
    return found


def test_every_table_that_a_process_fills_says_how_a_new_process_gets_it() -> None:
    found = _tables()
    new, gone = sorted(found - TABLES.keys()), sorted(TABLES.keys() - found)
    assert not new, (
        f"a spawned process finds {new} empty. If it holds something of a map that this process has read, hand it over "
        "as `sprinklers.shared` does, or put it into the `SimMap`. Then add it to TABLES with its word."
    )
    assert not gone, f"take these out of TABLES: {gone}"


def test_every_pool_that_plays_rounds_hands_over_the_shared_tables() -> None:
    pools = {}
    for path in ROOT.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if count := text.count('get_context("spawn")'):
            pools[path.relative_to(ROOT).as_posix()] = count, text
    assert pools.keys() == SHARING.keys() | OTHERS, "a pool that plays rounds goes into SHARING, any other into OTHERS"
    for file, expected in SHARING.items():
        count, text = pools[file]
        assert (count, re.findall(r"initializer=([\w.]+)\(", text)) == (expected, ["sprinklers.shared"] * expected)


def test_a_map_that_is_sent_to_a_process_keeps_its_breakables_and_plants() -> None:
    source = world.window_yard(world.WINDOW)
    assert source.mesh is not None
    mesh = breakage.with_facts(source.sim, source.mesh, {world.WINDOW.entity: Fact(5.0, True)})
    balls = _plant()
    balls[:, :3] += np.asarray(source.sim.areas[0].center) - balls[:, :3].mean(axis=0)
    foliage.attach(mesh, foliage.foliage_of(balls))
    played = map_world(source.sim, mesh)
    sent = pickle.loads(pickle.dumps(played))
    fields = [m.hull_field for m in (played, sent)]
    for held in ([breakage.breakables_in(field) for field in fields], [foliage.veils_of(field) for field in fields]):
        before, after = held
        assert before is not None
        assert after is not None
        for name, column in before._asdict().items():
            np.testing.assert_array_equal(getattr(after, name), column, err_msg=name)
    veils = foliage.veils_of(fields[0])
    assert veils is not None
    assert (np.asarray(veils.balls)[:, 4] > 0).any(), "no plant near the yard: the comparison shows nothing"
