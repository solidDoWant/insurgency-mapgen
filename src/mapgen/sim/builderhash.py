"""The hash of the code that builds a simulator map, so a map kept or exported by other code is noticed.

A map file holds the area heights, the links, the light, the sight matrix and the stages; the files beside it hold
the collision mesh and the links a hull cannot pass. A change to any module of `BUILDER_MODULES` can change them. The
hash takes the code of each module without its comments and docstrings, so a corrected comment builds nothing again.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Final

import mapgen
from mapgen.atomic import write_bytes_atomic
from mapgen.hashing import code_only
from mapgen.sim import movement

# The modules whose code decides what is in a map file, its mesh or its hull links.
BUILDER_MODULES: Final = (
    "mapgen.analyze.climbs",
    "mapgen.analyze.doors",
    "mapgen.geometry._openings_fast",
    "mapgen.geometry._openings_gpu",
    "mapgen.geometry.collision",
    "mapgen.geometry.displacement",
    "mapgen.geometry.materials",
    "mapgen.geometry.phy",
    "mapgen.graphreach",
    "mapgen.model.bsp_entities",
    "mapgen.model.bsp_file",
    "mapgen.model.exposure",
    "mapgen.model.mapscript",
    "mapgen.model.nav",
    "mapgen.model.navgraph",
    "mapgen.model.objectives",
    "mapgen.model.spawnsafety",
    "mapgen.sim._boxwalk_gpu",
    "mapgen.sim._cuda_hull_links",
    "mapgen.sim._cuda_nvrtc",
    "mapgen.sim._cuda_openings",
    "mapgen.sim._cuda_openings_kernels",
    "mapgen.sim._cuda_raytrace",
    "mapgen.sim._cuda_raytrace_kernels",
    "mapgen.sim._gpu_lock",
    "mapgen.sim._hullfield_build",
    "mapgen.sim._hullfield_gpu",
    "mapgen.sim._hullfield_gpu_raster",
    "mapgen.sim.borderledges",
    "mapgen.sim.boxwalk",
    "mapgen.sim.breaks",
    "mapgen.sim.climbs",
    "mapgen.sim.doors",
    "mapgen.sim.fog",
    "mapgen.sim.gpu_raytrace",
    "mapgen.sim.ground",
    "mapgen.sim.hullfield",
    "mapgen.sim.hullroutes",
    "mapgen.sim.inferlinks",
    "mapgen.sim.lighting",
    "mapgen.sim.map",
    "mapgen.sim.mapparts",
    "mapgen.sim.movement",
    "mapgen.sim.reach",
    "mapgen.sim.water",
)


def module_text(module: str) -> bytes:
    """The source of a `mapgen` module."""
    return Path(mapgen.__file__).parent.joinpath(*module.split(".")[1:]).with_suffix(".py").read_bytes()


def _code_hash_cache_path() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "mapgen" / f"builderhash-py{sys.version_info.major}.{sys.version_info.minor}.json"


def _load_code_hash_cache(path: Path) -> dict[str, str]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): str(v) for k, v in raw.items()}
    except (OSError, ValueError):
        pass
    return {}


def _save_code_hash_cache(path: Path, cache: dict[str, str]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_bytes_atomic(path, json.dumps(cache, sort_keys=True).encode("utf-8"))
    except OSError:
        try:
            ver = f"{sys.version_info.major}.{sys.version_info.minor}"
            fallback = Path(tempfile.gettempdir()) / f"mapgen-builderhash-py{ver}.json"
            write_bytes_atomic(fallback, json.dumps(cache, sort_keys=True).encode("utf-8"))
        except OSError:
            pass


def builder_hash(text: Callable[[str], bytes] = module_text) -> str:
    """The sha256 of the code of every module of `BUILDER_MODULES` and of the speeds a link's time comes from (they
    are read from the theater values, not written in a module)."""
    cache_path = _code_hash_cache_path()
    cache = _load_code_hash_cache(cache_path)
    dirty = False
    digest = hashlib.sha256()
    for name in BUILDER_MODULES:
        source = text(name)
        raw_hex = hashlib.sha256(source).hexdigest()
        code_hex = cache.get(raw_hex)
        if code_hex is None:
            code_hex = hashlib.sha256(code_only(source)).hexdigest()
            cache[raw_hex] = code_hex
            dirty = True
        digest.update(f"{name}\n{code_hex}\n".encode())
    if dirty:
        if len(cache) > 512:
            # Keep cache file bounded by retaining the latest entries.
            cache = dict(list(cache.items())[-512:])
        _save_code_hash_cache(cache_path, cache)
    digest.update(repr((movement.RUN_SPEED, movement.CROUCH_RUN_SPEED, movement.WALK_SPEED)).encode())
    return digest.hexdigest()


@functools.cache
def running_builder() -> str:
    """`builder_hash` of the code of this process."""
    return builder_hash()


__all__ = ["BUILDER_MODULES", "builder_hash", "module_text", "running_builder"]
