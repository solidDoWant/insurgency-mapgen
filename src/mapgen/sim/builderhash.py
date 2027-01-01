"""The hash of the code that builds a simulator map, so a map kept or exported by other code is noticed.

A map file holds the area heights, the links, the light, the sight matrix and the stages; the files beside it hold
the collision mesh and the links a hull cannot pass. A change to any module of `BUILDER_MODULES` can change them. The
hash takes the code of each module without its comments and docstrings, so a corrected comment builds nothing again.
"""

from __future__ import annotations

import functools
import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Final

import mapgen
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


def builder_hash(text: Callable[[str], bytes] = module_text) -> str:
    """The sha256 of the code of every module of `BUILDER_MODULES` and of the speeds a link's time comes from (they
    are read from the theater values, not written in a module)."""
    digest = hashlib.sha256()
    for name in BUILDER_MODULES:
        digest.update(f"{name}\n{hashlib.sha256(code_only(text(name))).hexdigest()}\n".encode())
    digest.update(repr((movement.RUN_SPEED, movement.CROUCH_RUN_SPEED, movement.WALK_SPEED)).encode())
    return digest.hexdigest()


@functools.cache
def running_builder() -> str:
    """`builder_hash` of the code of this process."""
    return builder_hash()


__all__ = ["BUILDER_MODULES", "builder_hash", "module_text", "running_builder"]
