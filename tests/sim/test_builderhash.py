"""The list of the modules whose code builds a map is whole."""

from __future__ import annotations

import ast

from mapgen.sim.builderhash import BUILDER_MODULES, module_text

# The modules the builder imports that decide nothing in a map file, its mesh or its hull links.
NOT_BUILDER = {
    "mapgen.analyze": "the analyzer registry",
    "mapgen.analyze.cache": "cache directory path",
    "mapgen.analyze.output": "the JSON writer: the file formats have versions",
    "mapgen.atomic": "writes files",
    "mapgen.corpus": "the name of the corpus folder",
    "mapgen.hashing": "hashes files",
    "mapgen.memory": "memory limits",
    "mapgen.sim": "the package",
    "mapgen.sim.builderhash": "the hash itself",
    "mapgen.sim.jaxcache": "compilation cache directory setup",
    "mapgen.sim.limits": "constants of the motor; `RUN_SPEED` is in the hash",
    "mapgen.sim.regions": "only the type of a region, which is cut from a finished map",
    "mapgen.sim.settings": "game settings",
    "mapgen.sim.setuptiming": "timings",
    "mapgen.sim.sightfield": "the field of a view; the stored links read the mover's field",
    "mapgen.sim.startup": "progress lines",
    "mapgen.sim.theater_values": "the speeds taken from it are in the hash",
    "mapgen.sim.walks": "walk tables of a finished map",
    "mapgen.sim.xlaflags": "XLA compiler flags for export",
    "mapgen.workerpool": "processes",
}


def test_every_module_a_builder_module_imports_is_in_the_hash_or_named_as_no_part_of_it() -> None:
    found = set()
    for module in BUILDER_MODULES:
        for node in ast.walk(ast.parse(module_text(module))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("mapgen"):
                found |= {name for a in node.names if resolves(name := f"{node.module}.{a.name}")} or {node.module}
            elif isinstance(node, ast.Import):
                found |= {a.name for a in node.names if a.name.startswith("mapgen.")}
    assert found - set(BUILDER_MODULES) - set(NOT_BUILDER) == set()


def test_no_private_module_is_named_as_no_part_of_the_hash() -> None:
    """A private module holds a part of the code of the module that imports it, so it is a builder module too."""
    assert [name for name in NOT_BUILDER if name.rpartition(".")[2].startswith("_")] == []


def resolves(module: str) -> bool:
    try:
        module_text(module)
    except OSError:
        return False
    return True
