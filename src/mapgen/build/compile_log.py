"""Reading a compile's result from ``compile-map``'s log, exit code and outputs.

A compile fails on a ``**** leaked ****`` line (a leak), and otherwise on a
vbsp/vvis/vrad line starting with ``Error`` or naming a ``MAX_MAP_`` overflow,
a non-zero exit, or a missing BSP (a compile error).
"""

from __future__ import annotations

import re
from typing import Literal

from srctools import KeyValError, Keyvalues

CompileStatus = Literal["ok", "compile_error", "leak"]

_LEAK = re.compile(r"\*\*\*\* leaked \*\*\*\*")
_ERROR = re.compile(r"^\s*Error\b|MAX_MAP_\w+")
MAX_ERRORS = 50


def read_compile_log(text: str, exit_code: int, bsp_written: bool) -> tuple[CompileStatus, list[str]]:
    """The compile's status and its error lines, in log order (at most :data:`MAX_ERRORS`)."""
    lines = [line.rstrip() for line in text.splitlines()]
    leaks = [line for line in lines if _LEAK.search(line)]
    if leaks:
        return "leak", leaks[:MAX_ERRORS]
    errors = [line for line in lines if _ERROR.search(line)]
    if exit_code != 0:
        errors.append(f"compile-map exited with status {exit_code}")
    elif not bsp_written:
        errors.append("the compile wrote no BSP")
    if errors:
        return "compile_error", errors[:MAX_ERRORS]
    return "ok", []


_LEAKED_ENTITY = re.compile(r"^Entity (\S+) \(([-\d.]+) ([-\d.]+) ([-\d.]+)\) leaked!")
_BRUSH = re.compile(r"^Brush (\d+):")


def _origin(text: str) -> tuple[float, float, float] | None:
    try:
        x, y, z = (float(part) for part in text.split())
    except ValueError:
        return None
    return x, y, z


def _float_triple(*texts: str) -> tuple[float, float, float] | None:
    """The three numbers, or None when any text is not a number (the pattern also admits `1.2.3`)."""
    try:
        x, y, z = (float(t) for t in texts)
    except ValueError:
        return None
    return (x, y, z)


def spec_ids_of_faults(log_text: str, vmf_text: str) -> list[str]:
    """The spec IDs a log's leaked entities and failing brushes belong to, sorted.

    A leaked entity is found in the VMF by class name and origin and gives its ``mapgen_id`` key.
    A failing brush is found by its solid ID and gives the name of the visgroup it is in, or the
    ``mapgen_id`` of the entity that owns it. Faults with no match in the VMF add nothing.
    """
    try:
        root = Keyvalues.parse(vmf_text, allow_escapes=False)
    except KeyValError:
        return []
    groups = {
        kv["visgroupid", ""]: kv["name", ""] for vg in root.find_all("visgroups") for kv in vg.find_all("visgroup")
    }
    brushes: dict[str, str] = {}
    entities: list[tuple[str, tuple[float, float, float] | None, str]] = []
    for world in root.find_all("world"):
        for solid in world.find_all("solid"):
            group = groups.get(next((e["visgroupid", ""] for e in solid.find_all("editor")), ""), "")
            if group:
                brushes[solid["id", ""]] = group
    for entity in root.find_all("entity"):
        spec_id = entity["mapgen_id", ""]
        if not spec_id:
            continue
        entities.append((entity["classname", ""], _origin(entity["origin", ""]), spec_id))
        for solid in entity.find_all("solid"):
            brushes.setdefault(solid["id", ""], spec_id)
    found: set[str] = set()
    for line in log_text.splitlines():
        leak = _LEAKED_ENTITY.match(line.strip())
        at = _float_triple(leak[2], leak[3], leak[4]) if leak else None
        if leak and at is not None:
            found.update(
                spec_id
                for name, origin, spec_id in entities
                if name == leak[1]
                and origin is not None
                and all(abs(a - b) < 0.01 for a, b in zip(origin, at, strict=True))
            )
        brush = _BRUSH.match(line.strip())
        if brush and brush[1] in brushes:
            found.add(brushes[brush[1]])
    return sorted(found)
