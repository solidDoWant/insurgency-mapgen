"""Count what a jitted function launches, from its compiled HLO, on any device (the CPU too).

On the GPU each fusion is one kernel launch per run of the computation that holds it, so the counts are a
stand-in for launch cost that needs no GPU. The CPU and GPU compilers fuse differently: the `while` count
(sequential loops) carries over, the fusion count only roughly.

Launches alone are not enough: a change can halve the launches and make each one read more, and be slower.
So the count also adds up the bytes each fusion reads and writes, times the number of times it runs (a
fusion in a loop body runs once per trip). XLA's own `bytes accessed` counts a loop body once and counts a
whole array for a fusion that gathers a few cells of it, so it hides both effects; this count reads the
HLO text instead."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from mapgen.sim import rays

_FUSION = re.compile(r"=\s*\S+\s+fusion\(")
_HEADER = re.compile(r"^(?:ENTRY\s+)?%(\S+)\s+\((.*)\)\s+->\s+(.*)\s+\{$")
_SHAPE = re.compile(r"\b(pred|[suf]\d+|bf16)\[([\d,]*)\]")
_DEFINE = re.compile(r"^\s*(?:ROOT\s+)?%(\S+)\s+=\s+(.*?)\s+([a-z][a-z0-9-]*)\((.*)$")
_CALLS = re.compile(r"\b(?:calls|to_apply)=%([\w.\-]+)")
_BODY = re.compile(r"\bbody=%([\w.\-]+)")
_CONDITION = re.compile(r"\bcondition=%([\w.\-]+)")
_TRIPS = re.compile(r'"known_trip_count":\{"n":"(\d+)"\}')
_SLICING = ("gather", "dynamic-slice")


def _bytes(shapes: str) -> int:
    """The bytes of every array in an HLO shape string (a tuple adds up its parts)."""
    total = 0
    for dtype, dims in _SHAPE.findall(shapes):
        width = 1 if dtype == "pred" else int(dtype.lstrip("subf")) // 8
        total += width * math.prod(int(d) for d in dims.split(",") if d)
    return total


def _computations(text: str) -> dict[str, tuple[str, list[str]]]:
    """Each computation's result shape and body lines, by name; the entry computation is also `ENTRY`."""
    found: dict[str, tuple[str, list[str]]] = {}
    name = ""
    for line in text.splitlines():
        header = _HEADER.match(line)
        if header:
            name = header.group(1)
            found[name] = (header.group(3), [])
            if line.startswith("ENTRY"):
                found["ENTRY"] = found[name]
        elif line.startswith("}"):
            name = ""
        elif name:
            found[name][1].append(line)
    return found


def _fusion_bytes(result: str, body: list[str]) -> int:
    """What one launch of a fused computation moves: its result, plus each parameter, except that a
    parameter read only by gathers or dynamic slices counts as the slices read, not the whole array."""
    defined = [m for m in (_DEFINE.match(line) for line in body) if m]
    total = _bytes(result)
    for param in (m for m in defined if m.group(3) == "parameter"):
        use = re.compile(rf"%{re.escape(param.group(1))}\b")
        users = [m for m in defined if use.search(m.group(4))]
        if users and all(m.group(3) in _SLICING and use.match(m.group(4)) for m in users):
            total += sum(_bytes(m.group(2)) for m in users)
        else:
            total += _bytes(param.group(2))
    return total


def _walk(computations: dict[str, tuple[str, list[str]]], name: str, runs: int, out: dict[str, int]) -> None:
    for line in computations[name][1]:
        define = _DEFINE.match(line)
        if not define:
            continue
        op = define.group(3)
        if op == "fusion" and (called := _CALLS.search(line)):
            out["launches"] += runs
            out["bytes"] += runs * _fusion_bytes(*computations[called.group(1)])
        elif op == "while" and (body := _BODY.search(line)) and (condition := _CONDITION.search(line)):
            trips = _TRIPS.search(line)
            if trips is None:
                out["unknown_trips"] += 1
            count = runs * (int(trips.group(1)) if trips else 1)
            _walk(computations, body.group(1), count, out)
            _walk(computations, condition.group(1), count + runs, out)
        elif op == "call" and (called := _CALLS.search(line)):
            _walk(computations, called.group(1), runs, out)


def count_launches(fn: Callable[..., Any], *args: Any) -> dict[str, int]:
    """The compiled HLO of `fn(*args)`: `fusions` and `whiles` as written, `instructions` (all lines that
    define a value), `launches` (fusion runs, a loop body's counted once per trip), `bytes` (what those
    launches read and write) and `unknown_trips` (loops whose trip count XLA does not know, counted once)."""
    text = jax.jit(fn).lower(*args).compile().as_text() or ""
    counts = {
        "fusions": len(_FUSION.findall(text)),
        "whiles": len(re.findall(r"\swhile\(", text)),
        "instructions": sum(" = " in line for line in text.splitlines()),
        "launches": 0,
        "bytes": 0,
        "unknown_trips": 0,
    }
    _walk(_computations(text), "ENTRY", 1, counts)
    return counts


def ray_cast_launches(rays_count: int = 32, *, crouch: bool = True, size: int = 64) -> dict[str, int]:
    """The counts of one level-0 ray cast over an empty `size` by `size` field (the default 24 samples). The
    field is larger than a ray's reach, so a fusion that reads the whole field shows in `bytes`."""
    shape = (size, size, 1)
    grid = (jnp.zeros(shape, jnp.float32), jnp.full(shape, 1e3, jnp.float32), jnp.zeros(3, jnp.float32))
    heights = rays.stance_heights(crouch)
    return count_launches(
        lambda g, p, y: rays.cast(g, p, y, rays_count, heights=heights), grid, jnp.zeros(3, jnp.float32), jnp.float32(0)
    )


if __name__ == "__main__":
    print(json.dumps(ray_cast_launches(), sort_keys=True))
