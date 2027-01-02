"""Pickle-free ``.npz`` + JSON disk cache and single-item prefetcher for :class:`MapSpec`.

Serializes resolved :class:`~mapgen.sim.core.map_bridge.MapSpec` instances into an
uncompressed NumPy ``.npz`` archive paired with a JSON metadata descriptor so repeated
map loads skip ``.simmap.json`` / ``.simvis.npy`` / ``.simray.npy`` parsing and SDF /
shortest-path baking.

RAM safety: by default, :class:`MapSpecPrefetcher` holds at most one full :class:`MapSpec`
in memory at any time and releases the previous map via :func:`release_map_spec` before
loading the next. Callers may explicitly opt into single-item background prefetch
(``prefetch=True``) to overlap disk reload of the next map with GPU training on the
current map while capping in-flight background loads to one item.

This module performs no JAX array allocation at import time, uses no pickle, and contains
zero imports of legacy simulator modules.
"""

from __future__ import annotations

import dataclasses
import functools
import gc
import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Final, cast

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.atomic import write_text_atomic
from mapgen.sim.builderhash import running_builder
from mapgen.sim.core.ballistics import BallisticsTables, LauncherTables
from mapgen.sim.core.bvh import SightBVH
from mapgen.sim.core.explosives import ExplosivesTables
from mapgen.sim.core.map_bridge import (
    USE_DEFAULT_WEAPON_STATS,
    MapSpec,
    _map_spec_from_world_with_hints,
    _MapSpecCacheHints,
    _PackedBoolHint,
    _Sparse2DHint,
    map_spec_from_simmap,
    resolve_weapon_stats_doc,
)
from mapgen.sim.core.map_bridge_weapons import DEFAULT_WEAPON_SWITCH_PATH
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.state import (
    DEFAULT_AGENTS,
    DEFAULT_RAYS,
    BucketCaps,
    SimConfig,
    SimStaticTables,
)
from mapgen.sim.foliage import SUFFIX as FOLIAGE_SUFFIX
from mapgen.sim.foliage import FoliageError
from mapgen.sim.map import (
    SCHEMA_VERSION as SIMMAP_SCHEMA_VERSION,
)
from mapgen.sim.map import (
    SimMap,
    read_sim_map,
    source_stamp_path,
)
from mapgen.workerpool import trim_heap

MAPSPEC_CACHE_SCHEMA_VERSION: Final[int] = 18
MAPSPEC_CACHE_ENV_VAR: Final[str] = "MAPGEN_CORE_MAPSPEC_CACHE"
MAPSPEC_NPZ_SUFFIX: Final[str] = ".mapspec.npz"
MAPSPEC_META_SUFFIX: Final[str] = ".mapspec.json"

_SPARSE_MIN_ELEMENTS: Final[int] = 262_144
_SPARSE_MAX_FILL_FRACTION: Final[float] = 0.25
_PACKED_BOOL_MIN_ELEMENTS: Final[int] = 262_144
_INT32_MAX: Final[int] = int(np.iinfo(np.int32).max)

_SPARSE_SENTINELS: Final[dict[np.dtype[Any], tuple[Any, int | str]]] = {
    np.dtype(np.int32): (np.int32(-1), -1),
    np.dtype(np.float32): (np.float32(np.inf), "inf"),
}

_MAP_FILE_SUFFIX: Final[str] = ".simmap.json"
_SIDECAR_SUFFIXES: Final[tuple[str, ...]] = (
    ".simvis.npy",
    ".simray.npy",
    ".simhull.json",
    ".borderledges.json",
    ".simmesh.npz",
    ".simfoliage.json",
)
_SAFE_STEM_RE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9._-]+")

# Table-builder modules whose source bytes determine the cached MapSpec payload.
# Kept sorted by dotted module name so digest computation is order-independent.
MAPSPEC_BUILDER_MODULES: Final[tuple[str, ...]] = (
    "mapgen.sim.core.ballistics",
    "mapgen.sim.core.bvh",
    "mapgen.sim.core.explosives",
    "mapgen.sim.core.map_bridge",
    "mapgen.sim.core.map_bridge_hull",
    "mapgen.sim.core.map_bridge_nav",
    "mapgen.sim.core.map_bridge_weapons",
    "mapgen.sim.core.map_cache",
    "mapgen.sim.core.objectives",
    "mapgen.sim.core.rays_pallas",
    "mapgen.sim.core.sight",
    "mapgen.sim.core.state",
    "mapgen.sim.foliage",
    "mapgen.sim.guns",
    "mapgen.sim.regions",
    "mapgen.sim.sightfield",
    "mapgen.sim.weapon_slots",
    "mapgen.sim.weapon_switch",
)

_NAMEDTUPLE_REGISTRY: Final[dict[str, type[Any]]] = {
    "SimStaticTables": SimStaticTables,
    "BallisticsTables": BallisticsTables,
    "LauncherTables": LauncherTables,
    "ExplosivesTables": ExplosivesTables,
    "SightBVH": SightBVH,
}

_SCALAR_PARSERS: Final[dict[str, Callable[[Any], Any]]] = {
    "bool": bool,
    "int": int,
    "float": float,
    "str": str,
}


def release_map_spec(
    prev_spec: MapSpec | None,
    next_caps: BucketCaps | None = None,
    *,
    force_clear_caches: bool = False,
    run_gc: bool = True,
) -> bool:
    """Release ``prev_spec`` host RAM (optionally via ``gc.collect()``) and clear XLA caches on ``BucketCaps`` change.

    Avoids redundant ``jax.clear_caches()`` calls when consecutive maps share the same
    :class:`BucketCaps` so compiled PPO kernels stay warm across map rotations. Returns
    ``True`` if ``jax.clear_caches()`` was invoked, ``False`` otherwise.
    """
    prev_caps = None if prev_spec is None else prev_spec.config.caps
    should_clear = bool(
        force_clear_caches or (prev_caps is not None and next_caps is not None and prev_caps != next_caps)
    )
    del prev_spec
    if run_gc:
        trim_heap()
    if should_clear:
        jax.clear_caches()
    return should_clear


def resolve_map_cache_dir(map_cache_dir: Path | None = None) -> Path | None:
    """Resolve explicit ``map_cache_dir`` or fall back to ``MAPGEN_CORE_MAPSPEC_CACHE``."""
    if map_cache_dir is not None:
        return Path(map_cache_dir)
    raw = os.environ.get(MAPSPEC_CACHE_ENV_VAR, "").strip()
    return Path(raw) if raw else None


def _sanitize_stem(name: str) -> str:
    """Sanitize a map stem for safe filename construction inside a cache directory."""
    cleaned = _SAFE_STEM_RE.sub("_", name).strip("._")
    return cleaned or "map"


def _confined_cache_paths(cache_dir: Path, stem: str) -> tuple[Path, Path]:
    """Return ``(npz_path, meta_path)`` confined strictly inside ``cache_dir``."""
    root = cache_dir.resolve()
    safe_stem = _sanitize_stem(stem)
    npz_path = (root / f"{safe_stem}{MAPSPEC_NPZ_SUFFIX}").resolve()
    meta_path = (root / f"{safe_stem}{MAPSPEC_META_SUFFIX}").resolve()
    if npz_path.parent != root or meta_path.parent != root:
        raise ValueError(f"Cache stem escapes cache directory: {stem!r}")
    return npz_path, meta_path


def _cache_paths_for_prefix(cache_prefix: Path) -> tuple[Path, Path]:
    """Resolve ``(npz_path, meta_path)`` from a prefix path or existing ``.mapspec.*`` path."""
    name = cache_prefix.name
    if name.endswith(MAPSPEC_NPZ_SUFFIX):
        base = name.removesuffix(MAPSPEC_NPZ_SUFFIX)
        parent = cache_prefix.parent
    elif name.endswith(MAPSPEC_META_SUFFIX):
        base = name.removesuffix(MAPSPEC_META_SUFFIX)
        parent = cache_prefix.parent
    else:
        base = name
        parent = cache_prefix.parent
    return parent / f"{base}{MAPSPEC_NPZ_SUFFIX}", parent / f"{base}{MAPSPEC_META_SUFFIX}"


@functools.lru_cache(maxsize=4)
def _default_weapon_stats_digest(use_default: bool) -> str:
    """Cached SHA-256 digest for the default committed weapon stats mapping."""
    if not use_default:
        return "none"
    resolved = resolve_weapon_stats_doc(USE_DEFAULT_WEAPON_STATS)
    if resolved is None:
        return "none"
    payload = json.dumps(resolved, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _weapon_stats_digest(weapon_stats_doc: Mapping[str, Any] | object | None) -> str:
    """Compute a deterministic SHA-256 digest of the resolved weapon stats mapping."""
    if weapon_stats_doc is USE_DEFAULT_WEAPON_STATS:
        return _default_weapon_stats_digest(True)
    if weapon_stats_doc is None:
        return _default_weapon_stats_digest(False)
    resolved = resolve_weapon_stats_doc(weapon_stats_doc)
    if resolved is None:
        return "none"
    payload = json.dumps(resolved, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@functools.lru_cache(maxsize=8)
def _weapon_switch_digest_cached(target: Path, mtime_ns: int, size: int) -> str:
    """Cached SHA-256 digest of a ``weapon_switch.json`` file keyed by path and stat signature."""
    del mtime_ns, size
    return hashlib.sha256(target.read_bytes()).hexdigest()


def _weapon_switch_digest(path: Path | None = None) -> str:
    """Compute a deterministic SHA-256 digest of the committed ``weapon_switch.json`` table."""
    target = DEFAULT_WEAPON_SWITCH_PATH if path is None else path
    if not target.is_file():
        return "none"
    st = target.stat()
    return _weapon_switch_digest_cached(target, int(st.st_mtime_ns), int(st.st_size))


def _module_source_path(package_root: Path, module_name: str) -> Path:
    """Resolve a ``mapgen.*`` dotted module name to its ``.py`` path under ``package_root``."""
    parts = module_name.split(".")
    if len(parts) < 2 or parts[0] != "mapgen":
        raise ValueError(f"Expected a mapgen.* module name, got {module_name!r}")
    return package_root.joinpath(*parts[1:]).with_suffix(".py")


def compute_mapspec_builder_code_digest(
    *,
    package_root: Path | None = None,
    modules: Sequence[str] | None = None,
) -> str:
    """Compute a deterministic SHA-256 digest over the raw bytes of MapSpec table-builder modules.

    Hashes each sorted dotted module name with the byte length and raw bytes of its ``.py``
    file, never any absolute directory path, so identical checkouts at different filesystem
    locations produce the same digest.
    """
    root = Path(__file__).resolve().parents[2] if package_root is None else Path(package_root)
    resolved_modules = MAPSPEC_BUILDER_MODULES if modules is None else modules
    hasher = hashlib.sha256()
    for module_name in sorted(resolved_modules):
        src_path = _module_source_path(root, module_name)
        raw = src_path.read_bytes()
        hasher.update(module_name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(str(len(raw)).encode("ascii"))
        hasher.update(b"\0")
        hasher.update(raw)
        hasher.update(b"\0")
    return hasher.hexdigest()


@functools.lru_cache(maxsize=1)
def _mapspec_builder_code_digest() -> str:
    """Cached in-process SHA-256 digest of the MapSpec table-builder ``.py`` modules."""
    return compute_mapspec_builder_code_digest()


def _source_map_stem(map_path: Path) -> str:
    """Return the logical map stem for a ``*.simmap.json`` path."""
    name = map_path.name
    if name.endswith(_MAP_FILE_SUFFIX):
        return name.removesuffix(_MAP_FILE_SUFFIX)
    return map_path.stem


def _read_source_stamp(map_path: Path) -> dict[str, Any] | None:
    """Read the sibling ``.simmap.simsrc.json`` builder stamp when present."""
    stamp_path = source_stamp_path(map_path)
    if not stamp_path.is_file():
        return None
    try:
        raw = stamp_path.read_bytes()
    except OSError:
        return None
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {"raw_sha256": hashlib.sha256(raw).hexdigest()}
    if isinstance(doc, dict):
        return doc
    return {"raw_sha256": hashlib.sha256(raw).hexdigest()}


def _collect_source_fingerprint(map_path: Path) -> dict[str, Any]:
    """Collect path, mtime_ns, size, source stamp, and sibling sidecars for ``map_path``."""
    resolved = map_path.resolve()
    st = resolved.stat()
    stem = _source_map_stem(resolved)
    sidecars: list[dict[str, Any]] = []
    for suffix in _SIDECAR_SUFFIXES:
        sidecar_path = resolved.parent / f"{stem}{suffix}"
        if sidecar_path.is_file():
            sc_stat = sidecar_path.stat()
            sidecars.append(
                {
                    "suffix": suffix,
                    "mtime_ns": int(sc_stat.st_mtime_ns),
                    "size": int(sc_stat.st_size),
                }
            )
    return {
        "source_path": str(resolved),
        "source_mtime_ns": int(st.st_mtime_ns),
        "source_size": int(st.st_size),
        "source_stamp": _read_source_stamp(resolved),
        "sidecars": sidecars,
    }


def map_spec_cache_key(
    map_path: Path,
    *,
    num_agents: int = DEFAULT_AGENTS,
    num_rays: int = DEFAULT_RAYS,
    enable_rays: bool = True,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
) -> str:
    """Compute a deterministic SHA-256 cache key for a source ``*.simmap.json`` and build caps."""
    key_doc = {
        "schema_version": MAPSPEC_CACHE_SCHEMA_VERSION,
        "simmap_schema_version": int(SIMMAP_SCHEMA_VERSION),
        "builder_hash": running_builder(),
        "mapspec_builder_code_digest": _mapspec_builder_code_digest(),
        "source": _collect_source_fingerprint(map_path),
        "num_agents": int(num_agents),
        "num_rays": int(num_rays),
        "enable_rays": bool(enable_rays),
        "weapon_stats_digest": _weapon_stats_digest(weapon_stats_doc),
        "weapon_switch_digest": _weapon_switch_digest(),
    }
    raw = json.dumps(key_doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _store_array_leaf(
    node: jax.Array | np.ndarray[Any, Any],
    prefix: str,
    arrays: dict[str, np.ndarray[Any, Any]],
    counter: list[int],
    *,
    hint: _Sparse2DHint | _PackedBoolHint | None = None,
) -> dict[str, Any]:
    """Store one array leaf in ``arrays`` and return its JSON descriptor.

    Large sparse 2D ``int32`` / ``float32`` matrices (e.g. ``walk_next`` / ``walk_dist``)
    whose non-sentinel density is below ``_SPARSE_MAX_FILL_FRACTION`` are stored as
    ``(rows, cols, vals)`` COO triplets under ``$sparse_2d``. Large ``bool`` arrays
    (e.g. ``sight_table``) are bit-packed via ``np.packbits`` under ``$packed_bool``.
    When a precomputed ``hint`` matches the leaf's shape and dtype, it is stored directly
    without touching the dense array or performing a full host scan.
    """
    idx = counter[0]
    counter[0] += 1
    leaf_key = f"{prefix}_{idx}"

    node_shape = tuple(int(d) for d in node.shape)
    node_size = int(node.size)
    node_dtype = np.dtype(node.dtype)

    if (
        isinstance(hint, _PackedBoolHint)
        and node_dtype == np.bool_
        and node_size >= _PACKED_BOOL_MIN_ELEMENTS
        and node_shape == hint.shape
    ):
        arrays[leaf_key] = hint.packed
        return {"$packed_bool": leaf_key, "shape": [int(d) for d in node_shape]}

    if (
        isinstance(hint, _Sparse2DHint)
        and len(node_shape) == 2
        and node_size >= _SPARSE_MIN_ELEMENTS
        and node_dtype == hint.dtype
        and node_shape == hint.shape
    ):
        rows_key = f"{leaf_key}_r"
        cols_key = f"{leaf_key}_c"
        vals_key = f"{leaf_key}_v"
        arrays[rows_key] = hint.rows
        arrays[cols_key] = hint.cols
        arrays[vals_key] = hint.vals
        return {
            "$sparse_2d": leaf_key,
            "shape": [int(node_shape[0]), int(node_shape[1])],
            "dtype": str(node_dtype),
            "fill": hint.fill_json,
            "rows": rows_key,
            "cols": cols_key,
            "vals": vals_key,
        }

    host_arr = np.asarray(jax.device_get(node)) if isinstance(node, jax.Array) else np.asarray(node)

    if host_arr.dtype == np.bool_ and host_arr.size >= _PACKED_BOOL_MIN_ELEMENTS:
        packed = np.packbits(np.ascontiguousarray(host_arr).ravel())
        arrays[leaf_key] = packed
        return {"$packed_bool": leaf_key, "shape": [int(d) for d in host_arr.shape]}

    if (
        host_arr.ndim == 2
        and host_arr.size >= _SPARSE_MIN_ELEMENTS
        and host_arr.dtype in _SPARSE_SENTINELS
        and max(host_arr.shape) <= _INT32_MAX
    ):
        sentinel_val, fill_json = _SPARSE_SENTINELS[host_arr.dtype]
        mask = host_arr != sentinel_val
        nnz = int(np.count_nonzero(mask))
        if nnz < int(host_arr.size * _SPARSE_MAX_FILL_FRACTION):
            rows, cols = np.nonzero(mask)
            rows_key = f"{leaf_key}_r"
            cols_key = f"{leaf_key}_c"
            vals_key = f"{leaf_key}_v"
            arrays[rows_key] = rows.astype(np.int32)
            arrays[cols_key] = cols.astype(np.int32)
            arrays[vals_key] = np.ascontiguousarray(host_arr[rows, cols])
            return {
                "$sparse_2d": leaf_key,
                "shape": [int(host_arr.shape[0]), int(host_arr.shape[1])],
                "dtype": str(host_arr.dtype),
                "fill": fill_json,
                "rows": rows_key,
                "cols": cols_key,
                "vals": vals_key,
            }

    arrays[leaf_key] = host_arr
    return {"$leaf": leaf_key, "dtype": str(host_arr.dtype), "shape": list(host_arr.shape)}


def _serialize_tree(
    node: Any,
    prefix: str,
    arrays: dict[str, np.ndarray[Any, Any]],
    counter: list[int],
    *,
    cache_hints: _MapSpecCacheHints | None = None,
    leaf_hint: _Sparse2DHint | _PackedBoolHint | None = None,
) -> Any:
    """Recursively encode a static-table PyTree into a JSON spec and flat array dict."""
    if node is None:
        return {"$none": True}
    if isinstance(node, (jax.Array, np.ndarray)):
        return _store_array_leaf(node, prefix, arrays, counter, hint=leaf_hint)
    if isinstance(node, (bool, int, float, str)):
        return {"$scalar": node, "type": type(node).__name__}
    if isinstance(node, dict):
        return {"$dict": {str(k): _serialize_tree(v, prefix, arrays, counter) for k, v in node.items()}}
    if isinstance(node, tuple) and hasattr(node, "_fields"):
        cls_name = type(node).__name__
        if cls_name not in _NAMEDTUPLE_REGISTRY:
            raise TypeError(f"Unsupported NamedTuple type in MapSpec cache: {cls_name}")
        fields: tuple[str, ...] = node._fields
        field_hints: dict[str, _Sparse2DHint | _PackedBoolHint | None] = {}
        if cls_name == "SimStaticTables" and cache_hints is not None:
            field_hints = {
                "walk_next": cache_hints.walk_next,
                "walk_dist": cache_hints.walk_dist,
                "sight_table": cache_hints.sight_table,
            }
        encoded = {
            name: _serialize_tree(getattr(node, name), prefix, arrays, counter, leaf_hint=field_hints.get(name))
            for name in fields
        }
        return {"$namedtuple": cls_name, "fields": encoded}
    if isinstance(node, (tuple, list)):
        tag = "$tuple" if isinstance(node, tuple) else "$list"
        return {tag: [_serialize_tree(v, prefix, arrays, counter) for v in node]}
    raise TypeError(f"Unsupported MapSpec cache leaf type: {type(node).__name__}")


def _deserialize_container(
    spec: dict[str, Any],
    archive: np.lib.npyio.NpzFile,
    *,
    device: jax.Device | None = None,
) -> Any:
    """Reconstruct a dict, NamedTuple, tuple, or list node from its JSON tree spec."""
    if "$dict" in spec:
        return {str(k): _deserialize_tree(v, archive, device=device) for k, v in spec["$dict"].items()}
    if "$namedtuple" in spec:
        cls_name = str(spec["$namedtuple"])
        cls = _NAMEDTUPLE_REGISTRY.get(cls_name)
        if cls is None:
            raise ValueError(f"Unknown NamedTuple type in MapSpec cache: {cls_name!r}")
        kwargs = {str(k): _deserialize_tree(v, archive, device=device) for k, v in spec["fields"].items()}
        return cls(**kwargs)
    if "$tuple" in spec:
        return tuple(_deserialize_tree(v, archive, device=device) for v in spec["$tuple"])
    if "$list" in spec:
        return [_deserialize_tree(v, archive, device=device) for v in spec["$list"]]
    raise ValueError(f"Unrecognized MapSpec cache node keys: {sorted(spec.keys())}")


def _parse_sparse_fill(raw_fill: Any, dtype: np.dtype[Any]) -> Any:
    """Decode the JSON ``fill`` sentinel value for a ``$sparse_2d`` array."""
    if raw_fill == "inf":
        return dtype.type(np.inf)
    if raw_fill == "-inf":
        return dtype.type(-np.inf)
    if isinstance(raw_fill, (int, float)) and not isinstance(raw_fill, bool):
        return dtype.type(raw_fill)
    raise ValueError(f"Unsupported $sparse_2d fill value: {raw_fill!r}")


def _to_jax_array(arr: np.ndarray[Any, Any], device: jax.Device | None) -> jax.Array:
    """Place a fresh standalone NumPy array onto ``device`` (or default device) without extra host copies."""
    if device is not None:
        return jax.device_put(arr, device)
    return jnp.asarray(arr)


def _deserialize_sparse_2d(
    spec: Mapping[str, Any],
    archive: np.lib.npyio.NpzFile,
    *,
    device: jax.Device | None = None,
) -> jax.Array:
    """Reconstruct a 2D array from a ``$sparse_2d`` COO descriptor."""
    raw_shape = spec.get("shape")
    if not isinstance(raw_shape, list) or len(raw_shape) != 2:
        raise ValueError(f"Corrupt $sparse_2d shape: {raw_shape!r}")
    h, w = int(raw_shape[0]), int(raw_shape[1])
    if h < 0 or w < 0:
        raise ValueError(f"Negative $sparse_2d shape: {(h, w)!r}")
    dtype = np.dtype(str(spec["dtype"]))
    fill_val = _parse_sparse_fill(spec["fill"], dtype)

    rows = np.asarray(archive[str(spec["rows"])])
    cols = np.asarray(archive[str(spec["cols"])])
    vals = np.asarray(archive[str(spec["vals"])])
    if rows.ndim != 1 or cols.shape != rows.shape or vals.shape != rows.shape:
        raise ValueError(f"Corrupt $sparse_2d COO shapes: rows={rows.shape}, cols={cols.shape}, vals={vals.shape}")
    if vals.dtype != dtype:
        raise ValueError(f"MapSpec cache $sparse_2d dtype mismatch: expected {dtype}, got {vals.dtype}")

    out = np.full((h, w), fill_val, dtype=dtype)
    if rows.size > 0:
        if int(rows.min()) < 0 or int(rows.max()) >= h or int(cols.min()) < 0 or int(cols.max()) >= w:
            raise ValueError(f"Out-of-bounds $sparse_2d indices for shape {(h, w)}")
        out[rows, cols] = vals
    return _to_jax_array(out, device)


def _deserialize_packed_bool(
    spec: Mapping[str, Any],
    archive: np.lib.npyio.NpzFile,
    *,
    device: jax.Device | None = None,
) -> jax.Array:
    """Reconstruct a boolean array from a ``$packed_bool`` bit-packed descriptor."""
    key = str(spec["$packed_bool"])
    raw_shape = spec.get("shape")
    if not isinstance(raw_shape, list):
        raise ValueError(f"Corrupt $packed_bool shape for {key}: {raw_shape!r}")
    shape = tuple(int(d) for d in raw_shape)
    if any(d < 0 for d in shape):
        raise ValueError(f"Negative $packed_bool shape for {key}: {shape!r}")
    size = int(np.prod(shape, dtype=np.int64)) if shape else 1

    packed = np.asarray(archive[key])
    if packed.dtype != np.uint8 or packed.ndim != 1:
        raise ValueError(f"Corrupt $packed_bool buffer for {key}: dtype={packed.dtype}, shape={packed.shape}")
    expected_bytes = (size + 7) // 8
    if int(packed.size) != expected_bytes:
        raise ValueError(f"Corrupt $packed_bool length for {key}: expected {expected_bytes} bytes, got {packed.size}")
    unpacked = np.unpackbits(packed)[:size].reshape(shape).view(np.bool_)
    return _to_jax_array(unpacked, device)


def _deserialize_tree(
    spec: Any,
    archive: np.lib.npyio.NpzFile,
    *,
    device: jax.Device | None = None,
) -> Any:
    """Reconstruct a static-table PyTree from a JSON spec and an open ``.npz`` archive."""
    if not isinstance(spec, dict):
        raise ValueError(f"Corrupt MapSpec cache tree node: expected dict, got {type(spec).__name__}")
    if "$none" in spec:
        return None
    if "$sparse_2d" in spec:
        return _deserialize_sparse_2d(spec, archive, device=device)
    if "$packed_bool" in spec:
        return _deserialize_packed_bool(spec, archive, device=device)
    if "$leaf" in spec:
        key = str(spec["$leaf"])
        arr = np.asarray(archive[key])
        expected_dtype = spec.get("dtype")
        expected_shape = spec.get("shape")
        if expected_dtype is not None and str(arr.dtype) != str(expected_dtype):
            raise ValueError(f"MapSpec cache dtype mismatch for {key}: expected {expected_dtype}, got {arr.dtype}")
        if expected_shape is not None and list(arr.shape) != list(expected_shape):
            raise ValueError(
                f"MapSpec cache shape mismatch for {key}: expected {expected_shape}, got {list(arr.shape)}"
            )
        return _to_jax_array(arr, device)
    if "$scalar" in spec:
        parser = _SCALAR_PARSERS.get(str(spec["type"]))
        if parser is None:
            raise ValueError(f"Unsupported scalar type tag in MapSpec cache: {spec['type']!r}")
        return parser(spec["$scalar"])
    return _deserialize_container(spec, archive, device=device)


def _serialize_config(config: SimConfig) -> dict[str, Any]:
    """Serialize :class:`SimConfig` and its :class:`BucketCaps` to a JSON dict."""
    doc = dataclasses.asdict(config)
    return doc


def _deserialize_config(doc: Mapping[str, Any]) -> SimConfig:
    """Reconstruct :class:`SimConfig` from a JSON dict."""
    caps_raw = doc.get("caps")
    if not isinstance(caps_raw, Mapping):
        raise ValueError("Corrupt MapSpec cache: config.caps must be a mapping")
    caps = BucketCaps(**{str(k): int(v) for k, v in caps_raw.items()})
    kwargs = {str(k): v for k, v in doc.items() if k != "caps"}
    return SimConfig(caps=caps, **kwargs)


def _serialize_rules(rules: ObjectiveRules) -> dict[str, Any]:
    """Serialize :class:`ObjectiveRules` to a JSON dict."""
    doc = dataclasses.asdict(rules)
    doc["stage_is_cache"] = [bool(v) for v in rules.stage_is_cache]
    return doc


def _deserialize_rules(doc: Mapping[str, Any]) -> ObjectiveRules:
    """Reconstruct :class:`ObjectiveRules` from a JSON dict."""
    kwargs = dict(doc)
    raw_cache = kwargs.get("stage_is_cache", ())
    if not isinstance(raw_cache, (list, tuple)):
        raise ValueError("Corrupt MapSpec cache: rules.stage_is_cache must be a list")
    kwargs["stage_is_cache"] = tuple(bool(v) for v in raw_cache)
    return ObjectiveRules(**kwargs)


def _write_npz_atomic(target: Path, arrays: Mapping[str, np.ndarray[Any, Any]]) -> None:
    """Write an uncompressed ``.npz`` archive atomically via temp file + rename."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        with tmp_path.open("wb") as handle:
            np.savez(handle, allow_pickle=False, **arrays)
        tmp_path.replace(target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def save_map_spec_cache(
    spec: MapSpec,
    cache_prefix: Path,
    *,
    cache_key: str | None = None,
    _cache_hints: _MapSpecCacheHints | None = None,
) -> tuple[Path, Path]:
    """Serialize ``spec`` to an uncompressed ``.mapspec.npz`` + ``.mapspec.json`` pair.

    Writes the ``.npz`` archive atomically first, then writes the JSON metadata atomically
    so concurrent readers never observe metadata pointing to a partial archive.
    """
    npz_path, meta_path = _cache_paths_for_prefix(cache_prefix)
    arrays: dict[str, np.ndarray[Any, Any]] = {}
    counter = [0]
    tables_spec = _serialize_tree(spec.tables, "t", arrays, counter, cache_hints=_cache_hints)
    origin_spec = _store_array_leaf(spec.origin_xy, "m", arrays, counter)
    wall_spec = _store_array_leaf(spec.wall_flags, "m", arrays, counter)
    cover_spec = _store_array_leaf(spec.cover_flags, "m", arrays, counter)

    source_digest = spec.source_digest
    if source_digest is None:
        from mapgen.sim.core.train_runner_config import _compute_single_map_digest  # noqa: PLC0415

        source_digest = _compute_single_map_digest(spec)

    meta: dict[str, Any] = {
        "schema_version": MAPSPEC_CACHE_SCHEMA_VERSION,
        "cache_key": cache_key,
        "source_digest": source_digest,
        "map_name": str(spec.map_name),
        "cell_size": float(spec.cell_size),
        "valid_area_count": int(spec.valid_area_count),
        "valid_edge_count": int(spec.valid_edge_count),
        "valid_door_count": int(spec.valid_door_count),
        "valid_breakable_count": int(spec.valid_breakable_count),
        "config": _serialize_config(spec.config),
        "rules": _serialize_rules(spec.rules),
        "tables": tables_spec,
        "origin_xy": origin_spec,
        "wall_flags": wall_spec,
        "cover_flags": cover_spec,
    }
    _write_npz_atomic(npz_path, arrays)
    arrays.clear()
    del arrays
    write_text_atomic(meta_path, json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return npz_path, meta_path


def load_map_spec_cache(
    cache_prefix: Path,
    *,
    expected_cache_key: str | None = None,
    device: jax.Device | None = None,
) -> MapSpec:
    """Load a :class:`MapSpec` from a ``.mapspec.npz`` + ``.mapspec.json`` cache pair."""
    npz_path, meta_path = _cache_paths_for_prefix(cache_prefix)
    if not meta_path.is_file() or not npz_path.is_file():
        raise FileNotFoundError(f"MapSpec cache entry missing: {meta_path} / {npz_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"Corrupt MapSpec cache metadata at {meta_path}")
    version = meta.get("schema_version")
    if version != MAPSPEC_CACHE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported MapSpec cache schema_version={version!r} (expected {MAPSPEC_CACHE_SCHEMA_VERSION})"
        )
    if expected_cache_key is not None and meta.get("cache_key") != expected_cache_key:
        raise ValueError(f"MapSpec cache key mismatch at {meta_path}")

    with np.load(npz_path, allow_pickle=False) as archive:
        tables = cast(SimStaticTables, _deserialize_tree(meta["tables"], archive, device=device))
        origin_xy = cast(jax.Array, _deserialize_tree(meta["origin_xy"], archive, device=device))
        wall_flags = cast(jax.Array, _deserialize_tree(meta["wall_flags"], archive, device=device))
        cover_flags = cast(jax.Array, _deserialize_tree(meta["cover_flags"], archive, device=device))

    config = _deserialize_config(meta["config"])
    rules = _deserialize_rules(meta["rules"])
    raw_digest = meta.get("source_digest")
    source_digest = str(raw_digest) if isinstance(raw_digest, str) and raw_digest else None
    return MapSpec(
        map_name=str(meta["map_name"]),
        tables=tables,
        config=config,
        rules=rules,
        origin_xy=origin_xy,
        cell_size=float(meta["cell_size"]),
        wall_flags=wall_flags,
        cover_flags=cover_flags,
        valid_area_count=int(meta["valid_area_count"]),
        valid_edge_count=int(meta["valid_edge_count"]),
        valid_door_count=int(meta["valid_door_count"]),
        valid_breakable_count=int(meta["valid_breakable_count"]),
        source_digest=source_digest,
    )


def _build_map_spec_from_path(
    map_path: Path,
    *,
    num_agents: int,
    num_rays: int,
    enable_rays: bool,
    weapon_stats_doc: Mapping[str, Any] | object | None,
    read_sim_map_fn: Callable[[Path], SimMap] | None = None,
    map_spec_from_simmap_fn: Callable[..., MapSpec] | None = None,
    device: jax.Device | None = None,
    collect_cache_hints: bool = False,
) -> tuple[MapSpec, _MapSpecCacheHints | None]:
    """Parse ``map_path``, build a :class:`MapSpec`, and immediately release intermediates."""
    reader = read_sim_map if read_sim_map_fn is None else read_sim_map_fn
    sim_map = reader(map_path)
    hints: _MapSpecCacheHints | None = None
    if map_spec_from_simmap_fn is None or map_spec_from_simmap_fn is map_spec_from_simmap:
        spec, hints = _map_spec_from_world_with_hints(
            sim_map,
            hull_field=sim_map.hull_field,
            sight_field=None if sim_map.hull_field is None else sim_map.hull_field.sight,
            weapon_stats_doc=weapon_stats_doc,
            num_agents=num_agents,
            num_rays=num_rays,
            sim_cache=map_path.parent,
            device=device,
            collect_cache_hints=collect_cache_hints,
        )
    else:
        spec = map_spec_from_simmap_fn(
            sim_map,
            weapon_stats_doc=weapon_stats_doc,
            num_agents=num_agents,
            num_rays=num_rays,
            sim_cache=map_path.parent,
        )
    if spec.config.enable_rays != enable_rays:
        spec = spec._replace(config=dataclasses.replace(spec.config, enable_rays=enable_rays))
    del sim_map
    gc.collect()
    return spec, hints


def _place_map_spec_on_device(spec: MapSpec, device: jax.Device | None) -> MapSpec:
    """Move all JAX array leaves in ``spec`` onto ``device`` when not already resident there."""
    if device is None:
        return spec

    def _put_if_needed(x: Any) -> Any:
        if isinstance(x, jax.Array) and x.devices() != {device}:
            return jax.device_put(x, device)
        return x

    return jax.tree.map(_put_if_needed, spec)


def _check_required_foliage(spec: MapSpec, map_path: Path, *, require_foliage: bool) -> MapSpec:
    """Raise :class:`FoliageError` if ``require_foliage`` is set and ``spec`` has no foliage sidecar."""
    if require_foliage and spec.tables.foliage_spheres is None:
        foliage_path = map_path.parent / f"{_source_map_stem(map_path)}{FOLIAGE_SUFFIX}"
        raise FoliageError(
            f"{foliage_path}: missing required foliage sidecar; build it with scripts/sim/export-foliage.py"
        )
    return spec


def load_or_build_map_spec(
    map_path: Path,
    *,
    cache_dir: Path | None = None,
    num_agents: int = DEFAULT_AGENTS,
    num_rays: int = DEFAULT_RAYS,
    enable_rays: bool = True,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
    read_sim_map_fn: Callable[[Path], SimMap] | None = None,
    map_spec_from_simmap_fn: Callable[..., MapSpec] | None = None,
    device: jax.Device | None = None,
    require_foliage: bool = False,
) -> MapSpec:
    """Load a :class:`MapSpec` from disk cache when valid, otherwise build and cache it.

    When ``cache_dir`` is ``None``, consults ``MAPGEN_CORE_MAPSPEC_CACHE``. If neither is
    set, builds directly from ``map_path`` without writing cache files.
    """
    resolved_path = Path(map_path)
    effective_cache = resolve_map_cache_dir(cache_dir)
    if effective_cache is None:
        spec, _ = _build_map_spec_from_path(
            resolved_path,
            num_agents=num_agents,
            num_rays=num_rays,
            enable_rays=enable_rays,
            weapon_stats_doc=weapon_stats_doc,
            read_sim_map_fn=read_sim_map_fn,
            map_spec_from_simmap_fn=map_spec_from_simmap_fn,
            device=device,
            collect_cache_hints=False,
        )
        return _check_required_foliage(
            _place_map_spec_on_device(spec, device), resolved_path, require_foliage=require_foliage
        )

    key = map_spec_cache_key(
        resolved_path,
        num_agents=num_agents,
        num_rays=num_rays,
        enable_rays=enable_rays,
        weapon_stats_doc=weapon_stats_doc,
    )
    entry_stem = f"{_source_map_stem(resolved_path)}_{key[:16]}"
    effective_cache.mkdir(parents=True, exist_ok=True)
    npz_path, meta_path = _confined_cache_paths(effective_cache, entry_stem)
    if meta_path.is_file() and npz_path.is_file():
        try:
            loaded = load_map_spec_cache(meta_path, expected_cache_key=key, device=device)
        except (OSError, ValueError, KeyError, TypeError):
            # Corrupt or incompatible entry: rebuild cleanly and overwrite atomically.
            pass
        else:
            return _check_required_foliage(loaded, resolved_path, require_foliage=require_foliage)

    # Build on CPU for cold cache population so digesting and saving incur zero GPU->host
    # transfers and zero dense GPU->CPU->scan roundtrips, then place on target device once.
    cpu_dev = jax.devices("cpu")[0]
    spec, cache_hints = _build_map_spec_from_path(
        resolved_path,
        num_agents=num_agents,
        num_rays=num_rays,
        enable_rays=enable_rays,
        weapon_stats_doc=weapon_stats_doc,
        read_sim_map_fn=read_sim_map_fn,
        map_spec_from_simmap_fn=map_spec_from_simmap_fn,
        device=cpu_dev,
        collect_cache_hints=True,
    )
    if spec.source_digest is None:
        from mapgen.sim.core.train_runner_config import _compute_single_map_digest  # noqa: PLC0415

        spec = spec._replace(source_digest=_compute_single_map_digest(spec))
    save_map_spec_cache(spec, meta_path, cache_key=key, _cache_hints=cache_hints)
    del cache_hints
    target_device = jax.devices()[0] if device is None else device
    placed = _place_map_spec_on_device(spec, target_device)
    if placed is not spec:
        del spec
        gc.collect()
    return _check_required_foliage(placed, resolved_path, require_foliage=require_foliage)


class MapSpecPrefetcher(Iterator[MapSpec]):
    """Sequential :class:`MapSpec` loader with strict single-map RAM safety and opt-in prefetch.

    By default (``prefetch=False``), at most one :class:`MapSpec` is held in memory at a
    time: advancing to the next map releases the previous map via :func:`release_map_spec`
    before loading the next.

    When ``prefetch=True`` is explicitly requested, a single-thread background executor
    prefetches at most one upcoming map from disk while the caller trains on the current
    map, releasing each previous map cleanly on advance and on :meth:`close`.
    """

    def __init__(
        self,
        items: Sequence[SimMap | MapSpec | Path],
        *,
        cache_dir: Path | None = None,
        num_agents: int = DEFAULT_AGENTS,
        num_rays: int = DEFAULT_RAYS,
        enable_rays: bool = True,
        weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
        prefetch: bool = False,
    ) -> None:
        self._items: list[SimMap | MapSpec | Path] = list(items)
        self._cache_dir = resolve_map_cache_dir(cache_dir)
        self._num_agents = int(num_agents)
        self._num_rays = int(num_rays)
        self._enable_rays = bool(enable_rays)
        self._weapon_stats_doc = weapon_stats_doc
        self._prefetch = bool(prefetch)
        self._next_idx: int = 0
        self._current: MapSpec | None = None
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="mapspec-prefetch")
            if self._prefetch and len(self._items) > 1
            else None
        )
        self._future: Future[MapSpec] | None = None
        self._closed: bool = False

    @property
    def current(self) -> MapSpec | None:
        """Return the currently active :class:`MapSpec`, or ``None`` if none is loaded."""
        return self._current

    @property
    def prefetch_enabled(self) -> bool:
        """Return ``True`` when single-item background prefetch was explicitly enabled."""
        return self._prefetch

    def _load_item(self, item: SimMap | MapSpec | Path) -> MapSpec:
        if isinstance(item, MapSpec):
            return item
        if isinstance(item, Path):
            return load_or_build_map_spec(
                item,
                cache_dir=self._cache_dir,
                num_agents=self._num_agents,
                num_rays=self._num_rays,
                enable_rays=self._enable_rays,
                weapon_stats_doc=self._weapon_stats_doc,
            )
        spec = map_spec_from_simmap(
            item,
            weapon_stats_doc=self._weapon_stats_doc,
            num_agents=self._num_agents,
            num_rays=self._num_rays,
        )
        if spec.config.enable_rays != self._enable_rays:
            spec = spec._replace(config=dataclasses.replace(spec.config, enable_rays=self._enable_rays))
        return spec

    def _submit_next(self) -> None:
        if self._executor is None or self._future is not None or self._next_idx >= len(self._items):
            return
        idx = self._next_idx
        self._next_idx += 1
        self._future = self._executor.submit(self._load_item, self._items[idx])

    def __iter__(self) -> MapSpecPrefetcher:
        return self

    def __next__(self) -> MapSpec:
        if self._closed:
            raise StopIteration
        if self._future is not None:
            fut = self._future
            self._future = None
            next_spec = fut.result()
            prev = self._current
            self._current = None
            if prev is not None:
                release_map_spec(prev, next_spec.config.caps)
            self._current = next_spec
            self._submit_next()
            return next_spec

        if self._next_idx >= len(self._items):
            self.close()
            raise StopIteration

        prev = self._current
        prev_caps = None if prev is None else prev.config.caps
        self._current = None
        if prev is not None:
            # Release previous MapSpec BEFORE loading next when not prefetching to keep peak RAM <= 1 map.
            release_map_spec(prev)

        item = self._items[self._next_idx]
        self._next_idx += 1
        next_spec = self._load_item(item)
        if prev_caps is not None and prev_caps != next_spec.config.caps:
            jax.clear_caches()
        self._current = next_spec
        self._submit_next()
        return next_spec

    def close(self) -> None:
        """Cancel/drain any pending prefetch, release the active :class:`MapSpec`, and shut down worker."""
        if self._closed:
            return
        self._closed = True
        if self._future is not None:
            fut = self._future
            self._future = None
            fut.cancel()
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        prev = self._current
        self._current = None
        if prev is not None:
            release_map_spec(prev)

    def __enter__(self) -> MapSpecPrefetcher:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


__all__ = [
    "MAPSPEC_BUILDER_MODULES",
    "MAPSPEC_CACHE_ENV_VAR",
    "MAPSPEC_CACHE_SCHEMA_VERSION",
    "MAPSPEC_META_SUFFIX",
    "MAPSPEC_NPZ_SUFFIX",
    "MapSpecPrefetcher",
    "compute_mapspec_builder_code_digest",
    "load_map_spec_cache",
    "load_or_build_map_spec",
    "map_spec_cache_key",
    "release_map_spec",
    "resolve_map_cache_dir",
    "save_map_spec_cache",
]
