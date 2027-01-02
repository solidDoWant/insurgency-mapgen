"""Versioned, pickle-free checkpoint save, resume, and standalone inference loaders for the unified core.

Each checkpoint is a self-contained directory containing:
- ``weights.npz``: uncompressed NumPy archive of flattened float32/int32/uint32/bool array leaves
  covering ``params``, ``obs_norm``, ``popart_state``, ``opt_state``, and ``prng_key``.
- ``meta.json``: JSON metadata holding ``schema_version``, ``level``, ``step``, ``obs_dim``,
  ``action_dim``, serialized ``config``, optional ``extra_meta``, and explicit PyTree structure
  specs so ``params``, ``obs_norm``, and ``popart_state`` reconstruct cleanly without pickle.

No JAX array allocation occurs at import time, no pickle is used on save or load, and no legacy
simulator modules are imported.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Final, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.env_contract import PRNGKey
from mapgen.sim.rl_dist import (
    beta_sample,
    hybrid_bernoulli_mode,
    hybrid_bernoulli_sample_with_raw,
    tanh_gaussian_mode,
    tanh_gaussian_sample,
)
from mapgen.sim.rl_norm import PopArtState, RunningStats, obs_min_std_from_meta
from mapgen.sim.rl_rnn import GRUCellBlock, init_gru_carry
from mapgen.sim.rl_trainer_core import (
    ActorCriticParams,
    EnemyAttentionParams,
    TrainState,
    encode_actor_critic_obs,
    mup_readout_scale,
    normalize_actor_critic_obs,
)

CHECKPOINT_SCHEMA_VERSION: Final[int] = 2
SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS: Final[frozenset[int]] = frozenset({1, 2})
POLICY_VERSION: Final[int] = 2
WEIGHTS_NAME: Final[str] = "weights.npz"
META_NAME: Final[str] = "meta.json"

_NAMEDTUPLE_REGISTRY: Final[dict[str, type[Any]]] = {
    "ActorCriticParams": ActorCriticParams,
    "EnemyAttentionParams": EnemyAttentionParams,
    "RunningStats": RunningStats,
    "PopArtState": PopArtState,
}

_SCALAR_PARSERS: Final[dict[str, Callable[[Any], Any]]] = {
    "bool": bool,
    "int": int,
    "float": float,
    "str": str,
}


class LoadedCoreCheckpoint(NamedTuple):
    """Full training state restored from a core checkpoint for seamless resume."""

    train_state: TrainState
    prng_key: jax.Array
    step: int
    meta: dict[str, Any]


class LoadedCorePolicy(NamedTuple):
    """Standalone inference policy bundle loaded without optimizer state."""

    params: ActorCriticParams
    obs_norm: RunningStats
    popart_state: PopArtState
    meta: dict[str, Any]
    act_fn: Callable[..., tuple[jax.Array, jax.Array, jax.Array]]


class _TypedKeyData(NamedTuple):
    """Internal PyTree marker wrapping raw uint32 data extracted from a JAX typed PRNG key."""

    data: Any


class _CoreCheckpointSnapshot(NamedTuple):
    """Pure-host checkpoint payload captured via a single batched ``jax.device_get``."""

    params: Any
    obs_stats: Any
    popart_state: Any
    opt_state: Any
    raw_key: np.ndarray
    key_typed: bool
    level: str
    step: int
    obs_dim: int
    action_dim: int
    config_json: Any
    extra_meta_json: Any | None


def _is_typed_prng_key(arr: Any) -> bool:
    """Return True when ``arr`` is a JAX typed PRNG key array (``key<...>``)."""
    return isinstance(arr, jax.Array) and bool(jnp.issubdtype(arr.dtype, jax.dtypes.prng_key))


def _unwrap_typed_keys(tree: Any) -> Any:
    """Replace JAX typed PRNG key leaves with ``_TypedKeyData`` holding uint32 key data."""
    return jax.tree.map(
        lambda x: _TypedKeyData(jax.random.key_data(x)) if _is_typed_prng_key(x) else x,
        tree,
    )


def _json_safe(value: Any) -> Any:
    """Convert dataclasses, Paths, NumPy/JAX scalars, and containers into JSON-safe values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _json_safe(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (Path, np.generic)):
        return str(value) if isinstance(value, Path) else value.item()
    if isinstance(value, jax.Array) and value.ndim == 0:
        return np.asarray(jax.device_get(value)).item()
    raise TypeError(f"Cannot JSON-serialize value of type {type(value).__name__}")


def _store_typed_key_leaf(
    raw_data: jax.Array | np.ndarray,
    prefix: str,
    arrays: dict[str, np.ndarray],
    counter: list[int],
) -> dict[str, Any]:
    """Store one typed PRNG key leaf in ``arrays`` and return its JSON descriptor."""
    idx = counter[0]
    counter[0] += 1
    leaf_key = f"{prefix}_{idx}"
    host_arr = (
        np.asarray(jax.device_get(raw_data), dtype=np.uint32)
        if isinstance(raw_data, jax.Array)
        else np.asarray(raw_data, dtype=np.uint32)
    )
    arrays[leaf_key] = host_arr
    return {"$key": leaf_key}


def _store_array_leaf(
    node: _TypedKeyData | jax.Array | np.ndarray,
    prefix: str,
    arrays: dict[str, np.ndarray],
    counter: list[int],
) -> dict[str, Any]:
    """Store one array or PRNG key leaf in ``arrays`` and return its JSON descriptor."""
    if isinstance(node, _TypedKeyData):
        return _store_typed_key_leaf(node.data, prefix, arrays, counter)
    if isinstance(node, jax.Array) and _is_typed_prng_key(node):
        return _store_typed_key_leaf(jax.random.key_data(node), prefix, arrays, counter)
    idx = counter[0]
    counter[0] += 1
    leaf_key = f"{prefix}_{idx}"
    host_arr = np.asarray(jax.device_get(node)) if isinstance(node, jax.Array) else node
    arrays[leaf_key] = host_arr
    return {"$leaf": leaf_key, "dtype": str(host_arr.dtype), "shape": list(host_arr.shape)}


def _serialize_tree(
    node: Any,
    prefix: str,
    arrays: dict[str, np.ndarray],
    counter: list[int],
) -> Any:
    """Recursively encode a PyTree into a JSON spec while placing array leaves into ``arrays``."""
    if node is None:
        return {"$none": True}
    if isinstance(node, (_TypedKeyData, jax.Array, np.ndarray)):
        return _store_array_leaf(node, prefix, arrays, counter)
    if isinstance(node, (bool, int, float, str)):
        return {"$scalar": node, "type": type(node).__name__}
    if isinstance(node, dict):
        return {"$dict": {str(k): _serialize_tree(v, prefix, arrays, counter) for k, v in node.items()}}
    if isinstance(node, tuple) and hasattr(node, "_fields"):
        cls_name = type(node).__name__
        if cls_name not in _NAMEDTUPLE_REGISTRY:
            raise TypeError(f"Unsupported NamedTuple type in checkpoint tree: {cls_name}")
        fields: tuple[str, ...] = node._fields
        encoded: dict[str, Any] = {}
        for name in fields:
            val = getattr(node, name)
            if cls_name == "EnemyAttentionParams" and name in ("gate_w", "gate_b") and val is None:
                continue
            encoded[name] = _serialize_tree(val, prefix, arrays, counter)
        return {"$namedtuple": cls_name, "fields": encoded}
    if isinstance(node, (tuple, list)):
        tag = "$tuple" if isinstance(node, tuple) else "$list"
        return {tag: [_serialize_tree(v, prefix, arrays, counter) for v in node]}
    raise TypeError(f"Unsupported checkpoint leaf type: {type(node).__name__}")


def _parse_scalar(type_name: str, value: Any) -> Any:
    """Convert a JSON scalar back to its tagged Python primitive type."""
    parser = _SCALAR_PARSERS.get(type_name)
    if parser is None:
        raise ValueError(f"Unsupported scalar type tag in checkpoint: {type_name!r}")
    return parser(value)


def _deserialize_container(spec: dict[str, Any], archive: np.lib.npyio.NpzFile) -> Any:
    """Reconstruct a dict, NamedTuple, tuple, or list node from its JSON tree spec."""
    if "$dict" in spec:
        return {k: _deserialize_tree(v, archive) for k, v in spec["$dict"].items()}
    if "$namedtuple" in spec:
        cls_name = spec["$namedtuple"]
        cls = _NAMEDTUPLE_REGISTRY.get(cls_name)
        if cls is None:
            raise ValueError(f"Unknown NamedTuple type in checkpoint: {cls_name!r}")
        kwargs = {k: _deserialize_tree(v, archive) for k, v in spec["fields"].items()}
        return cls(**kwargs)
    if "$tuple" in spec:
        return tuple(_deserialize_tree(v, archive) for v in spec["$tuple"])
    if "$list" in spec:
        return [_deserialize_tree(v, archive) for v in spec["$list"]]
    raise ValueError(f"Unrecognized checkpoint tree spec node keys: {sorted(spec.keys())}")


def _deserialize_tree(spec: Any, archive: np.lib.npyio.NpzFile) -> Any:
    """Reconstruct a PyTree from a JSON spec and an open ``weights.npz`` archive (no pickle)."""
    if not isinstance(spec, dict):
        raise ValueError(f"Corrupt checkpoint tree spec node: expected dict, got {type(spec).__name__}")
    if "$none" in spec:
        return None
    if "$key" in spec:
        arr = np.asarray(archive[spec["$key"]], dtype=np.uint32)
        return jax.random.wrap_key_data(jnp.array(arr, dtype=jnp.uint32, copy=True))
    if "$leaf" in spec:
        return jnp.array(np.asarray(archive[spec["$leaf"]]), copy=True)
    if "$scalar" in spec:
        return _parse_scalar(spec["type"], spec["$scalar"])
    return _deserialize_container(spec, archive)


def _serialize_flat_leaves(
    tree: Any,
    prefix: str,
    arrays: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Flatten an arbitrary PyTree (e.g. ``opt_state``) into NPZ arrays and JSON descriptors."""
    descriptors: list[dict[str, Any]] = []
    leaves = jax.tree_util.tree_leaves(tree, is_leaf=lambda x: isinstance(x, _TypedKeyData))
    for idx, leaf in enumerate(leaves):
        if isinstance(leaf, _TypedKeyData):
            leaf_key = f"{prefix}_{idx}"
            raw = jax.device_get(leaf.data) if isinstance(leaf.data, jax.Array) else leaf.data
            arr = np.asarray(raw, dtype=np.uint32)
            arrays[leaf_key] = arr
            descriptors.append({"kind": "key", "key": leaf_key, "dtype": str(arr.dtype), "shape": list(arr.shape)})
        elif isinstance(leaf, (jax.Array, np.ndarray)):
            leaf_key = f"{prefix}_{idx}"
            is_key = isinstance(leaf, jax.Array) and _is_typed_prng_key(leaf)
            if is_key:
                arr = np.asarray(jax.device_get(jax.random.key_data(leaf)), dtype=np.uint32)
            else:
                arr = np.asarray(jax.device_get(leaf)) if isinstance(leaf, jax.Array) else leaf
            arrays[leaf_key] = arr
            kind = "key" if is_key else "array"
            descriptors.append({"kind": kind, "key": leaf_key, "dtype": str(arr.dtype), "shape": list(arr.shape)})
        elif isinstance(leaf, (bool, int, float, str)):
            descriptors.append({"kind": "scalar", "type": type(leaf).__name__, "value": leaf})
        else:
            raise TypeError(f"Unsupported opt_state leaf type: {type(leaf).__name__}")
    return descriptors


def _restore_one_leaf(idx: int, tmpl: Any, desc: dict[str, Any], archive: np.lib.npyio.NpzFile) -> Any:
    """Restore one flattened ``opt_state`` leaf and validate its shape against ``tmpl``."""
    kind = desc["kind"]
    if kind == "key":
        arr = np.asarray(archive[desc["key"]], dtype=np.uint32)
        return jax.random.wrap_key_data(jnp.array(arr, dtype=jnp.uint32, copy=True))
    if kind == "array":
        arr = np.asarray(archive[desc["key"]])
        expected_shape = tuple(int(d) for d in desc["shape"])
        if arr.shape != expected_shape:
            raise ValueError(f"opt_state leaf {idx} shape mismatch: {arr.shape} != {expected_shape}")
        if isinstance(tmpl, jax.Array) and tuple(tmpl.shape) != arr.shape:
            raise ValueError(f"opt_state leaf {idx} shape {arr.shape} does not match template {tmpl.shape}")
        return jnp.array(arr, copy=True)
    if kind == "scalar":
        return _parse_scalar(desc["type"], desc["value"])
    raise ValueError(f"Unsupported opt_state leaf kind: {kind!r}")


def _restore_flat_leaves(
    template: Any,
    descriptors: list[dict[str, Any]],
    archive: np.lib.npyio.NpzFile,
) -> Any:
    """Restore a flattened PyTree into ``template``'s exact treedef with distinct buffers."""
    template_leaves, treedef = jax.tree_util.tree_flatten(template)
    if len(template_leaves) != len(descriptors):
        raise ValueError(
            f"Checkpoint opt_state leaf count ({len(descriptors)}) does not match template ({len(template_leaves)})"
        )
    restored = [
        _restore_one_leaf(idx, tmpl, desc, archive)
        for idx, (tmpl, desc) in enumerate(zip(template_leaves, descriptors, strict=True))
    ]
    return jax.tree_util.tree_unflatten(treedef, restored)


def _atomic_replace_dir(tmp_dir: Path, target_dir: Path) -> None:
    """Atomically move ``tmp_dir`` into place at ``target_dir``, replacing any prior directory."""
    backup_dir: Path | None = None
    try:
        if target_dir.exists():
            backup_dir = target_dir.parent / f".{target_dir.name}.bak.{os.getpid()}.{time.time_ns()}"
            target_dir.replace(backup_dir)
        tmp_dir.replace(target_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            backup_dir.replace(target_dir)
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    if backup_dir is not None and backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)


def action_dist_from_meta(meta: Mapping[str, Any]) -> str:
    """Resolve the active ``action_dist`` from checkpoint ``extra_meta`` or ``config``."""
    extra = meta.get("extra_meta")
    if isinstance(extra, Mapping) and isinstance(extra.get("action_dist"), str):
        return str(extra["action_dist"])
    cfg = meta.get("config")
    if isinstance(cfg, Mapping) and isinstance(cfg.get("action_dist"), str):
        return str(cfg["action_dist"])
    return "tanh_gaussian"


def binary_action_indices_from_meta(meta: Mapping[str, Any]) -> tuple[int, ...]:
    """Extract sorted ``binary_action_indices`` from checkpoint ``config`` or ``extra_meta``."""
    cfg = meta.get("config")
    raw: Any = cfg.get("binary_action_indices") if isinstance(cfg, Mapping) else None
    if not raw:
        extra = meta.get("extra_meta")
        if isinstance(extra, Mapping):
            raw = extra.get("binary_action_indices")
    if not isinstance(raw, list | tuple) or not raw:
        return ()
    return tuple(sorted(int(i) for i in raw))


def categorical_action_slices_from_meta(meta: Mapping[str, Any]) -> tuple[tuple[int, int], ...]:
    """Extract ``categorical_action_slices`` ``((start, end), ...)`` from checkpoint metadata."""
    cfg = meta.get("config")
    raw: Any = cfg.get("categorical_action_slices") if isinstance(cfg, Mapping) else None
    if not raw:
        extra = meta.get("extra_meta")
        if isinstance(extra, Mapping):
            raw = extra.get("categorical_action_slices")
    if not isinstance(raw, list | tuple) or not raw:
        return ()
    return tuple((int(pair[0]), int(pair[1])) for pair in raw)


def enemy_set_spec_from_meta(meta: Mapping[str, Any]) -> tuple[int, int, int | None]:
    """Extract ``(enemy_set_k, enemy_slot_dim, enemy_set_start)`` from checkpoint metadata."""
    extra = meta.get("extra_meta")
    cfg = meta.get("config")
    raw_k = extra.get("enemy_set_k") if isinstance(extra, Mapping) else None
    if raw_k is None and isinstance(cfg, Mapping):
        raw_k = cfg.get("enemy_set_k")
    raw_d = extra.get("enemy_slot_dim") if isinstance(extra, Mapping) else None
    if raw_d is None and isinstance(cfg, Mapping):
        raw_d = cfg.get("enemy_slot_dim")
    raw_s = extra.get("enemy_set_start") if isinstance(extra, Mapping) else None
    if raw_s is None and isinstance(cfg, Mapping):
        raw_s = cfg.get("enemy_set_start")
    k = int(raw_k) if isinstance(raw_k, int) and not isinstance(raw_k, bool) else 0
    d = int(raw_d) if isinstance(raw_d, int) and not isinstance(raw_d, bool) else 0
    s = int(raw_s) if isinstance(raw_s, int) and not isinstance(raw_s, bool) else None
    if k <= 0 or d <= 0:
        return 0, 0, None
    return k, d, s


def scale_enemy_slot_features_from_meta(meta: Mapping[str, Any]) -> bool:
    """Resolve ``scale_enemy_slot_features`` from checkpoint ``extra_meta`` or ``config``."""
    extra = meta.get("extra_meta")
    if isinstance(extra, Mapping) and isinstance(extra.get("scale_enemy_slot_features"), bool):
        return bool(extra["scale_enemy_slot_features"])
    cfg = meta.get("config")
    if isinstance(cfg, Mapping) and isinstance(cfg.get("scale_enemy_slot_features"), bool):
        return bool(cfg["scale_enemy_slot_features"])
    return False


def enemy_qk_norm_gate_from_meta(meta: Mapping[str, Any]) -> bool:
    """Resolve ``use_enemy_qk_norm_gate`` from checkpoint ``extra_meta`` or ``config``."""
    extra = meta.get("extra_meta")
    if isinstance(extra, Mapping) and isinstance(extra.get("use_enemy_qk_norm_gate"), bool):
        return bool(extra["use_enemy_qk_norm_gate"])
    cfg = meta.get("config")
    if isinstance(cfg, Mapping) and isinstance(cfg.get("use_enemy_qk_norm_gate"), bool):
        return bool(cfg["use_enemy_qk_norm_gate"])
    return False


def enemy_ste_top1_from_meta(meta: Mapping[str, Any]) -> bool:
    """Resolve ``use_enemy_ste_top1`` from checkpoint ``extra_meta`` or ``config``."""
    extra = meta.get("extra_meta")
    if isinstance(extra, Mapping) and isinstance(extra.get("use_enemy_ste_top1"), bool):
        return bool(extra["use_enemy_ste_top1"])
    cfg = meta.get("config")
    if isinstance(cfg, Mapping) and isinstance(cfg.get("use_enemy_ste_top1"), bool):
        return bool(cfg["use_enemy_ste_top1"])
    return False


def encoder_rmsnorm_silu_from_meta(meta: Mapping[str, Any]) -> bool:
    """Resolve ``use_encoder_rmsnorm_silu`` from checkpoint ``extra_meta`` or ``config``."""
    extra = meta.get("extra_meta")
    if isinstance(extra, Mapping) and isinstance(extra.get("use_encoder_rmsnorm_silu"), bool):
        return bool(extra["use_encoder_rmsnorm_silu"])
    cfg = meta.get("config")
    if isinstance(cfg, Mapping) and isinstance(cfg.get("use_encoder_rmsnorm_silu"), bool):
        return bool(cfg["use_encoder_rmsnorm_silu"])
    return False


def mup_base_width_from_meta(meta: Mapping[str, Any]) -> int | None:
    """Resolve optional ``mup_base_width`` from checkpoint ``extra_meta`` or ``config``."""
    extra = meta.get("extra_meta")
    raw = extra.get("mup_base_width") if isinstance(extra, Mapping) else None
    if raw is None:
        cfg = meta.get("config")
        raw = cfg.get("mup_base_width") if isinstance(cfg, Mapping) else None
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
        return int(raw)
    return None


def _validate_policy_params_metadata(params: ActorCriticParams, meta: Mapping[str, Any], path: Path) -> None:
    """Validate that loaded ``params.pi_log_std`` matches ``action_dist`` and hybrid head metadata."""
    action_dist = action_dist_from_meta(meta)
    action_dim = int(meta["action_dim"])
    bin_indices = binary_action_indices_from_meta(meta)
    cat_slices = categorical_action_slices_from_meta(meta)
    if action_dist == "hybrid_bernoulli":
        if not bin_indices and not cat_slices:
            raise ValueError(
                f"Checkpoint {path} has action_dist='hybrid_bernoulli' without binary_action_indices "
                "or categorical_action_slices metadata"
            )
        if any(i < 0 or i >= action_dim for i in bin_indices):
            raise ValueError(
                f"Checkpoint {path} has out-of-range binary_action_indices {bin_indices} for action_dim={action_dim}"
            )
        if any(s < 0 or e > action_dim or e - s < 2 for s, e in cat_slices):
            raise ValueError(
                f"Checkpoint {path} has out-of-range categorical_action_slices {cat_slices} for action_dim={action_dim}"
            )
        cat_count = sum(e - s for s, e in cat_slices)
        expected_cont = action_dim - len(bin_indices) - cat_count
        if params.pi_log_std is None or tuple(params.pi_log_std.shape) != (expected_cont,):
            actual = None if params.pi_log_std is None else tuple(params.pi_log_std.shape)
            raise ValueError(
                f"Checkpoint {path} pi_log_std shape {actual} does not match hybrid_bernoulli "
                f"continuous action count ({expected_cont},)"
            )
    elif (
        action_dist == "tanh_gaussian"
        and params.pi_log_std is not None
        and tuple(params.pi_log_std.shape) != (action_dim,)
    ):
        raise ValueError(
            f"Checkpoint {path} pi_log_std shape {tuple(params.pi_log_std.shape)} does not match "
            f"tanh_gaussian action_dim ({action_dim},)"
        )


def _read_checkpoint_meta(ckpt_dir: Path) -> dict[str, Any]:
    """Read and validate ``meta.json`` from ``ckpt_dir``."""
    meta_path = ckpt_dir / META_NAME
    weights_path = ckpt_dir / WEIGHTS_NAME
    if not meta_path.is_file():
        raise FileNotFoundError(f"Checkpoint metadata not found: {meta_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Checkpoint weights archive not found: {weights_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"Checkpoint metadata must be a JSON object: {meta_path}")
    version = meta.get("schema_version")
    if version not in SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS:
        supported = sorted(SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS)
        raise ValueError(
            f"Unsupported checkpoint schema_version {version!r} (expected one of {supported}): {meta_path}"
        )
    policy_version = meta.get("policy_version")
    if policy_version != POLICY_VERSION:
        raise ValueError(
            f"Incompatible checkpoint policy_version {policy_version!r} (expected {POLICY_VERSION}): {meta_path}"
        )
    return meta


def compute_checkpoint_digest(checkpoint_dir: Path) -> str:
    """Compute a deterministic SHA-256 hex digest over ``meta.json`` (sorted keys) and ``weights.npz``."""
    ckpt_dir = Path(checkpoint_dir)
    meta = _read_checkpoint_meta(ckpt_dir)
    weights_path = ckpt_dir / WEIGHTS_NAME
    hasher = hashlib.sha256()
    hasher.update(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    hasher.update(b"\n")
    with weights_path.open("rb") as wf:
        while chunk := wf.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _copy_host_tree(tree: Any) -> Any:
    """Copy host NumPy leaves so background writers never alias donated CPU JAX buffers."""
    return jax.tree.map(lambda x: np.array(x, copy=True) if isinstance(x, np.ndarray) else x, tree)


def _snapshot_core_checkpoint(
    train_state: TrainState,
    *,
    level: str,
    obs_dim: int,
    action_dim: int,
    config: Any,
    step: int,
    prng_key: jax.Array,
    extra_meta: dict[str, Any] | None = None,
    copy_host: bool = False,
) -> _CoreCheckpointSnapshot:
    """Transfer all checkpoint pytrees to host memory in a single batched ``jax.device_get``."""
    key_typed = _is_typed_prng_key(prng_key)
    raw_key = jax.random.key_data(prng_key) if key_typed else prng_key
    host_params, host_obs_stats, host_popart_state, host_opt_state, host_raw_key = jax.device_get(
        (
            _unwrap_typed_keys(train_state.params),
            _unwrap_typed_keys(train_state.obs_stats),
            _unwrap_typed_keys(train_state.popart_state),
            _unwrap_typed_keys(train_state.opt_state),
            raw_key,
        )
    )
    if copy_host:
        host_params = _copy_host_tree(host_params)
        host_obs_stats = _copy_host_tree(host_obs_stats)
        host_popart_state = _copy_host_tree(host_popart_state)
        host_opt_state = _copy_host_tree(host_opt_state)
    return _CoreCheckpointSnapshot(
        params=host_params,
        obs_stats=host_obs_stats,
        popart_state=host_popart_state,
        opt_state=host_opt_state,
        raw_key=np.array(host_raw_key, dtype=np.uint32, copy=copy_host),
        key_typed=key_typed,
        level=str(level),
        step=int(step),
        obs_dim=int(obs_dim),
        action_dim=int(action_dim),
        config_json=_json_safe(config),
        extra_meta_json=None if extra_meta is None else _json_safe(extra_meta),
    )


def _write_core_checkpoint_snapshot(path: Path, snapshot: _CoreCheckpointSnapshot) -> Path:
    """Serialize a pure-host checkpoint snapshot to ``weights.npz`` + ``meta.json`` atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = target.parent / f".{target.name}.tmp.{os.getpid()}.{time.time_ns()}"
    tmp_dir.mkdir(parents=True, exist_ok=False)

    try:
        arrays: dict[str, np.ndarray] = {}
        counter = [0]
        params_tree = _serialize_tree(snapshot.params, "params", arrays, counter)
        obs_norm_tree = _serialize_tree(snapshot.obs_stats, "obs_norm", arrays, counter)
        popart_tree = _serialize_tree(snapshot.popart_state, "popart", arrays, counter)
        opt_leaves = _serialize_flat_leaves(snapshot.opt_state, "opt_state", arrays)
        arrays["prng_key"] = snapshot.raw_key

        meta: dict[str, Any] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "policy_version": POLICY_VERSION,
            "level": snapshot.level,
            "step": snapshot.step,
            "obs_dim": snapshot.obs_dim,
            "action_dim": snapshot.action_dim,
            "config": snapshot.config_json,
            "prng_key_typed": snapshot.key_typed,
            "trees": {
                "params": params_tree,
                "obs_norm": obs_norm_tree,
                "popart_state": popart_tree,
            },
            "opt_state_leaves": opt_leaves,
            "array_keys": sorted(arrays.keys()),
        }
        if snapshot.extra_meta_json is not None:
            meta["extra_meta"] = snapshot.extra_meta_json
        required_features: list[str] = []
        if mup_base_width_from_meta(meta) is not None:
            required_features.append("mup_base_width")
        if encoder_rmsnorm_silu_from_meta(meta):
            required_features.append("use_encoder_rmsnorm_silu")
        if enemy_qk_norm_gate_from_meta(meta):
            required_features.append("use_enemy_qk_norm_gate")
        if enemy_ste_top1_from_meta(meta):
            required_features.append("use_enemy_ste_top1")
        if scale_enemy_slot_features_from_meta(meta):
            required_features.append("scale_enemy_slot_features")
        meta["required_features"] = required_features

        with (tmp_dir / WEIGHTS_NAME).open("wb") as wf:
            np.savez(wf, **cast(Any, arrays))
        (tmp_dir / META_NAME).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _atomic_replace_dir(tmp_dir, target)
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return target


class AsyncCheckpointWriter:
    """Single-worker background checkpoint writer with batched main-thread D2H snapshots.

    Captures JAX arrays on the calling thread via one batched ``jax.device_get`` so donated
    GPU buffers can be reused immediately, then runs ``np.savez``, ``meta.json`` formatting,
    and atomic directory replacement off the main thread.
    """

    def __init__(self) -> None:
        self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="core-ckpt-writer",
        )
        self._pending: list[Future[Path]] = []

    def _drain_completed(self) -> None:
        still_running: list[Future[Path]] = []
        for fut in self._pending:
            if fut.done():
                fut.result()
            else:
                still_running.append(fut)
        self._pending = still_running

    def submit(self, write_fn: Callable[[], Path]) -> Future[Path]:
        """Submit a pure-CPU checkpoint write callable to the background worker."""
        if self._executor is None:
            raise RuntimeError("AsyncCheckpointWriter is already closed")
        self._drain_completed()
        fut = self._executor.submit(write_fn)
        self._pending.append(fut)
        return fut

    def save_core_checkpoint(
        self,
        path: Path,
        train_state: TrainState,
        *,
        level: str,
        obs_dim: int,
        action_dim: int,
        config: Any,
        step: int,
        prng_key: jax.Array,
        extra_meta: dict[str, Any] | None = None,
    ) -> Future[Path]:
        """Snapshot ``train_state`` on the calling thread and write atomically in the background."""
        snapshot = _snapshot_core_checkpoint(
            train_state,
            level=level,
            obs_dim=obs_dim,
            action_dim=action_dim,
            config=config,
            step=step,
            prng_key=prng_key,
            extra_meta=extra_meta,
            copy_host=True,
        )
        target = Path(path)
        return self.submit(lambda: _write_core_checkpoint_snapshot(target, snapshot))

    def flush(self) -> None:
        """Block until all queued background checkpoint writes complete and re-raise any error."""
        pending = self._pending
        self._pending = []
        first_exc: BaseException | None = None
        for fut in pending:
            try:
                fut.result()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc

    def close(self) -> None:
        """Flush all pending checkpoint writes and shut down the background worker thread."""
        try:
            self.flush()
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None

    def __enter__(self) -> AsyncCheckpointWriter:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


def _link_or_copy_checkpoint_file(src: str, dst: str) -> str:
    """Hardlink immutable binary weight archives while copying small metadata files."""
    if Path(src).name == WEIGHTS_NAME:
        try:
            os.link(src, dst)
            return dst
        except OSError:
            pass
    return shutil.copy2(src, dst)


def clone_core_checkpoint_dir(src_dir: Path, dst_dir: Path) -> Path:
    """Atomically clone an existing checkpoint directory to ``dst_dir`` without re-serializing."""
    src = Path(src_dir)
    target = Path(dst_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = target.parent / f".{target.name}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        shutil.copytree(src, tmp_dir, symlinks=False, copy_function=_link_or_copy_checkpoint_file)
        _atomic_replace_dir(tmp_dir, target)
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return target


def save_core_checkpoint(
    path: Path,
    train_state: TrainState,
    *,
    level: str,
    obs_dim: int,
    action_dim: int,
    config: Any,
    step: int,
    prng_key: jax.Array,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Atomically save a versioned, pickle-free unified-core training checkpoint directory."""
    snapshot = _snapshot_core_checkpoint(
        train_state,
        level=level,
        obs_dim=obs_dim,
        action_dim=action_dim,
        config=config,
        step=step,
        prng_key=prng_key,
        extra_meta=extra_meta,
        copy_host=False,
    )
    return _write_core_checkpoint_snapshot(Path(path), snapshot)


def _validate_resume_arch_config(
    meta: Mapping[str, Any],
    expected_config: Any,
    path: Path,
) -> None:
    """Validate that architecture settings in ``expected_config`` match checkpoint ``meta``."""
    mismatches: list[str] = []
    ckpt_qk = enemy_qk_norm_gate_from_meta(meta)
    exp_qk = bool(getattr(expected_config, "use_enemy_qk_norm_gate", False))
    if ckpt_qk != exp_qk:
        mismatches.append(f"use_enemy_qk_norm_gate (checkpoint={ckpt_qk}, active={exp_qk})")
    ckpt_ste = enemy_ste_top1_from_meta(meta)
    exp_ste = bool(getattr(expected_config, "use_enemy_ste_top1", False))
    if ckpt_ste != exp_ste:
        mismatches.append(f"use_enemy_ste_top1 (checkpoint={ckpt_ste}, active={exp_ste})")
    ckpt_scale = scale_enemy_slot_features_from_meta(meta)
    exp_scale = bool(getattr(expected_config, "scale_enemy_slot_features", False))
    if ckpt_scale != exp_scale:
        mismatches.append(f"scale_enemy_slot_features (checkpoint={ckpt_scale}, active={exp_scale})")
    ckpt_rms = encoder_rmsnorm_silu_from_meta(meta)
    exp_rms = bool(getattr(expected_config, "use_encoder_rmsnorm_silu", False))
    if ckpt_rms != exp_rms:
        mismatches.append(f"use_encoder_rmsnorm_silu (checkpoint={ckpt_rms}, active={exp_rms})")
    ckpt_mup = mup_base_width_from_meta(meta)
    exp_mup_raw = getattr(expected_config, "mup_base_width", None)
    exp_mup = int(exp_mup_raw) if isinstance(exp_mup_raw, int) and not isinstance(exp_mup_raw, bool) else None
    if ckpt_mup != exp_mup:
        mismatches.append(f"mup_base_width (checkpoint={ckpt_mup}, active={exp_mup})")
    if mismatches:
        raise ValueError(f"Checkpoint architecture mismatch on resume ({path}): {', '.join(mismatches)}")


def load_core_checkpoint(
    path: Path,
    template_train_state: TrainState,
    *,
    allow_obs_pad: int = 0,
    expected_config: Any | None = None,
) -> LoadedCoreCheckpoint:
    """Load a full checkpoint into ``template_train_state`` for exact resume.

    When ``allow_obs_pad > 0`` and the checkpoint's ``enc_w1`` / ``obs_norm`` are narrower than
    ``template_train_state`` by exactly ``allow_obs_pad`` trailing observation channels (for
    example resuming a standalone Level-1 checkpoint into ``include_l2_order=True``), appends
    zero-initialized rows to ``enc_w1``, pads ``obs_norm`` with ``mean=0, var=1``, and resets
    ``opt_state`` cleanly from ``template_train_state``.
    """
    if allow_obs_pad < 0:
        raise ValueError(f"allow_obs_pad must be >= 0, got {allow_obs_pad}")
    ckpt_dir = Path(path)
    meta = _read_checkpoint_meta(ckpt_dir)
    if expected_config is not None:
        _validate_resume_arch_config(meta, expected_config, ckpt_dir)

    with np.load(ckpt_dir / WEIGHTS_NAME, allow_pickle=False) as archive:
        trees = meta["trees"]
        params = cast(ActorCriticParams, _deserialize_tree(trees["params"], archive))
        _validate_policy_params_metadata(params, meta, ckpt_dir)
        tmpl_ls = template_train_state.params.pi_log_std
        if (params.pi_log_std is None) != (tmpl_ls is None) or (
            params.pi_log_std is not None and tmpl_ls is not None and params.pi_log_std.shape != tmpl_ls.shape
        ):
            raise ValueError(
                f"Checkpoint pi_log_std shape {None if params.pi_log_std is None else tuple(params.pi_log_std.shape)} "
                f"does not match template {None if tmpl_ls is None else tuple(tmpl_ls.shape)}: {ckpt_dir}"
            )
        tmpl_attn = template_train_state.params.enemy_attn
        if (params.enemy_attn is None) != (tmpl_attn is None):
            raise ValueError(
                f"Checkpoint enemy_attn presence ({params.enemy_attn is not None}) "
                f"does not match template ({tmpl_attn is not None}): {ckpt_dir}"
            )
        if (
            params.enemy_attn is not None
            and tmpl_attn is not None
            and (params.enemy_attn.gate_w is None) != (tmpl_attn.gate_w is None)
        ):
            raise ValueError(
                f"Checkpoint enemy_attn gate_w presence ({params.enemy_attn.gate_w is not None}) "
                f"does not match template ({tmpl_attn.gate_w is not None}): {ckpt_dir}"
            )
        obs_stats = cast(RunningStats, _deserialize_tree(trees["obs_norm"], archive))
        popart_state = cast(PopArtState, _deserialize_tree(trees["popart_state"], archive))
        ckpt_obs_dim = int(params.enc_w1.shape[0])
        tmpl_obs_dim = int(template_train_state.params.enc_w1.shape[0])
        if allow_obs_pad > 0 and ckpt_obs_dim + allow_obs_pad == tmpl_obs_dim:
            pad_rows = jnp.zeros((allow_obs_pad, int(params.enc_w1.shape[1])), dtype=params.enc_w1.dtype)
            params = params._replace(enc_w1=jnp.concatenate([params.enc_w1, pad_rows], axis=0))
            obs_stats = RunningStats(
                mean=jnp.concatenate([obs_stats.mean, jnp.zeros((allow_obs_pad,), dtype=jnp.float32)], axis=0),
                var=jnp.concatenate([obs_stats.var, jnp.ones((allow_obs_pad,), dtype=jnp.float32)], axis=0),
                count=obs_stats.count,
            )
            opt_state = jax.tree.map(
                lambda x: jnp.array(x, copy=True) if isinstance(x, jax.Array) else x,
                template_train_state.opt_state,
            )
        else:
            opt_state = _restore_flat_leaves(template_train_state.opt_state, meta["opt_state_leaves"], archive)
        key_arr = np.asarray(archive["prng_key"], dtype=np.uint32)

    key_jnp = jnp.array(key_arr, dtype=jnp.uint32, copy=True)
    prng_key = jax.random.wrap_key_data(key_jnp) if bool(meta.get("prng_key_typed", False)) else key_jnp
    step = int(meta["step"])
    carry_cloned = jax.tree.map(
        lambda x: jnp.array(x, copy=True) if isinstance(x, jax.Array) else x,
        template_train_state.carry,
    )
    restored_state = TrainState(
        params=params,
        opt_state=opt_state,
        obs_stats=obs_stats,
        popart_state=popart_state,
        carry=carry_cloned,
        step=jnp.int32(step),
    )
    return LoadedCoreCheckpoint(
        train_state=restored_state,
        prng_key=prng_key,
        step=step,
        meta=meta,
    )


def _select_policy_action(
    pi_raw_b: jax.Array,
    log_std: jax.Array | None,
    *,
    action_dist: str,
    binary_action_indices: tuple[int, ...] = (),
    categorical_action_slices: tuple[tuple[int, int], ...] = (),
    categorical_masks: tuple[jax.Array | None, ...] = (),
    deterministic: bool,
    key: PRNGKey | None,
) -> jax.Array:
    """Decode raw actor head output into a deterministic or sampled batched action."""
    if not deterministic and key is None:
        raise ValueError("key must be provided when deterministic=False")
    if action_dist == "hybrid_bernoulli":
        matched_masks = tuple(
            m if (m is not None and int(m.shape[-1]) == (end - start)) else None
            for (start, end), m in zip(categorical_action_slices, categorical_masks, strict=False)
        )
        if deterministic:
            return hybrid_bernoulli_mode(
                pi_raw_b,
                binary_action_indices,
                categorical_slices=categorical_action_slices,
                categorical_masks=matched_masks,
            )
        if log_std is None:
            raise ValueError("hybrid_bernoulli policy requires continuous pi_log_std for sampling")
        assert key is not None
        act_b, _, _ = hybrid_bernoulli_sample_with_raw(
            key,
            pi_raw_b,
            log_std.astype(jnp.float32),
            binary_action_indices,
            categorical_slices=categorical_action_slices,
            categorical_masks=matched_masks,
        )
        return act_b
    if action_dist == "beta":
        a_raw, b_raw = jnp.split(pi_raw_b, 2, axis=-1)
        alpha = jax.nn.softplus(a_raw) + 1.0
        beta = jax.nn.softplus(b_raw) + 1.0
        u = (alpha / (alpha + beta)) if deterministic else beta_sample(cast(PRNGKey, key), alpha, beta)
        return jnp.float32(2.0) * u - jnp.float32(1.0)
    if log_std is None:
        out = (
            jnp.argmax(pi_raw_b, axis=-1)
            if deterministic
            else jax.random.categorical(cast(PRNGKey, key), pi_raw_b, axis=-1)
        )
        return out.astype(jnp.int32)
    if deterministic:
        return tanh_gaussian_mode(pi_raw_b)
    ls = jnp.broadcast_to(log_std.astype(jnp.float32), pi_raw_b.shape)
    act_b, _ = tanh_gaussian_sample(cast(PRNGKey, key), pi_raw_b, ls)
    return act_b


def _make_policy_act_fn(
    params: ActorCriticParams,
    obs_norm: RunningStats,
    meta: dict[str, Any],
) -> Callable[..., tuple[jax.Array, jax.Array, jax.Array]]:
    """Build the pure-JAX standalone inference closure for a loaded policy bundle."""
    cfg = meta.get("config", {}) if isinstance(meta.get("config"), dict) else {}
    obs_dim = int(meta["obs_dim"])
    hidden_dim = int(params.enc_b1.shape[0])
    use_obs_norm = bool(cfg.get("use_obs_norm", True))
    obs_clip = float(cfg.get("obs_clip", 10.0))
    obs_min_std = obs_min_std_from_meta(meta)
    action_dist = action_dist_from_meta(meta)
    binary_action_indices = binary_action_indices_from_meta(meta)
    categorical_action_slices = categorical_action_slices_from_meta(meta)
    enemy_set_k, enemy_slot_dim, enemy_set_start = enemy_set_spec_from_meta(meta)
    use_enemy_qk_norm_gate = enemy_qk_norm_gate_from_meta(meta)
    use_enemy_ste_top1 = enemy_ste_top1_from_meta(meta)
    scale_enemy_slot_features = scale_enemy_slot_features_from_meta(meta)
    use_encoder_rmsnorm_silu = encoder_rmsnorm_silu_from_meta(meta)
    mup_base_width = mup_base_width_from_meta(meta)
    readout_scale = mup_readout_scale(hidden_dim, mup_base_width)
    gru = GRUCellBlock(hidden_size=hidden_dim)

    def _act_fn(
        obs: jax.Array,
        hidden: jax.Array | None = None,
        *,
        key: PRNGKey | None = None,
        prev_done: jax.Array | None = None,
        deterministic: bool = True,
        categorical_masks: tuple[jax.Array | None, ...] = (),
        enemy_slots: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        unbatched = obs.ndim == 1
        obs_b = obs[None, :] if unbatched else obs
        batch_size = int(obs_b.shape[0])
        flat_obs = obs_b.reshape((batch_size, obs_dim))
        normed = normalize_actor_critic_obs(
            flat_obs,
            obs_norm,
            use_obs_norm=use_obs_norm,
            obs_clip=obs_clip,
            obs_min_std=obs_min_std,
            enemy_set_k=enemy_set_k,
            enemy_slot_dim=enemy_slot_dim,
            enemy_set_start=enemy_set_start,
        )

        hidden_b = (
            init_gru_carry(batch_size, hidden_dim, jnp.float32)
            if hidden is None
            else (hidden[None, :] if unbatched and hidden.ndim == 1 else hidden)
        )
        done_b = (
            jnp.zeros((batch_size,), dtype=jnp.bool_)
            if prev_done is None
            else (prev_done[None] if unbatched and prev_done.ndim == 0 else prev_done.astype(jnp.bool_))
        )
        slots_b = (
            None
            if enemy_slots is None
            else (enemy_slots[None, ...] if unbatched and enemy_slots.ndim == 2 else enemy_slots)
        )

        enc = encode_actor_critic_obs(
            params,
            normed,
            enemy_set_k=enemy_set_k,
            enemy_slot_dim=enemy_slot_dim,
            enemy_set_start=enemy_set_start,
            enemy_slots_override=slots_b,
            use_enemy_qk_norm_gate=use_enemy_qk_norm_gate,
            use_encoder_rmsnorm_silu=use_encoder_rmsnorm_silu,
            scale_enemy_slot_features=scale_enemy_slot_features,
            use_enemy_ste_top1=use_enemy_ste_top1,
        )
        next_hidden_b, feat_b = cast(tuple[jax.Array, jax.Array], gru.apply(params.gru, hidden_b, enc, done_b))
        pi_proj_b = feat_b @ params.pi_w
        if mup_base_width is not None:
            pi_proj_b = pi_proj_b * jnp.asarray(readout_scale, dtype=pi_proj_b.dtype)
        pi_raw_b = (pi_proj_b + params.pi_b).astype(jnp.float32)
        act_b = _select_policy_action(
            pi_raw_b,
            params.pi_log_std,
            action_dist=action_dist,
            binary_action_indices=binary_action_indices,
            categorical_action_slices=categorical_action_slices,
            categorical_masks=categorical_masks,
            deterministic=deterministic,
            key=key,
        )
        if unbatched:
            return act_b[0], next_hidden_b[0], pi_raw_b[0]
        return act_b, next_hidden_b, pi_raw_b

    return _act_fn


def load_core_policy(path: Path) -> LoadedCorePolicy:
    """Load a standalone policy bundle for inference without optimizer state or templates."""
    ckpt_dir = Path(path)
    meta = _read_checkpoint_meta(ckpt_dir)

    with np.load(ckpt_dir / WEIGHTS_NAME, allow_pickle=False) as archive:
        trees = meta["trees"]
        params = cast(ActorCriticParams, _deserialize_tree(trees["params"], archive))
        _validate_policy_params_metadata(params, meta, ckpt_dir)
        obs_norm = cast(RunningStats, _deserialize_tree(trees["obs_norm"], archive))
        popart_state = cast(PopArtState, _deserialize_tree(trees["popart_state"], archive))

    return LoadedCorePolicy(
        params=params,
        obs_norm=obs_norm,
        popart_state=popart_state,
        meta=meta,
        act_fn=_make_policy_act_fn(params, obs_norm, meta),
    )


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "META_NAME",
    "POLICY_VERSION",
    "SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS",
    "WEIGHTS_NAME",
    "AsyncCheckpointWriter",
    "LoadedCoreCheckpoint",
    "LoadedCorePolicy",
    "action_dist_from_meta",
    "binary_action_indices_from_meta",
    "categorical_action_slices_from_meta",
    "compute_checkpoint_digest",
    "encoder_rmsnorm_silu_from_meta",
    "enemy_qk_norm_gate_from_meta",
    "enemy_set_spec_from_meta",
    "enemy_ste_top1_from_meta",
    "load_core_checkpoint",
    "load_core_policy",
    "mup_base_width_from_meta",
    "save_core_checkpoint",
    "scale_enemy_slot_features_from_meta",
]
