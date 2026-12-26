"""Pure-JAX server-plugin extension hook API for the unified simulator core.

Provides immutable extension declarations (``PluginExtensionSpec``), version-checked
server profiles (``ServerProfile``), a PyTree state container (``ExtensionState``),
and deterministic branchless hook runners covering the lifecycle points used by
co-op server gameplay plugins (round start, per-tick timers, damage, death, spawn).

When no extensions are enabled (``extensions=()``), ``SimState.ext_state`` stays
``None`` and callers take an exact zero-overhead fast path with zero extra arrays,
RNG splits, or XLA operations.

This module performs no JAX array allocation at import time and uses strictly
32-bit or narrower numeric dtypes (``float32``, ``int32``, ``int16``, ``int8``, ``bool``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core.state import (
    AgentState,
    SimConfig,
    SimState,
    SimStaticTables,
)

SettingValue = float | int | bool
SettingsMap = Mapping[str, SettingValue]

# Supported plugin lifecycle hook names.
VALID_EXTENSION_HOOKS: Final[frozenset[str]] = frozenset(
    {
        "state_init",
        "on_round_start",
        "on_tick",
        "on_damage",
        "on_death",
        "on_spawn",
    }
)


@dataclass(frozen=True, slots=True)
class HookContext:
    """Read-only map tables, config, and per-plugin settings passed to every hook."""

    tables: SimStaticTables
    config: SimConfig
    settings: SettingsMap


class DamageEvent(NamedTuple):
    """Per-agent and cache damage payload passed to ``on_damage`` hooks.

    Hooks may return a modified ``DamageEvent`` (for example scaling ``damage`` for
    mitigation/amplification or zeroing ``cache_damage`` during a counterattack).
    """

    damage: jax.Array  # float32[B, A]  total incoming agent damage (modifiable)
    bullet_damage: jax.Array  # float32[B, A]  raw bullet damage dealt this tick
    blast_damage: jax.Array  # float32[B, A]  raw blast and fire DoT damage this tick
    cache_damage: jax.Array  # float32[B]  incoming cache damage (modifiable)
    pre_health: jax.Array  # float32[B, A]  agent health before ballistics and explosives
    team_damage: jax.Array  # float32[B, A]  friendly-fire bullet damage dealt per attacker
    damage_dealt: jax.Array  # float32[B, A]  bullet damage dealt per attacker


class DeathEvent(NamedTuple):
    """Per-tick death payload passed to ``on_death`` hooks."""

    died: jax.Array  # bool[B, A]  True for agents transitioning alive -> dead this tick
    bullet_kills: jax.Array  # int32[B, A]  bullet kill credit per attacker this tick
    bullet_damage: jax.Array  # float32[B, A]  raw bullet damage taken this tick
    blast_damage: jax.Array  # float32[B, A]  raw blast and fire damage taken this tick


class SpawnEvent(NamedTuple):
    """Per-tick spawn and respawn payload passed to ``on_spawn`` hooks."""

    spawned: jax.Array  # bool[B, A]  True for agents spawned or respawned this tick
    is_round_start: jax.Array  # bool[B]  True during round reset, False on mid-round respawn
    stage: jax.Array  # int16[B]  active objective stage index
    counterattack: jax.Array  # bool[B]  True while a counterattack is active


class TickEvent(NamedTuple):
    """Per-tick event summary passed to ``on_tick`` hooks for timers and sweeps."""

    tick: jax.Array  # int32[B]  tick index before incrementing
    dt: float  # static tick duration in seconds
    active_lane: jax.Array  # bool[B]  True for lanes not already terminal
    stage_captured: jax.Array  # bool[B]  True when the objective stage advanced this tick
    cache_damage: jax.Array  # float32[B]  effective cache damage after on_damage hooks
    fired: jax.Array  # bool[B, A]  True for agents that discharged a weapon this tick


StateInitFn = Callable[[jax.Array, int, HookContext], Any]
RoundStartHookFn = Callable[[jax.Array, SimState, Any, HookContext], tuple[SimState, Any]]
TickHookFn = Callable[[jax.Array, SimState, Any, TickEvent, HookContext], tuple[SimState, Any]]
DamageHookFn = Callable[[jax.Array, SimState, Any, DamageEvent, HookContext], tuple[DamageEvent, Any]]
DeathHookFn = Callable[[jax.Array, SimState, Any, DeathEvent, HookContext], tuple[SimState, Any]]
SpawnHookFn = Callable[[jax.Array, SimState, Any, SpawnEvent, HookContext], tuple[SimState, Any]]


class ExtensionState(NamedTuple):
    """PyTree container storing per-extension mutable state in registration order.

    Each element of ``states`` may be any JAX PyTree (dict, tuple, NamedTuple, array)
    or ``None`` for stateless plugins. When no extensions are enabled, callers leave
    ``SimState.ext_state`` as ``None`` (or ``ExtensionState(states=())``) for zero
    memory and compute overhead.
    """

    states: tuple[Any, ...] = ()


@dataclass(frozen=True, slots=True)
class PluginExtensionSpec:
    """Immutable metadata and pure-JAX callback table for a server-plugin extension.

    Callbacks must be pure JAX functions free of Python control flow on traced arrays,
    ``while_loop``, ``lax.cond``, nested ``jax.jit``, host callbacks, and 64-bit dtypes.
    """

    name: str
    version: str
    hooks: tuple[str, ...] = ()
    default_settings: SettingsMap = field(default_factory=dict)
    state_init: StateInitFn | None = None
    on_round_start: RoundStartHookFn | None = None
    on_tick: TickHookFn | None = None
    on_damage: DamageHookFn | None = None
    on_death: DeathHookFn | None = None
    on_spawn: SpawnHookFn | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("PluginExtensionSpec.name must be non-empty")
        if not self.version:
            raise ValueError("PluginExtensionSpec.version must be non-empty")
        unknown = [hook for hook in self.hooks if hook not in VALID_EXTENSION_HOOKS]
        if unknown:
            raise ValueError(f"PluginExtensionSpec {self.name!r} declared unknown hooks: {unknown}")
        if not isinstance(self.default_settings, MappingProxyType):
            object.__setattr__(self, "default_settings", MappingProxyType(dict(self.default_settings)))

    def __hash__(self) -> int:
        return hash(
            (
                self.name,
                self.version,
                self.hooks,
                tuple(sorted(self.default_settings.items())),
                self.state_init,
                self.on_round_start,
                self.on_tick,
                self.on_damage,
                self.on_death,
                self.on_spawn,
            )
        )


@dataclass(frozen=True, slots=True)
class ServerProfile:
    """Immutable server plugin profile pairing extensions with expected plugin versions."""

    name: str
    extensions: tuple[PluginExtensionSpec, ...] = ()
    expected_versions: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ServerProfile.name must be non-empty")
        seen: set[str] = set()
        merged: dict[str, str] = {}
        for ext in self.extensions:
            if ext.name in seen:
                raise ValueError(f"Duplicate extension name {ext.name!r} in ServerProfile {self.name!r}")
            seen.add(ext.name)
            merged[ext.name] = ext.version
        # Explicit expected_versions entries supplement or override extension versions.
        for plugin_name, version in self.expected_versions.items():
            merged[plugin_name] = version
        object.__setattr__(self, "expected_versions", MappingProxyType(merged))

    def __hash__(self) -> int:
        return hash((self.name, self.extensions, tuple(sorted(self.expected_versions.items()))))

    def verify_versions(self, installed: Mapping[str, str]) -> list[str]:
        """Return mismatch descriptions for missing or wrong-version installed plugins.

        Checks every entry in ``expected_versions`` in sorted order and returns an
        empty list when all expected plugins match exactly.
        """
        mismatches: list[str] = []
        for plugin_name in sorted(self.expected_versions):
            expected = self.expected_versions[plugin_name]
            actual = installed.get(plugin_name)
            if actual is None:
                mismatches.append(f"missing plugin {plugin_name!r}: expected version {expected!r}")
            elif actual != expected:
                mismatches.append(f"plugin {plugin_name!r} version mismatch: expected {expected!r}, got {actual!r}")
        return mismatches


@dataclass(frozen=True, slots=True)
class ComposedExtensions:
    """Validated ordered tuple of extensions with precomputed hook presence flags."""

    extensions: tuple[PluginExtensionSpec, ...] = ()
    has_state_init: bool = False
    has_on_round_start: bool = False
    has_on_tick: bool = False
    has_on_damage: bool = False
    has_on_death: bool = False
    has_on_spawn: bool = False

    @property
    def is_empty(self) -> bool:
        """Return ``True`` when no extensions are registered."""
        return len(self.extensions) == 0


def compose_extensions(
    extensions: tuple[PluginExtensionSpec, ...] | ComposedExtensions,
) -> ComposedExtensions:
    """Validate and bundle extensions into a deterministic execution order."""
    if isinstance(extensions, ComposedExtensions):
        return extensions
    if not extensions:
        return ComposedExtensions()
    ext_tuple = tuple(extensions)
    seen: set[str] = set()
    for ext in ext_tuple:
        if ext.name in seen:
            raise ValueError(f"Duplicate extension name {ext.name!r} in composed extensions")
        seen.add(ext.name)
    return ComposedExtensions(
        extensions=ext_tuple,
        has_state_init=any(ext.state_init is not None for ext in ext_tuple),
        has_on_round_start=any(ext.on_round_start is not None for ext in ext_tuple),
        has_on_tick=any(ext.on_tick is not None for ext in ext_tuple),
        has_on_damage=any(ext.on_damage is not None for ext in ext_tuple),
        has_on_death=any(ext.on_death is not None for ext in ext_tuple),
        has_on_spawn=any(ext.on_spawn is not None for ext in ext_tuple),
    )


def extension_state_by_name(
    ext_state: ExtensionState | None,
    extensions: tuple[PluginExtensionSpec, ...] | ComposedExtensions,
    name: str,
) -> Any:
    """Return the per-extension state slot matching ``name``."""
    composed = compose_extensions(extensions)
    for idx, ext in enumerate(composed.extensions):
        if ext.name == name:
            if ext_state is None or idx >= len(ext_state.states):
                return None
            return ext_state.states[idx]
    raise KeyError(f"Extension {name!r} not found in composed extensions")


def _unpack_slots(ext_state: ExtensionState | None, count: int) -> list[Any]:
    """Extract a mutable list of length ``count`` from ``ext_state``."""
    if ext_state is None:
        return [None] * count
    if len(ext_state.states) != count:
        raise ValueError(f"ExtensionState length {len(ext_state.states)} does not match {count} extensions")
    return list(ext_state.states)


def init_extension_state(
    extensions: tuple[PluginExtensionSpec, ...] | ComposedExtensions,
    key: jax.Array,
    batch_size: int,
    *,
    config: SimConfig,
    tables: SimStaticTables,
) -> ExtensionState | None:
    """Initialize per-extension state PyTrees in registration order.

    Returns ``None`` when ``extensions`` is empty so stock runs allocate no extra state.
    """
    composed = compose_extensions(extensions)
    if composed.is_empty:
        return None
    active_indices = [i for i, ext in enumerate(composed.extensions) if ext.state_init is not None]
    slots: list[Any] = [None] * len(composed.extensions)
    if active_indices:
        subkeys = jax.random.split(key, len(active_indices))
        for subkey, idx in zip(subkeys, active_indices, strict=True):
            ext = composed.extensions[idx]
            fn = ext.state_init
            if fn is not None:
                ctx = HookContext(tables=tables, config=config, settings=ext.default_settings)
                slots[idx] = fn(subkey, batch_size, ctx)
    return ExtensionState(states=tuple(slots))


def ensure_extension_state(
    ext_state: ExtensionState | None,
    extensions: tuple[PluginExtensionSpec, ...] | ComposedExtensions,
    key: jax.Array,
    batch_size: int,
    *,
    config: SimConfig,
    tables: SimStaticTables,
) -> ExtensionState | None:
    """Return ``ext_state`` if already initialized, otherwise allocate via ``init_extension_state``."""
    composed = compose_extensions(extensions)
    if composed.is_empty:
        return None
    if ext_state is not None:
        if len(ext_state.states) != len(composed.extensions):
            raise ValueError(
                f"ExtensionState length {len(ext_state.states)} does not match {len(composed.extensions)} extensions"
            )
        return ext_state
    return init_extension_state(composed, key, batch_size, config=config, tables=tables)


def run_on_round_start(
    extensions: tuple[PluginExtensionSpec, ...] | ComposedExtensions,
    key: jax.Array,
    state: SimState,
    ext_state: ExtensionState | None,
    *,
    tables: SimStaticTables,
    config: SimConfig,
) -> tuple[SimState, ExtensionState | None]:
    """Run all enabled ``on_round_start`` hooks in deterministic registration order."""
    composed = compose_extensions(extensions)
    if not composed.has_on_round_start:
        return state, ext_state
    active_indices = [i for i, ext in enumerate(composed.extensions) if ext.on_round_start is not None]
    slots = _unpack_slots(ext_state, len(composed.extensions))
    subkeys = jax.random.split(key, len(active_indices))
    cur_state = state
    for subkey, idx in zip(subkeys, active_indices, strict=True):
        ext = composed.extensions[idx]
        fn = ext.on_round_start
        if fn is not None:
            ctx = HookContext(tables=tables, config=config, settings=ext.default_settings)
            cur_state, slots[idx] = fn(subkey, cur_state, slots[idx], ctx)
    return cur_state, ExtensionState(states=tuple(slots))


def run_on_damage(
    extensions: tuple[PluginExtensionSpec, ...] | ComposedExtensions,
    key: jax.Array,
    state: SimState,
    event: DamageEvent,
    ext_state: ExtensionState | None,
    *,
    tables: SimStaticTables,
    config: SimConfig,
) -> tuple[DamageEvent, ExtensionState | None]:
    """Run all enabled ``on_damage`` hooks in deterministic registration order."""
    composed = compose_extensions(extensions)
    if not composed.has_on_damage:
        return event, ext_state
    active_indices = [i for i, ext in enumerate(composed.extensions) if ext.on_damage is not None]
    slots = _unpack_slots(ext_state, len(composed.extensions))
    subkeys = jax.random.split(key, len(active_indices))
    cur_event = event
    for subkey, idx in zip(subkeys, active_indices, strict=True):
        ext = composed.extensions[idx]
        fn = ext.on_damage
        if fn is not None:
            ctx = HookContext(tables=tables, config=config, settings=ext.default_settings)
            cur_event, slots[idx] = fn(subkey, state, slots[idx], cur_event, ctx)
    return cur_event, ExtensionState(states=tuple(slots))


def run_on_death(
    extensions: tuple[PluginExtensionSpec, ...] | ComposedExtensions,
    key: jax.Array,
    state: SimState,
    event: DeathEvent,
    ext_state: ExtensionState | None,
    *,
    tables: SimStaticTables,
    config: SimConfig,
) -> tuple[SimState, ExtensionState | None]:
    """Run all enabled ``on_death`` hooks in deterministic registration order."""
    composed = compose_extensions(extensions)
    if not composed.has_on_death:
        return state, ext_state
    active_indices = [i for i, ext in enumerate(composed.extensions) if ext.on_death is not None]
    slots = _unpack_slots(ext_state, len(composed.extensions))
    subkeys = jax.random.split(key, len(active_indices))
    cur_state = state
    for subkey, idx in zip(subkeys, active_indices, strict=True):
        ext = composed.extensions[idx]
        fn = ext.on_death
        if fn is not None:
            ctx = HookContext(tables=tables, config=config, settings=ext.default_settings)
            cur_state, slots[idx] = fn(subkey, cur_state, slots[idx], event, ctx)
    return cur_state, ExtensionState(states=tuple(slots))


def run_on_spawn(
    extensions: tuple[PluginExtensionSpec, ...] | ComposedExtensions,
    key: jax.Array,
    state: SimState,
    event: SpawnEvent,
    ext_state: ExtensionState | None,
    *,
    tables: SimStaticTables,
    config: SimConfig,
) -> tuple[SimState, ExtensionState | None]:
    """Run all enabled ``on_spawn`` hooks in deterministic registration order."""
    composed = compose_extensions(extensions)
    if not composed.has_on_spawn:
        return state, ext_state
    active_indices = [i for i, ext in enumerate(composed.extensions) if ext.on_spawn is not None]
    slots = _unpack_slots(ext_state, len(composed.extensions))
    subkeys = jax.random.split(key, len(active_indices))
    cur_state = state
    for subkey, idx in zip(subkeys, active_indices, strict=True):
        ext = composed.extensions[idx]
        fn = ext.on_spawn
        if fn is not None:
            ctx = HookContext(tables=tables, config=config, settings=ext.default_settings)
            cur_state, slots[idx] = fn(subkey, cur_state, slots[idx], event, ctx)
    return cur_state, ExtensionState(states=tuple(slots))


def run_on_tick(
    extensions: tuple[PluginExtensionSpec, ...] | ComposedExtensions,
    key: jax.Array,
    state: SimState,
    event: TickEvent,
    ext_state: ExtensionState | None,
    *,
    tables: SimStaticTables,
    config: SimConfig,
) -> tuple[SimState, ExtensionState | None]:
    """Run all enabled ``on_tick`` hooks in deterministic registration order."""
    composed = compose_extensions(extensions)
    if not composed.has_on_tick:
        return state, ext_state
    active_indices = [i for i, ext in enumerate(composed.extensions) if ext.on_tick is not None]
    slots = _unpack_slots(ext_state, len(composed.extensions))
    subkeys = jax.random.split(key, len(active_indices))
    cur_state = state
    for subkey, idx in zip(subkeys, active_indices, strict=True):
        ext = composed.extensions[idx]
        fn = ext.on_tick
        if fn is not None:
            ctx = HookContext(tables=tables, config=config, settings=ext.default_settings)
            cur_state, slots[idx] = fn(subkey, cur_state, slots[idx], event, ctx)
    return cur_state, ExtensionState(states=tuple(slots))


def apply_damage_event(
    agents: AgentState,
    event: DamageEvent,
    *,
    orig_total_damage: jax.Array,
    pre_alive: jax.Array,
) -> AgentState:
    """Reconcile modified ``DamageEvent.damage`` onto ``agents.health`` and ``agents.alive``.

    Leaves agents whose total damage was unchanged by ``on_damage`` hooks untouched.
    """
    final_damage = jnp.maximum(event.damage.astype(jnp.float32), jnp.float32(0.0))
    orig_damage = orig_total_damage.astype(jnp.float32)
    changed = final_damage != orig_damage
    reconciled_hp = jnp.clip(
        event.pre_health.astype(jnp.float32) - final_damage,
        jnp.float32(0.0),
        jnp.float32(FULL_HEALTH),
    )
    can_update = changed & pre_alive & agents.active_mask
    next_health = jnp.where(can_update, reconciled_hp, agents.health)
    next_alive = jnp.where(can_update, reconciled_hp > jnp.float32(0.0), agents.alive)
    return agents._replace(health=next_health, alive=next_alive)


__all__ = [
    "VALID_EXTENSION_HOOKS",
    "ComposedExtensions",
    "DamageEvent",
    "DamageHookFn",
    "DeathEvent",
    "DeathHookFn",
    "ExtensionState",
    "HookContext",
    "PluginExtensionSpec",
    "RoundStartHookFn",
    "ServerProfile",
    "SettingValue",
    "SettingsMap",
    "SpawnEvent",
    "SpawnHookFn",
    "StateInitFn",
    "TickEvent",
    "TickHookFn",
    "apply_damage_event",
    "compose_extensions",
    "ensure_extension_state",
    "extension_state_by_name",
    "init_extension_state",
    "run_on_damage",
    "run_on_death",
    "run_on_round_start",
    "run_on_spawn",
    "run_on_tick",
]
