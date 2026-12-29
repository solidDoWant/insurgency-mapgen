"""Compiled-loop caches, hoisted `jax.jit` wrappers, `DeviceState` and hook protocols for `mapgen.sim.jaxbatch`."""

from __future__ import annotations

import collections
import contextlib
import functools
import gc
import itertools
import math
import sys
import threading
from collections.abc import (
    Callable,
    Generator,
    Hashable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    Protocol,
    cast,
    runtime_checkable,
)

import jax
import jax.core
import jax.numpy as jnp
import numpy as np

from mapgen.sim import (
    areagrid,
    floorsight,
    habits,
    jaxcache,
    settings,
)
from mapgen.sim.agentspec import _round_seeds
from mapgen.sim.constants import TICK
from mapgen.sim.jaxbullets import once
from mapgen.sim.jaxguns import (
    GunTables,
    gun_tables,
)
from mapgen.sim.jaxmotor import (
    CROUCH_EYE_HEIGHT,
    PRONE_EYE_HEIGHT,
    STAND_EYE_HEIGHT,
)
from mapgen.sim.joined import Joined
from mapgen.sim.map import SimMap

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch
    from mapgen.sim.kit_table import KitTable


jaxcache.configure()


# Decimals kept of every time in the documents. Float32 noise on a 15-minute round is about
# 1e-4 seconds, below the rounding step, and a tick is 0.1 seconds, far above it.
TIME_DIGITS: Final = 3


# A capture counts as done at this progress; float32 sums of a few hundred steps miss 1 by about 1e-5.
_DONE: Final = 1 - 1e-4


# The health of a new weapon cache (`ins_cache_health`; 200 as measured, `cache.attacker.*.health`).
CACHE_HEALTH: Final = settings.GAME_VALUES.cache_health


# Folded into the tick key of the checkpoint rules (plus the side) to draw who takes which spawn point.
_SPAWN_STREAM: Final = 0x5A


# The draw of the spawn of a bot that comes back after its idle time.
_IDLE_STREAM: Final = 0x1D


# Lines from eyes to things on the floor that are cast in one call (`JaxBatch.eyes_to_floor`).
FLOOR_LINES: Final = floorsight.BLOCK


_CAPTURING, _COUNTER = 0, 1


# The list of the attackers' spawn points is padded to at least this many (`JaxCheckpointRules._set_turns`).
_LIST_LENGTH: Final = 64


State = dict[str, Any]


# Compiled whole-batch loops, the most recently used last. Each holds its first batch's objects alive.
_LOOP_CACHE_SIZE: Final = 32


_loops: collections.OrderedDict[Hashable, Callable[..., Any]] = collections.OrderedDict()


_traces = collections.Counter[str]()


# The jitted steps of `JaxBatch.step` (place, sense, each hook, finish) kept for batches with the same trace
# key and shapes, the most recently used last (`_SharedStep`).
STEP_ROOM: Final = 64


_step_room: list[int] = [STEP_ROOM]


_steps: collections.OrderedDict[Hashable, _SharedStep] = collections.OrderedDict()


_shared_step_calling = threading.local()

_token_counter = itertools.count(1)


def _next_token() -> int:
    with _cache_lock:
        return next(_token_counter)


def _step_builds() -> dict[int, Callable[[], Callable[..., Any]]]:
    builds: dict[int, Callable[[], Callable[..., Any]]] | None = getattr(_shared_step_calling, "builds", None)
    if builds is None:
        builds = {}
        _shared_step_calling.builds = builds
    return builds


def _call_targets() -> dict[int, Callable[..., Any]]:
    targets: dict[int, Callable[..., Any]] | None = getattr(_shared_step_calling, "targets", None)
    if targets is None:
        targets = {}
        _shared_step_calling.targets = targets
    return targets


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_shared_step(token: int, *args: Any) -> Any:
    with _cache_lock:
        _traces["step"] += 1
    return _step_builds()[token]()(*args)


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_call(token: int, *args: Any) -> Any:
    return _call_targets()[token](*args)


@jax.jit
def _jit_floor_lines(grid: tuple[Any, ...], table: Any, eyes: Any, ends: Any, taken: Any = None) -> Any:
    return floorsight.lines(grid, table, eyes, ends, taken)


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_loop(
    token: int,
    inputs: list[dict[str, Any]],
    keys: Any,
    carry: tuple[Any, State, list[State]],
    rows: Any = None,
) -> Any:
    return _call_targets()[token](inputs, keys, carry, rows)


@functools.partial(jax.jit, static_argnums=(0, 1, 2))
def _jit_vmap_loop(  # noqa: PLR0917 - positional, so `jax.jit` can mark static arguments
    token: int,
    tree: Any,
    varying: tuple[bool, ...],
    inputs: Any,
    keys: Any,
    carry: Any,
) -> Any:
    axes = jax.tree_util.tree_unflatten(tree, [0 if v else None for v in varying])
    return jax.vmap(_call_targets()[token], in_axes=tuple(axes))(inputs, keys, carry)


class _BoundStatic:
    """Binds a callable target and static prefix to a module-level `jax.jit` function without pinning the target
    closure in JAX's static-argument cache, while forwarding `lower` and `trace`."""

    __slots__ = ("_fn", "_prefix", "_target", "_token")

    def __init__(self, fn: Any, target: Callable[..., Any], *prefix: Any) -> None:
        self._fn = fn
        self._target = target
        self._token = _next_token()
        self._prefix = prefix

    def _run(self, invoke: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        targets = _call_targets()
        prev = targets.get(self._token)
        targets[self._token] = self._target
        try:
            return invoke(self._token, *self._prefix, *args, **kwargs)
        finally:
            if prev is None:
                targets.pop(self._token, None)
            else:
                targets[self._token] = prev

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._run(self._fn, *args, **kwargs)

    def lower(self, *args: Any, **kwargs: Any) -> Any:
        return self._run(self._fn.lower, *args, **kwargs)

    def trace(self, *args: Any, **kwargs: Any) -> Any:
        return self._run(self._fn.trace, *args, **kwargs)


class _SharedStep:
    """A jitted function that the batches of one key share. A call brings `build`, which gives the function over the
    calling batch's objects.

    JAX traces a function again when its own caches were dropped (`jax.clear_caches`, after the links of a map are
    built and where a training stage ends). The batch of the first call may have changed by then: a finished level 2
    play has no commanders any more. So every trace reads the batch that calls, and no batch is held between calls."""

    def __init__(self, key: Hashable) -> None:
        self._key = key
        self._token = _next_token()

    def __call__(self, build: Callable[[], Callable[..., Any]], *args: Any) -> Any:
        builds = _step_builds()
        prev = builds.get(self._token)
        builds[self._token] = build
        try:
            return _jit_shared_step(self._token, *args)
        finally:
            if prev is None:
                builds.pop(self._token, None)
            else:
                builds[self._token] = prev


def loop_traces() -> int:
    """How many times a whole-batch loop has been traced in this process; each trace is one compile."""
    return _traces["loop"]


# The large device tables of a map (its sight matrix and walk tables), uploaded once and shared by every batch
# on the map: candidates played together need one copy, not one each. Only the tables of the last
# `_held_maps[0]` maps are held: one map unless the fit plays several maps at the same time (`hold_map_tables`).
_map_tables: dict[int, dict[Hashable, Any]] = {}


_map_tables_owner: list[SimMap] = []


_held_maps: list[int] = [1]


# The loop cache and the shared tables are read and changed by every thread that plays a map.
_cache_lock = threading.RLock()


def hold_map_tables(maps: int) -> None:
    """Hold the shared tables of the last `maps` maps (at least one) instead of only the last map's, so maps
    played at the same time in threads do not drop each other's tables."""
    with _cache_lock:
        _held_maps[0] = max(1, maps)
        _drop_old_tables()


def _drop_old_tables() -> None:
    while len(_map_tables_owner) > _held_maps[0]:
        _map_tables.pop(id(_map_tables_owner.pop(0)), None)


def walk_units(first: Any, target: Any, distance: Any) -> np.ndarray[Any, Any]:
    """How many units each walk of the table `first` (T x N: the first edge from each area, -1 at the end or with no
    walk) is long, from the edges' end areas and lengths. Two bytes an entry; a longer walk counts as the most they
    hold."""
    most, areas = np.iinfo(np.uint16).max, np.arange(first.shape[1])
    # One more edge for the areas with none.
    target, distance = np.append(target, 0), np.append(distance, 0.0)
    units = np.zeros(first.shape, np.uint16)
    for row, edges in enumerate(first):
        end, length = np.where(edges >= 0, target[edges], areas), distance[np.where(edges >= 0, edges, -1)]
        # Every pass doubles the edges each length holds.
        while (end[end] != end).any():
            length, end = length + length[end], end[end]
        units[row] = np.minimum(length, most)
    return units


def shared_table(sim_map: SimMap, key: Hashable, build: Callable[[], Any]) -> Any:
    """The device value of `build()` for `sim_map` under `key`, built and uploaded on the first call for
    the map and shared by the later ones. A call for a map not held drops the tables of the least recently
    used map past the held count."""
    with _cache_lock:
        if not any(owner is sim_map for owner in _map_tables_owner):
            _map_tables_owner.append(sim_map)
            _map_tables[id(sim_map)] = {}
            _drop_old_tables()
        tables = _map_tables[id(sim_map)]
        if key in tables:
            return tables[key]
    value = jax.tree_util.tree_map(jnp.asarray, build())
    with _cache_lock:
        return tables.setdefault(key, value)


def keep_loop(key: Hashable, loop: Callable[..., Any]) -> None:
    """Keep a compiled whole-batch loop under `key`, where the next run of a batch with that key finds it; the
    least recently used loops past the cache's size are dropped."""
    with _cache_lock:
        _loops[key] = loop
        while len(_loops) > _LOOP_CACHE_SIZE:
            _loops.popitem(last=False)


def _kept(key: Hashable) -> Callable[..., Any] | None:
    """The loop kept under `key`, marked as the most recently used, or None."""
    with _cache_lock:
        loop = _loops.get(key)
        if loop is not None:
            _loops.move_to_end(key)
        return loop


def _shared_step(key: Hashable) -> _SharedStep:
    """The step kept under `key`, or a new one, marked as the most recently used; the least recently used past the
    cache's size are dropped."""
    with _cache_lock:
        step = _steps.get(key)
        if step is None:
            step = _steps[key] = _SharedStep(key)
        _steps.move_to_end(key)
        _drop_old_steps()
        return step


def forget_stacked_inputs() -> None:
    """Forget the stacked device inputs of the groups that were played, when their batches are done: what is kept holds
    every table of the last `_STACKED_INPUTS_SIZE` groups on the device."""
    with _cache_lock:
        _stacked_inputs.clear()


def keep_steps(count: int) -> None:
    """Keep up to `count` jitted steps (at least one) instead of `STEP_ROOM`. A run that builds batches of more kinds
    in turn than there is room for traces the steps of each new batch again. Every kept step costs memory."""
    with _cache_lock:
        _step_room[0] = max(1, count)
        _drop_old_steps()


@contextlib.contextmanager
def own_programs() -> Generator[None]:
    """Forget the steps that were first kept inside as it ends, and free them: for a part of a long run whose programs
    no later part plays. The steps from before stay."""
    with _cache_lock:
        before = set(_steps)
    try:
        yield
    finally:
        with _cache_lock:
            for key in [key for key in _steps if key not in before]:
                del _steps[key]
        # A batch and its hooks hold each other, and the batch its steps.
        gc.collect()


def _drop_old_steps() -> None:
    dropped = False
    while len(_steps) > _step_room[0]:
        _steps.popitem(last=False)
        dropped = True
    if dropped and cast("Any", _jit_shared_step)._cache_size() > _step_room[0]:
        cast("Any", _jit_shared_step).clear_cache()


def step_traces() -> int:
    """How many times a step of `JaxBatch.step` kept under a key has been traced in this process."""
    return _traces["step"]


def clear_loop_cache() -> None:
    """Forget every compiled whole-batch loop and the shared map tables, so the next run of each batch compiles
    and uploads again; the memory they held is released."""
    with _cache_lock:
        _loops.clear()
        _steps.clear()
        _map_tables.clear()
        _map_tables_owner.clear()
        _stacked_inputs.clear()
        _joined_tables.clear()
        for jitted in (_jit_shared_step, _jit_call, _jit_loop, _jit_vmap_loop):
            cast("Any", jitted).clear_cache()


# The height over its feet (units) at which a round goes through a player that it is fired at.
_CHEST: Final = 48.0


class _InputsMemo:
    """`_device_inputs` of some owners and `_shapes` of the result, kept while the owners' attributes are the same
    objects as at the last call: the scan then costs one identity check for each attribute."""

    def __init__(self, owners: Sequence[object]) -> None:
        self.owners = owners
        self._seen: list[dict[str, Any]] | None = None
        self.inputs: list[dict[str, Any]] = []
        self.shapes: tuple[Any, ...] = ()

    def refresh(self) -> None:
        if self._seen is not None and self._same_inputs():
            return
        self.inputs = [_device_inputs(owner) for owner in self.owners]
        self.shapes = _shapes(self.inputs)
        self._seen = [dict(vars(owner)) for owner in self.owners]

    def _same_inputs(self) -> bool:
        """Whether no input changed since the last scan. An owner also holds attributes that change at every call but
        are not inputs (the tick, the device state, the sight source): replacing one of those, by a value that is
        not an input either, keeps the scan."""
        assert self._seen is not None
        for owner, old, inputs in zip(self.owners, self._seen, self.inputs, strict=True):
            now = vars(owner)
            if len(now) != len(old):
                return False
            for name, value in now.items():
                before = old.get(name, _NEW)
                if before is value:
                    continue
                if before is _NEW or name in inputs or _is_input(value):
                    return False
                old[name] = value
        return True


_NEW: Final = object()


def _is_input(value: Any) -> bool:
    return not _holds_state(value) and _is_device_tree(value)


def _is_device_tree(value: Any) -> bool:
    leaves = jax.tree_util.tree_leaves(value)
    return bool(leaves) and all(isinstance(leaf, jax.Array) for leaf in leaves)


def _weapons_of(table: KitTable) -> tuple[str, ...]:
    """The weapon of each row of the catalogue of `table`."""

    def made() -> tuple[str, ...]:
        return tuple(gun.weapon for gun in table.names)

    found: tuple[str, ...] = once(table.names, "weapons", made)
    return found


def _catalogue_guns(table: KitTable) -> GunTables:
    """The device tables of the guns of `table`; one set for every batch of a catalogue that they share."""
    found: GunTables = once(table.names, "gun tables", lambda: gun_tables(table.guns))
    return found


def _device_inputs(owner: object) -> dict[str, Any]:
    """The attributes of `owner` that are device arrays or pytrees of them, by name in sorted order. States held
    on the device (`DeviceState`, alone or in a list) are arguments of the steps, not inputs."""
    return {name: value for name, value in sorted(vars(owner).items()) if _is_input(value)}


def _holds_state(value: Any) -> bool:
    return isinstance(value, DeviceState) or (
        isinstance(value, list | tuple) and any(isinstance(v, DeviceState) for v in value)
    )


@contextlib.contextmanager
def _bound(owners: Sequence[object], inputs: Sequence[Mapping[str, Any]]) -> Generator[None]:
    """Set the attributes of `owners` to `inputs` (the traced arrays) while a loop is traced."""
    saved = [{name: getattr(owner, name) for name in values} for owner, values in zip(owners, inputs, strict=True)]
    try:
        for owner, values in zip(owners, inputs, strict=True):
            for name, value in values.items():
                object.__setattr__(owner, name, value)
        yield
    finally:
        for owner, values in zip(owners, saved, strict=True):
            for name, value in values.items():
                object.__setattr__(owner, name, value)


_type_name = functools.lru_cache(maxsize=None)(lambda dtype: str(np.dtype(dtype).name))


def _dtype_name(value: Any) -> str:
    """The type that a compiled function reads `value` as. An array of 64 bits on the host is read as one of 32, so a
    first call with such an array and the calls after it, which get the outputs of the first, share one program."""
    dtype = value.dtype if hasattr(value, "dtype") else np.result_type(value)
    name: str = _type_name(dtype if isinstance(value, jax.Array) else jax.dtypes.canonicalize_dtype(dtype))
    return name


def _shapes(tree: Any) -> tuple[Any, ...]:
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    return (
        treedef,
        tuple((np.shape(x), _dtype_name(x), bool(getattr(x, "weak_type", False))) for x in leaves),
    )


class _Key:
    """A key of the kept steps, hashed once."""

    __slots__ = ("hash", "parts")

    def __init__(self, parts: tuple[Any, ...]) -> None:
        self.parts, self.hash = parts, hash(parts)

    def __hash__(self) -> int:
        return self.hash

    def __eq__(self, other: object) -> bool:
        return self is other or (isinstance(other, _Key) and self.hash == other.hash and self.parts == other.parts)


class _StepKey:
    """The key of one step's calls (`parts` and the `_shapes` of its inputs and arguments), kept while they stay the
    same. The outputs of a compiled step share their type records (`aval`), so a check of a call that follows
    another costs one identity test for most arrays, where the names and shapes of all of them cost more than the
    rest of the call."""

    def __init__(self, *parts: Any) -> None:
        self.parts = parts
        self._inputs: Any = None
        self._seen: tuple[Any, ...] | None = None
        self._key: _Key | None = None

    def __call__(self, inputs: Any, args: Any) -> _Key:
        """The key of a call with `args`; `inputs` is the `_shapes` of the device inputs, one object while they stay."""
        leaves, treedef = jax.tree_util.tree_flatten(args)
        seen = (treedef, [_record(x) for x in leaves])
        last = self._seen
        if self._key is None or last is None or self._inputs is not inputs or seen != last:
            self._key = _Key((*self.parts, inputs, _shapes(args)))
            self._seen, self._inputs = seen, inputs
        return self._key


def _record(value: Any) -> Any:
    """What `_shapes` reads of an array, cheap to get and to compare."""
    if isinstance(value, jax.Array):
        return value.aval
    return (np.shape(value), value.dtype if hasattr(value, "dtype") else np.result_type(value))


# The respawn tick of a defender with no respawn coming.
_NEVER_TICK: Final = np.iinfo(np.int32).max // 2


# No edge, in a walk table of two bytes an entry.
_NO_EDGE: Final = np.iinfo(np.uint16).max


def _ticks(seconds: float) -> int:
    """The first tick at which `seconds` have passed, with a half-tick tolerance."""
    return math.ceil(seconds / TICK - 0.5 - 1e-9)


def _time(tick: int) -> float | None:
    return None if tick < 0 else round(tick * TICK, TIME_DIGITS)


def _facade_attr(name: str, default: Any) -> Any:
    """Look up `name` on `mapgen.sim.jaxbatch` when loaded, so monkeypatches on the facade take effect."""
    mod = sys.modules.get("mapgen.sim.jaxbatch")
    return default if mod is None else getattr(mod, name, default)


def to_host(value: Any) -> np.ndarray[Any, Any]:
    """One device array copied to the host: the one way a state entry or the sight leaves the device between
    ticks."""
    return np.asarray(value)


class _Stacked:
    """Device arrays with a game axis first, as `step_together` leaves them, and the entries already copied to the
    host: one transfer of an entry serves every game that reads it."""

    def __init__(self, device: Mapping[str, Any]) -> None:
        self.device = dict(device)
        self._host: dict[str, np.ndarray[Any, Any]] = {}

    def host(self, name: str) -> np.ndarray[Any, Any]:
        if name not in self._host:
            self._host[name] = _facade_attr("to_host", to_host)(self.device[name])
        return self._host[name]


@dataclass(frozen=True)
class _Row:
    """Entry `name` of game `game` of a `_Stacked`, not copied or sliced yet. Its shape and dtype are those of the
    slice, so input shapes can be compared without it."""

    stacked: _Stacked
    name: str
    game: int

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.stacked.device[self.name].shape[1:])

    @property
    def dtype(self) -> Any:
        return self.stacked.device[self.name].dtype

    def device(self) -> Any:
        return self.stacked.device[self.name][self.game]

    def held_on_device(self) -> bool:
        return isinstance(self.stacked.device[self.name], jax.Array)

    def host(self) -> np.ndarray[Any, Any]:
        return np.array(self.stacked.host(self.name)[self.game])


class _Held:
    """One value held outside the pytrees, so an array in it is no device input of the jitted steps."""

    def __init__(self, value: Any) -> None:
        self.value = value


class DeviceState(dict[str, Any]):
    """A state (core or hook) whose entries stay on the device between ticks.

    Reading an entry copies that entry alone to a writable host array, which replaces the device one, so a host
    reader may change it in place and the next tick uploads it. Entries nobody reads never leave the device.
    `device_tree` gives the entries as the jitted steps take them. As a pytree its leaves are the held entries,
    copying nothing; `_device_inputs` leaves it out, since a batch's state is an argument of the jitted steps,
    not an input bound to the batch.

    `views` holds host copies of entries that are still on the device (`JaxBatch.read_each_tick`), for `peek`. An
    entry that is written, or read to be written, loses its view."""

    def __init__(self, *args: Any, **entries: Any) -> None:
        super().__init__(*args, **entries)
        self.views: dict[str, np.ndarray[Any, Any]] = {}

    def __setitem__(self, name: str, value: Any) -> None:
        self.views.pop(name, None)
        super().__setitem__(name, value)

    def update(self, *args: Any, **entries: Any) -> None:
        for name, value in dict(*args, **entries).items():
            self[name] = value

    def __getitem__(self, name: str) -> Any:
        value = super().__getitem__(name)
        if isinstance(value, _Row):
            value = self.views.pop(name).copy() if name in self.views else value.host()
        elif isinstance(value, jax.Array) and not isinstance(value, jax.core.Tracer):
            value = (self.views.pop(name) if name in self.views else _facade_attr("to_host", to_host)(value)).copy()
        else:
            return value
        super().__setitem__(name, value)
        return value

    def __iter__(self) -> Iterator[str]:
        # Not dict's own iterator, so `dict(state)` and `{**state}` read the entries through `__getitem__`.
        return iter(self._names())

    def _names(self) -> list[str]:
        return list(dict.__iter__(self))

    def get(self, name: str, default: Any = None) -> Any:  # ty: ignore[incompatible-method-override]
        if name not in self:
            return default
        return self[name]

    def values(self) -> Any:
        return [self[name] for name in self]

    def items(self) -> Any:
        return [(name, self[name]) for name in self]

    def copy(self) -> dict[str, Any]:
        return {name: self[name] for name in self}

    def raw(self, name: str) -> Any:
        """Entry `name` as it is held: a host array, a device array or a `_Row`, copying nothing."""
        return super().__getitem__(name)

    def peek(self, name: str) -> np.ndarray[Any, Any]:
        """Entry `name` for reading only: it stays on the device, so the next tick does not upload it again."""
        if name in self.views:
            return self.views[name]
        value = self.raw(name)
        if isinstance(value, _Row):
            return value.stacked.host(value.name)[value.game]
        if not isinstance(value, jax.Array):
            return np.asarray(self[name])
        # Kept, so that a second look at it is no second transfer.
        self.views[name] = _facade_attr("to_host", to_host)(value)
        return self.views[name]

    def on_device(self) -> list[str]:
        """The names of the entries not copied to the host, sorted."""
        return sorted(name for name in self._names() if _held_on_device(self.raw(name)))

    def device_tree(self) -> State:
        """The entries as a plain dict for a jitted step: device arrays where held, host arrays as they are."""
        return {name: _device_value(self.raw(name)) for name in self._names()}

    def spec(self) -> State:
        """The entries as held, for comparing shapes and dtypes without copying or slicing anything."""
        return {name: self.raw(name) for name in self._names()}


def _flatten_state(state: DeviceState) -> tuple[list[Any], tuple[str, ...]]:
    names = tuple(sorted(dict.keys(state)))
    return [_device_value(state.raw(name)) for name in names], names


def _unflatten_state(names: tuple[str, ...], children: Any) -> State:
    return dict(zip(names, children, strict=True))


# A state passed to a jitted function goes in with its device entries as they are, and comes out a plain dict.
jax.tree_util.register_pytree_node(DeviceState, _flatten_state, cast(Any, _unflatten_state))


def _held_on_device(value: Any) -> bool:
    return value.held_on_device() if isinstance(value, _Row) else isinstance(value, jax.Array)


def _device_value(value: Any) -> Any:
    return value.device() if isinstance(value, _Row) else value


def device_tree(state: Mapping[str, Any]) -> State:
    """`state` as a plain dict a jitted step takes, without copying device entries to the host."""
    return state.device_tree() if isinstance(state, DeviceState) else dict(state)


def as_held(state: Mapping[str, Any], name: str) -> Any:
    """Entry `name` of `state` for a compiled function: on the device if it is there, without a copy to the host."""
    return _device_value(state.raw(name)) if isinstance(state, DeviceState) else state[name]


@jax.jit
def _as_bytes(values: tuple[Any, ...]) -> Any:
    """All `values` in one row of bytes, in their order."""
    return jnp.concatenate(
        [
            (v.astype(jnp.uint8) if v.dtype == jnp.bool_ else jax.lax.bitcast_convert_type(v, jnp.uint8)).reshape(-1)
            for v in values
        ]
    )


def _apart(fn: Callable[[Any], Any], start: Any, tick: Any) -> Any:
    """`fn(start)`, which has the structure of `start`, as a computation of its own inside a larger program: a branch
    that is always taken. XLA fuses nothing across it. Fused with the steps beside it, a multiplication and an addition
    can become one operation with another last digit. A loop of one pass gave other last digits than the program of `fn`
    alone in level 0's timers, and this form gave none in the same ticks. That is measured, not promised by XLA: small
    programs exist where a branch rounds otherwise too. `tick` is a traced number from 0 on, so the compiler does not
    see that the branch is always taken."""
    return jax.lax.cond(tick >= 0, fn, lambda value: value, start)


# An entry in a row of `JaxBatch.frames`: where it is from, its name, type and shape (`JaxBatch._layout`).
_Place = tuple[int, str, Any, tuple[int, ...]]


def _row_size(layout: Sequence[_Place]) -> int:
    """The bytes of a row, up to a multiple of 8, so that the entries of the row after it are aligned too."""
    return -(-sum(math.prod(shape) * dtype.itemsize for _, _, dtype, shape in layout) // 8) * 8


def _row_of(layout: Sequence[_Place], state: State, own: Sequence[State], seen: State) -> Any:
    """The row of bytes of one tick, as `_split_row` reads it."""
    row = _as_bytes(tuple((seen if i == -2 else state if i == -1 else own[i])[name] for i, name, *_ in layout))
    return jnp.pad(row, (0, _row_size(layout) - row.shape[0]))


def _split_row(row: np.ndarray[Any, Any], layout: Sequence[_Place], hooks: int) -> tuple[State, list[State], State]:
    """The entries of the core state and of each hook's state, and who sees whom, in one row of `JaxBatch.frames`."""
    places: dict[int, State] = {i: {} for i in range(-2, hooks)}
    at = 0
    for place, name, dtype, shape in layout:
        size = math.prod(shape) * dtype.itemsize
        places[place][name] = row[at : at + size].view(dtype).reshape(shape)
        at += size
    return places[-1], [places[i] for i in range(hooks)], places[-2]


def show_together(entries: Sequence[tuple[DeviceState, str]]) -> None:
    """Copy the entries that are on the device to the host in one transfer, as the `views` of their states. Each
    transfer waits for the device, so many small ones cost far more than one."""
    # The wide types come first, so that every view is aligned.
    held = sorted(
        ((state, name, value) for state, name in entries if isinstance(value := state.raw(name), jax.Array)),
        key=lambda entry: -entry[2].dtype.itemsize,
    )
    if not held:
        return
    together, at = _facade_attr("to_host", to_host)(_as_bytes(tuple(value for _, _, value in held))), 0
    for state, name, value in held:
        size = value.size * value.dtype.itemsize
        state.views[name] = together[at : at + size].view(np.dtype(value.dtype)).reshape(value.shape)
        at += size


def peek(state: Mapping[str, Any], name: str) -> np.ndarray[Any, Any]:
    """Entry `name` of `state` for reading only (`DeviceState.peek`)."""
    return state.peek(name) if isinstance(state, DeviceState) else np.asarray(state[name])


def _spec(state: Mapping[str, Any]) -> State:
    return state.spec() if isinstance(state, DeviceState) else dict(state)


def next_power_of_two(n: int) -> int:
    """The default bucket rule: the smallest power of two that is at least `n` (and at least 1)."""
    return 1 << max(n - 1, 0).bit_length()


# The fields of `TeamOrders` that ask something of a bot's charge. They live in the core state only.
_CHARGE_ASKS: Final = ("detonate", "plant", "take_back")


# The orders that go into the state of the batch and not into that of the policies.
_TO_THE_CORE: Final = ("switch_to", "hurry_over", "route_kind", "view_kick", "suicide", *_CHARGE_ASKS)


def _with_ask(asks: Any, players: Any, ask: Any, observed: Any) -> Any:
    """`asks` (A) with what the living `players` of a team ask (`ask`; None: nothing)."""
    return asks if ask is None else asks.at[players].set(ask & observed.alive)


# What `JaxBatch._eyes` reads of the state.
_EYE_KEYS: Final = frozenset({"positions", "eye_offset", "alive", "crouched", "prone", "eye_z"})


def eyes_of(s: State) -> Any:
    """A x 3: each agent's eye. A hook that moves bots publishes where their eyes are from where they stand,
    leaned and at the height of their stance (``eye_offset``); without it an agent looks from the eye of its
    stance over where it stands."""
    if "eye_offset" in s:
        return s["positions"] + s["eye_offset"]
    crouched = s["crouched"] if "crouched" in s else jnp.zeros(s["alive"].shape, jnp.bool_)
    height = jnp.where(crouched, jnp.float32(CROUCH_EYE_HEIGHT), jnp.float32(STAND_EYE_HEIGHT))
    if "prone" in s:
        height = jnp.where(s["prone"], jnp.float32(PRONE_EYE_HEIGHT), height)
    return jnp.concatenate([s["positions"][:, :2], (s["eye_z"] + height)[:, None]], axis=-1)


# The eyes of every round, compiled once for all batches of one shape: it is asked on every tick of a stage with drops.
_every_eye = jax.jit(jax.vmap(eyes_of))


_areas_under = jax.jit(areagrid.area_at)


def round_keys(seed: int, first_round: int, rounds: int) -> np.ndarray[Any, np.dtype[np.uint32]]:
    """The JAX key of each round, R x 2: the round's NumPy child seed, as two 32-bit words."""
    return np.array([s.generate_state(2, np.uint32) for s in _round_seeds(seed, first_round, rounds)], dtype=np.uint32)


@runtime_checkable
class JaxHook(Protocol):
    """A tick hook that runs inside the jitted tick, for one round at a time."""

    def setup(self, batch: JaxBatch) -> State:
        """The hook's own state for every round, as NumPy arrays with the rounds first."""
        ...

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        """One tick of one round: the new core and own state."""
        ...


class MemoryHook(JaxHook, Protocol):
    """A hook that remembers what the levels above the bodies know, and decides for them. It goes after all other hooks,
    gets no random key, and its `tick` is not called. `owns` holds the states of all hooks: an order that one memory
    gives is in the state of another."""

    def before(self, batch: JaxBatch, core: State, owns: list[State], *, tick: Any) -> tuple[State, list[State]]:
        """Ahead of a tick of one round: the new core and hook states. `core` is as the last tick left it."""
        ...

    def after(self, batch: JaxBatch, core: State, owns: list[State], *, seen: State, tick: Any) -> list[State]:
        """After everything else in a tick of one round: the new hook states. `seen` holds who sees whom (`sight`)."""
        ...


def _is_memory(hook: Any) -> bool:
    return hasattr(hook, "before") and hasattr(hook, "after")


def _trace_key(hook: JaxHook) -> Hashable | None:
    """What the hook's tick reads as Python values, or None when the hook does not say."""
    method = getattr(hook, "trace_key", None)
    return None if method is None else (type(hook), method())


def unkeyed_hooks(batch: JaxBatch) -> list[str]:
    """The JAX hooks of `batch` without a trace key. With one of them no compiled loop is kept: every batch compiles
    its own."""
    return [type(h).__name__ for h in batch.hooks if isinstance(h, JaxHook) and _trace_key(h) is None]


TickHook = Callable[["JaxBatch", Any], None] | JaxHook


def _core_probe(core: State, own: list[State]) -> State:
    """What `JaxBatch.run` records of a round by default: positions (x, y), who is alive, the stage."""
    return {"positions": core["positions"][:, :2], "alive": core["alive"], "stage": core["stage"]}


# What `JaxBatch._place` reads for agents that no motor moves yet: tables of the batch and entries of its state.
_START_TABLES: Final = (
    *("_next_edge", "_edge_seconds", "_edge_distance", "_agent_speeds", "_legs", "_points", "_fraction_knots"),
    *("_distance_knots", "_crossing", "_target", "_source", "_leads", "_centers", "_rects", "_heights", "_ladder"),
)


_START_STATE: Final = (
    *("step_index", "route_length", "route_edges", "route_seconds", "progress", "walk", "walk_from", "goal"),
)


@jax.jit
def _draw_routes(keys: Any, sizes: Any) -> Any:
    """R x A: a route index below `sizes` (A) for each agent of each round, from the round's key."""
    return jax.vmap(lambda key: jax.random.randint(jax.random.fold_in(key, 0), sizes.shape, 0, sizes))(keys)


# Device inputs of batches stepped together, stacked on the game axis: kept for the next tick of the same batches,
# since their tables do not change between ticks. Each entry holds the leaves it was stacked from, so their ids
# stay theirs.
_STACKED_INPUTS_SIZE: Final = 8


_stacked_inputs: collections.OrderedDict[tuple[int, ...], tuple[list[Any], list[Any]]] = collections.OrderedDict()


# The joined tables of maps, by the ids of the tables: a map keeps its large tables, so environments that are built
# later find them joined. The entry holds the tables, so an id stays valid.
_JOINED_SIZE: Final = 32


_LARGE: Final = 1 << 20


_joined_tables: collections.OrderedDict[tuple[int, ...], tuple[list[Any], list[Joined]]] = collections.OrderedDict()


# The throw orders of a team, kept per player like its other orders.
_THROW_FIELDS: Final = ("throw_kind", "throw_area")


# The longest line the engine traces (units).
LONGEST_SHOT: Final = 56755.84


# How many lines through walls one tick of a round reads, and how far off a line of fire (degrees) a player behind a
# wall can be to be on it. A gun's spread and the width of a player are inside this angle.
WALL_LINES: Final = 2


WALL_ANGLE: Final = 3.0


def _clear_eyes(s: State, mask: Any) -> State:
    """The flash fields of `s` with no flash for the agents in `mask` (dead, or placed again): the game ends a flash
    at every change of a player's state. Nothing in a state without flashes."""
    return {k: jnp.where(mask, 0, s[k]) for k in ("blind_peak", "blind_from", "blind_ticks", "flashed_until") if k in s}


def _per_viewer(s: State, name: str, viewers: Any = slice(None)) -> Any:
    """V x 1: the habit `name` (`mapgen.sim.habits`) of each of `viewers`, to scale what a viewer sees of each agent."""
    return jnp.broadcast_to(jnp.asarray(habits.of(s, name), jnp.float32), s["alive"].shape)[viewers][:, None]


def _flash_peak(s: State) -> Any:
    """A: the peak of each agent's flash blindness, 0 for a stock bot: its sight and its aim take none."""
    return jnp.where(s["sees_in_flash"], 0.0, s["blind_peak"]) if "sees_in_flash" in s else s["blind_peak"]


def agent_squared_distances(positions: Any) -> Any:
    """A x A: the squared distance between every two agents of one round. The engagement model and the
    policy hook both call this on the same positions, so the compiler computes it once a tick for both.
    Both only compare these values, and a square root keeps their order."""
    delta = positions[:, None, :] - positions[None, :, :]
    return (delta**2).sum(axis=2)
