"""The simulator core on JAX: many rounds on one simulator map, stepped together.

`JaxBatch` takes agents with routes and gaits, and has `step`, `run`, `place`, `set_route` and `document`. Its
rules are movement on the walkable graph, sight from the map's ray matrix, and tick hooks after movement and
sight. One tick of one round is a JAX function, `vmap`ped over the rounds and jitted;
`jax.default_backend()` picks the GPU or the CPU.

Randomness. Round `i` of a seed gets the key made of the two words of
`np.random.SeedSequence(seed).spawn(...)[i].generate_state(2)`, the child
seed of NumPy's `SeedSequence`. Each tick folds the tick number into it and each hook
folds its position in the hook list into that, so a round depends only on the
seed and its index, never on the batch size. Route choice uses the round key
folded with tick 0, which no tick uses.

Hooks. A JAX hook (`JaxHook`: the checkpoint rules and the engagement model of
this module) runs inside the jitted tick. Any other callable runs on the host
between ticks, with the batch state as NumPy arrays it may change (as tests do
to kill or move an agent). With JAX hooks only, `run` plays the whole batch in
one `lax.while_loop` and nothing leaves the device until the end. `JaxPolicies` is
the policy driver as a JAX hook: it builds each team's observations and calls the
JAX policy functions (`mapgen.sim.policy`) inside that loop, reading the stage and
counterattack the checkpoint rules publish in the core state.

Compiling. The whole-batch loop is compiled once and kept for later batches. Every
device array of the batch and of its hooks (the map's tables, the hooks' tables, each
policy's tables and params) goes into the loop as an input, so a new parameter vector
reuses the compiled loop. The loop is kept under what the trace reads as Python values
(each hook's `trace_key`) and the shapes and dtypes of every input, not under the map: the time
limit and the checkpoint rules' stage count and timings are inputs too, so a batch on another map
with the same shapes and trace keys reuses the loop. Tables
of another shape (another `max_routes` or `hold_radius` can change them) compile
a loop of their own. A hook without `trace_key` compiles a new loop for each batch, and
so does a recorded run without a `probe_key`, since its probe is part of the trace.

Buckets. With `bucket` (a rule from an axis length to a length at least as large, such as
`next_power_of_two`), the batch pads the map's area and edge axes and the per-map tables (the walk
tables, the checkpoint rules' zones and respawn places, the policies' route and hold tables, the routes in
the state) to the rule's length, so maps of other sizes give inputs of the same shapes and can share a
compiled loop. Padding goes at the end of each axis: no edge leads to a padded area, no route or walk takes
a padded edge, and the counts beside each table stop before its padded rows, so they are never read and the
rounds are the same bytes as without padding. The agent axis is never padded. Without `bucket` nothing is
padded.

Stepping together. `step_together(batches)` plays one tick of many batches whose inputs have the same shapes
(maps of other sizes padded to the same buckets) as one call per program of `step`, `vmap`ped over a game axis.
It keeps the separate programs of `step` (sense, each hook, finish) rather than the fused tick of `run`, so
each batch gets the bytes it gets from `step` alone.

Notes on the numbers: floats are 32 bit, so times are kept
as whole ticks (plus the part of a tick an agent arrived before its end), and
floats in the documents are rounded to `TIME_DIGITS` decimals. Sight is level
0's test (`mapgen.sim.sight`): the coarse table, then each pair's eye line in
the hull field. The same seed gives
the same bytes on the same backend.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import gc
import itertools
import math
import threading
import time
from collections.abc import Callable, Generator, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, cast, runtime_checkable

import jax
import jax.core
import jax.numpy as jnp
import networkx as nx
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim import (
    areagrid,
    botpath,
    breakage,
    bullet_damage,
    bullet_hits,
    bullet_pierce,
    deafness,
    drowning,
    fireperception,
    floorsight,
    foliage,
    habits,
    hurt,
    jaxcache,
    jaxsuppression,
    jumping,
    level0recoil,
    roundfield,
    settings,
    silhouettes,
    soundevents,
    speedfactors,
    stepperception,
    suicide,
    supply,
    turning,
    water,
    weapon_slots,
    weapon_stats,
    weaponlights,
)
from mapgen.sim import glare as glare_module
from mapgen.sim.agentspec import AgentSpec, SimCoreError, _check_settings, _round_seeds, expand_route
from mapgen.sim.areageometry import _Geometry, distance_travelled, jump_edges
from mapgen.sim.checkpoint import (
    COUNTERATTACK_EARLY_END,
    OUTCOMES,
    WAVE_SHARE,
    CheckpointRules,
    capture_speed,
    counterattack_clock,
    counterattack_odds,
    round_limit,
)
from mapgen.sim.checkpoint import SCHEMA_NAME as RULES_SCHEMA_NAME
from mapgen.sim.checkpoint import SCHEMA_VERSION as RULES_SCHEMA_VERSION
from mapgen.sim.climbs import movement_of
from mapgen.sim.concealment import cover_volumes, depth_through
from mapgen.sim.constants import FULL_HEALTH, SCHEMA_NAME, SCHEMA_VERSION, TICK
from mapgen.sim.countedareas import counted_in
from mapgen.sim.engagement import DEFAULT_PARAMS
from mapgen.sim.explosive_use import (
    DANGERS,
    DEFAULT_SMOKE_LIFE_TICKS,
    EYE_HEIGHT,
    TURN_FIGHT,
    TURN_HIT,
    TURN_LOST,
    TURN_RANGE,
    TURN_SHOT,
    VIEW_MEMORY,
    blind_strength,
    body_behind,
    driven_yaw,
    remembered_view_point,
    stand_in_yaw,
    turned_view,
)
from mapgen.sim.fireperception import open_point
from mapgen.sim.firesight import fire_extent, value_rows
from mapgen.sim.fogsight import master_fog
from mapgen.sim.grenadeenv import REST_HEIGHT as CHARGE_REST_HEIGHT
from mapgen.sim.guns import BOT_DRAW_RATE, Gun, bot_team, max_range
from mapgen.sim.healthbit import health_bit
from mapgen.sim.hullfield import HULL_HALF_WIDTH, HullField
from mapgen.sim.jaxbullets import BulletHits, Hits, once
from mapgen.sim.jaxdrops import (
    GUN_SLOTS,
    ITEM,
    NO_LIMIT,
    PRIMARY,
    SECONDARY,
    CarryRules,
    could_see,
    initial_items,
    play_tick,
)
from mapgen.sim.jaxguns import (
    BODY_RADIUS,
    MODE_FEATURES,
    GunTables,
    agent_tables,
    best_gun,
    cone_closeness,
    deal_guns,
    draws_line,
    gun_list,
    gun_noise,
    gun_state,
    gun_tables,
    gun_tick,
    kit_used,
    magazines_carried,
    mode_seen,
    next_gun,
    noise_state,
    put_guns,
    racking_now,
    stray_chances,
    switch_guns,
)
from mapgen.sim.jaxguns import (
    NONE as NO_RELOAD,
)
from mapgen.sim.jaxmotor import (
    CROUCH_EYE_HEIGHT,
    HEAD_TICKS,
    PRONE_EYE_HEIGHT,
    STAND_EYE_HEIGHT,
    is_behind,
    loop_values,
    melee_hits,
    scripted_reload,
)
from mapgen.sim.jaxprotection import unshielded
from mapgen.sim.jaxresupply import friendly_factor, in_own_spawn_zone, spawn_zone_table
from mapgen.sim.joined import Joined, join_tables, most_rows, rows_of, whole
from mapgen.sim.level0guns import ROUNDS_PER_STEP
from mapgen.sim.limits import SPRINT_ABOVE
from mapgen.sim.map import Movement, SimMap, crouch_only
from mapgen.sim.mapshare import by_map, fields_with, hull_grid_of, map_arrays, map_group, room, shared_ids
from mapgen.sim.movement import GAIT_SPEEDS, RUN_SPEED, SPRINT_SPEED
from mapgen.sim.policy import (
    DECISION_STEP,
    EVENT_HISTORY,
    EVENT_KINDS,
    STANCES,
    VIEW_AHEAD,
    LoadoutArrays,
    StockFacts,
    TeamObservations,
    TeamOrders,
    device_loadout,
    loadout_arrays,
)
from mapgen.sim.settings import (
    LEVEL0_AMMO_NOISE,
    OWNER_SERVER,
    ROUND_SERVER,
    TRAINING_WAVE_RANGES,
    AmmoNoise,
    Darkness,
    EngagementParams,
    GameSettings,
    Glare,
    HealthNoise,
    PositionNoise,
    TrainingWaves,
)
from mapgen.sim.sight import (
    ATTACK_CONE,
    IDLE_CONE,
    LOW_LIGHT_SEED,
    PLANT_SEED,
    POINT_SEED,
    Fire,
    Flash,
    Fog,
    Obscurants,
    Smoke,
    Viewers,
    clear_of,
    cover_chance,
    eye_line_clear,
    grid_seen,
    held_draws,
    in_cone,
    pair_sight,
    plant_chance,
    smoke_hides,
)
from mapgen.sim.sightfield import RISE, blast_grid_of, grid_of, solid_grid_of, view_grid_of, walled_ahead
from mapgen.sim.sights import of as sights_of
from mapgen.sim.spawnplaces import PLAYER_HEIGHT, PLAYER_WIDTH, TURN_STEPS, TurnList
from mapgen.sim.spawnpoints import hurts_of
from mapgen.sim.weapon_slots import LIST_PLACES

if TYPE_CHECKING:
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


def _step_builds() -> dict[Hashable, Callable[[], Callable[..., Any]]]:
    builds: dict[Hashable, Callable[[], Callable[..., Any]]] | None = getattr(_shared_step_calling, "builds", None)
    if builds is None:
        builds = {}
        _shared_step_calling.builds = builds
    return builds


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_shared_step(key: Hashable, *args: Any) -> Any:
    with _cache_lock:
        _traces["step"] += 1
    return _step_builds()[key]()(*args)


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_call(fn: Callable[..., Any], *args: Any) -> Any:
    return fn(*args)


@jax.jit
def _jit_floor_lines(grid: tuple[Any, ...], table: Any, eyes: Any, ends: Any, taken: Any = None) -> Any:
    return floorsight.lines(grid, table, eyes, ends, taken)


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_loop(
    loop_fn: Callable[..., Any],
    inputs: list[dict[str, Any]],
    keys: Any,
    carry: tuple[Any, State, list[State]],
    rows: Any = None,
) -> Any:
    return loop_fn(inputs, keys, carry, rows)


@functools.partial(jax.jit, static_argnums=(0, 1, 2))
def _jit_vmap_loop(  # noqa: PLR0917 - positional, so `jax.jit` can mark static arguments
    loop_fn: Callable[..., Any],
    tree: Any,
    varying: tuple[bool, ...],
    inputs: Any,
    keys: Any,
    carry: Any,
) -> Any:
    axes = jax.tree_util.tree_unflatten(tree, [0 if v else None for v in varying])
    return jax.vmap(loop_fn, in_axes=tuple(axes))(inputs, keys, carry)


class _BoundStatic:
    """Binds a static prefix to a module-level `jax.jit` function while forwarding `lower` and `trace`."""

    __slots__ = ("_fn", "_prefix")

    def __init__(self, fn: Any, *prefix: Any) -> None:
        self._fn = fn
        self._prefix = prefix

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(*self._prefix, *args, **kwargs)

    def lower(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn.lower(*self._prefix, *args, **kwargs)

    def trace(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn.trace(*self._prefix, *args, **kwargs)


class _SharedStep:
    """A jitted function that the batches of one key share. A call brings `build`, which gives the function over the
    calling batch's objects.

    JAX traces a function again when its own caches were dropped (`jax.clear_caches`, after the links of a map are
    built and where a training stage ends). The batch of the first call may have changed by then: a finished level 2
    play has no commanders any more. So every trace reads the batch that calls, and no batch is held between calls."""

    def __init__(self, key: Hashable) -> None:
        self._key = key

    def __call__(self, build: Callable[[], Callable[..., Any]], *args: Any) -> Any:
        builds = _step_builds()
        prev = builds.get(self._key)
        builds[self._key] = build
        try:
            return _jit_shared_step(self._key, *args)
        finally:
            if prev is None:
                builds.pop(self._key, None)
            else:
                builds[self._key] = prev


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
    while len(_steps) > _step_room[0]:
        _steps.popitem(last=False)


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
            self._host[name] = to_host(self.device[name])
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
            value = (self.views.pop(name) if name in self.views else to_host(value)).copy()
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
        self.views[name] = to_host(value)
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
    together, at = to_host(_as_bytes(tuple(value for _, _, value in held))), 0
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


# One compiled program for every batch of one shape, as for the steps: an exam builds a batch for each cell.
@jax.jit
def _starts(tables: State, state: State, points: Any) -> Any:
    """`JaxBatch.start_positions` from the batch's `tables` and `state` and the start `points` of its agents."""
    batch = object.__new__(JaxBatch)
    batch.__dict__.update(tables)
    placed = jax.vmap(batch._place)(state)
    xy = jnp.where(jnp.isnan(points[..., :2]), placed["positions"][..., :2], points[..., :2])
    return jnp.concatenate([xy, batch._height_at(placed["area_index"], xy)[..., None]], axis=-1)


@jax.jit
def _draw_routes(keys: Any, sizes: Any) -> Any:
    """R x A: a route index below `sizes` (A) for each agent of each round, from the round's key."""
    return jax.vmap(lambda key: jax.random.randint(jax.random.fold_in(key, 0), sizes.shape, 0, sizes))(keys)


class JaxBatch:
    """R rounds of the same agents on one map, stepped together on JAX."""

    # Ticks one pass of the whole-batch loop plays, and the edge steps each of them moves the agents by
    # before the chunk falls back to the exact movement loop (`_compile_loop`).
    CHUNK_TICKS: Final = 32
    MOVE_PASSES: Final = 2
    # The most ticks of one call of `frames`: a second.
    FRAMES: Final = 10
    # What the host reads after every `step` (`read_each_tick`).
    _read: tuple[tuple[str, ...], Mapping[int, tuple[str, ...]]] = ((), {})
    # The most ticks that a call of `frames` may ask for, and whether its ticks give the teammate sight: both from
    # `read_each_tick`.
    _most: int = FRAMES
    _mates: bool = False
    # Whether `step` plays its tick as the one program of `frames`, not as one program for each hook.
    one_program: bool = False
    # R x A x A: who saw which teammate after the last tick of `frames`, when `read_each_tick` asked for it.
    mates_seen: np.ndarray[Any, Any] | None = None
    # The program of `frames`, made at its first call: it depends on what `read_each_tick` names.
    _jit_frames: Callable[..., Any] | None = None
    _jit_play: Callable[..., Any] | None = None
    # Whether the loop plays chunks: None plays them on every backend but the CPU, which never waits for the
    # host at a loop pass and so only pays for the chunk's extra work and its second trace of the tick.
    CHUNKED: bool | None = None

    def _chunked(self, platform: str) -> bool:
        return self.CHUNKED if self.CHUNKED is not None else platform != "cpu"

    # The radius of a smoke cloud when an explosives hook throws smoke (`mapgen.sim.jaxexplosives`); its
    # setup sets it and adds the clouds to the state, and `_sight` then lets no line through a cloud.
    smoke_radius: float | None = None
    smoke_life_ticks: int = DEFAULT_SMOKE_LIFE_TICKS
    # With fire on (`mapgen.sim.jaxexplosives`), the tables by fire kind its setup sets: lifetime in ticks, spread
    # seconds, start radius and radius. The sight then follows `mapgen.sim.firesight`.
    fire_sight: tuple[Any, Any, Any, Any] | None = None
    # Where `sight` comes from: a `_Row` or a `_Held` array (not an array attribute, so it is no device input of
    # the jitted steps); None before the first `step`.
    _sight_source: _Row | _Held | None = None

    @property
    def sight(self) -> np.ndarray[Any, np.dtype[np.bool_]] | None:
        """R x A x A: who saw whom (viewer, then the seen agent) at the last `step`; None before the first. Copied
        to the host when first read."""
        source = self._sight_source
        if source is None:
            return None
        if isinstance(source, _Row):
            source = _Held(source.host())
        elif not isinstance(source.value, np.ndarray):
            source = _Held(to_host(source.value))
        self._sight_source = source
        result: np.ndarray[Any, np.dtype[np.bool_]] = source.value
        return result

    @sight.setter
    def sight(self, value: Any) -> None:
        self._sight_source = None if value is None else value if isinstance(value, _Row) else _Held(value)

    def __init__(  # noqa: PLR0915 - the batch's tables
        self,
        sim_map: SimMap,
        agents: Sequence[AgentSpec],
        *,
        seed: int,
        rounds: int,
        time_limit: float,
        hooks: Sequence[TickHook] = (),
        ends_on_arrival: bool = True,
        first_round: int = 0,
        bucket: Callable[[int], int] | None = None,
        start_separation: float = 0.0,
        pair_sight: bool = False,
        sight_table: tuple[Any, Any] | None = None,
        hull_field: HullField | None = None,
        coarse_sight: bool = True,
        low_light: Darkness | None = None,
        low_light_strength: float | None = None,
        play_settings: GameSettings = OWNER_SERVER,
    ) -> None:
        """`play_settings`: the settings whose movement and damage values the batch plays (`settings.PlayValues`)
        when no checkpoint rules say them.

        `start_separation`: when above 0, agents that choose among several routes start at least this far
        (units, centre to centre) from each earlier agent's start where some route allows it, so no two bots
        spawn on top of each other. 0 keeps the independent draws.

        `pair_sight`: when True, the state also holds `sight` (rounds x agents x agents), the enemies each agent
        sees this tick, so a host can tell when a pair comes into sight. Off leaves the state as it was.

        Sight is `mapgen.sim.sight.pair_sight`, the test level 0 uses. `sight_table`: the coarse step's table of
        the map (`sight`, A x A x G x G, and `bounds`, A x 4, in the order of the map's areas), or None for the
        map's ray matrix, one cell per area. `hull_field`: the field each pair's eye line is checked in, or None
        for no eye-line check. `coarse_sight` False skips the coarse step, so the eye line is the only wall test
        (it needs a hull field). What makes an agent miss a target is the `position_noise` of the batch's
        hooks."""
        if not coarse_sight and hull_field is None:
            raise SimCoreError("sight without the coarse step needs a hull field")
        _check_settings(seed, rounds, first_round, time_limit, agents)
        if sim_map.ray_visibility is None:
            raise SimCoreError(f"simulator map {sim_map.map_name!r} has no ray visibility matrix")
        if any(not spec.routes for spec in agents):
            raise SimCoreError("every agent needs at least one route")
        self.sim_map = sim_map
        self.agents = tuple(agents)
        self.seed = seed
        self.first_round = first_round
        self.time_limit = time_limit
        self.hooks = tuple(hooks)
        # The rule that pads the map's axes and tables to bucket lengths (`size`), or None to pad nothing.
        self.ends_on_arrival, self.bucket = ends_on_arrival, bucket
        self.geometry = g = _Geometry(sim_map)
        self.tick = 0
        # Seconds the last `run` spent tracing and compiling its loop; 0 when a kept loop was used.
        self.compile_seconds = 0.0
        # Called with a line before and after each compile of the whole-batch loop, so a long compile shows.
        self.compile_log: Callable[[str], None] | None = None
        # Passes of the last `run`'s loop, and the chunks of them played again on the exact movement path.
        self.loop_passes = 0
        self.exact_chunks = 0
        self.limit_ticks = _ticks(time_limit)
        # The limit is a loop input, not a constant of the trace, so maps with other time limits share a loop.
        self._limit = jnp.asarray(self.limit_ticks, jnp.int32)
        # The server's movement and damage values, loop inputs too. The checkpoint rules set those of the episode's
        # settings in their `setup`.
        self.play_values = loop_values(play_settings)
        self.keys = round_keys(seed, first_round, rounds)

        count = len(self.agents)
        self.team = np.array([spec.team for spec in self.agents], dtype=np.int64)
        self.speeds = np.array([GAIT_SPEEDS.get(spec.gait, 0.0) for spec in self.agents], dtype=np.float64)
        self._graph = by_map(sim_map, "graph", sim_map.graph)
        self._graphs: dict[Movement, nx.DiGraph[int]] = {"human": self._graph}
        self._routes: dict[tuple[int, int, Movement], list[int] | None] = {}
        options = [[expand_route(self._graph, g.index, spec, route) for route in spec.routes] for spec in self.agents]
        self.paths, self._start_points = self._drawn_starts(options, start_separation)

        self._tables(sim_map, sight_table if coarse_sight else False, hull_field)
        self._set_viewers(low_light, low_light_strength)

        longest = self.size(max([len(p) - 1 for row in self.paths for p in row] + [1]))
        route_edges = np.zeros((rounds, count, longest), dtype=np.int32)
        route_length = np.zeros((rounds, count), dtype=np.int32)
        goal = np.zeros((rounds, count), dtype=np.int32)
        for r, row in enumerate(self.paths):
            for a, path in enumerate(row):
                edges = [g.edge_index[(s, t)] for s, t in itertools.pairwise(path)]
                route_edges[r, a, : len(edges)] = edges
                route_length[r, a] = len(edges)
                goal[r, a] = g.index[path[-1]]
        self.state: State = {
            "route_edges": route_edges,
            "route_seconds": self._seconds(route_edges),
            "route_length": route_length,
            "step_index": np.zeros((rounds, count), dtype=np.int32),
            "progress": np.zeros((rounds, count), dtype=np.float32),
            "goal": goal,
            # A walk of the policies' next-hop table instead of `route_edges`: its row, -1 for none, and
            # the area the agent's current edge starts from.
            "walk": np.full((rounds, count), -1, dtype=np.int32),
            "walk_from": np.zeros((rounds, count), dtype=np.int32),
            "alive": np.ones((rounds, count), dtype=bool),
            # Each agent's health, 0 to `FULL_HEALTH`: full at a spawn or a respawn (`place_round`), lowered by
            # blasts, 0 once the agent is dead. A bullet hit still kills outright.
            "health": np.full((rounds, count), FULL_HEALTH, dtype=np.float32),
            # What hurt each agent in this tick so that others hear it (`mapgen.sim.soundevents`): a bullet in the head,
            # a bullet elsewhere, a knife, and a fall.
            **{f"pain_{kind}": np.zeros((rounds, count), dtype=bool) for kind in ("head", "bullet", "blow", "fall")},
            # How often each agent was placed while dead (`place_round`): a respawn. A host that compares `alive`
            # before and after a tick misses a death that a respawn undid in the same tick; this count shows it.
            "respawns": np.zeros((rounds, count), dtype=np.int32),
            # Set at the start of each tick (`_mark_new_lives`): who began a new life since the last tick, also when
            # the death and the respawn fell in one tick. Every hook reads this mark and none compares ``alive``
            # with an earlier tick. `lives` is the count of `respawns` the mark was last read against.
            "respawned": np.zeros((rounds, count), dtype=bool),
            # The yaw (degrees) that the point of each agent's last spawn faces; NaN: not known.
            "spawn_yaw": self._start_points[..., 2],
            # The seconds since each agent's eyes went under water, 0 out of it (`mapgen.sim.drowning`).
            "under_water": np.zeros((rounds, count), dtype=np.float32),
            # Who presses the command to kill itself, until the next tick uses it, and the first tick in which the game
            # takes the command again (`mapgen.sim.suicide`).
            "suicide_order": np.zeros((rounds, count), dtype=bool),
            "suicide_next": np.zeros((rounds, count), dtype=np.int32),
            # The tick from which a trigger that hurts takes health of each agent again (`mapgen.sim.hurt`).
            "hurt_pass": np.zeros((rounds, self._hurts[2].shape[0]), dtype=np.int32),
            "hurt_in": np.zeros((rounds, count, self._hurts[2].shape[0]), dtype=bool),
            "hurt_done": np.zeros((rounds, count, self._hurts[2].shape[0]), dtype=bool),
            "lives": np.zeros((rounds, count), dtype=np.int32),
            "round_over": np.zeros(rounds, dtype=bool),
            "ended_tick": np.full(rounds, -1, dtype=np.int32),
            "arrived_tick": np.where(route_length == 0, 0, -1).astype(np.int32),
            "arrived_rest": np.zeros((rounds, count), dtype=np.float32),
            "seen_tick": np.full((rounds, count), -1, dtype=np.int32),
            "seen_enemy": np.full((rounds, count), -1, dtype=np.int32),
            "positions": np.zeros((rounds, count, 3), dtype=np.float32),
            # Whether an agent is on a ladder edge, and the z its sight starts from (its eye is the area's
            # eye height above it): the area's surface, or the height on the ladder while it climbs.
            "climbing": np.zeros((rounds, count), dtype=bool),
            # The move type is the ladder's: the climb itself, not the walk to it and from it.
            "on_ladder": np.zeros((rounds, count), dtype=bool),
            "eye_z": np.zeros((rounds, count), dtype=np.float32),
            # The key of the round's sight draws (`mapgen.sim.sight.held_draws`).
            "sight_key": np.asarray(self.keys, np.uint32).copy(),
            # The round's strength of low light (`Darkness`).
            "low_light_strength": self._low_light_strengths(),
            # Published by the policies' fire perception: each agent's view yaw in degrees, which glare reads.
            "look_yaw": np.zeros((rounds, count), dtype=np.float32),
            "area_index": np.zeros((rounds, count), dtype=np.int32),
            # Published by the checkpoint rules for the policies: the active stage and its counterattack.
            "stage": np.zeros(rounds, dtype=np.int32),
            "counterattack": np.zeros(rounds, dtype=bool),
            # Also published by the checkpoint rules: the active objective's progress and the stages taken.
            "objective_progress": np.zeros(rounds, dtype=np.float32),
            "stages_done": np.zeros(rounds, dtype=np.int32),
            # Published by the policies: whether an agent's order is to stay in the area it is in.
            "holding": np.zeros((rounds, count), dtype=bool),
            # Published by the engagement model: the agents its gunfire killed on their own team.
            "friendly_kills": np.zeros(rounds, dtype=np.int32),
            # Published by the engagement model for the policies: each agent's estimate of the rounds in its
            # gun and the magazines it carries (zero without guns).
            "ammo_estimate": np.zeros((rounds, count), dtype=np.float32),
            "mode_seen": np.zeros((rounds, count, MODE_FEATURES), dtype=np.float32),
            "magazines": np.zeros((rounds, count), dtype=np.int32),
            # Published by the engagement model: the rounds a full magazine of the gun in hand holds.
            "magazine_size": np.zeros((rounds, count), dtype=np.int32),
            # Published by the engagement model: who waits for its gun's rack.
            "racking": np.zeros((rounds, count), dtype=bool),
            # Published by the engagement model: who has a reload under way, and whose gun loads one round at a
            # time.
            "reloading": np.zeros((rounds, count), dtype=bool),
            "round_by_round": np.zeros((rounds, count), dtype=bool),
            # Published by the engagement model: each agent's weapon's draw time, 0 where not measured.
            "draw_seconds": np.zeros((rounds, count), dtype=np.float32),
            # Published by the engagement model for the policies' fire perception: the agent each agent fired
            # at this tick, or -1.
            "fired_at": np.full((rounds, count), -1, dtype=np.int32),
            "shot_silenced": np.zeros((rounds, count), dtype=bool),
            "shot_db": np.full((rounds, count), fireperception.UNSILENCED_DB, dtype=np.float32),
            "shot_tracer": np.zeros((rounds, count), dtype=bool),
            # The order to have the flashlight or laser of the held gun on, and to have night vision on, and who carries
            # night vision goggles. Whoever gives a bot its orders and its gear writes them.
            "siderail_order": np.zeros((rounds, count), dtype=bool),
            "night_vision_order": np.zeros((rounds, count), dtype=bool),
            "night_vision_gear": np.zeros((rounds, count), dtype=bool),
            # For how many ticks each bot has had its goggles on.
            "night_vision_worn": np.zeros((rounds, count), dtype=np.int32),
            # Published by the engagement model: the accessory of each held gun (`mapgen.sim.weaponlights`), and who
            # has it on.
            "siderail_kind": np.zeros((rounds, count), dtype=np.int32),
            "siderail_on": np.zeros((rounds, count), dtype=bool),
            # Published with them: what the upgrades of each held gun add to the reach that a near wall blocks, units.
            "gun_length": np.zeros((rounds, count), dtype=np.float32),
            # Published by the engagement model: where the last round of each agent ended, at a player it hit or at the
            # first wall on its way.
            "shot_end": np.zeros((rounds, count, 3), dtype=np.float32),
            # Published by the engagement model: the rounds each agent fired this tick, which a level 0 motor turns
            # into recoil on its next step.
            "shots_fired": np.zeros((rounds, count), dtype=np.int32),
            # Published with it: the seconds from the start of this tick to the first of those rounds.
            "shot_offset": np.zeros((rounds, count), dtype=np.float32),
            # Published by a level 0 motor: the yaw and pitch, in degrees, that the last round's kick still turns each
            # agent's view before its next round leaves (`mapgen.sim.level0recoil.kick_before_shot`).
            "kick_ahead": np.zeros((rounds, count, 2), dtype=np.float32),
            # Published by it too: how far, in degrees, the kicks of the rounds before it in the same tick turn each
            # round of this tick (`mapgen.sim.level0recoil.kick_between`).
            "kick_between": np.zeros((rounds, count, ROUNDS_PER_STEP, 2), dtype=np.float32),
            # The pitch, in degrees, that each agent's rounds leave above its view: the aim punch of its earlier
            # rounds. Only a stock bot's bullets follow it in the engine, so the engagement model writes it for the
            # simulated stock bots only. A learner stands for a puppet: its entry must stay 0.
            "aim_punch": np.zeros((rounds, count), dtype=np.float32),
            # The pitch, in degrees, by which the picture of an agent that stands for a player is above its view: from
            # its aim punch, which its rounds do not follow (`mapgen.sim.level0recoil.SCREEN_PUNCH`). Level 0's hook
            # writes it.
            "screen_punch": np.zeros((rounds, count), dtype=np.float32),
            # How many degrees up the kicks of this tick turned the view of a stock bot that did not turn it back.
            "view_climb": np.zeros((rounds, count), dtype=np.float32),
            # The part of the pitch of its view kick that each agent gets if it is a stock bot. Its policy writes it.
            "bot_view_kick": np.full((rounds, count), level0recoil.BOT_VIEW_KICK[1], dtype=np.float32),
            # Published by the engagement model: row s, column j is true when a round of agent s reached agent j
            # this tick.
            "reached": np.zeros((rounds, count, count), dtype=bool),
            # The tick each agent last saw an enemy at in this life, or -1, and the view cone that gives it, in degrees.
            "enemy_tick": np.full((rounds, count), -1, dtype=np.int32),
            "own_shot_tick": np.full((rounds, count), -1, dtype=np.int32),
            "view_cone": np.full((rounds, count), IDLE_CONE, dtype=np.float32),
            **({"sight": np.zeros((rounds, count, count), dtype=bool)} if pair_sight else {}),
            **self._nothing_broken(rounds),
        }
        self.hook_state: list[State] = self._hook_states()
        self._jit_place = self._tick_fn("place", lambda: self._place, 0)
        self._jit_sense = self._tick_fn("sense", lambda: self._sense, (0, None))
        self._jit_hooks = {
            i: self._tick_fn(("hook", i), functools.partial(self._hook_fn, i), (0, 0, 0, 0, None))
            for i, h in enumerate(self.hooks[: self._playing])
            if isinstance(h, JaxHook)
        }
        # A hook that `joins_next` plays in the call of the hook after it: every call costs time for each entry of the
        # state.
        self._jit_joined = {
            i: self._tick_fn(("joined", i), functools.partial(self._joined_fn, i), (0, 0, 0, 0, None))
            for i, (h, after) in enumerate(itertools.pairwise(self.hooks[: self._playing]))
            if getattr(h, "joins_next", False) and isinstance(after, JaxHook)
        }
        self._jit_finish = self._tick_fn("finish", lambda: self._finish, (0, None))
        self.state = DeviceState(self._jit_place(self.state))

    @functools.cached_property
    def _jit_memories(self) -> tuple[Callable[..., Any], Callable[..., Any]]:
        """`_before` and `_after` for every round, jitted."""
        before = self._tick_fn("before", lambda: self._before, (0, 0, None))
        return before, self._tick_fn("after", lambda: self._after, (0, 0, 0, None))

    @property
    def _playing(self) -> int:
        """How many hooks play in the tick; the memories (`MemoryHook`) come after them."""
        return sum(not _is_memory(h) for h in self.hooks)

    def _hook_states(self) -> list[State]:
        """What each hook keeps from tick to tick. The checkpoint rules first take out the defenders that a round plays
        without, so that no other hook takes one of them for alive."""
        if any(_is_memory(h) for h in self.hooks[: self._playing]):
            raise ValueError("a memory goes after every other hook")
        for hook in self.hooks:
            if isinstance(hook, JaxCheckpointRules):
                hook.before_setups(self)
        return [h.setup(self) if isinstance(h, JaxHook) else {} for h in self.hooks]

    def _chosen(self, options: Sequence[Sequence[Sequence[int]]], separation: float) -> Any:
        """Each round's route index per agent: independent draws from the round's key, then `_apart`."""
        sizes = np.array([len(o) for o in options], dtype=np.int32)
        chosen = np.asarray(_draw_routes(jnp.asarray(self.keys), sizes))
        # Players that start at spawn points take one each, as in the game.
        if any(spec.spots for spec in self.agents):
            separation = max(separation, PLAYER_WIDTH)
        chosen = self._apart(options, chosen, separation) if separation > 0.0 else chosen
        # The attackers take theirs in turn. `last_point` is the place in their `TurnList` that the last one took.
        self.last_point = np.zeros(len(self.keys), dtype=np.int32)
        in_turn = [a for a, spec in enumerate(self.agents) if spec.in_turn]
        if in_turn:
            order, chosen = TurnList.of(self.sim_map, len(in_turn)), chosen.copy()
            for r in range(len(self.keys)):
                rng = np.random.default_rng(np.random.SeedSequence([*(int(k) for k in self.keys[r]), 9]))
                chosen[r, in_turn], self.last_point[r] = order.starts(len(in_turn), rng)
        return chosen

    def _drawn_starts(self, options: Any, separation: float) -> tuple[list[list[Any]], np.ndarray[Any, Any]]:
        """The route of each agent of each round, and the point at which it starts with the yaw (degrees) it faces
        there: R x A x 3 (x, y, yaw), NaN for the middle of its area and for a yaw that is not known."""
        chosen = self._chosen(options, separation)
        spots = [spec.spots or ((np.nan, np.nan),) * len(spec.routes) for spec in self.agents]
        yaws = [spec.yaws or (np.nan,) * len(spec.routes) for spec in self.agents]
        points = [[(*spots[a][int(c)][:2], yaws[a][int(c)]) for a, c in enumerate(row)] for row in chosen]
        return [[options[a][int(c)] for a, c in enumerate(row)] for row in chosen], np.asarray(points, np.float32)

    def _apart(self, options: Sequence[Sequence[Sequence[int]]], chosen: Any, separation: float) -> Any:
        """`chosen` (one route index per round and agent) with each agent whose start is within `separation` of an
        earlier-placed agent's start in its round given another route. The placing order and the new route are drawn
        from the round's seed; an agent with no route far enough keeps its own."""
        centers = {a.id: np.asarray(a.center, np.float64) for a in self.sim_map.areas}
        starts = [
            np.asarray(spec.spots, np.float64) if spec.spots else np.stack([centers[route[0]] for route in routes])
            for spec, routes in zip(self.agents, options, strict=True)
        ]
        result = chosen.copy()
        for r in range(len(self.keys)):
            key = self.keys[r]
            rng = np.random.default_rng(np.random.SeedSequence([int(key[0]), int(key[1]), 5]))
            placed: list[Any] = []
            # A random order, so no team is the one that gives way.
            for a in rng.permutation(len(starts)):
                options_at = starts[a]
                if placed:
                    near = np.linalg.norm(options_at[:, None] - np.stack(placed)[None], axis=-1).min(axis=1)
                    free = np.flatnonzero(near >= separation)
                    if near[result[r, a]] < separation and len(free):
                        result[r, a] = free[rng.integers(len(free))]
                placed.append(options_at[result[r, a]])
        return result

    def _tick_fn(self, name: Hashable, build: Callable[[], Callable[..., Any]], in_axes: Any) -> Callable[..., Any]:
        """One step of `step`, `build()` mapped over the rounds and jitted.

        When every JAX hook names its trace (`_loop_key`), the jitted function is kept under that key, the step's
        name and the shapes of its inputs, and later batches with an equal key call it with their own device
        inputs: a batch built for each exam cell traces and compiles each step once, not once per batch. A
        trace reads the calling batch's objects with their device arrays bound to the call's inputs, as the
        whole-batch loop does. Without a key the function is this batch's own."""
        return self._kept_fn(name, lambda: jax.vmap(build(), in_axes=in_axes))

    def _kept_fn(self, name: Hashable, build: Callable[[], Callable[..., Any]]) -> Callable[..., Any]:
        """`build()`, a function of the whole batch, jitted and kept as `_tick_fn` says."""
        statics = self._loop_key(None, False, ())
        if statics is None:
            return _BoundStatic(_jit_call, build())
        owners = self._owners()

        def bound(inputs: list[dict[str, Any]], *args: Any) -> Any:
            with _bound(owners, inputs):
                return build()(*args)

        memo, keys = _InputsMemo(owners), _StepKey("step", name, statics)

        def call(*args: Any) -> Any:
            memo.refresh()
            return _shared_step(keys(memo.shapes, args))(lambda: bound, memo.inputs, *args)

        return call

    def _owners(self) -> tuple[object, ...]:
        """The objects whose device arrays are inputs of the jitted steps and loops: the batch, its hooks and what
        each hook plays through (its `inner_owners`, such as the policies a level 0 wraps)."""
        owners: list[object] = [self]
        for hook in self.hooks:
            owners.append(hook)
            inner = getattr(hook, "inner_owners", None)
            owners.extend(inner() if inner is not None else ())
        return tuple(owners)

    def size(self, n: int) -> int:
        """The length an axis of `n` entries is padded to: `n` itself without a bucket rule."""
        if self.bucket is None:
            return n
        size = int(self.bucket(n))
        if size < n:
            raise ValueError(f"the bucket rule gives {size} for an axis of {n}; it needs at least as many")
        return size

    def padded(self, table: Any, fill: Any, axes: Sequence[int]) -> np.ndarray[Any, Any]:
        """`table` with each axis of `axes` padded at its end with `fill` to its bucket length (`size`)."""
        array = np.asarray(table)
        if self.bucket is None:
            return array
        widths = [(0, self.size(n) - n if axis in axes else 0) for axis, n in enumerate(array.shape)]
        return np.pad(array, widths, constant_values=fill)

    def _tables(  # noqa: PLR0915
        self, sim_map: SimMap, sight_table: tuple[Any, Any] | Literal[False] | None, hull_field: HullField | None
    ) -> None:
        """The map's per-edge and per-area arrays on the device, padded to their buckets when the batch pads."""
        g, self.hull_field = self.geometry, hull_field
        n = len(sim_map.areas)
        self.set_fog(master_fog(sim_map))
        self._water = jnp.asarray(water.batch_table(sim_map.water))
        normals, limits, amounts = hurt.tables(hurts_of(sim_map))
        self._hurts = (
            jnp.asarray(self.padded(normals, 0.0, (0, 1, 2))),
            # A padded plane holds everybody, a padded brush nobody.
            jnp.asarray(self.padded(self.padded(limits, np.inf, (2,)), -np.inf, (0, 1))),
            jnp.asarray(self.padded(amounts, 0.0, (0,))),
        )
        # Edge tables, with one blank edge so a map without edges still indexes. Padded edges are blank too:
        # no route or walk names them.
        f = jnp.float32
        pad = 1 if len(g.seconds) == 0 else 0

        def edges(table: np.ndarray[Any, Any], dtype: Any = f) -> Any:
            blank = np.concatenate([table, np.zeros((pad, *table.shape[1:]), table.dtype)])
            return jnp.asarray(self.padded(blank, 0, (0,)), dtype)

        self._legs = edges(g.legs.reshape(-1, 3))
        self._points = edges(g.points.reshape(-1, 4, 3))
        self._fraction_knots = edges(g.fraction_knots.reshape(-1, 6))
        self._distance_knots = edges(g.distance_knots.reshape(-1, 6))
        self._crossing = edges(g.crossing, jnp.bool_)
        self._ladder = edges(g.ladder, jnp.bool_)
        self._jump = edges(jump_edges(sim_map), jnp.bool_)
        self._fall = edges(g.fall)
        self._target = edges(g.target, jnp.int32)
        self._source = edges(g.source, jnp.int32)
        # The areas a bot counts as standing in at the two ends of each edge, and the nav area of each area for the
        # stock bots: the walk tables lead from one such area to the next (`mapgen.sim.countedareas`).
        counted = counted_in(sim_map)
        self._leads = edges(counted[g.target], jnp.int32)
        self._leaves = edges(counted[g.source], jnp.int32)
        self._under = shared_table(
            sim_map, ("nav_under", self.bucket), lambda: self.padded(botpath.nav_areas_under(sim_map), 0, (0,))
        )
        # Padded areas sit at the origin with an empty rectangle; no edge leads to them.
        self._centers, self._rects, self._heights = (
            jnp.asarray(self.padded(x, 0, (0,)), f) for x in (g.centers, g.rects, g.heights)
        )
        # An input, not a constant of the trace, so maps of other sizes in the same bucket share a program.
        self._real_areas = jnp.asarray(len(g.centers), jnp.int32)
        # The light in each area and its strongest lamps, positions and brightness 0 to 1 (`_viewers`).
        slots = self.size(max([len(a.glare) for a in sim_map.areas] + [1]))
        lamps, brightness = np.zeros((n, slots, 3), np.float32), np.zeros((n, slots), np.float32)
        for area in sim_map.areas:
            for j, lamp in enumerate(area.glare):
                lamps[g.index[area.id], j], brightness[g.index[area.id], j] = lamp.position, min(1.0, lamp.light)
        self._lamps = (jnp.asarray(self.padded(lamps, 0.0, (0,))), jnp.asarray(self.padded(brightness, 0.0, (0,))))
        light = np.zeros(n, np.float32)
        light[[g.index[a.id] for a in sim_map.areas]] = [a.light for a in sim_map.areas]
        self._light = jnp.asarray(self.padded(light, 0.0, (0,)))
        self._area_grid = shared_table(
            sim_map, ("area_grid", self.bucket), lambda: areagrid.area_grid(g.rects, g.heights, self.size)
        )
        self._edge_seconds = edges(g.seconds)
        self._edge_distance = edges(g.distance)
        self._agent_speeds = jnp.asarray(self.speeds, f)
        self._next_edge = jnp.full((1, self.size(n)), -1, jnp.int32)
        # Device inputs, not constants of the trace: batches of the same shapes share a program.
        packed = sim_map.ray_visibility
        assert packed is not None
        # What each area sees as a whole: where an item lies or a shot was fired is known only by its area. Who
        # sees whom is not read from it but from `mapgen.sim.sight` (`_lines_of_sight`).
        self._vis = shared_table(
            sim_map,
            ("sight", self.size(n)),
            # The ray matrix holds no cell for an area and itself, but a player sees its own area.
            lambda: self.padded(
                np.unpackbits(packed, axis=1)[:, :n].astype(bool) | np.eye(n, dtype=bool), False, (0, 1)
            ),
        )
        self._sight_table = None
        if sight_table is None:
            # Without a cast grid the area matrix is the coarse table, one cell per area: areas see each other as a
            # whole, as level 0's tables hold for a region cast without a mesh.
            self._sight_table = (self._vis[:, :, None, None], jnp.zeros((self._vis.shape[0], 4), jnp.float32))
        elif sight_table is not False:
            table, bounds = sight_table
            self._sight_table = (
                jnp.asarray(self.padded(np.asarray(table, bool), False, (0, 1))),
                jnp.asarray(self.padded(np.asarray(bounds, np.float32), 0.0, (0,))),
            )
        # Batches side by side on one map hold one copy of its walls.
        of_field = functools.partial(map_arrays, hull_field)
        self._sight_grid = of_field("view", view_grid_of)
        # What stops the light of a flash: `blast_lines` reads it with the hull field, in cells of the same width.
        self._flash_grid = of_field("sight", grid_of)
        # The plants and view brushes of the map (`mapgen.sim.foliage`).
        self._veils = of_field("veils", foliage.veils_of)
        self._floor_lines: Callable[[Any, Any], Any] | None = None
        self._solid_grid = of_field("solid", solid_grid_of)
        # What stops a blast (`mapgen.sim.jaxexplosives`).
        self._hull_grid = None
        # What takes the power of a round, closed doors too.
        self._wall_grid = None
        self._wall_materials = None
        self._clear_solids = False
        # What breaks on the map (`mapgen.sim.breakage`), None when nothing does.
        self._breaking = of_field(
            "breaking", lambda field: jax.tree.map(jnp.asarray, breakage.of_field(field)), breakage.of_fields
        )
        self._places_of_map: tuple[Any, ...] = getattr(hull_field, "places", ())
        whole = self._breaking is None
        self._blast_grid = of_field(("blast", whole), functools.partial(blast_grid_of, panes=whole))
        if hull_field is not None:
            self._hull_grid = of_field("hull", hull_grid_of)
            fields = fields_with(hull_field)
            layers = max(roundfield.solids_of(f).floors.shape[-1] for f in fields)

            def solids(field: HullField) -> HullField:
                return roundfield.with_layers(roundfield.solids_of(field), layers)

            self._wall_grid = of_field("walls", lambda field: hull_grid_of(solids(field)))
            if roundfield.solids_of(hull_field).materials is not None:
                self._wall_materials = of_field("materials", lambda field: jnp.asarray(solids(field).materials))
                self._wall_costs = tuple(jnp.asarray(c) for c in roundfield.costs(bullet_pierce.wall_costs()))
                # On a map without such a solid the second reading of the lines costs a round nothing.
                self._clear_solids = any(roundfield.has_clear(roundfield.solids_of(f)) for f in fields)

    # -- host helpers ----------------------------------------------------

    def set_fog(self, fog: tuple[float, float, float] | None) -> None:
        """Play with the fog `fog` (`fogsight.master_fog`). Its numbers are inputs of the program, so maps with other
        fog share one."""
        self._fog = None if fog is None else tuple(jnp.asarray(x, jnp.float32) for x in (*fog, 1.0 / (fog[1] - fog[0])))

    def _set_viewers(self, low_light: Darkness | None, strength: float | None) -> None:
        """Who sees how (`mapgen.sim.sight.Viewers`), from the batch's hooks, and who is whose enemy."""
        # What low light hides. A map without light data has light 0 everywhere: it plays without.
        self.low_light = low_light if any(a.light > 0.0 for a in self.sim_map.areas) else None
        self._low_light_strength = strength
        self._enemies = jnp.asarray(self.team[:, None] != self.team[None, :])
        # The game's own bots see otherwise than ours: the teams whose policy is a model of one.
        stock = {t for h in self._owners()[1:] for t, m in getattr(h, "movements", {}).items() if m == "stock_bot"}
        self._stock_viewers = jnp.asarray(np.isin(self.team, sorted(stock)), jnp.bool_)
        # What makes our bots miss a target (`_viewers`), from the hook that gives them their observation.
        noises = [n for h in self._owners()[1:] if (n := getattr(h, "position_noise", None)) is not None]
        self._noise: PositionNoise | None = noises[0] if noises else None

    def rekey(self, keys: np.ndarray[Any, np.dtype[np.uint32]]) -> None:
        """Play the rounds with other keys, before the first tick."""
        self.keys = keys
        self.state["sight_key"] = np.asarray(keys, np.uint32).copy()
        self.state["low_light_strength"] = self._low_light_strengths()

    def _low_light_strengths(self) -> np.ndarray[Any, np.dtype[np.float32]]:
        """R: the strength of low light in each round, drawn from 0 to 1 by the round's key when none is given."""
        if self._low_light_strength is not None:
            return np.full(len(self.keys), self._low_light_strength, np.float32)
        draws = [np.random.default_rng([LOW_LIGHT_SEED, *(int(w) for w in key)]).random() for key in self.keys]
        return np.array(draws, np.float32)

    def _seconds(self, route_edges: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        g = self.geometry
        if len(g.seconds) == 0:
            return np.zeros(route_edges.shape, dtype=np.float32)
        seconds: np.ndarray[Any, Any] = np.maximum(
            g.seconds[route_edges], g.distance[route_edges] / self.speeds[None, :, None]
        ).astype(np.float32)
        return seconds

    @staticmethod
    def _host(state: State) -> State:
        return {name: np.array(value) for name, value in jax.device_get(state).items()}

    @property
    def time(self) -> float:
        """Game seconds since round start."""
        return self.tick * TICK

    @property
    def alive(self) -> np.ndarray[Any, np.dtype[np.bool_]]:
        """Which agents are alive, R x A; a host hook may change it in place."""
        result: np.ndarray[Any, np.dtype[np.bool_]] = self.state["alive"]
        return result

    @property
    def health(self) -> np.ndarray[Any, np.dtype[np.float32]]:
        """Each agent's health, R x A: 0 to `FULL_HEALTH`, 0 for a dead agent."""
        result: np.ndarray[Any, np.dtype[np.float32]] = self.state["health"]
        return result

    @property
    def round_over(self) -> np.ndarray[Any, np.dtype[np.bool_]]:
        result: np.ndarray[Any, np.dtype[np.bool_]] = self.state["round_over"]
        return result

    @property
    def positions(self) -> np.ndarray[Any, np.dtype[np.float32]]:
        """Each agent's position, R x A x 3."""
        result: np.ndarray[Any, np.dtype[np.float32]] = self.state["positions"]
        return result

    @property
    def sight_positions(self) -> np.ndarray[Any, np.dtype[np.float32]]:
        """Where each agent's sight starts, below its eye, R x A x 3: its position, with z following the
        ladder while it climbs."""
        result: np.ndarray[Any, np.dtype[np.float32]] = np.concatenate(
            [self.state["positions"][..., :2], self.state["eye_z"][..., None]], axis=-1
        )
        return result

    @property
    def area_ids(self) -> np.ndarray[Any, np.dtype[np.int64]]:
        """The nav area id each agent counts as inside, R x A."""
        result: np.ndarray[Any, np.dtype[np.int64]] = self.geometry.ids[peek(self.state, "area_index")]
        return result

    @property
    def finished(self) -> bool:
        return bool(peek(self.state, "round_over").all())

    # -- one round, in JAX -------------------------------------------------

    def _height_at(self, area: Any, xy: Any) -> Any:
        return areagrid.height_at(self._rects[area], self._heights[area], xy)

    def start_positions(self) -> np.ndarray[Any, Any]:
        """Where each agent of each round (R x A x 3) stands before the first tick: at its spawn point or, without
        one, in the middle of its area."""
        tables = {name: getattr(self, name) for name in _START_TABLES}
        return np.asarray(_starts(tables, {name: self.state[name] for name in _START_STATE}, self._start_points))

    def _current(self, s: State) -> tuple[Any, Any]:
        """The edge each agent walks and how long it takes: from its route, or on a walk from the next-hop table."""
        slot = jnp.minimum(s["step_index"], s["route_edges"].shape[-1] - 1)
        edge = jnp.take_along_axis(s["route_edges"], slot[:, None], axis=1)[:, 0]
        duration = jnp.take_along_axis(s["route_seconds"], slot[:, None], axis=1)[:, 0]
        walking = s["walk"] >= 0
        hop = jnp.maximum(self.next_edge(jnp.maximum(s["walk"], 0), s["walk_from"]), 0)
        hop_seconds = jnp.maximum(self._edge_seconds[hop], self._edge_distance[hop] / self._agent_speeds)
        return jnp.where(walking, hop, edge), jnp.where(walking, hop_seconds, duration)

    def use_walks(self, next_edge: Any) -> None:
        """Let hooks send agents on walks: `next_edge` is T x N, the first edge from each area on the walk
        to each of T targets (-1 at the target). A hook starts a walk by setting the agent's `walk` row,
        `walk_from` (its area), `route_length` (the walk's edges) and `step_index` 0. The table takes two bytes an
        entry where the map's edges fit: it has a row for each place a bot can go to."""
        table = np.asarray(next_edge)
        small = self._target.shape[0] < _NO_EDGE
        self._next_edge = jnp.asarray(np.where(table < 0, _NO_EDGE, table).astype(np.uint16) if small else table)

    def next_edge(self, walk: Any, area: Any) -> Any:
        """The first edge from `area` on the walk of row `walk`, -1 at its end or with no walk."""
        edge = self._next_edge[walk, area]
        return edge if edge.dtype == jnp.int32 else jnp.where(edge == _NO_EDGE, -1, edge.astype(jnp.int32))

    def walk_edge(self, s: State, players: Any, here: Any) -> Any:
        """The next edge of each of `players` on its walk from the area `here`: of the path its stock bot chose
        (`mapgen.sim.botpath`) while it is on that, else of the walk table."""
        hop = self.next_edge(jnp.maximum(s["walk"][players], 0), here)
        if "path_edges" not in s:
            return hop
        edges = s["path_edges"][players]
        # The last one that leaves this area comes first; a stock bot counts as in the nav area under it.
        path, nav = jnp.maximum(edges, 0), self._under[here][:, None]
        leaves = (edges >= 0) & ((self._source[path] == nav) | (self._under[self._leaves[path]] == nav))
        chosen = jnp.take_along_axis(edges, jnp.argmax(leaves, axis=-1)[:, None], 1)[:, 0]
        return jnp.where(leaves.any(axis=-1), chosen, hop)

    def _place(self, s: State) -> State:
        """Positions and areas from each agent's edge and progress."""
        moving = s["step_index"] < s["route_length"]
        edge, duration = self._current(s)
        fraction = jnp.where(duration > 0, s["progress"] / jnp.where(duration > 0, duration, 1.0), 0.0)
        fraction = jnp.clip(fraction, 0, 1)
        legs, points = self._legs[edge], self._points[edge]
        travelled = distance_travelled(jnp, fraction, self._fraction_knots[edge], self._distance_knots[edge])
        ends = jnp.cumsum(legs, axis=-1)
        starts = ends - legs
        leg = jnp.minimum((travelled[..., None] > ends).sum(axis=-1), 2)
        leg_start = jnp.take_along_axis(starts, leg[..., None], axis=-1)[..., 0]
        leg_length = jnp.take_along_axis(legs, leg[..., None], axis=-1)[..., 0]
        safe = jnp.where(leg_length > 0, leg_length, 1.0)
        t = jnp.clip(jnp.where(leg_length > 0, (travelled - leg_start) / safe, 0.0), 0, 1)
        a = jnp.take_along_axis(points, leg[..., None, None], axis=-2)[..., 0, :]
        b = jnp.take_along_axis(points, (leg + 1)[..., None, None], axis=-2)[..., 0, :]
        on_edge = a + (b - a) * t[..., None]
        passed = self._crossing[edge] & (travelled > legs[..., 0] + legs[..., 1] / 2)
        edge_area = jnp.where(passed, self._target[edge], self._source[edge])
        area = jnp.where(moving, edge_area, s["goal"])
        xy = jnp.where(moving[..., None], on_edge[..., :2], self._centers[s["goal"]][..., :2])
        rect = self._rects[area]
        xy = jnp.clip(xy, rect[..., :2], rect[..., 2:])
        surface = self._height_at(area, xy)
        position = jnp.concatenate([xy, surface[..., None]], axis=-1)
        climbing = moving & self._ladder[edge]
        eye_z = jnp.where(climbing, on_edge[..., 2], surface)
        # The knots end the walk to the foot, the mount, the climb, the dismount and the walk after it.
        knots = self._fraction_knots[edge]
        on_ladder = climbing & (fraction >= knots[..., 2]) & (fraction < knots[..., 3])
        if "motor_driven" in s:
            # An agent its own motor moves (`mapgen.sim.level0hook.Level0Hook`) stays where the motor put it, in
            # the area under it.
            free = s["motor_driven"]
            here = self.area_at(s["positions"])
            area = jnp.where(free, here, area)
            position = jnp.where(free[..., None], s["positions"], position)
            # Its ladder state is the hook's (`mapgen.sim.level0hook.Level0Hook`), kept as it left it.
            climbing = jnp.where(free, s["climbing"], climbing)
            on_ladder = jnp.where(free, s["on_ladder"], on_ladder)
            eye_z = jnp.where(free, s["positions"][..., 2], eye_z)
        return {
            **s,
            "area_index": area.astype(jnp.int32),
            "positions": position,
            "climbing": climbing,
            "on_ladder": on_ladder,
            "eye_z": eye_z,
        }

    def area_at(self, position: Any) -> Any:
        """The index of the area each point (... x 3) stands in (`mapgen.sim.areagrid.area_at`)."""
        return areagrid.area_at(self._area_grid, self._rects, self._heights, self._real_areas, position)

    def areas_under(self, position: Any) -> Any:
        """`area_at` for the host, as one compiled function."""
        return _areas_under(*self.area_tables(), position)

    def area_tables(self) -> tuple[Any, ...]:
        """What `area_at` finds the area under a point with, before the point."""
        return self._area_grid, self._rects, self._heights, self._real_areas

    def hurries(self, s: State) -> Any:
        """Whether each agent sprints: its goal is farther than the distance beyond which its policy lets it hurry
        (`TeamOrders.hurry_over`)."""
        left = jnp.linalg.norm(s["positions"] - self._centers[s["goal"]], axis=-1)
        return s["alive"] & ~s["climbing"] & (left > s["hurry_over"])

    def _move(self, s: State, tick: Any, passes: int | None = None) -> tuple[State, Any]:
        """Advance every agent by one tick along its edges; also whether an agent still has an edge to finish.

        With `passes` None the edges are followed in a loop until none is finished, and the flag is False.
        Otherwise exactly `passes` steps are taken, with no loop: a step where no edge is finished changes
        nothing, so the result is the loop's whenever the flag is False."""
        live = ~s["round_over"]
        active = live & s["alive"] & (s["step_index"] < s["route_length"])
        # The edges are timed at the run speed: a bot that sprints is that much further on.
        passed = TICK * jnp.where(self.hurries(s), SPRINT_SPEED / RUN_SPEED, 1.0) if "hurry_over" in s else TICK
        progress = jnp.where(active, s["progress"] + passed, s["progress"])

        walking = s["walk"] >= 0

        def pending(c: tuple[Any, ...]) -> Any:
            step, prog, act, start = c[0], c[1], c[4], c[5]
            _, duration = self._current({**s, "step_index": step, "walk_from": start})
            return jnp.any(act & (prog >= duration))

        def advance(c: tuple[Any, ...]) -> tuple[Any, ...]:
            step, prog, arrived_tick, rest, act, start, lost = c
            edge, duration = self._current({**s, "step_index": step, "walk_from": start})
            over = act & (prog >= duration)
            # An agent that finishes a drop edge lands: the fall costs health like any other damage.
            lost = lost + jnp.where(over, jumping.drop_damage(self._fall[edge], self.play_values), 0.0)
            prog = jnp.where(over, prog - duration, prog)
            step = jnp.where(over, step + 1, step)
            start = jnp.where(over & walking, self._leads[edge], start)
            arrived = over & (step >= s["route_length"])
            arrived_tick = jnp.where(arrived, tick, arrived_tick)
            rest = jnp.where(arrived, prog, rest)
            prog = jnp.where(arrived, 0.0, prog)
            return step, prog, arrived_tick, rest, act & ~arrived, start, lost

        carry = (
            s["step_index"],
            progress,
            s["arrived_tick"],
            s["arrived_rest"],
            active,
            s["walk_from"],
            jnp.zeros_like(s["health"]),
        )
        if passes is None:
            carry, left = jax.lax.while_loop(pending, advance, carry), jnp.asarray(False)
        else:
            for _ in range(passes):
                carry = advance(carry)
            left = pending(carry)
        step, progress, arrived_tick, rest, _, start, fall_lost = carry
        if "motor_driven" in s:
            # A motor-driven agent pays for its own landing (`mapgen.sim.level0hook.Level0Hook`), not for an edge.
            fall_lost = jnp.where(s["motor_driven"], 0.0, fall_lost)
        # Whoever has the eyes under water where the last tick left it drowns when its air is gone.
        below = live & s["alive"] & drowning.submerged(jnp, self._water, self._eyes(s))
        under, drowned = drowning.step(jnp, s["under_water"], below, TICK)
        health = jnp.maximum(s["health"] - fall_lost - drowned, 0.0)
        dies, again = suicide.step(
            jnp, s["suicide_order"], live & s["alive"], s["suicide_next"], tick, wait=round(suicide.WAIT_SECONDS / TICK)
        )
        health = jnp.where(dies, 0.0, health)
        # The triggers that hurt, as drowning where the last tick left each body.
        hurting = s["hurt_pass"], s["hurt_in"], s["hurt_done"]
        health, hurting = hurt.step(jnp, self._hurts, s["positions"], health, live & s["alive"], hurting, tick)
        s = {
            **s,
            "hurt_pass": hurting[0],
            "hurt_in": hurting[1],
            "hurt_done": hurting[2],
            "under_water": under.astype(jnp.float32),
            "suicide_order": jnp.zeros_like(s["suicide_order"]),
            "suicide_next": again.astype(jnp.int32),
            "health": health,
            # Of a motor-driven agent the hook of level 0 says it.
            "pain_fall": jnp.where(s["motor_driven"], s["pain_fall"], fall_lost > 0.0)
            if "motor_driven" in s
            else fall_lost > 0.0,
            "alive": s["alive"] & (health > 0.0),
            "step_index": step,
            "progress": progress,
            "arrived_tick": arrived_tick,
            "arrived_rest": rest,
            "walk_from": start,
        }
        return self._place(s), left

    def eyes(self) -> np.ndarray[Any, np.dtype[np.float32]]:
        """Each agent's eye at the batch's tick, R x A x 3, at the height of its stance."""
        return np.asarray(self.eyes_held())

    def eyes_held(self) -> Any:
        """`eyes`, left on the device."""
        return _every_eye({k: as_held(self.state, k) for k in _EYE_KEYS if k in self.state})

    def _eyes(self, s: State) -> Any:
        """A x 3: each agent's eye (`eyes_of`)."""
        return eyes_of(s)

    @staticmethod
    def _looks(s: State) -> Any:
        """A x 2: the yaw and pitch (degrees) that each agent's view cone is around: its view and the aim punch of its
        gun, which moves the eyes of a bot of the game and the picture of a player."""
        return s["view"].at[:, 1].add(s.get("aim_punch", 0.0) + s.get("screen_punch", 0.0))

    def _lines_of_sight(self, s: State, tick: Any) -> tuple[Any, Any, Any]:
        """A x A each: the pairs of living agents, of any team, with no wall between them this tick, those where the row
        would see the column if it looked there, and those where it does."""
        area = s["area_index"]
        living = s["alive"][:, None] & s["alive"][None, :]
        feet = jnp.concatenate([s["positions"][:, :2], s["eye_z"][:, None]], axis=-1)
        eyes = self._eyes(s)
        line = pair_sight(self._sight_table, self._sight_grid, area, s["positions"], eyes)
        line = (line | self._past_boards(s, eyes, eyes, self._sight_grid)) & living & ~s["round_over"]
        clear = line & clear_of(feet, s["positions"], tick, self._obscurants(s, tick), eyes)
        return line, clear, clear & in_cone(self._looks(s), s["view_cone"], eyes) if "view" in s else clear

    def ahead(self, s: State) -> Any:
        """A x A: whether the row's view cone holds the column. A bot without a view looks to all sides."""
        if "view" not in s:
            return jnp.ones((s["alive"].shape[0],) * 2, jnp.bool_)
        return in_cone(self._looks(s), s["view_cone"], self._eyes(s))

    def _obscurants(self, s: State, tick: Any) -> Obscurants:
        """The smoke clouds, fires, fog and flash blindness of this round at `tick`, for `mapgen.sim.sight`."""
        smoke = None
        if self.smoke_radius is not None:
            clouds = s["smoke_center"], s["smoke_until"]
            smoke = Smoke(*clouds, self.smoke_radius, self.smoke_life_ticks, s.get("dust"))
        fire = None
        if self.fire_sight is not None and "fire_start" in s:
            fires = s["fire_start"].size
            live, radius = fire_extent(
                jnp,
                tick,
                s["fire_start"].reshape(-1),
                value_rows(jnp, s["fire_row"], s["fire_kind"]).reshape(-1),
                *self.fire_sight,
            )
            burning = (s["flame_until"] > tick).any(-1)
            fire = Fire(s["fire_center"].reshape(fires, 3), radius, live, burning)
        fog = None if self._fog is None else Fog(*self._fog)
        flash = None
        if "blind_peak" in s:
            flash = Flash(_flash_peak(s), s["blind_from"], s["blind_ticks"])
        return Obscurants(smoke=smoke, fire=fire, fog=fog, flash=flash, viewers=self._viewers(s))

    def _viewers(self, s: State) -> Viewers:
        """How the agents of this round see: their draws' key, who is a stock bot, and what darkness, glare and cover
        hide from the others."""
        noise, dark = self._noise, self.low_light
        viewers = Viewers(key=s["sight_key"], stock=self._stock_viewers, veils=self._veils)
        glare = None if noise is None else noise.glare
        if noise is not None and noise.concealment is not None:
            still = jnp.where(s["holding"], 1.0, noise.concealment.moving_scale)
            viewers = viewers._replace(cover=noise.concealment, hidden=still)
        if dark is None and glare is None:
            return viewers
        seen: Any = jnp.ones((), jnp.float32)
        if dark is not None:
            most = jnp.minimum(dark.miss_dark * _per_viewer(s, "poor_light"), 1.0)
            seen = seen * (1.0 - s["low_light_strength"] * most * self._dark_share(s, glare, dark))
            # Goggles that have just gone on take the view from their wearer for a moment.
            goggles = s["night_vision_order"] & s["night_vision_gear"]
            seen = seen * (1.0 - weaponlights.glare_share(goggles, s["night_vision_worn"]))[:, None]
        if glare is not None:
            seen = seen * (1.0 - jnp.minimum(self._dazzled(s, glare) * _per_viewer(s, "poor_light"), 1.0))
        return viewers._replace(miss=1.0 - seen)

    def _dark_share(self, s: State, glare: Glare | None, dark: Darkness) -> Any:
        """A x A: the share (0 to 1) of missing light of each agent for each viewer (`Darkness`). A lit flashlight adds
        light to its bearer and to those in its beam, and a lamp that faces the viewer is as easy to see as in full
        light (`mapgen.sim.weaponlights`, as of the tick before). A viewer with night vision goggles on misses none."""
        light = self._light[s["area_index"]]
        if glare is not None:
            light = glare_module.lit_light(glare, light, self._lit(glare), dark.full_light, jnp)
        shows: Any = jnp.zeros((light.shape[0], light.shape[0]), jnp.bool_)
        if "beam_light" in s:
            light, shows = light + dark.full_light * s["beam_light"], s["light_shows"]
        goggles = s["night_vision_order"] & s["night_vision_gear"]
        return weaponlights.dark_share(light, dark.full_light, shows, goggles)

    def _lit(self, glare: Glare) -> Any:
        """A: who has a lit flashlight. A number past the last agent (an exam may seat fewer) has none."""
        lit = np.zeros(len(self.agents), bool)
        lit[[a for a in glare.lit if a < len(self.agents)]] = True
        return jnp.asarray(lit)

    def _dazzled(self, s: State, glare: Glare) -> Any:
        """A x A: the chance that each agent misses each other one because a light shines at it: a flashlight that is on
        (switched on by its bearer, or lit by the settings), aimed along its bearer's view, or one of the strongest
        lamps of the viewer's area, which shine every way."""
        count = len(self.agents)
        eyes = self._eyes(s)
        yaw = jnp.radians(s["look_yaw"])
        beam = jnp.stack([jnp.cos(yaw), jnp.sin(yaw), jnp.zeros_like(yaw)], axis=-1)
        others = ~jnp.eye(count, dtype=jnp.bool_)
        lit = self._lit(glare) | (s["siderail_on"] & (s["siderail_kind"] == weaponlights.FLASHLIGHT))
        shines = jnp.where(lit & s["alive"] & others, 1.0, 0.0)
        lamps, brightness = self._lamps[0][s["area_index"]], self._lamps[1][s["area_index"]]
        every = (count, count, 3)
        source = jnp.concatenate([jnp.broadcast_to(eyes[None], every), lamps], axis=1)
        beams = jnp.concatenate([jnp.broadcast_to(beam[None], every), jnp.zeros_like(lamps)], axis=1)
        # A flashlight never hides its own bearer.
        own = jnp.concatenate([jnp.eye(count, dtype=jnp.bool_), jnp.zeros((count, lamps.shape[1]), jnp.bool_)], axis=1)
        missed: Any = glare_module.miss_chance(
            glare,
            eyes[:, None],
            s["look_yaw"][:, None],
            target=eyes[None],
            source=source[:, None],
            beam=beams[:, None],
            brightness=jnp.concatenate([shines, brightness], axis=1)[:, None],
            own=own[None],
            xp=jnp,
        )
        return missed

    def shot_lines(self, s: State) -> Any:
        """A x A: the pairs of living agents with nothing solid between their eyes where they stand now, after the
        hooks before moved them: a round of the row can reach the column. Smoke, fire, fog and a flash hide a player
        and stop no round."""
        area = s["area_index"]
        if "motor_driven" in s:
            area = jnp.where(s["motor_driven"], self.area_at(s["positions"]), area)
        eyes = self._eyes(s)
        lines = pair_sight(self._sight_table, self._sight_grid, area, s["positions"], eyes)
        lines = lines | self._past_boards(s, eyes, eyes, self._sight_grid)
        apart = ~jnp.eye(area.shape[0], dtype=jnp.bool_)
        return lines & apart & s["alive"][:, None] & s["alive"][None, :]

    @property
    def reads_walls(self) -> bool:
        """Whether a wall between two agents can take a part of a round: the map has a field with materials."""
        return self._wall_materials is not None and self._wall_grid is not None

    def shot_walls(self, s: State, lines: Any, off: Any) -> Any:
        """A x A: the power the walls between two agents take from a round (`mapgen.sim.wall_penetration`), inf where no
        round gets through. `off` (A x A, degrees) is how far each agent is off the line of a round that leaves this
        tick, inf for the agents that fire none. On an open line (`lines`: `shot_lines`) only glass takes any: what does
        not break, and a whole pane, from the rounds of the tick that breaks it.

        Reading the walls of a line costs much more than a sight test. So one tick reads at most `WALL_LINES` shut lines
        and, on a map with such glass, as many open ones: those of the agents nearest to a line of fire. Every other
        shut line stops the round, and every other open one costs it nothing."""
        power = jnp.where(lines, 0.0, jnp.inf)
        if not self.reads_walls:
            return power
        power = self._solids_read(s, power, off, ~lines, shut=True)
        if self._clear_solids:
            power = self._solids_read(s, power, off, lines, shut=False)
        return power if self._breaking is None else self._panes_read(s, power, off)

    def _panes_read(self, s: State, power: Any, off: Any) -> Any:
        """`power` (A x A) with what the whole panes take from the round that breaks them (`breakage.pane_use`), on the
        `WALL_LINES` lines nearest to a line of fire (`off`) that a round gets along."""
        table, taken = self._breaking, s["breaking_taken"]
        assert table is not None
        count, eyes = off.shape[0], self._eyes(s)
        near = jnp.where(jnp.isfinite(power) & (off < WALL_ANGLE), off, jnp.inf).reshape(-1)
        found, pick = jax.lax.top_k(-near, min(WALL_LINES, near.shape[0]))
        pays = jax.vmap(lambda a, b: breakage.pane_use(table, 0, taken, a, b, self._wall_costs[0]))(
            eyes[pick // count], eyes[pick % count]
        )
        return power.reshape(-1).at[pick].add(jnp.where(jnp.isfinite(found), pays, 0.0)).reshape(count, count)

    def _solids_read(self, s: State, power: Any, off: Any, asked: Any, *, shut: bool) -> Any:
        """`power` (A x A) with what the solids take on the `WALL_LINES` lines of `asked` (A x A) nearest to a line of
        fire (`off`), which are `shut` to sight or open (`bullet_pierce.line_use`)."""
        grid, codes = self._wall_grid, self._wall_materials
        assert grid is not None
        count = off.shape[0]
        alive = s["alive"][:, None] & s["alive"][None, :] & ~jnp.eye(count, dtype=jnp.bool_)
        near = jnp.where(asked & alive & (off < WALL_ANGLE), off, jnp.inf).reshape(-1)
        found, pick = jax.lax.top_k(-near, min(WALL_LINES, near.shape[0]))
        eyes = self._eyes(s)
        shooter, body = pick // count, pick % count
        use = functools.partial(bullet_pierce.line_use, grid, materials=codes, costs=self._wall_costs, shut=shut)
        taken = jax.vmap(use)(eyes[shooter], eyes[body])
        flat = power.reshape(-1)
        return flat.at[pick].set(jnp.where(jnp.isfinite(found), taken, flat[pick])).reshape(count, count)

    def shot_end(self, s: State, target: Any, line: Any) -> Any:
        """A x 3: where a round of each agent ends when it hits no player: at the first wall along `line` (A x 2, the
        yaw and pitch in degrees it leaves by), NaN when it meets none. Without a field of the map's walls, at the
        player `target` (A)."""
        grid = self._wall_grid
        if grid is None:
            return s["positions"][target]
        yaw, pitch = jnp.radians(line[:, 0]), jnp.radians(line[:, 1])
        way = jnp.stack([jnp.cos(pitch) * jnp.cos(yaw), jnp.cos(pitch) * jnp.sin(yaw), jnp.sin(pitch)], axis=-1)
        eyes = self._eyes(s)
        return jax.vmap(lambda eye, end: open_point(grid, eye, end))(eyes, eyes + LONGEST_SHOT * way)

    def pair_sight(self, s: State, tick: Any) -> Any:
        """A x A: the pairs of living agents, of any team, where the row sees the column this tick."""
        return self._lines_of_sight(s, tick)[2]

    def teammate_sight(self, s: State, tick: Any) -> Any:
        """A x A: the teammates each agent sees, by the test that gives the enemies it sees; never itself."""
        mates = ~self._enemies & ~jnp.eye(self._enemies.shape[0], dtype=jnp.bool_)
        return self._lines_of_sight(s, tick)[2] & mates

    def point_sight(self, s: State, points: Any, areas: Any, tick: Any) -> Any:
        """A x S: the agents that see each of `points` (S x 3, in the areas `areas`) this tick, by the walls, the eye
        line, the smoke and the plants that decide which players they see."""
        return self.through_smoke(s, points, self.no_wall(s, points, areas), tick)

    def through_smoke(self, s: State, points: Any, clear: Any, tick: Any) -> Any:
        """A x S: `clear` (no wall is between each agent and each of `points`) for the living agents whom neither smoke
        nor a plant keeps from seeing the point."""
        smoke = self._obscurants(s, tick).smoke
        if smoke is not None:
            # Smoke is a solid ball to a stock bot, and our bots see into it by depth, as with players.
            eyes, viewers = self._eyes(s), self._viewers(s)
            count = eyes.shape[0]
            solid = smoke_hides(jnp, jnp.concatenate([eyes, points]), smoke, tick)[:count, count:]
            look = held_draws(viewers.key, POINT_SEED, clear.shape, tick)
            partly = look < cover_chance(eyes, points, tick, smoke, cover=viewers.cover)
            clear = clear & jnp.where(self._stock_viewers[:, None], ~solid, partly)
        if self._veils is not None:
            eyes, viewers = self._eyes(s), self._viewers(s)
            depth = foliage.depth_in(self._veils, eyes, points)
            veiled = foliage.hides_from_stock(self._veils, s["positions"], eyes, points, depth)
            seen = held_draws(viewers.key, PLANT_SEED, clear.shape, tick) < plant_chance(depth, viewers.cover)
            clear = clear & jnp.where(self._stock_viewers[:, None], ~veiled, seen)
        return clear & s["alive"][:, None]

    def _nothing_broken(self, rounds: int) -> State:
        """The state of the map's breakables at the start of a round: the damage that each has taken
        (`breakage.broken`), rounds x D. Empty when nothing on the map breaks."""
        if self._breaking is None:
            return {}
        return {"breaking_taken": np.zeros((rounds, self._breaking.health.shape[1]), dtype=np.float32)}

    @property
    def breaking(self) -> breakage.Breakables | None:
        """What breaks on the map (`mapgen.sim.breakage`), None when nothing does."""
        return self._breaking

    def falling(self, stages: Sequence[Any]) -> Any:
        """`breakage.fallen_at` of the map for a round of these `stages`; None when nothing on the map breaks."""
        if self._breaking is None:
            return None
        return jnp.asarray(breakage.fallen_at(np.asarray(self._breaking.falls[0]), self._places_of_map, stages))

    def broken(self, s: State) -> Any:
        """D: how far each breakable of the map is out of the way in the round (`breakage.opening`), for the moves of
        the bots; None when nothing on it breaks."""
        return None if self._breaking is None else breakage.opening(self._breaking, 0, s["breaking_taken"])

    def _shots_break(self, s: State, targets: Any, reach: Any) -> State:
        """The state after the rounds of each agent that fires at `targets` (A, -1: it does not) met what breaks on
        their line, up to the first wall within `reach` (A). A round that misses flies on along the same line."""
        if self._breaking is None or self._sight_grid is None:
            return s
        table, taken = self._breaking, s["breaking_taken"]
        eyes = self._eyes(s)
        ends = s["positions"][jnp.maximum(targets, 0)] + jnp.array([0.0, 0.0, _CHEST], jnp.float32)
        line = ends - eyes
        ahead = line / jnp.maximum(jnp.linalg.norm(line, axis=-1, keepdims=True), 1.0)
        sight = self._sight_grid
        hit = jax.vmap(lambda fires, a, b, far: breakage.shot(table, 0, taken, fires, a, b, far, sight))(
            targets >= 0, eyes, ahead, jnp.minimum(reach, breakage.FAR)
        )
        lost = hit.sum(axis=0) * breakage.ONE_ROUND
        return {**s, "breaking_taken": breakage.hurt(table, 0, taken, lost, "bullet", values=self.play_values)}

    def _past_boards(self, s: State, eyes: Any, points: Any, grid: Any) -> Any:
        """A x S: the line from each of `eyes` to each of `points` is open in the field `grid` because a board on it
        broke (`breakage.past_boards`)."""
        if self._breaking is None or grid is None:
            return jnp.zeros((), jnp.bool_)
        table, taken = self._breaking, s["breaking_taken"]

        def past(eye: Any, point: Any) -> Any:
            return breakage.past_boards(table, 0, taken, eye, point, grid)

        return jax.vmap(lambda eye: jax.vmap(lambda point: past(eye, point))(points))(eyes)

    def muffled(self, s: State, points: Any, areas: Any) -> Any:
        """A x S: a wall or a pane is between the eyes of each agent and each of `points`, which makes a sound from
        there quieter. A fence or a grate does not."""
        return ~self.no_wall(s, points, areas, glass=True)

    def no_wall(self, s: State, points: Any, areas: Any, *, glass: bool = False) -> Any:
        """A x S: no wall is between the eyes of each agent and each of `points` (S x 3, in the areas `areas`), by the
        exact line when the batch has the sight grid, else by the areas. With `glass`, a pane counts as a wall too; the
        areas know no panes."""
        viewers, eyes = s["area_index"], self._eyes(s)
        grid = self._blast_grid if glass else self._sight_grid
        if grid is not None:
            clear = jax.vmap(lambda eye: jax.vmap(lambda point: eye_line_clear(grid, eye, point))(points))(eyes)
            clear |= self._past_boards(s, eyes, points, grid)
            if glass and self._breaking is not None:
                # The grid holds only the glass that never breaks. The rest counts as long as it is whole.
                table, taken = self._breaking, s["breaking_taken"]
                clear &= ~jax.vmap(lambda eye: breakage.crossed(table, 0, taken, eye, points)[1])(eyes)
        elif self._sight_table is None:
            clear = jnp.ones((eyes.shape[0], points.shape[0]), jnp.bool_)
        else:
            sight, bounds = self._sight_table
            clear = jax.vmap(
                lambda viewer: jax.vmap(lambda area, point: grid_seen(sight, bounds, viewer, area, point))(
                    areas, points
                )
            )(viewers)
            clear = clear | (viewers[:, None] == areas[None, :])  # nothing of an area hides one part from another
        return clear

    def eyes_to_floor(self, points: Any, wanted: Any = None, *, above: float = RISE) -> np.ndarray[Any, Any] | None:
        """R x A x C: no wall is between the eyes of each agent and each small thing that lies at `points` (R x C x 3)
        in the current state; None without the sight grid. The line ends `above` the floor and a cell before the thing,
        so neither what it lies on nor what it leans on hides it. Only the lines of `wanted` (R x A x C, None for all)
        are cast, the others are False."""
        grid = self._sight_grid
        if grid is None:
            return None
        ends = np.asarray(points, np.float32) + np.asarray([0.0, 0.0, above], np.float32)
        shape = (*peek(self.state, "alive").shape, ends.shape[1])
        rounds, agents, things = np.nonzero(np.ones(shape, bool) if wanted is None else np.broadcast_to(wanted, shape))
        clear = np.zeros(shape, bool)
        if not len(rounds):
            return clear
        if self._floor_lines is None:
            self._floor_lines = functools.partial(_jit_floor_lines, grid, self._breaking)
        eyes, ends = self.eyes()[rounds, agents], ends[rounds, things]
        taken = peek(self.state, "breaking_taken") if "breaking_taken" in self.state else None
        parts = [eyes, ends] if taken is None else [eyes, ends, np.asarray(taken)[rounds]]
        found = []
        # Blocks of one size, so the lines are compiled once however many there are.
        for first in range(0, len(eyes), FLOOR_LINES):
            block = [part[first : first + FLOOR_LINES] for part in parts]
            count = len(block[0])
            full = [np.resize(part, (FLOOR_LINES, part.shape[1])) for part in block]
            found.append(np.asarray(self._floor_lines(*full))[:count])
        clear[rounds, agents, things] = np.concatenate(found)
        return clear

    def _sight(self, s: State, tick: Any) -> tuple[State, Any]:
        # A bot is in an attack while its gun fires (the shots of the last tick), and its cone is narrower then.
        attacks = s["fired_at"] >= 0
        s = {**s, "view_cone": jnp.where(attacks, jnp.float32(ATTACK_CONE), jnp.float32(IDLE_CONE))}
        s["own_shot_tick"] = jnp.where(s["alive"], jnp.where(attacks, tick, s["own_shot_tick"]), -1).astype(jnp.int32)
        line, clear, sight = self._lines_of_sight(s, tick)
        if "clear_sight" in s:
            s["clear_sight"] = clear
        if "pair_sight" in s:
            s["pair_sight"] = sight
        sight = sight & self._enemies
        enemy_tick = jnp.where(sight.any(axis=1), tick, s["enemy_tick"])
        s["enemy_tick"] = jnp.where(s["alive"], enemy_tick, -1).astype(jnp.int32)
        new = sight.any(axis=1) & (s["seen_tick"] < 0)
        seen_tick = jnp.where(new, tick, s["seen_tick"])
        seen_enemy = jnp.where(new, jnp.argmax(sight, axis=1).astype(jnp.int32), s["seen_enemy"])
        s = {**s, "seen_tick": seen_tick, "seen_enemy": seen_enemy}
        if "sight" in s:
            s["sight"] = sight
        if "open_line" in s:
            s["open_line"] = line
        if "turn_point" in s:
            s = {**s, **self._turns(s, line, sight, tick)}
        return s, sight

    def _turns(self, s: State, line: Any, sight: Any, tick: Any) -> State:
        """Where the head of each bot turns when its order gives it no aim (``turn_point``, A x 3 on the floor), and
        the last tick of that (``turn_until``). The reasons, a later one before an earlier one:

        * an enemy's steps with no wall between (`stepperception.told_steps`), unless it fights or looks at something
          else than steps (``turn_steps``);
        * an enemy's shot it hears with no wall between, unless it fights;
        * the enemy it lost, whom it follows while they are near and in the open;
        * the enemy whose round hit it;
        * the nearest enemy it sees.

        `line` and `sight` are those of `_lines_of_sight`."""
        rows, positions, foes = jnp.arange(sight.shape[0]), s["positions"], self._enemies
        # Squares, because the play loop takes no root of every pair.
        away = ((positions[:, None] - positions[None]) ** 2).sum(axis=-1)

        def nearest(which: Any) -> tuple[Any, Any]:
            return which.any(axis=1), jnp.where(which, away, jnp.inf).argmin(axis=1).astype(jnp.int32)

        point, until, last = s["turn_point"], s["turn_until"], s["turn_enemy"]
        calm = (s["own_shot_tick"] < 0) | (tick - s["own_shot_tick"] > round(TURN_FIGHT / TICK))
        steps, walker = nearest(
            line
            & stepperception.told_steps(
                away,
                jnp.linalg.norm(positions - s["turn_from"], axis=-1) / TICK,
                due=tick % round(stepperception.STEP_EVERY / TICK) == 0,
                listens=s["alive"],
                foes=foes,
            )
        )
        steps &= calm & ((tick > until) | s["turn_steps"])
        point = jnp.where(steps[:, None], positions[walker], point)
        until = jnp.where(steps, tick + round(stepperception.LOOK_STEPS / TICK), until)

        level = jnp.broadcast_to(s["shot_db"], away.shape)
        share = deafness.hearing(jnp, s, tick)
        loud = fireperception.gunshot_range(level, 1.0 if share is None else share[:, None])
        shots, shooter = nearest(foes & line & (s["fired_at"] >= 0)[None, :] & (away <= loud**2))
        shots &= calm
        point = jnp.where(shots[:, None], positions[shooter], point)
        until = jnp.where(shots, tick + round(TURN_SHOT / TICK), until)

        lost = (s["enemy_tick"] >= 0) & (tick - s["enemy_tick"] < round(TURN_LOST / TICK)) & (last >= 0)
        lost &= (away[rows, last] <= TURN_RANGE**2) & line[rows, last]
        point = jnp.where(lost[:, None], positions[last], point)
        until = jnp.where(lost, jnp.maximum(until, tick), until)

        struck, attacker = nearest(s["reached"].T & foes)
        point = jnp.where(struck[:, None], positions[attacker], point)
        until = jnp.where(struck, tick + round(TURN_HIT / TICK), until)
        last = jnp.where(struck, attacker, last)

        sees, target = nearest(sight)
        point = jnp.where(sees[:, None], positions[target], point)
        until = jnp.where(sees, tick + round(VIEW_MEMORY / TICK), until)
        lives = s["alive"] & ~s["respawned"]
        return {
            "turn_point": point.astype(jnp.float32),
            "turn_until": jnp.where(lives | (s["alive"] & sees), until, -1).astype(jnp.int32),
            "turn_enemy": jnp.where(sees, target, jnp.where(lives, last, -1)).astype(jnp.int32),
            "turn_steps": (steps | s["turn_steps"]) & ~(shots | lost | struck | sees),
            "turn_from": positions,
        }

    def _sense(self, s: State, tick: Any, passes: int | None = None) -> tuple[State, Any, Any]:
        """Mark the new lives, move (see `_move` for `passes` and the flag it returns), then look."""
        moved, left = self._move(self._mark_new_lives(s), tick, passes)
        s, sight = self._sight(moved, tick)
        return s, sight, left

    @staticmethod
    def _mark_new_lives(s: State) -> State:
        """The state with ``respawned``: who respawned since the last tick began. This is the only place that decides
        it, so every hook of the tick renews the same agents."""
        return {**s, "respawned": s["respawns"] != s["lives"], "lives": s["respawns"]}

    def _hook_fn(self, i: int) -> Callable[..., tuple[State, State]]:
        hook = self.hooks[i]
        assert isinstance(hook, JaxHook)

        def run(core: State, own: State, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
            # One split a tick gives every hook its key; XLA computes it once for all of them.
            tick_key = jax.random.split(jax.random.fold_in(key, tick), self._playing)[i]
            return hook.tick(self, core, own, sight=sight, key=tick_key, tick=tick)

        return run

    def _joined_fn(self, i: int) -> Callable[..., tuple[State, list[State]]]:
        """Hook `i` and the one after it, in one step."""
        first, second = self._hook_fn(i), self._hook_fn(i + 1)

        def run(core: State, owns: list[State], sight: Any, key: Any, tick: Any) -> tuple[State, list[State]]:
            core, one = first(core, owns[0], sight, key, tick)
            core, two = second(core, owns[1], sight, key, tick)
            return core, [one, two]

        return run

    def _before(self, core: State, owns: list[State], tick: Any) -> tuple[State, list[State]]:
        """The core and hook states with what the memories do ahead of a tick of one round. The last hook comes first:
        a higher level goes after the lower one in the list, and its orders are for this tick."""
        for hook in reversed(self.hooks[self._playing :]):
            core, owns = cast(MemoryHook, hook).before(self, core, owns, tick=tick)
        return core, owns

    def _after(self, core: State, owns: list[State], seen: State, tick: Any) -> list[State]:
        """The hook states with what the memories keep of a tick of one round."""
        for hook in self.hooks[self._playing :]:
            owns = cast(MemoryHook, hook).after(self, core, owns, seen=seen, tick=tick)
        return owns

    def _finish(self, s: State, tick: Any) -> State:
        arrived = jnp.all(s["arrived_tick"] >= 0) & self.ends_on_arrival
        done = ~s["round_over"] & (arrived | (tick >= self._limit))
        return {
            **s,
            "ended_tick": jnp.where(done, tick, s["ended_tick"]),
            "round_over": s["round_over"] | done,
            "health": jnp.where(s["alive"], s["health"], 0.0),
            **_clear_eyes(s, ~s["alive"]),
        }

    def place_round(self, s: State, mask: Any, area_index: Any, points: Any = None) -> State:
        """`place` for one round inside a JAX hook: area indices, not ids. `points` (A x 3: x, y and the yaw it
        faces) is where in its area each agent stands; without it, in the middle, facing no known way."""
        s = {
            **s,
            "goal": jnp.where(mask, area_index, s["goal"]).astype(jnp.int32),
            "route_length": jnp.where(mask, 0, s["route_length"]),
            "walk": jnp.where(mask, -1, s["walk"]),
            "step_index": jnp.where(mask, 0, s["step_index"]),
            "progress": jnp.where(mask, 0.0, s["progress"]),
            "respawns": s["respawns"] + (mask & ~s["alive"]).astype(jnp.int32),
            "alive": s["alive"] | mask,
            "health": jnp.where(mask, FULL_HEALTH, s["health"]),
            "spawn_yaw": jnp.where(mask, jnp.nan if points is None else points[:, 2], s["spawn_yaw"]),
        }
        if "motor_driven" in s:
            # A motor-driven agent is placed on the floor of its area.
            at = self._centers[area_index][..., :2] if points is None else points[:, :2]
            spot = jnp.concatenate([at, self._height_at(area_index, at)[..., None]], axis=-1)
            s = {**s, "positions": jnp.where(mask[..., None], spot, s["positions"])}
        if "flame_until" in s:
            # A player placed again starts a new life without its old flames.
            s["flame_until"] = jnp.where(mask[:, None], -1, s["flame_until"])
        s = {**s, **_clear_eyes(s, mask)}
        if "blast_hit_tick" in s:
            # Nor does it carry the hit mark of its last life.
            s["blast_hit_tick"] = jnp.where(mask, -1, s["blast_hit_tick"])
            s["blast_from"] = jnp.where(mask[:, None], jnp.nan, s["blast_from"])
        return self._place(s)

    # -- stepping --------------------------------------------------------

    def step(self) -> None:
        """Advance every round that is not over by one tick."""
        if self.finished:
            return
        if self.one_program and all(isinstance(hook, JaxHook) for hook in self.hooks):
            for _ in self.frames(1):
                pass
            return
        self.tick += 1
        self.mates_seen = None
        keys = jnp.asarray(self.keys)
        # The state and the hook states stay on the device: a host reader copies only the entries it reads.
        state = device_tree(self.state)
        if self._playing < len(self.hooks):
            state, owns = self._jit_memories[0](state, [device_tree(o) for o in self.hook_state], self.tick)
            self.hook_state = [DeviceState(own) for own in owns]
        state, sight, _ = self._jit_sense(state, self.tick)
        self.sight = sight
        for i, hook in enumerate(self.hooks[: self._playing]):
            if i in self._jit_joined:
                owns = [device_tree(own) for own in self.hook_state[i : i + 2]]
                state, owns = self._jit_joined[i](state, owns, sight, keys, self.tick)
                self.hook_state[i : i + 2] = [DeviceState(own) for own in owns]
            elif i - 1 in self._jit_joined:
                continue
            elif isinstance(hook, JaxHook):
                state, own = self._jit_hooks[i](state, device_tree(self.hook_state[i]), sight, keys, self.tick)
                self.hook_state[i] = DeviceState(own)
            else:
                self.state = DeviceState(state)
                hook(self, np.asarray(sight))
                state = device_tree(self.state)
        self.state = DeviceState(self._jit_finish(state, self.tick))
        if self._playing < len(self.hooks):
            held = [device_tree(o) for o in self.hook_state]
            owns = self._jit_memories[1](device_tree(self.state), held, {"sight": sight}, self.tick)
            self.hook_state = [DeviceState(own) for own in owns]
        self._show()

    def read_each_tick(
        self, core: Iterable[str], hooks: Mapping[int, Iterable[str]], *, mates: bool = False, most: int = FRAMES
    ) -> None:
        """Name the entries of the core state and of the hooks' states (by index) that the host reads after every
        `step`: they come over in one transfer, for `peek`. A name that a state does not have is left out. With
        `mates`, `frames` gives the teammate sight after each tick too (`mates_seen`). `most` is the most ticks that
        one call of `frames` will ask for: it transfers room for so many."""
        self._mates, self._most = mates, most
        self._read = (
            tuple(n for n in core if n in self.state),
            {i: tuple(n for n in names if n in self.hook_state[i]) for i, names in hooks.items()},
        )
        self.forget_loops()

    def _asked(self) -> tuple[Any, ...]:
        """What the host asked for with `read_each_tick`: it is a part of the program of `frames`."""
        return self._read, self._most, self._mates

    def frames(self, count: int) -> Iterator[int]:
        """Play up to `count` ticks (at most the `most` of `read_each_tick`) in one call of one compiled loop, which
        ends early once every round is over, and then go through them on the host: the batch stands at each tick in
        turn while its number is given.

        The host gets what `read_each_tick` named, and `sight`, of all these ticks in one transfer. At a tick before the
        last one the states hold these entries alone, for reading only: any other name raises a `KeyError`. At the last
        one the batch is as `step` leaves it. A host reader may change the states only there, so orders that start in
        between need a call of their own."""
        if not 1 <= count <= self._most:
            raise ValueError(f"count must be from 1 to {self._most}, not {count}")
        if not all(isinstance(hook, JaxHook) for hook in self.hooks):
            last = self.tick + count
            while self.tick < last and not self.finished:
                self.step()
                yield self.tick
            return
        if self.finished:
            return
        if self._jit_frames is None:
            self._jit_frames = self._kept_fn(("frames", repr(self._asked())), self._frames_fn)
        first = self.tick
        carry = (jnp.asarray(first, jnp.int32), device_tree(self.state), [device_tree(o) for o in self.hook_state])
        tick, state, own, rows = self._jit_frames(jnp.asarray(self.keys), carry, jnp.asarray(count, jnp.int32))
        seen = to_host(rows)
        seen.flags.writeable = False
        yield from self._show_frames(seen, self._layout(state, own), state, own, range(first + 1, int(tick) + 1))

    def forget_loops(self) -> None:
        """Drop the loops at hand: a hook now reads something else as a part of the program."""
        self._jit_frames = self._jit_play = None

    def play(self, count: int) -> None:
        """Play up to `count` ticks, ending once every round is over, in one call of one compiled loop that keeps no
        row for the host: the ticks of `frames`, of which the states after the last one are left."""
        self.tick = int(self.prepare_play(count)())

    def prepare_play(self, count: int) -> Callable[[], Any]:
        """`play`, ready to run: what goes to the device is there. The call plays, leaves the states and gives the last
        tick on the device; the caller sets `tick` from it."""
        if not all(isinstance(hook, JaxHook) for hook in self.hooks):
            raise ValueError("play needs JAX hooks only")
        if self._jit_play is None:
            self._jit_play = self._kept_fn(("play", repr(self._asked())), self._play_fn)
        fn, keys = self._jit_play, jnp.asarray(self.keys)
        carry = (
            jnp.asarray(self.tick, jnp.int32),
            device_tree(self.state),
            [device_tree(o) for o in self.hook_state],
        )
        carry = jax.tree.map(jnp.asarray, carry)
        rounds, agents = self.alive.shape
        sight = jnp.zeros((rounds, agents, agents), bool) if self.sight is None else jnp.asarray(self.sight)
        most = jnp.asarray(count, jnp.int32)

        def run() -> Any:
            tick, state, own, seen = fn(keys, carry, sight, most)
            self.state, self.hook_state = DeviceState(state), list[State](DeviceState(e) for e in own)
            self.sight, self.mates_seen = seen, None
            return tick

        return run

    def _chooser(self) -> Any:
        """The memory that has sides choose kits ahead of ticks (`mapgen.sim.level2memory`), or None."""
        return next((h for h in self.hooks[self._playing :] if getattr(h, "choosing", False)), None)

    def with_kits(self, chooser: Any, core: State, owns: list[State], tick: Any) -> tuple[State, list[State]]:
        """The states of all rounds after the sides chose kits ahead of `tick`. One call of a policy sees every round,
        so the choice is ahead of the rounds of the tick."""
        asks, some, owns = chooser.kit_due(self, core, owns, tick)
        chosen: tuple[State, list[State]] = jax.lax.cond(
            some, lambda x: chooser.kit_choose(self, *x, asks, tick), lambda x: x, (core, owns)
        )
        return chosen

    def _play_fn(self) -> Callable[..., Any]:
        """The loop of `play` over (round keys, (tick, core state, hook states), who saw whom, number of ticks): the
        last tick, the states after it and who saw whom in it."""
        one, chooser = self._frame_fn(), self._chooser()

        def loop(keys: Any, carry: tuple[Any, State, list[State]], sight: Any, count: Any) -> Any:
            first, start, start_own = carry

            def tick_once(c: tuple[Any, ...]) -> tuple[Any, ...]:
                tick = c[0] + 1
                states = c[1], c[2]
                if chooser is not None:
                    states = self.with_kits(chooser, *states, tick)
                s, own, seen = jax.vmap(one, in_axes=(0, 0, 0, None, None))(*states, keys, tick, tick)
                return tick, s, own, seen["sight"]

            def going(c: tuple[Any, ...]) -> Any:
                return (c[0] < first + count) & ~jnp.all(c[1]["round_over"])

            return jax.lax.while_loop(going, tick_once, (first, start, start_own, sight))

        return loop

    def _show_frames(
        self, seen: np.ndarray[Any, Any], layout: Sequence[_Place], state: State, own: Sequence[State], ticks: range
    ) -> Iterator[int]:
        """Stand at each of `ticks` in turn: `seen` holds a row of each (`layout`), and `state` and `own` are the
        states after the last one."""
        first, last = ticks.start - 1, ticks.stop - 1
        for at in ticks:
            core, hooks, seen_now = _split_row(seen[at - first - 1], layout, len(self.hooks))
            held = [DeviceState(entries) for entries in ((state, *own) if at == last else (core, *hooks))]
            if at == last:
                for full, view in zip(held, (core, *hooks), strict=True):
                    full.views.update(view)
            self.state, self.hook_state = held[0], list[State](held[1:])
            self.tick, self.sight, self.mates_seen = at, seen_now["sight"], seen_now.get("mates")
            yield at

    def _layout(self, state: State, own: Sequence[State]) -> list[_Place]:
        """What a row of `frames` holds, in its order: the place it is from (-1: the core state, -2: who sees whom, else
        the index of the hook), its name, type and shape. The wide types come first, so that every entry is aligned."""
        core, hooks = self._read
        entries = [(-1, n, state[n]) for n in core] + [(i, n, own[i][n]) for i, names in hooks.items() for n in names]
        rounds, agents = state["alive"].shape
        found: list[_Place] = [(i, n, np.dtype(v.dtype), tuple(v.shape)) for i, n, v in entries]
        seen = ("sight", "mates") if self._mates else ("sight",)
        found += [(-2, name, np.dtype(bool), (rounds, agents, agents)) for name in seen]
        return sorted(found, key=lambda entry: -entry[2].itemsize)

    def _frames_fn(self) -> Callable[..., Any]:
        """The loop of `frames` over (round keys, (tick, core state, hook states), number of ticks): the last tick and
        the states after it, and one row of bytes for each tick (`_layout`)."""
        one = self._frame_fn()

        def loop(keys: Any, carry: tuple[Any, State, list[State]], count: Any) -> tuple[Any, State, list[State], Any]:
            first, start, start_own = carry
            layout = self._layout(start, start_own)
            size = _row_size(layout)

            def play(c: tuple[Any, ...]) -> tuple[Any, ...]:
                tick, s, own, rows = c
                tick = tick + 1
                s, own, seen = jax.vmap(one, in_axes=(0, 0, 0, None, None))(s, own, keys, tick, tick)
                return tick, s, own, rows.at[tick - first - 1].set(_row_of(layout, s, own, seen))

            def going(c: tuple[Any, ...]) -> Any:
                return (c[0] < first + count) & ~jnp.all(c[1]["round_over"])

            rows = jnp.zeros((self._most, size), jnp.uint8)
            tick, s, own, rows = jax.lax.while_loop(going, play, (first, start, start_own, rows))
            return tick, s, own, rows

        return loop

    def _frame_fn(self, mates: bool | None = None) -> Callable[..., Any]:
        """One tick of one round inside a loop on the device, each of its steps `_apart`. The last argument is a number
        from 0 on that every round and batch of the loop shares. `mates` says whether it gives the teammate sight too
        (None: as `read_each_tick` asked)."""
        mates = self._mates if mates is None else mates
        hooks = [self._hook_fn(i) for i in range(self._playing)]

        def one(s: State, own: list[State], key: Any, tick: Any, clock: Any) -> tuple[State, list[State], Any]:
            agents = s["alive"].shape[0]
            if self._playing < len(self.hooks):
                s, own = _apart(lambda c: self._before(*c, tick), (s, list(own)), clock)
            start = s, jnp.zeros((agents, agents), jnp.bool_)
            s, sight = _apart(lambda c: self._sense(c[0], tick)[:2], start, clock)
            own = list(own)
            for i, fn in enumerate(hooks):
                s, own[i] = _apart(lambda c, fn=fn: fn(*c, sight, key, tick), (s, own[i]), clock)
            s = _apart(lambda c: self._finish(c, tick), s, clock)
            seen = {"sight": sight}
            if mates:
                seen["mates"] = _apart(lambda c: (c[0], self.teammate_sight(c[0], tick)), (s, start[1]), clock)[1]
            if self._playing < len(self.hooks):
                own = _apart(lambda o: self._after(s, o, seen, tick), own, clock)
            return s, own, seen

        return one

    def _show(self) -> None:
        core, hooks = self._read
        states = [(self.state, core), *((self.hook_state[i], names) for i, names in hooks.items())]
        show_together([(s, n) for s, names in states if isinstance(s, DeviceState) for n in names])

    def run(
        self,
        record: np.ndarray[Any, np.dtype[np.bool_]] | None = None,
        probe: Callable[[State, list[State]], Any] | None = None,
        probe_key: Hashable | None = None,
    ) -> Any:
        """Step until every round is over; with JAX hooks only, in one jitted loop.

        `record` is one bool for each round. The rounds it marks keep what `probe(core, hook
        states)` reads from them after each tick, written into a buffer on the device inside the
        same loop, so the other rounds pay only for the masked write. The probe sees one round
        and returns a pytree of arrays; the default reads the positions (x, y), who is alive and
        the stage. The result stacks its values with first axis ticks (the state before the
        first tick is entry 0, the buffer runs to the time limit, past the batch's last tick it
        holds zeros), then the recorded rounds in round order. It is copied to the host once.
        Without a mask, or with an empty one, the result is None. `probe_key` names what `probe`
        reads as Python values, so a later recorded run with an equal key, as many recorded rounds and the
        same shapes reuses the compiled loop; without it a recorded run compiles its own loop.
        """
        chosen = np.flatnonzero(np.zeros(0, bool) if record is None else np.asarray(record, dtype=bool))
        if record is not None and np.asarray(record).shape != self.state["round_over"].shape:
            raise ValueError("the record mask needs one bool for each round")
        if not all(isinstance(h, JaxHook) for h in self.hooks):
            if chosen.size:
                raise ValueError("recording needs JAX hooks only")
            while not self.finished:
                self.step()
            return None
        if probe is None:
            probe, probe_key = _core_probe, _core_probe
        return self._loop(chosen, probe, probe_key)

    def _loop(
        self,
        chosen: np.ndarray[Any, Any],
        probe: Callable[[State, list[State]], Any],
        probe_key: Hashable | None,
    ) -> Any:
        recording = bool(chosen.size)
        # A recorded loop also bakes in the probe, the number of recorded rounds and the buffer's length. Which rounds
        # they are is an input.
        recorded = (probe_key, chosen.size, self.limit_ticks + 1 - self.tick) if recording else None
        rows = (jnp.asarray(chosen, jnp.int32),) if recording else ()
        chunked = self._chunked(jax.default_backend())
        inputs, keys, carry = self._loop_args()
        cache_key = (
            self._loop_key(recorded, chunked, (inputs, keys, carry)) if not recording or probe_key is not None else None
        )
        loop, self.compile_seconds = self._kept_loop(cache_key, rows, probe, chunked)
        tick, state, own, buf, passes, redone = loop(inputs, keys, carry, *rows)
        self.tick = int(tick)
        self.loop_passes, self.exact_chunks = int(passes), int(redone)
        self.state = self._host(state)
        self.hook_state = [self._host(o) for o in own]
        if not recording:
            return None
        return jax.tree_util.tree_map(np.asarray, jax.device_get(buf))

    def _kept_loop(
        self,
        cache_key: Hashable | None,
        rows: tuple[jax.Array] | tuple[()],
        probe: Callable[[State, list[State]], Any],
        chunked: bool,
    ) -> tuple[Any, float]:
        """The compiled loop kept under `cache_key`, compiled (and kept, with a key) when there is none; and the
        seconds the compile took, 0 for a kept loop."""
        loop = None if cache_key is None else _kept(cache_key)
        if loop is not None:
            return loop, 0.0
        began = time.perf_counter()
        with _logged_compile(self):
            loop = self._compile_loop(probe, chunked).lower(*self._loop_args(), *rows).compile()
        if cache_key is not None:
            keep_loop(cache_key, loop)
        return loop, time.perf_counter() - began

    def _plain_loop(self) -> Any:
        """The compiled loop `run` plays this batch with when nothing is recorded."""
        chunked = self._chunked(jax.default_backend())
        return self._kept_loop(self._loop_key(None, chunked, self._loop_args()), (), _core_probe, chunked)[0]

    def _loop_key(self, recorded: Hashable, chunked: bool, args: Any) -> Hashable | None:
        """The key a compiled loop of this batch is kept under, or None when a hook does not name its trace.

        The map is not part of the key: every value the trace reads from the map is a loop input, so batches on other
        maps with the same input shapes and hook trace keys share the loop."""
        statics = [_trace_key(h) for h in self.hooks if isinstance(h, JaxHook)]
        if any(k is None for k in statics):
            return None
        return (
            type(self),
            self.ends_on_arrival,
            self._noise,
            self.low_light,
            self._fog is None,
            self._clear_solids,
            tuple(np.asarray(self._stock_viewers).tolist()),
            tuple(statics),
            recorded,
            chunked,
            _shapes(args),
        )

    def _loop_args(self) -> tuple[list[dict[str, Any]], Any, tuple[Any, State, list[State]]]:
        inputs = [_device_inputs(owner) for owner in self._owners()]
        carry = (jnp.asarray(self.tick, jnp.int32), device_tree(self.state), [device_tree(o) for o in self.hook_state])
        return inputs, jnp.asarray(self.keys), carry

    def loop_text(self) -> tuple[str, str]:
        """The whole-batch loop of `run` (no recording) as lowered StableHLO text and as compiled HLO text,
        for checks that it keeps its work on the device."""
        lowered = self._compile_loop(_core_probe, self._chunked(jax.default_backend())).lower(*self._loop_args())
        return lowered.as_text(), lowered.compile().as_text()

    def lowered_loop_text(self, platform: str) -> str:
        """The whole-batch loop of `run` (no recording) as StableHLO text lowered for `platform` ("cuda",
        "cpu"), which needs no such device here: the GPU's own lowering of a loop can differ from the CPU's."""
        traced = self._compile_loop(_core_probe, self._chunked(platform)).trace(*self._loop_args())
        text: str = traced.lower(lowering_platforms=(platform,)).as_text()
        return text

    def _compile_loop(self, probe: Callable[[State, list[State]], Any], chunked: bool) -> Any:
        """The jitted whole-batch loop over (device inputs, round keys, carry) and, to record, the indices of the
        rounds to record; traced on this batch's objects.

        It returns the final tick, core state, hook states, the record buffer when it got rounds
        to record (else None), and the loop's passes and the chunks it played again on the exact path.

        A GPU copies a loop's condition to the host at every pass, so one pass plays a chunk of
        `CHUNK_TICKS` ticks. The chunk is a loop of a fixed count, which the GPU runs without that copy,
        and each of its ticks moves the agents by `MOVE_PASSES` edge steps, with no loop.
        A tick played once every round is over changes nothing. When an agent still had an edge to finish
        after those steps, the chunk is played again from its start with the exact movement loop. So
        the result is the same as one tick per pass, byte for byte. Without `chunked`, a pass plays one tick
        with the exact movement loop.
        """
        owners = self._owners()
        size = self.limit_ticks + 1 - self.tick
        hooks = [self._hook_fn(i) for i in range(self._playing)]
        vread = jax.vmap(probe)

        def one(s: State, own: list[State], key: Any, tick: Any, passes: int | None) -> tuple[State, list[State], Any]:
            s, own = self._before(s, list(own), tick)
            s, sight, left = self._sense(s, tick, passes)
            own = list(own)
            for i, fn in enumerate(hooks):
                s, own[i] = fn(s, own[i], sight, key, tick)
            s = self._finish(s, tick)
            return s, self._after(s, own, {"sight": sight}, tick), left

        def over(s: State) -> Any:
            return jnp.all(s["round_over"])

        def read(s: State, own: list[State], rows: Any) -> Any:
            return vread(*jax.tree_util.tree_map(lambda leaf: leaf[rows], (s, own)))

        def put(buf: Any, frame: Any, at: Any) -> Any:
            return jax.tree_util.tree_map(lambda b, f: b.at[at].set(f, mode="drop"), buf, frame)

        def loop(
            inputs: list[dict[str, Any]], keys: Any, carry: tuple[Any, State, list[State]], rows: Any = None
        ) -> Any:
            recording = rows is not None
            with _cache_lock:
                _traces["loop"] += 1
            every = {
                passes: jax.vmap(functools.partial(one, passes=passes), in_axes=(0, 0, 0, None))
                for passes in ((None, self.MOVE_PASSES) if chunked else (None,))
            }

            def tick_once(c: tuple[Any, ...], passes: int | None, masked: bool = True) -> tuple[tuple[Any, ...], Any]:
                """One tick, or nothing once every round is over; and whether the movement left work. Without
                `masked` the caller knows a round is still being played, and the state is not copied."""
                tick, s, own, buf = c
                done = over(s) if masked else jnp.asarray(False)
                s2, own2, left = every[passes](s, own, keys, tick + 1)
                if masked:
                    s2, own2 = jax.tree_util.tree_map(lambda new, old: jnp.where(done, old, new), (s2, own2), (s, own))
                if recording:
                    at = jnp.where(done, size, tick + 1 - carry[0])
                    buf = put(buf, read(s2, own2, rows), at)
                return (jnp.where(done, tick, tick + 1), s2, own2, buf), jnp.any(left) & ~done

            def fast_tick(_: Any, c: tuple[tuple[Any, ...], Any]) -> tuple[tuple[Any, ...], Any]:
                played, more = tick_once(c[0], self.MOVE_PASSES)
                return played, c[1] | more

            def fast(c: tuple[Any, ...]) -> Any:
                return jax.lax.fori_loop(0, self.CHUNK_TICKS, fast_tick, (c, jnp.asarray(False)))

            def exact(c: tuple[Any, ...]) -> Any:
                return jax.lax.fori_loop(0, self.CHUNK_TICKS, lambda _, c: tick_once(c, None)[0], c)

            def body(c: tuple[Any, ...]) -> tuple[Any, ...]:
                state, passes, redone = c[:4], c[4], c[5]
                if not chunked:
                    return (*tick_once(state, None, masked=False)[0], passes + 1, redone)
                played, left = fast(state)
                state = jax.lax.cond(left, lambda: exact(state), lambda: played)
                return (*state, passes + 1, redone + left.astype(jnp.int32))

            def going(c: tuple[Any, ...]) -> Any:
                return ~over(c[1])

            with _bound(owners, inputs):
                buf = None
                if recording:
                    first = read(carry[1], carry[2], rows)
                    buf = jax.tree_util.tree_map(lambda leaf: jnp.zeros((size, *leaf.shape), leaf.dtype), first)
                    buf = put(buf, first, 0)
                zero = jnp.asarray(0, jnp.int32)
                return jax.lax.while_loop(going, body, (*carry, buf, zero, zero))

        return _BoundStatic(_jit_loop, loop)

    def place(self, mask: np.ndarray[Any, Any], area_ids: np.ndarray[Any, Any]) -> None:
        """Stand the agents of `mask` (R x A) still, alive, in the nav areas `area_ids` (R x A)."""
        index = self.geometry.index
        goal = np.array(
            [index[int(a)] if m else 0 for a, m in zip(area_ids.ravel(), mask.ravel(), strict=True)], dtype=np.int32
        ).reshape(mask.shape)
        place = jax.vmap(self.place_round)
        self.state = DeviceState(place(device_tree(self.state), jnp.asarray(mask), jnp.asarray(goal)))

    def widen_routes(self, width: int) -> None:
        """Make room for routes of up to `width` edges."""
        s = self.state
        extra = width - s["route_edges"].shape[2]
        if extra > 0:
            s["route_edges"] = np.pad(s["route_edges"], ((0, 0), (0, 0), (0, extra)))
            s["route_seconds"] = np.pad(s["route_seconds"], ((0, 0), (0, 0), (0, extra)))

    def set_route(self, r: int, a: int, target: int, movement: Movement = "human") -> bool:
        """Send agent `a` of round `r` along the quickest walkable path from where it is to area `target`, on
        the graph of the movement class (`SimMap.graph`).

        Returns False, changing nothing, when the area is unknown or cannot be reached."""
        g = self.geometry
        if target not in g.index:
            return False
        start = int(g.ids[self.state["area_index"][r, a]])
        key = (start, target, movement)
        if key not in self._routes:
            if movement not in self._graphs:
                self._graphs[movement] = self.sim_map.graph(movement)
            graph = self._graphs[movement]
            try:
                path = [start] if start == target else nx.shortest_path(graph, start, target, weight="time")
            except nx.NetworkXNoPath:
                self._routes[key] = None
            else:
                self._routes[key] = [g.edge_index[(s, t)] for s, t in itertools.pairwise(path)]
        edges = self._routes[key]
        if edges is None:
            return False
        n = len(edges)
        self.widen_routes(n)
        s = self.state
        s["route_edges"][r, a, :] = 0
        s["route_edges"][r, a, :n] = edges
        s["route_seconds"][r, a, :] = 0.0
        if n:
            index = np.array(edges)
            s["route_seconds"][r, a, :n] = np.maximum(g.seconds[index], g.distance[index] / self.speeds[a])
        s["route_length"][r, a] = n
        s["walk"][r, a] = -1
        s["goal"][r, a] = g.index[target]
        s["step_index"][r, a] = 0
        s["progress"][r, a] = 0.0
        return True

    # -- results ---------------------------------------------------------

    def document(self) -> dict[str, object]:
        """The batch's results as plain JSON values, in a fixed order (the `sim_rounds` schema)."""
        s = self.state
        rounds = []
        for r, row in enumerate(self.paths):
            agents = []
            for a, spec in enumerate(self.agents):
                arrived = int(s["arrived_tick"][r, a])
                arrived_at = (
                    None if arrived < 0 else round(arrived * TICK - float(s["arrived_rest"][r, a]), TIME_DIGITS)
                )
                seen = _time(int(s["seen_tick"][r, a]))
                agents.append(
                    {
                        "agent": a,
                        "team": spec.team,
                        "gait": spec.gait,
                        "route": list(row[a]),
                        "arrived_at": arrived_at,
                        "first_seen": None if seen is None else {"time": seen, "enemy": int(s["seen_enemy"][r, a])},
                    }
                )
            ended = _time(int(s["ended_tick"][r]))
            rounds.append({"round": self.first_round + r, "ended_at": ended, "agents": agents})
        return {
            "schema": {"name": SCHEMA_NAME, "version": SCHEMA_VERSION},
            "map": self.sim_map.map_name,
            "nav_sha256": self.sim_map.nav_sha256,
            "seed": self.seed,
            "tick": TICK,
            "time_limit": self.time_limit,
            "rounds": rounds,
        }


@contextlib.contextmanager
def _logged_compile(batch: JaxBatch) -> Generator[None]:
    """Log `compiling <map>` before the block and `compiled <map> in Ns` after it, through the batch's
    `compile_log`."""
    log = batch.compile_log
    if log is None:
        yield
        return
    log(f"compiling {batch.sim_map.map_name}")
    began = time.perf_counter()
    yield
    log(f"compiled {batch.sim_map.map_name} in {time.perf_counter() - began:.1f}s")


def run_jax_batch(
    sim_map: SimMap,
    agents: Sequence[AgentSpec],
    *,
    seed: int,
    rounds: int,
    time_limit: float,
    hooks: Sequence[TickHook] = (),
    ends_on_arrival: bool = True,
) -> bytes:
    """Play a batch to the end on JAX and return its results as deterministic JSON bytes."""
    batch = JaxBatch(
        sim_map, agents, seed=seed, rounds=rounds, time_limit=time_limit, hooks=hooks, ends_on_arrival=ends_on_arrival
    )
    batch.run()
    return dumps(batch.document())


def run_together(batches: Sequence[JaxBatch]) -> None:
    """Play batches that differ only in the values of their inputs as one loop, `vmap`ped over the batches.

    The batches must be built alike: the same map, agents, rounds, time limit and hooks of the same kinds
    with the same `trace_key`s, so only array values (a policy's params, the engagement's reaction times)
    differ. The inputs whose values differ get a batch axis; the others (the map's tables) go in once. Each
    batch ends as if it had been played alone by `run`: its tick, core state and hook states are its own.
    """
    if not batches:
        return
    if len(batches) == 1:
        batches[0].run()
        return
    loop, args, compiled = _together_loop(batches)
    tick, state, own, _, passes, redone = loop(*args)
    tick, state, own, passes, redone = jax.device_get((tick, state, own, passes, redone))
    for k, b in enumerate(batches):
        b.compile_seconds = compiled if k == 0 else 0.0
        b.tick = int(tick[k])
        b.loop_passes, b.exact_chunks = int(passes[k]), int(redone[k])
        b.state = b._host({name: value[k] for name, value in state.items()})
        b.hook_state = [b._host({name: value[k] for name, value in o.items()}) for o in own]


def step_together(batches: Sequence[JaxBatch]) -> None:
    """Advance each batch by one tick, as `step` does for each alone, with the batches stacked on a game axis.

    Each program of `step` (sense, each hook's tick, finish) runs once for all batches, `vmap`ped over the game
    axis. These are the same per-hook programs as `step`, not the fused tick of `run`, so the bytes stay those of
    `step`. The stacked state, hook states and sight stay on the device: each batch's `state`, `hook_state` and
    `sight` hold its row of them, and an entry is copied to the host (once for all batches) only when one is read.
    The next call takes the stacked arrays as they are, restacking only the entries a host reader copied. A
    finished batch is masked: it still rides in the stacked call, so the game axis keeps its size and the programs
    their shapes, but its tick, state, hook states and sight are left unchanged. The batches must have JAX hooks
    that name their trace, with equal trace keys and inputs of the same shapes (built with the same `bucket`, maps
    of other sizes can qualify)."""
    if not batches or all(b.finished for b in batches):
        return
    together = _StepTogether(batches)
    live = np.array([not b.finished for b in batches])
    ticks = np.array([b.tick + 1 for b in batches], dtype=np.int32)
    keys = np.stack([b.keys for b in batches])
    old = _stacked_tree([b.state for b in batches])
    hooks = batches[0].hooks
    olds = [_stacked_tree([b.hook_state[i] for b in batches]) for i in range(len(hooks))]
    owns: list[State] = list(olds)
    state: Any = old
    first = together.first
    remembers = first._playing < len(hooks)
    if remembers:
        state, owns = together.call("before", lambda: first._before, (0, 0, None), (old, owns, ticks))
    state, sight, _ = together.call("sense", lambda: together.first._sense, (0, None), (state, ticks))
    for i in range(first._playing):
        build = functools.partial(first._hook_fn, i)
        state, owns[i] = together.call(("hook", i), build, (0, 0, 0, 0, None), (state, owns[i], sight, keys, ticks))
    final = together.call("finish", lambda: together.first._finish, (0, None), (state, ticks))
    if remembers:
        owns = together.call("after", lambda: first._after, (0, 0, 0, None), (final, owns, {"sight": sight}, ticks))
    if not live.all():
        old_sight = _stacked_sight(batches, sight)
        final, owns, sight = _keep_finished(jnp.asarray(live), (final, owns, sight), (old, olds, old_sight))
    stacked, stacked_owns, sights = _Stacked(final), [_Stacked(own) for own in owns], _Stacked({"sight": sight})
    for k, b in enumerate(batches):
        b.tick = int(ticks[k]) if live[k] else b.tick
        b.state = _rows(stacked, k)
        b.hook_state = [_rows(o, k) for o in stacked_owns]
        b.sight = _Row(sights, "sight", k)


@jax.jit
def _keep_finished(live: Any, new: Any, old: Any) -> Any:
    """`new` for the live games and `old` for the finished ones, entry by entry (game axis first)."""

    def pick(n: Any, o: Any) -> Any:
        return jnp.where(live.reshape((-1,) + (1,) * (n.ndim - 1)), n, o)

    return jax.tree_util.tree_map(pick, new, old)


def _stacked_sight(batches: Sequence[JaxBatch], fresh: Any) -> Any:
    """The batches' sight as last stepped together, stacked on the game axis; `fresh` where there is none yet."""
    rows = [b._sight_source for b in batches]
    first = rows[0]
    if isinstance(first, _Row) and all(
        isinstance(r, _Row) and r.stacked is first.stacked and r.game == k for k, r in enumerate(rows)
    ):
        return first.stacked.device["sight"]
    held = [b.sight for b in batches]
    return jnp.stack([jnp.asarray(fresh[k] if h is None else h) for k, h in enumerate(held)])


def _rows(stacked: _Stacked, game: int) -> DeviceState:
    return DeviceState({name: _Row(stacked, name, game) for name in stacked.device})


def _stacked_tree(states: Sequence[Mapping[str, Any]]) -> State:
    """The states stacked on a game axis, as device arrays. An entry every state holds as its row of the same
    stacked array is that array, untouched; any other entry is stacked from the states' own values."""
    result: State = {}
    first = states[0]
    for name in first:
        raws = [s.raw(name) if isinstance(s, DeviceState) else s[name] for s in states]
        head = raws[0]
        if isinstance(head, _Row) and all(
            isinstance(r, _Row) and r.stacked is head.stacked and r.game == k for k, r in enumerate(raws)
        ):
            result[name] = head.stacked.device[name]
        elif all(isinstance(r, np.ndarray | _Row) for r in raws):
            result[name] = np.stack([r.host() if isinstance(r, _Row) else r for r in raws])
        else:
            result[name] = jnp.stack([_device_value(r) for r in raws])
    return result


def teammate_sight_together(batches: Sequence[JaxBatch]) -> list[np.ndarray[Any, Any]]:
    """Each batch's teammate sight at its tick (R x A x A, `JaxBatch.teammate_sight` for every round), in one
    device call for all batches, under the conditions of `step_together`."""
    if not batches:
        return []
    together = _StepTogether(batches)
    ticks = np.array([b.tick for b in batches], dtype=np.int32)
    state = _stacked_tree([b.state for b in batches])
    sight = together.call("teammate sight", lambda: together.first.teammate_sight, (0, None), (state, ticks))
    host = np.asarray(jax.device_get(sight))
    return [host[k].copy() for k in range(len(batches))]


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


def _joined_once(tables: list[Any], lead: int) -> list[Joined]:
    """`join_tables`, which for large tables gives what it gave the last time."""
    if sum(t.nbytes for t in tables) < _LARGE:
        return join_tables(tables, lead)
    key = (lead, *map(id, tables))
    with _cache_lock:
        kept = _joined_tables.get(key)
        if kept is not None:
            _joined_tables.move_to_end(key)
            return kept[1]
    joined = join_tables(tables, lead)
    with _cache_lock:
        _joined_tables[key] = (tables, joined)
        while len(_joined_tables) > _JOINED_SIZE:
            _joined_tables.popitem(last=False)
    return joined


def _side_by_side(column: Sequence[Any]) -> Any:
    """One input of several batches with a game axis first. Tables of maps of other sizes are joined, each once."""
    if len({leaf.shape for leaf in column}) == 1:
        return jnp.stack(column)
    tables = list({id(leaf): leaf for leaf in column}.values())
    lead = max(k for k, sizes in enumerate(zip(*(t.shape for t in tables), strict=True)) if len(set(sizes)) > 1) + 1
    joined = dict(zip(map(id, tables), _joined_once(tables, lead), strict=True))
    first, *others = [joined[id(leaf)] for leaf in column]
    parts = [jnp.stack(part) for part in zip(*(t.tree_flatten()[0][1:] for t in (first, *others)), strict=True)]
    return Joined(first.values, *parts, (first.most, first.sides))


def _axes_of(value: Any, varying: bool) -> Any:
    if isinstance(value, Joined):
        return Joined(None, 0, 0, 0, (value.most, value.sides))
    return 0 if varying else None


def _input_kinds(batch: JaxBatch, inputs: Any) -> Hashable:
    """What the inputs of batches that play together have in common: their `_shapes`. On maps whose grids are joined
    (`mapgen.sim.mapshare.join_maps`) the sizes may differ, but not the number of axes."""
    if map_group(batch.hull_field) is None:
        return _shapes(inputs)
    leaves, tree = jax.tree_util.tree_flatten(inputs)
    return tree, tuple((np.ndim(x), _dtype_name(x), bool(getattr(x, "weak_type", False))) for x in leaves)


class _StepTogether:
    """The programs of `step` `vmap`ped over a game axis, for `step_together`: the batches' device inputs stacked
    once, and each program traced on the first batch's objects with its inputs bound to the traced ones."""

    def __init__(self, batches: Sequence[JaxBatch], *, apart: bool = False) -> None:
        self.first = batches[0]
        if not all(isinstance(h, JaxHook) for b in batches for h in b.hooks):
            raise ValueError("stepping batches together needs JAX hooks only")
        self.statics = self.first._loop_key(None, False, ())
        if self.statics is None:
            raise ValueError("batches stepped together need hooks that name their trace")
        self.owners = self.first._owners()
        inputs = [[_device_inputs(o) for o in b._owners()] for b in batches]
        trees = [jax.tree_util.tree_flatten(i) for i in inputs]
        tree = trees[0][1]
        shapes = _shapes((_spec(batches[0].state), [_spec(o) for o in batches[0].hook_state]))
        kinds = _input_kinds(batches[0], inputs[0])
        for b, i, (_, other) in zip(batches[1:], inputs[1:], trees[1:], strict=True):
            if (
                cast(Any, other) != tree
                or b._loop_key(None, False, ()) != self.statics
                or _input_kinds(b, i) != kinds
                or _shapes((_spec(b.state), [_spec(o) for o in b.hook_state])) != shapes
            ):
                raise ValueError("batches stepped together must have the same hooks, trace keys and input shapes")
        columns = list(zip(*(leaves for leaves, _ in trees), strict=True))
        # With `apart`, every input but the map's shared tables gets the game axis, whether it differs or not: which of
        # them differ depends on who is in the group, and each such pattern would be a program of its own.
        shared = _shared_leaves() if apart else None
        varying = [
            any(leaf is not column[0] for leaf in column[1:]) or (shared is not None and id(column[0]) not in shared)
            for column in columns
        ]
        self.varying = tuple(varying)
        stacked = self._stacked(columns, self.varying)
        self.axes = jax.tree_util.tree_unflatten(
            tree, [_axes_of(x, v) for x, v in zip(stacked, self.varying, strict=True)]
        )
        self.inputs = jax.tree_util.tree_unflatten(tree, stacked)

    @staticmethod
    def _stacked(columns: Sequence[tuple[Any, ...]], varying: Sequence[bool]) -> list[Any]:
        held = [leaf for column in columns for leaf in column]
        key = tuple(id(leaf) for leaf in held)
        with _cache_lock:
            kept = _stacked_inputs.get(key)
            if kept is not None:
                _stacked_inputs.move_to_end(key)
                return kept[1]
        stacked = [_side_by_side(column) if v else column[0] for column, v in zip(columns, varying, strict=True)]
        with _cache_lock:
            _stacked_inputs[key] = (held, stacked)
            while len(_stacked_inputs) > _STACKED_INPUTS_SIZE:
                _stacked_inputs.popitem(last=False)
        return stacked

    def call(self, name: Hashable, build: Callable[[], Callable[..., Any]], in_axes: Any, args: tuple[Any, ...]) -> Any:
        """`build()` (one round) `vmap`ped over the rounds with `in_axes`, as in `step`, then over the games; every
        argument in `args` has the game axis first."""
        key = ("step together", name, self.statics, self.varying, _shapes((self.inputs, args)))

        def one(inputs: list[dict[str, Any]], *game: Any) -> Any:
            with _bound(self.owners, inputs):
                return jax.vmap(build(), in_axes=in_axes)(*game)

        def mapped() -> Callable[..., Any]:
            return jax.vmap(one, in_axes=(self.axes, *([0] * len(args))))

        return _shared_step(key)(mapped, self.inputs, *args)


def _shared_leaves() -> set[int]:
    """The ids of the arrays that batches of one map share (`shared_table`, `shared_arrays`)."""
    with _cache_lock:
        return shared_ids() | {id(leaf) for tables in _map_tables.values() for leaf in jax.tree.leaves(tables)}


@functools.partial(jax.jit, static_argnames=("count",))
def _games(tree: Any, count: int) -> list[Any]:
    """The first `count` games of what a group played, cut apart in one program: an index from the host would be a
    copy to the device."""
    return [jax.tree.map(functools.partial(lambda k, value: value[k], k), tree) for k in range(count)]


class FramesTogether:
    """`JaxBatch.frames` of several batches in one compiled loop, for batches of one map that play side by side.

    The batches are stacked on a game axis, `size` long: a shorter group is filled up with idle copies of its first
    batch, so that every group of `size` runs one program. A single batch plays `frames`. Each batch keeps its own
    clock, and gets the bytes that `frames` gives it alone. The stacked states stay on the device between two calls;
    an entry that the host changed in some batches is put into its rows there (`_patched_tree`). The batches need
    equal `loop_shape`s and must read the same entries each tick (`play_together`)."""

    def __init__(self, batches: Sequence[JaxBatch], size: int) -> None:
        if not 1 <= len(batches) <= size:
            raise ValueError(f"a group of {size} cannot hold {len(batches)} batches")
        self.batches, self.size = list(batches), size
        self._memos = [_InputsMemo(b._owners()) for b in batches]
        self._apart = False
        self._seen: list[Any] = []
        self._together: _StepTogether | None = None
        self._key: _StepKey | None = None
        self._shapes: tuple[Any, ...] = ()

    def _group(self) -> _StepTogether:
        """The inputs of the batches, stacked again only when one of them changed."""
        for memo in self._memos:
            memo.refresh()
        inputs = [memo.inputs for memo in self._memos]
        if self._together is None or any(a is not b for a, b in zip(inputs, self._seen, strict=True)):
            games = [*self.batches, *[self.batches[0]] * (self.size - len(self.batches))]
            self._together, self._seen = _StepTogether(games, apart=self._apart), inputs
            if any(b._asked() != games[0]._asked() for b in games):
                raise ValueError("batches played together must read the same entries each tick")
            own = self._together
            self._key = _StepKey("frames together", own.statics, own.varying, repr(games[0]._asked()), self.size)
            self._shapes = _shapes(own.inputs)
        return self._together

    def frames(self, count: int, playing: Sequence[bool] | None = None) -> list[Iterator[int]]:
        """Play up to `count` ticks of every batch (or of those marked in `playing`), each until its own rounds are
        over, and give for each batch what `JaxBatch.frames` gives. The device has played them all when this returns."""
        playing = [True] * len(self.batches) if playing is None else playing
        first = self.batches[0]
        if len(self.batches) == 1:
            return [first.frames(count)]
        if not 1 <= count <= first._most:
            raise ValueError(f"count must be from 1 to {first._most}, not {count}")
        group = self._group()
        batches = [*self.batches, *[first] * (self.size - len(self.batches))]
        live = np.zeros(self.size, bool)
        live[: len(self.batches)] = [on and not b.finished for on, b in zip(playing, self.batches, strict=True)]
        if not live.any():
            return [iter(()) for _ in self.batches]
        ticks = np.array([b.tick for b in batches], np.int32)
        state = _patched_tree([b.state for b in self.batches], self.size)
        hooks = range(len(first.hooks))
        owns = [_patched_tree([b.hook_state[i] for b in self.batches], self.size) for i in hooks]
        args = np.stack([b.keys for b in batches]), (ticks, state, owns), live, np.int32(count)
        assert self._key is not None
        key = self._key(self._shapes, args)
        after, state, owns, rows = _shared_step(key)(lambda: self._loop(group), group.inputs, *args)
        seen, last = to_host(rows), to_host(after)
        seen.flags.writeable = False
        stacked, stacked_owns = _Stacked(state), [_Stacked(own) for own in owns]
        shown = []
        for k, b in enumerate(self.batches):
            held, helds = _rows(stacked, k), [_rows(own, k) for own in stacked_owns]
            if last[k] == ticks[k]:
                # It did not play: the rows hold what went in.
                b.state, b.hook_state = held, list[State](helds)
            core, hook_states = held.spec(), [own.spec() for own in helds]
            layout = b._layout(core, hook_states)
            shown.append(
                b._show_frames(seen[:, k], layout, core, hook_states, range(int(ticks[k]) + 1, int(last[k]) + 1))
            )
        return shown

    def prepare_play(self, counts: Sequence[int]) -> Callable[[], Any]:
        """`JaxBatch.prepare_play` of every batch in one loop, each up to its own number of `counts`. The call plays and
        gives the last tick of each batch on the device; the caller sets their `tick` from it."""
        first = self.batches[0]
        self._apart = True
        group = self._group()
        batches = [*self.batches, *[first] * (self.size - len(self.batches))]
        most = np.zeros(self.size, np.int32)
        most[: len(self.batches)] = counts
        ticks = np.array([b.tick for b in batches], np.int32)
        state = _patched_tree([b.state for b in self.batches], self.size)
        hooks = range(len(first.hooks))
        owns = [_patched_tree([b.hook_state[i] for b in self.batches], self.size) for i in hooks]
        args = jax.tree.map(jnp.asarray, (np.stack([b.keys for b in batches]), (ticks, state, owns), most > 0, most))
        assert self._key is not None
        key = self._key(self._shapes, args)
        key = _Key((*key.parts, "play"))
        step = _shared_step(key)

        def run() -> list[Any]:
            played = step(lambda: self._loop(group, rows=False), group.inputs, *args)
            # Also the idle places, so that the number of plays is no part of this program either.
            games = _games(played, self.size)[: len(self.batches)]
            for b, (_, state, owns) in zip(self.batches, games, strict=True):
                b.state = DeviceState(state)
                b.hook_state = list[State](DeviceState(own) for own in owns)
                b.sight, b.mates_seen = None, None
            return [after for after, _, _ in games]

        return run

    @staticmethod
    def _loop(group: _StepTogether, *, rows: bool = True) -> Callable[..., Any]:
        """The loop of `JaxBatch._frames_fn` with a game axis first. Its clock is the same number for all games, so a
        step that runs once inside it (`_apart`) stays one, and every game has its own tick beside it."""
        first, owners, axes = group.first, group.owners, group.axes
        # A play with rows has its choices made by the host, between two calls.
        chooser = None if rows else first._chooser()

        def loop(inputs: Any, keys: Any, start: tuple[Any, State, list[State]], live: Any, count: Any) -> Any:
            shape_of = functools.partial(jax.tree.map, lambda v: jax.ShapeDtypeStruct(v.shape[1:], v.dtype))
            layout = first._layout(shape_of(start[1]), shape_of(start[2])) if rows else None

            def on(clock: Any, state: State) -> Any:
                # Without rows `count` is a number for each game.
                return live & ~jnp.all(state["round_over"], axis=1) & (clock < count)

            def play(c: tuple[Any, ...]) -> tuple[Any, ...]:
                clock, ticks, state, owns, *kept = c

                def game(inputs: Any, s: State, own: list[State], keys: Any, tick: Any) -> tuple[Any, ...]:
                    with _bound(owners, inputs):
                        one = jax.vmap(first._frame_fn(), in_axes=(0, 0, 0, None, None))
                        s, own, seen = one(s, own, keys, tick, clock)
                    return s, own, _row_of(layout or [], s, own, seen) if rows else ()

                going = on(clock, state)
                states = state, owns
                if chooser is not None:

                    def due(inputs: Any, s: State, own: list[State], tick: Any) -> Any:
                        with _bound(owners, inputs):
                            return chooser.kit_due(first, s, own, tick)

                    def choose(inputs: Any, s: State, own: list[State], asks: Any, tick: Any) -> Any:
                        with _bound(owners, inputs):
                            return chooser.kit_choose(first, s, own, asks, tick)

                    asks, some, held = jax.vmap(due, in_axes=(axes, 0, 0, 0))(inputs, state, owns, ticks + 1)
                    states = jax.lax.cond(
                        jnp.any(some & going),
                        lambda x: jax.vmap(choose, in_axes=(axes, 0, 0, 0, 0))(inputs, *x, asks, ticks + 1),
                        lambda x: x,
                        (state, held),
                    )
                new, new_owns, row = jax.vmap(game, in_axes=(axes, 0, 0, 0, 0))(inputs, *states, keys, ticks + 1)
                state, owns = _keep_finished(going, (new, new_owns), (state, owns))
                kept = [kept[0].at[clock].set(row)] if rows else []
                return (clock + 1, ticks + going, state, owns, *kept)

            begin = (jnp.int32(0), *start)
            if rows:
                begin = (*begin, jnp.zeros((first._most, live.shape[0], _row_size(layout or [])), jnp.uint8))
            return jax.lax.while_loop(lambda c: jnp.any(on(c[0], c[2])), play, begin)[1:]

        return loop


def play_together(batch: JaxBatch) -> Hashable | None:
    """What `FramesTogether` needs equal in the batches of a group; None for a batch that plays alone."""
    if not all(isinstance(h, JaxHook) for h in batch.hooks):
        return None
    inputs = [_device_inputs(owner) for owner in batch._owners()]
    # The states as they are held: a batch that played in a group would cut each entry out of the stacked arrays.
    states = _shapes([_spec(batch.state), [_spec(own) for own in batch.hook_state]])
    statics = batch._loop_key(None, False, ())
    return None if statics is None else (statics, states, _input_kinds(batch, inputs), repr(batch._asked()))


def _patched_tree(states: Sequence[State], size: int) -> State:
    """`_stacked_tree` with the first state again at the end, up to `size` states. The entries that the host read or
    changed in some of the states go into the rows of the stacked array on the device, all in one call, and no other
    row is copied."""
    result: State = {}
    bases: State = {}
    rows: State = {}
    mine: State = {}
    whole = []
    held = [s.spec() if isinstance(s, DeviceState) else s for s in states]
    for name in held[0]:
        raws = [s[name] for s in held]
        head = next((r for k, r in enumerate(raws) if isinstance(r, _Row) and r.game == k), None)
        if head is None or head.stacked.device[name].shape[0] != size:
            whole.append(name)
            continue
        base = head.stacked.device[name]
        kept = [isinstance(r, _Row) and r.stacked is head.stacked and r.game == k for k, r in enumerate(raws)]
        if all(kept):
            result[name] = base
        elif all(k or isinstance(r, np.ndarray) for k, r in zip(kept, raws, strict=True)):
            bases[name], mine[name] = base, np.array([*kept, *[True] * (size - len(kept))])
            rows[name] = np.zeros(base.shape, base.dtype)
            for k, r in enumerate(raws):
                if not kept[k]:
                    rows[name][k] = r
        else:
            whole.append(name)
    if whole:
        parts = [{name: s[name] for name in whole} for s in held]
        result |= _stacked_tree([*parts, *[parts[0]] * (size - len(parts))])
    return result | (_put_rows(mine, bases, rows) if bases else {})


@jax.jit
def _put_rows(mine: Any, bases: Any, rows: Any) -> Any:
    """`bases` where `mine` (one flag for each game) and `rows` elsewhere, entry by entry."""
    return {name: _keep_finished(mine[name], bases[name], rows[name]) for name in bases}


def loop_shape(batch: JaxBatch) -> Hashable | None:
    """What a batch's plain loop is compiled for: its hooks' trace keys and the shapes of every input. Batches
    with equal values can be played together by `run_together`; None when a hook does not name its trace."""
    if not all(isinstance(h, JaxHook) for h in batch.hooks):
        return None
    return batch._loop_key(None, batch._chunked(jax.default_backend()), batch._loop_args())


def loop_bytes(batches: Sequence[JaxBatch]) -> int:
    """The device memory XLA plans for the loop `run_together` plays `batches` with: its arguments, outputs
    and temporaries, less the outputs that reuse an argument's buffer. The loop is compiled (and kept, so
    `run_together` on the same batches reuses it) but not run."""
    if not batches:
        return 0
    if len(batches) == 1:
        loop: Any = batches[0]._plain_loop()
    else:
        loop = _together_loop(batches)[0]
    return planned_bytes(loop)


def planned_bytes(loop: Any) -> int:
    """The device memory XLA plans for a compiled loop: its arguments, outputs and temporaries, less the outputs
    that reuse an argument's buffer."""
    stats = loop.memory_analysis()
    total = (
        int(stats.argument_size_in_bytes)
        + int(stats.output_size_in_bytes)
        + int(stats.temp_size_in_bytes)
        - int(stats.alias_size_in_bytes)
    )
    return max(total, 0)


def _together_loop(batches: Sequence[JaxBatch]) -> tuple[Any, tuple[Any, ...], float]:
    """The compiled `vmap`ped loop of `run_together`, its stacked arguments and the seconds its compile took
    (0 when a kept loop was used)."""
    cache_key, args, mapped = _together(batches)
    loop = _kept(cache_key)
    began = time.perf_counter()
    if loop is None:
        with _logged_compile(batches[0]):
            loop = mapped.lower(*args).compile()
        keep_loop(cache_key, loop)
    return loop, args, time.perf_counter() - began


def _together(batches: Sequence[JaxBatch]) -> tuple[Hashable, tuple[Any, ...], Any]:
    """For `run_together` of two or more batches: the key its loop is kept under, its stacked arguments, and the
    jitted loop `vmap`ped over the batches (not yet traced)."""
    first = batches[0]
    if not all(isinstance(h, JaxHook) for b in batches for h in b.hooks):
        raise ValueError("playing batches together needs JAX hooks only")
    chunked = first._chunked(jax.default_backend())
    args = [b._loop_args() for b in batches]
    leaves, tree = jax.tree_util.tree_flatten(args[0])
    others = []
    for b, a in zip(batches[1:], args[1:], strict=True):
        flat, other_tree = jax.tree_util.tree_flatten(a)
        if cast(Any, other_tree) != tree or b._loop_key(None, chunked, a) != first._loop_key(None, chunked, args[0]):
            raise ValueError("batches played together must have the same map, rounds, hooks and input shapes")
        others.append(flat)
    if first._loop_key(None, chunked, args[0]) is None:
        raise ValueError("batches played together need hooks that name their trace")
    varying = tuple(
        any(o[i] is not leaf and not np.array_equal(np.asarray(o[i]), np.asarray(leaf)) for o in others)
        for i, leaf in enumerate(leaves)
    )
    stacked = [
        jnp.stack([leaf, *(o[i] for o in others)]) if varies else leaf
        for i, (leaf, varies) in enumerate(zip(leaves, varying, strict=True))
    ]
    cache_key = ("together", len(batches), varying, first._loop_key(None, chunked, args[0]))
    mapped = _BoundStatic(_jit_vmap_loop, first._compile_loop(_core_probe, chunked), tree, varying)
    inputs, keys, carry = jax.tree_util.tree_unflatten(tree, stacked)
    return cache_key, (inputs, keys, carry), mapped


def lower_together(batches: Sequence[JaxBatch]) -> tuple[Hashable, Any] | None:
    """The key and the lowered (traced, not yet compiled) loop that `run_together(batches)` would compile, or
    None when a loop is already kept under that key. Compile the lowered loop (`.compile()`, which can run in
    another thread) and keep it with `keep_loop`; `run_together` then runs it without compiling."""
    first = batches[0]
    if len(batches) == 1:
        if not all(isinstance(h, JaxHook) for h in first.hooks):
            raise ValueError("compiling ahead needs JAX hooks only")
        chunked = first._chunked(jax.default_backend())
        args = first._loop_args()
        key = first._loop_key(None, chunked, args)
        if key is None:
            raise ValueError("compiling ahead needs hooks that name their trace")
        if key in _loops:
            return None
        return key, first._compile_loop(_core_probe, chunked).lower(*args)
    key, args, mapped = _together(batches)
    if key in _loops:
        return None
    return key, mapped.lower(*args)


def _next_bit(words: Sequence[Any], start: Any) -> tuple[Any, Any]:
    """The number of the first set bit from `start` on, in whole numbers of 32 bits each, going round to the first one
    after the last, and whether any bit is set."""

    def lowest(masked: list[Any]) -> tuple[Any, Any]:
        at, found = jnp.int32(0), jnp.asarray(False)
        for w in reversed(range(len(masked))):
            bits = masked[w]
            low = jax.lax.population_count((bits & (~bits + jnp.uint32(1))) - jnp.uint32(1)).astype(jnp.int32)
            at, found = jnp.where(bits != 0, 32 * w + low, at), found | (bits != 0)
        return at, found

    # The bits of each number from `start` on.
    every = [jnp.uint32(0xFFFFFFFF) << jnp.clip(start - 32 * w, 0, 31).astype(jnp.uint32) for w in range(len(words))]
    late = [jnp.where(start < 32 * (w + 1), bits & every[w], jnp.uint32(0)) for w, bits in enumerate(words)]
    (after, there), (anywhere, some) = lowest(late), lowest(list(words))
    return jnp.where(there, after, anywhere), some


class JaxCheckpointRules:
    """The checkpoint rules of `mapgen.sim.checkpoint` as a JAX hook; the same rules and documents.

    Whether a capture starts a counterattack is drawn from the hook's tick key. `waves` adds the reinforcement waves
    of a training stage, which the game does not have in this mode. `defender_counts` (one for each round) plays a round
    with fewer defenders than the batch has; None plays them all. Create one for each batch."""

    def __init__(
        self,
        sim_map: SimMap,
        settings: GameSettings = ROUND_SERVER,
        *,
        waves: TrainingWaves | None = None,
        defender_counts: Sequence[int] | None = None,
    ) -> None:
        self._host_rules = CheckpointRules(sim_map, settings)
        self.sim_map = sim_map
        self.settings = settings
        self.waves = waves
        self.defender_counts = None if defender_counts is None else tuple(int(n) for n in defender_counts)
        # R x A: who plays in each round; None when all do.
        self._present: np.ndarray[Any, Any] | None = None
        self._lives = settings.respawn_mode == "lives"
        self.stages = sim_map.stages
        self.attacking_team = sim_map.attacking_team

    @property
    def time_limit(self) -> float:
        return round_limit(self.settings, len(self.stages))

    def trace_key(self) -> Hashable:
        # Every setting is a loop input (`_rates`, `_limits`, the tick tables), so batches with other drawn settings
        # share the compiled loop; the shapes of the inputs are the rest of the key. The respawn mode and the
        # training waves change the traced code.
        parts = (
            ("lives", self._lives),
            ("waves", self.waves is not None),
            ("present", self.defender_counts is not None),
        )
        switches = [name for name, on in parts if on]
        return ("checkpoint-rules", *switches) if switches else "checkpoint-rules"

    def setup(self, batch: JaxBatch) -> State:
        s = self.settings
        attacks = batch.team == self.attacking_team
        if not attacks.any() or attacks.all():
            raise SimCoreError("the agents need attackers and defenders")
        g = batch.geometry
        count = len(self.stages)
        zone = np.zeros((count, len(g.ids)), dtype=bool)
        for i, stage in enumerate(self.stages):
            for area in stage.objective_areas:
                zone[i, g.index[area]] = True
        batch.play_values = loop_values(s)
        self._set_places(batch, attacks)
        self._attacks, self._fallen = jnp.asarray(attacks), batch.falling(self.stages)
        # Padded areas are in no zone.
        self._zone = jnp.asarray(batch.padded(zone, False, (1,)))
        self._is_cache = jnp.asarray([bool(st.objective and st.objective.kind == "cache") for st in self.stages])
        self._has_objective = jnp.asarray([st.objective is not None for st in self.stages])
        self._can_counter = jnp.asarray(
            [
                not s.counterattack_disable and st.objective is not None and st.objective.kind != "cache"
                for st in self.stages
            ]
        )
        i32 = jnp.int32
        self._last = jnp.asarray(count - 1, i32)
        # Ticks from the capture to each wave of a counterattack (an ordinary stage has one, the last stage two), to
        # its early end and to its end, for an ordinary stage and for the last one.
        first, finale = _ticks(s.counterattack_delay), _ticks(s.counterattack_delay_finale)
        second = finale + _ticks(s.counterattack_wave_finale)
        early = _ticks(COUNTERATTACK_EARLY_END)
        self._wave_ticks = jnp.asarray(((first, first), (finale, second)), i32)
        self._early = jnp.asarray((first + early, second + early), i32)
        self._duration = jnp.asarray((_ticks(s.counterattack_duration), _ticks(s.counterattack_duration_finale)), i32)
        # Ticks on the round clock: for an objective, and from a capture that starts a counterattack.
        clock = (
            _ticks(s.round_time),
            _ticks(counterattack_clock(s, finale=False)),
            _ticks(counterattack_clock(s, finale=True)),
        )
        self._clock = jnp.asarray(clock, i32)
        # The progress of one player's capture in a tick, and of a cache's destruction.
        self._capture_rate = jnp.asarray(TICK / s.capture_time, jnp.float32)
        self._cache_rate = jnp.asarray(TICK / s.cache_destroy_time, jnp.float32)
        self._speedups = tuple(
            jnp.asarray(v, jnp.float32) for v in (s.speedup_rate, s.speedup_max, s.counterattack_capture_speedup)
        )
        self._capture_respawns = jnp.asarray(s.capture_respawns)
        # The chance that a capture starts a counterattack, by the attackers alive.
        odds = [counterattack_odds(n, int(attacks.sum()), s.lobby_size) for n in range(len(attacks) + 1)]
        if s.counterattack_always or s.counterattack_chance is not None:
            odds = [1.0 if s.counterattack_always else s.counterattack_chance] * len(odds)
        self._odds = jnp.asarray(odds, jnp.float32)
        rounds = batch.alive.shape[0]
        waves = {} if self.waves is None else self._wave_state(self.waves, rounds)
        lives: State = {}
        if self._lives:
            size = s.lives_per_player * int(attacks.sum())
            # Pool size, low line, countdowns (first and later) and respawn delay, the last three in ticks.
            self._lives_limits = jnp.asarray(
                [
                    size,
                    size // s.reinforce_multiplier + s.reinforce_multiplier_base,
                    _ticks(s.reinforce_time),
                    _ticks(s.reinforce_time_subsequent),
                    _ticks(s.respawn_delay),
                    int(s.counterattack_infinite_pool),
                ],
                i32,
            )
            lives = {
                "pool": np.full(rounds, size, dtype=np.int32),
                "countdown": np.full(rounds, _ticks(s.reinforce_time), dtype=np.int32),
                "respawn_at": np.full(batch.alive.shape, _NEVER_TICK, dtype=np.int32),
                "was_alive": np.asarray(batch.state["alive"]).copy(),
            }
        return {
            **({} if self._present is None else {"present": self._present}),
            **lives,
            **waves,
            "stage": np.zeros(rounds, dtype=np.int32),
            "phase": np.zeros(rounds, dtype=np.int32),
            "since": np.zeros(rounds, dtype=np.int32),
            "deadline": np.full(rounds, clock[0], dtype=np.int32),
            "progress": np.zeros(rounds, dtype=np.float32),
            **({"cache_health": np.full(rounds, s.cache_health, np.float32)} if "cache_lost" in batch.state else {}),
            "outcome": np.zeros(rounds, dtype=np.int32),
            "stage_done": np.full((rounds, count), -1, dtype=np.int32),
        }

    def _set_places(self, batch: JaxBatch, attacks: Any) -> None:
        """The device tables of the places where each side spawns in each stage."""
        g, count = batch.geometry, len(self.stages)
        players = int(attacks.sum()), int((~attacks).sum())
        # The attackers' places stand in the order of their list. The third row of a stage is where the defenders come
        # back in its counterattack.
        order = TurnList.of(self.sim_map, players[0])
        places = []
        for i in range(count):
            ours, theirs = self._host_rules.respawn_places(i, *players)
            ours = [ours[j] for j in np.argsort(order.turns[i], kind="stable")]
            places.append((ours, theirs, self._host_rules.counterattack_places(i, players[1])))
        width = self._host_rules.most_places(*players)
        table = np.zeros((count, 3, width), dtype=np.int32)
        points = np.zeros((count, 3, width, 4), dtype=np.float32)
        sizes = np.zeros((count, 3), dtype=np.int32)
        for i, stage_places in enumerate(places):
            for j, side in enumerate(stage_places):
                if side:
                    table[i, j, : len(side)] = [g.index[p.area] for p in side]
                    points[i, j, : len(side)] = [(*p.point, p.yaw) for p in side]
                sizes[i, j] = len(side)
        # Padded places lie past each stage's count and are never read.
        self._places, self._sizes = jnp.asarray(batch.padded(table, 0, (2,))), jnp.asarray(sizes)
        self._spawn_points = jnp.asarray(batch.padded(points, 0.0, (2,)))
        # Padded as `_places` is, or games on maps with more or fewer places can't be stepped together.
        self._set_turns(order, attacks, batch.size(width))
        batch.state["last_point"] = batch.last_point.copy()

    def _set_turns(self, order: TurnList, attacks: Any, width: int) -> None:
        """The device tables of `_places_in_turn`: the attackers, the list place of each of their places in a stage
        (S x width), and for each list place the first of a stage's places that is no earlier in the list (S x T)."""
        # Rounded up, so that maps with lists of about one length share the compiled loop.
        length = max(_LIST_LENGTH, 1 << (order.listed - 1).bit_length())
        raw = np.zeros((len(order.turns), width), np.int32)
        first = np.zeros((len(order.turns), length), np.int32)
        for i, turns in enumerate(order.turns):
            ordered = np.sort(np.asarray(turns, np.int32))
            raw[i, : len(ordered)] = ordered
            if len(ordered):
                # Past the last one comes the first.
                first[i, : order.listed] = np.searchsorted(ordered, np.arange(order.listed)) % len(ordered)
        self._attackers = jnp.asarray(np.flatnonzero(attacks), jnp.int32)
        self._listed, self._list_place = jnp.asarray(order.listed, jnp.int32), jnp.asarray(raw)
        self._first_after = jnp.asarray(first)

    def before_setups(self, batch: JaxBatch) -> None:
        """Take the defenders that a round plays without off the map: with `defender_counts`, each round keeps that many
        of its defenders, drawn over all of them so that every weapon keeps its share. This comes before every hook's
        setup: one that saw them alive there would take them for killed in the first tick."""
        if self.defender_counts is None:
            return
        attacks = np.asarray(batch.team) == self.attacking_team
        alive = np.asarray(batch.state["alive"])
        counts = np.asarray(self.defender_counts, np.int64)
        if counts.shape != (len(alive),) or counts.min() < 1 or counts.max() > (~attacks).sum():
            raise SimCoreError("defender_counts needs one count for each round, from 1 to the defenders of the batch")
        # Each round draws from its own key, so it does not depend on the rounds beside it.
        streams = [np.random.default_rng(np.random.SeedSequence([*(int(k) for k in key), 8])) for key in batch.keys]
        draws = np.stack([stream.random(int((~attacks).sum())) for stream in streams])
        rank = np.zeros(alive.shape, np.int64)
        rank[:, ~attacks] = draws.argsort(axis=1).argsort(axis=1)
        self._present = attacks[None, :] | (rank < counts[:, None])
        batch.state["alive"] = alive & self._present
        batch.state["health"] = np.where(self._present, np.asarray(batch.state["health"]), np.float32(0.0))

    def _defending(self, own: State) -> Any:
        """The defenders that play this round (A)."""
        return ~self._attacks & own["present"] if "present" in own else ~self._attacks

    def _wave_state(self, w: TrainingWaves, rounds: int) -> State:
        """The inputs of `_waves` and its state: the waves left (attackers, defenders, defenders in this stage) and
        the log of the waves called."""
        # The dead shares that call a wave carry the tolerance already.
        self._wave_ratios = jnp.asarray(
            [
                w.wave_dpr_attackers - 1e-9,
                w.wave_dpr_attackers_finale - 1e-9,
                w.wave_dpr_defenders - 1e-9,
                w.wave_dpr_defenders_finale - 1e-9,
            ],
            jnp.float32,
        )
        self._waves_per_stage = jnp.asarray(w.wave_count_defenders_per_obj, jnp.int32)
        # The log is as long as the most waves any drawn count calls, so its shape (a part of the loop's key) does
        # not change from one draw to the next.
        drawn = int(
            TRAINING_WAVE_RANGES["wave_count_attackers"].high + TRAINING_WAVE_RANGES["wave_count_defenders"].high
        )
        log = max(1, drawn, w.wave_count_attackers + w.wave_count_defenders)
        counts = np.array([w.wave_count_attackers, w.wave_count_defenders, w.wave_count_defenders_per_obj], np.int32)
        return {
            "waves": np.tile(counts, (rounds, 1)),
            "log_tick": np.full((rounds, log), -1, dtype=np.int32),
            "log_side": np.zeros((rounds, log), dtype=np.int32),
            "log_count": np.zeros(rounds, dtype=np.int32),
        }

    def _walls_fall(self, batch: JaxBatch, core: State, own: State) -> State:
        """The damage of what breaks on the map (`breaking_taken`) once the walls are gone that the map itself breaks
        when an objective is taken (`breakage.fallen_at`), and the doors that it opens a tick further up
        (`breakage.slid`). Empty when nothing on it breaks."""
        table = batch.breaking
        if table is None:
            return {}
        stage = own["stage"]
        gone = self._fallen[stage, (own["stage_done"][stage] >= 0).astype(jnp.int32)]
        return {"breaking_taken": breakage.slid(table, 0, core["breaking_taken"], gone, TICK)}

    def _cache_left(self, core: State, own: State, ends: Any) -> State:
        """The health of the cache of each stage that explosives can damage in the next tick, infinite for the others;
        empty where they damage none."""
        if "cache_lost" not in core:
            return {}
        open_to = self._is_cache & (jnp.arange(self._is_cache.shape[0]) == own["stage"]) & (own["phase"] == _CAPTURING)
        open_to = open_to & ~(core["round_over"] | ends)
        return {"cache_left": jnp.where(open_to, own["cache_health"], jnp.inf).astype(jnp.float32)}

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:  # noqa: PLR0915 - the rules of one tick in the game's order
        stage, phase, progress = own["stage"], own["phase"], own["progress"]
        live = ~core["round_over"]
        in_zone = self._zone[stage, core["area_index"]] & core["alive"]
        attackers = (in_zone & self._attacks).sum()
        defenders = (in_zone & ~self._attacks).sum()
        zone_step = capture_speed(attackers, defenders, True, self._speedups) * self._capture_rate
        retake_step = capture_speed(defenders, attackers, False, self._speedups) * self._capture_rate

        taking = live & self._has_objective[stage] & (phase == _CAPTURING)
        cache = self._is_cache[stage]
        # A stay at the cache destroys it only in a scenario without explosives: the game has no such rule.
        cache_step = 0.0 if "cache_lost" in core else jnp.where(attackers > 0, self._cache_rate, -progress)
        progress = jnp.where(taking, jnp.clip(progress + jnp.where(cache, cache_step, zone_step), 0.0, 1.0), progress)
        if "cache_lost" in core:
            # The attackers' explosives and fires take the health of the active cache (`mapgen.sim.jaxexplosives`), and
            # it is destroyed at 0. No damage counts in a counterattack. The next stage has its own new cache.
            left = own["cache_health"] - jnp.where(taking & cache, core["cache_lost"][stage], 0.0)
            progress = jnp.where(taking & cache & (left <= 0.0), _DONE, progress)
            own, core = (
                {**own, "cache_health": jnp.where(left <= 0.0, batch.play_values.cache_health, left)},
                # The explosives hook plays the blast of the cache.
                {**core, "cache_blast": jnp.where(taking & cache & (left <= 0.0), stage, -1).astype(jnp.int32)},
            )
        countering = live & (phase == _COUNTER)
        progress = jnp.where(countering, jnp.clip(progress + retake_step, 0.0, 1.0), progress)

        finale = stage == self._last
        at = finale.astype(jnp.int32)
        elapsed = tick - own["since"]
        full = progress >= _DONE
        captured = taking & full & (cache | ((attackers > 0) & (defenders == 0)))
        retaken = countering & full & (defenders > 0) & (attackers == 0)
        beaten = ~(core["alive"] & ~self._attacks).any() & (elapsed >= self._early[at])
        if self._lives:
            beaten &= own["pool"] <= 0
        held = countering & ~retaken & (beaten | (elapsed >= self._duration[at]))

        alive = (core["alive"] & self._attacks).sum()
        counters = captured & self._can_counter[stage] & (jax.random.uniform(key) < self._odds[alive])
        advance = (captured & ~counters) | held
        win = advance & finale
        moves_on = advance & ~finale
        restart = counters | moves_on

        stage_done = jnp.where(captured, own["stage_done"].at[stage].set(tick), own["stage_done"])
        phase = jnp.where(counters, _COUNTER, jnp.where(moves_on, _CAPTURING, phase))
        counter_clock = jnp.where(finale, self._clock[2], self._clock[1])
        deadline = jnp.where(
            counters, tick + counter_clock, jnp.where(moves_on, tick + self._clock[0], own["deadline"])
        )
        timeout = live & ~win & ~retaken & (tick >= deadline)
        ends = win | retaken | timeout
        own = {
            **own,
            "stage": jnp.where(moves_on, stage + 1, stage),
            "phase": phase,
            "since": jnp.where(restart, tick, own["since"]),
            "deadline": deadline,
            "progress": jnp.where(restart, 0.0, progress),
            "outcome": jnp.where(win, 1, jnp.where(retaken, 2, own["outcome"])),
            "stage_done": stage_done,
        }
        core = {
            **core,
            "round_over": core["round_over"] | ends,
            "ended_tick": jnp.where(ends, tick, core["ended_tick"]),
            "stage": own["stage"],
            "counterattack": own["phase"] == _COUNTER,
            "objective_progress": own["progress"],
            "stages_done": (stage_done >= 0).sum().astype(jnp.int32),
            **self._walls_fall(batch, core, own),
            **self._cache_left(core, own, ends),
        }
        # A stage that moves on brings back all the dead, a wave of a counterattack a part of the dead defenders.
        wave = countering & ~held & ~retaken & (elapsed == self._wave_ticks[at]).any()
        defending = self._defending(own)
        size = jnp.where(moves_on, defending.sum(), jnp.where(wave, self._wave_size(alive, defending.sum()), 0))
        core = self._respawn_dead(
            batch,
            supply.captured(
                self._heal(core, captured),
                in_zone & jnp.where(self._attacks, captured & ~cache, retaken),
            ),
            own["stage"],
            (moves_on | (counters & finale)) & self._capture_respawns,
            jnp.where(self._capture_respawns, size, 0),
            defending,
            key,
        )
        if "instant_spawn" in core:
            core = self._instant_spawn(batch, core, own["stage"], key)
        if self.waves is not None:
            own = {**own, "waves": jnp.where(moves_on, own["waves"].at[2].set(self._waves_per_stage), own["waves"])}
            core, own = self._waves(batch, core, own, tick, key)
        if self._lives:
            core, own = self._lives_tick(batch, core, own, tick, captured | held, key)
        return self._eliminated(core, own, tick)

    def _instant_spawn(self, batch: JaxBatch, core: State, stage: Any, key: Any) -> State:
        """A defender that the game killed for its idle time is back at once at a spawn of the stage, while the round
        runs (`CINSRules::CheckInstantRespawn`, 0x68d3f0). The game's own bots play the defenders only."""
        mark, alive = core["instant_spawn"], core["alive"]
        back = (mark == 2) & ~alive & ~core["round_over"] & (self._sizes[stage, 1] > 0)
        area, points = self._defender_places(core, stage, back, jax.random.fold_in(key, _IDLE_STREAM))
        core = batch.place_round(core, back, area, points)
        return {**core, "instant_spawn": jnp.where(mark == 1, jnp.where(alive, 1, 2), 0).astype(jnp.int8)}

    def _wave_size(self, alive: Any, defenders: Any) -> Any:
        """How many of a team of `defenders` a wave of a counterattack may bring back with `alive` attackers alive. The
        game counts after it brought one back, so a wave has at least one."""
        share = WAVE_SHARE[0] + WAVE_SHARE[1] * alive / self._attacks.sum()
        # The small term keeps a whole number whole in single precision.
        return jnp.maximum(jnp.floor(defenders * share + 1e-3).astype(jnp.int32), 1)

    def _heal(self, core: State, captured: Any) -> State:
        """A capture gives each living attacker half of the health it misses, in whole points as the game counts it."""
        health = core["health"]
        gain = jnp.floor((FULL_HEALTH - health) / 2)
        return {**core, "health": jnp.where(captured & self._attacks & core["alive"], health + gain, health)}

    def _open_places(self, core: State, stage: Any, row: Any) -> tuple[Any, Any, Any]:
        """The number of places in a row of the tables, their points, and which of them a living agent stands on."""
        size, points = self._sizes[stage, row], rows_of(self._spawn_points, (stage, row), 0.0)
        gap = jnp.abs(points[:, None, :3] - core["positions"][None])
        taken = ((gap[..., :2] < PLAYER_WIDTH).all(axis=-1) & (gap[..., 2] < PLAYER_HEIGHT) & core["alive"]).any(axis=1)
        return size, points, taken

    def _defender_places(self, core: State, stage: Any, dead: Any, key: Any) -> tuple[Any, Any]:
        """The spawn area and the point (x, y and its yaw) of each defender of `dead`: a random one of the places of the
        stage, or of its counterattack, for each, first of those where no living agent stands
        (`mapgen.sim.spawnplaces`)."""
        row = 1 + core["counterattack"].astype(jnp.int32)
        size, points, taken = self._open_places(core, stage, row)
        draw = jax.random.uniform(jax.random.fold_in(key, _SPAWN_STREAM + 1), taken.shape)
        order = jnp.argsort(draw + taken + 2.0 * (jnp.arange(taken.size) >= size))
        slot = order[(jnp.cumsum(dead) - 1) % jnp.maximum(size, 1)]
        return self._places[stage, row, slot], points[slot][:, jnp.array([0, 1, 3])]

    def _places_in_turn(self, core: State, stage: Any, back: Any, key: Any) -> tuple[Any, Any, Any]:
        """The spawn area and the point of each attacker of `back`, which take the places of the stage in turn
        (`mapgen.sim.spawnplaces.TurnList`), and the list place of the last one."""
        size, points, taken = self._open_places(core, stage, 0)
        width, count = taken.shape[0], self._attackers.shape[0]
        places = jnp.arange(width)
        # The free places as the bits of whole numbers, so that all steps are plain arithmetic.
        bit = jnp.where(~taken & (places < size), jnp.uint32(1) << (places % 32).astype(jnp.uint32), jnp.uint32(0))
        free = [bit[at : at + 32].sum(dtype=jnp.uint32) for at in range(0, width, 32)]
        draws = jax.random.uniform(jax.random.fold_in(key, _SPAWN_STREAM), (count, 2))
        last, slots = core["last_point"], []
        for k in range(count):
            comes = back[self._attackers[k]]
            wanted = last + 1 + jnp.floor(draws[k, 0] * TURN_STEPS).astype(jnp.int32)
            wanted -= jnp.where(wanted >= self._listed, self._listed, 0)
            slot, any_free = _next_bit(free, self._first_after[stage, wanted])
            # With no place free it takes any of them, out of turn.
            slot = jnp.where(any_free, slot, jnp.floor(draws[k, 1] * size).astype(jnp.int32))
            last = jnp.where(comes & any_free, self._list_place[stage, slot], last)
            free = [
                bits & ~jnp.where(comes & (slot // 32 == w), jnp.uint32(1) << (slot % 32).astype(jnp.uint32), 0)
                for w, bits in enumerate(free)
            ]
            slots.append(slot)
        slot = jnp.zeros(back.shape, jnp.int32).at[self._attackers].set(jnp.stack(slots))
        return self._places[stage, 0, slot], points[slot][:, jnp.array([0, 1, 3])], last

    def _respawn_dead(  # noqa: PLR0917 - who comes back at which stage
        self, batch: JaxBatch, core: State, stage: Any, attackers: Any, defenders: Any, defending: Any, key: Any
    ) -> State:
        """The dead attackers (if `attackers`) and up to `defenders` of the dead among `defending` come back at the
        spawns of `stage`, the one that is active now. Living agents stay where they are.

        An attack team that died out in this same tick is not saved by it: the round is over (`_eliminated`). In
        lives mode the defenders come back from their pool only."""
        going_on = (core["alive"] & self._attacks).any()
        dead = ~core["alive"]
        mask = jnp.zeros_like(dead)
        area, points = jnp.zeros(dead.shape, jnp.int32), jnp.zeros((*dead.shape, 3), jnp.float32)
        for side in (0,) if self._lives else (0, 1):
            who = dead & (self._attacks if side == 0 else defending)
            back = attackers if side == 0 else jnp.cumsum(who) <= defenders
            back = who & back & going_on & (self._sizes[stage, side] > 0)
            mask |= back
            if side == 0:
                areas, at, last = self._places_in_turn(core, stage, back, key)
            else:
                areas, at = self._defender_places(core, stage, who, key)
            area, points = jnp.where(who, areas, area), jnp.where(who[:, None], at, points)
        return batch.place_round({**core, "last_point": last}, mask, area, points)

    def _lives_tick(  # noqa: PLR0917 - one tick of the pool
        self, batch: JaxBatch, core: State, own: State, tick: Any, refill: Any, key: Any
    ) -> tuple[State, State]:
        size, low_line, first, later, delay, infinite_setting = (self._lives_limits[i] for i in range(6))
        live = ~core["round_over"]
        dead = ~core["alive"] & self._defending(own) & live
        died = dead & own["was_alive"]
        # A capture or the end of a counterattack fills the pool and restarts the countdown.
        pool = jnp.where(refill, size, own["pool"])
        countdown = jnp.where(refill, first, own["countdown"])
        # Each death while the game's counterattack flag is set refills the pool to its size plus one.
        infinite = live & (own["phase"] == _COUNTER) & (infinite_setting > 0)
        pool = jnp.where(infinite & died.any(), size + 1, pool)
        respawn_at = jnp.where(died & (pool > 0), tick + delay, own["respawn_at"])
        low = live & (pool <= low_line)
        countdown = jnp.where(low, countdown - 1, countdown)
        reinforce = low & (countdown <= 0) & ((pool <= 0) | (pool < low_line))
        pool = jnp.where(reinforce, pool + size // 4 + dead.sum().astype(jnp.int32), pool)
        countdown = jnp.where(reinforce, later, countdown)
        respawn_at = jnp.where(reinforce & dead, jnp.minimum(respawn_at, tick + delay), respawn_at)
        stage = own["stage"]
        places = self._sizes[stage, 1]
        due = dead & (respawn_at <= tick) & (places > 0)
        area, points = self._defender_places(core, stage, due, key)
        pool = jnp.maximum(pool - due.sum().astype(jnp.int32), 0)
        respawn_at = jnp.where(due, _NEVER_TICK, respawn_at)
        core = batch.place_round(core, due, area, points)
        own = {**own, "pool": pool, "countdown": countdown, "respawn_at": respawn_at, "was_alive": core["alive"]}
        return core, own

    def respawn_state(self, batch: JaxBatch) -> dict[str, np.ndarray[Any, Any]]:
        """The respawn state: alive agents per team, and in lives mode the defenders' pool and
        reinforcement countdown."""
        own = batch.hook_state[batch.hooks.index(self)]
        alive = np.asarray(batch.alive)
        attacks = np.asarray(self._attacks)
        state: dict[str, np.ndarray[Any, Any]] = {
            "attackers_alive": (alive & attacks[None, :]).sum(axis=1),
            "defenders_alive": (alive & ~attacks[None, :]).sum(axis=1),
        }
        if self._lives:
            pool = np.asarray(own["pool"]).astype(np.int64)
            state["defenders_pool"] = pool
            state["defenders_countdown"] = np.asarray(own["countdown"]).astype(np.int64) * TICK
            state["defenders_countdown_running"] = pool <= int(self._lives_limits[1])
            counter = np.asarray(own["phase"]) == _COUNTER
            state["defenders_pool_infinite"] = counter & bool(self._lives_limits[5])
        return state

    def _eliminated(self, core: State, own: State, tick: Any) -> tuple[State, State]:
        """The defenders win the moment no attacker is alive after the respawns of this tick."""
        wiped = ~core["round_over"] & ~(core["alive"] & self._attacks).any()
        core = {
            **core,
            "round_over": core["round_over"] | wiped,
            "ended_tick": jnp.where(wiped, tick, core["ended_tick"]),
        }
        return core, {**own, "outcome": jnp.where(wiped, 2, own["outcome"])}

    def _waves(self, batch: JaxBatch, core: State, own: State, tick: Any, key: Any) -> tuple[State, State]:
        thresholds = self._wave_ratios
        dead = ~core["alive"]
        stage = own["stage"]
        finale = stage == self._last
        mask = jnp.zeros_like(dead)
        area, points = jnp.zeros(dead.shape, jnp.int32), jnp.zeros((*dead.shape, 3), jnp.float32)
        waves = own["waves"]
        log_tick, log_side, log_count = own["log_tick"], own["log_side"], own["log_count"]
        for side in (0, 1):
            members = self._attacks if side == 0 else self._defending(own)
            ratio = (dead & members).sum() / members.sum()
            if side == 0:
                threshold = jnp.where(finale, thresholds[1], thresholds[0])
                budget = waves[0] > 0
            else:
                threshold = jnp.where(finale, thresholds[3], thresholds[2])
                budget = (waves[1] > 0) & (waves[2] > 0) & (not self._lives)
            size = self._sizes[stage, side]
            called = ~core["round_over"] & budget & (ratio > 0) & (ratio >= threshold) & (size > 0)
            who = dead & members & called
            mask |= who
            if side == 0:
                areas, at, last = self._places_in_turn(core, stage, who, key)
                core = {**core, "last_point": last}
            else:
                areas, at = self._defender_places(core, stage, dead & members, key)
            area, points = jnp.where(who, areas, area), jnp.where(who[:, None], at, points)
            spent = waves.at[0].add(-1) if side == 0 else waves.at[1].add(-1).at[2].add(-1)
            waves = jnp.where(called, spent, waves)
            slot = jnp.minimum(log_count, log_tick.shape[-1] - 1)
            log_tick = jnp.where(called, log_tick.at[slot].set(tick), log_tick)
            log_side = jnp.where(called, log_side.at[slot].set(side), log_side)
            log_count = jnp.where(called, log_count + 1, log_count)
        own = {**own, "waves": waves, "log_tick": log_tick, "log_side": log_side, "log_count": log_count}
        return batch.place_round(core, mask, area, points), own

    def zones(self) -> np.ndarray[Any, np.dtype[np.bool_]]:
        """Which areas (by index, padded as the batch pads them) are in the objective zone of each stage (S x N)."""
        return np.asarray(self._zone)

    def document(self, batch: JaxBatch) -> dict[str, object]:
        """The rule results of each round as plain JSON values (the `sim_checkpoint` schema)."""
        own = batch.hook_state[batch.hooks.index(self)]
        rounds = []
        for r in range(len(own["outcome"])):
            ended = bool(batch.round_over[r])
            waves = []
            if self.waves is not None:
                count = int(own["log_count"][r])
                waves = [
                    {"time": _time(int(t)), "team": "attackers" if side == 0 else "defenders"}
                    for t, side in zip(own["log_tick"][r][:count], own["log_side"][r][:count], strict=True)
                ]
            rounds.append(
                {
                    "round": batch.first_round + r,
                    "outcome": OUTCOMES[int(own["outcome"][r])] if ended else None,
                    "ended_at": _time(int(batch.state["ended_tick"][r])),
                    "stage": int(own["stage"][r]),
                    "stages_done": [_time(int(t)) for t in own["stage_done"][r]],
                    "waves": waves,
                }
            )
        return {
            "schema": {"name": RULES_SCHEMA_NAME, "version": RULES_SCHEMA_VERSION},
            "map": self.sim_map.map_name,
            "rounds": rounds,
        }

    def document_bytes(self, batch: JaxBatch) -> bytes:
        return dumps(self.document(batch))


# The throw orders of a team, kept per player like its other orders.
_THROW_FIELDS: Final = ("throw_kind", "throw_area")

# The prefix of the gun state's keys (`mapgen.sim.jaxguns`) in the engagement hook's state.
_GUN: Final = "gun_"
# The prefix of the clock of the handling that others hear (`mapgen.sim.jaxguns.gun_noise`).
_NOISE: Final = "noise."
# The random stream (`jax.random.fold_in` of the engagement's key) of who gets a kill that several shooters share.
CREDIT_STREAM: Final = 6
# How near a teammate comes to the line of fire of one of our bots before the bot holds its fire, in units
# (`mapgen.build.puppet_level0`: `LINE_OF_FIRE_RADIUS`, and `SHOTGUN_LINE_OF_FIRE_RADIUS` for a gun with pellets), and
# how far off its line of fire (degrees) the enemy is that such a bot aims at.
HOLD_RADIUS: Final = 32.0
HOLD_RADIUS_SHOTGUN: Final = 64.0
HOLD_CONE: Final = 10.0
# The longest line the engine traces (units).
LONGEST_SHOT: Final = 56755.84
# How many lines through walls one tick of a round reads, and how far off a line of fire (degrees) a player behind a
# wall can be to be on it. A gun's spread and the width of a player are inside this angle.
WALL_LINES: Final = 2
WALL_ANGLE: Final = 3.0


# The age of a hit that never came (or a life that began since).
NO_HIT_AGO: Final = 600.0


def bodies_beside_lines(feet: Any, eyes: Any, starts: Any, ends: Any) -> Any:
    """K x S x A: the squared distance of each agent's body (its feet, its eyes or the point between, whichever is
    nearest) from K lines of each of S shooters. A line goes from `starts` (S x 3) as far as `ends` (K x S x 3, from the
    start)."""
    body = jnp.stack([feet, (feet + eyes) / 2.0, eyes])[:, None, None] - starts[:, None]  # 3 x 1 x S x A x 3
    ends = ends[None, :, :, None]
    share = jnp.sum(body * ends, axis=-1) / jnp.maximum(jnp.sum(ends**2, axis=-1), 1.0)
    return jnp.sum((body - jnp.clip(share, 0.0, 1.0)[..., None] * ends) ** 2, axis=-1).min(axis=0)


class JaxEngagement:
    """The engagement model of `mapgen.sim.engagement` as a JAX hook, with every target fully exposed.

    `reactions` (seconds) and `rate_scales` (a multiplier on the kill rate), one per agent, replace the
    shared reaction time and scale one side's aim, as the stock-defender model gives the defenders their
    own; they are loop inputs, so new values reuse the compiled loop. Create one for each batch.

    `guns`, one `mapgen.sim.guns.Gun` per agent, adds fire cycles, magazines and reloads
    (`mapgen.sim.jaxguns`): a shooter then fires only the rounds its gun lets it, and each round kills
    with `1 - exp(-rate * cycle)`, so under sustained fire the kill rate is the model's rate. A target
    beyond the gun's cutoff is not hit; a round also hits other enemies and teammates near its line of
    fire by the gun's spread, pellets and friendly-fire factor (`mapgen.sim.jaxguns.stray_chances`), and
    the core's `friendly_kills` counts the teammates it killed. Without `guns` a shooter kills at the
    model's rate with no ammunition and hits only its target. `held_weapons`, one weapon name of the theater per agent,
    then says how far its rounds reach; left out, a weapon class has no range limit.

    `kits` adds guns an agent may change to: the gun catalogue is `guns` (agent i's gun is entry i) followed
    by `kits`. Writing a catalogue index to an agent's ``gun_pending`` state holds the change until the agent
    respawns or resupplies (`mapgen.sim.jaxresupply`); the weapon class of the kill rate stays the agent's.

    An agent with more than one gun (`secondaries`, `kit_table` or `drops`) carries a list of up to
    `mapgen.sim.weapon_slots.MAX_GUNS` guns, each with its own magazines and ammunition (`mapgen.sim.jaxguns.gun_list`),
    and a knife in the last place when its drawn kit has one (`_swings`).
    `secondaries` gives each agent a `mapgen.sim.guns.Gun` or ``None`` as its second gun. The first gun of the list is
    in hand after a spawn, a respawn and a resupply, which fill every gun. A policy switches with ``switch_to`` (A, in
    the core state: the place of a gun in the list, -1 to keep) or with ``switch_weapon`` (A: yes means the next gun of
    the list). The gun in hand goes away with its rounds, a reload under way stops, and the agent fires no sooner than
    the holster time of the gun it puts away plus the draw time of the one it takes
    (`mapgen.sim.jaxguns.switch_seconds`).

    ``gun_row`` (A, in the core state) is the catalogue row of the gun in hand, whether it came from the kit, a switch
    or a pickup. Damage, penetration, pellets, recoil and the weapon input of level 0 all read it.

    The guns are level 0's (`mapgen.sim.level0guns`): each waits its rack time after a spawn, a respawn and a resupply
    before its first shot, so every gun needs a measured rack time; ``racking`` in the core state says who is waiting.
    No reload starts by itself: ``reload_request`` in the core state asks for one.

    `armour_rounds` (rounds x agents x hit groups, `mapgen.sim.armour.group_factor`) scales the kill rate of the
    shots at an agent by the armour factor of the group the shooter aims at, and each hit of a bullet model by the
    factor of the group it lands in; left out, the model ignores armour.

    `aimed_zoom`, one factor per agent (`mapgen.sim.aimed_zoom.zoom_factor`), multiplies that agent's half distance:
    the sights-up view zooms in, so a target keeps its kill rate farther away. Left out, the half distance is the
    class's.

    `optics`, one optic name per agent (``none`` for iron sights), is taken from the agents' loadouts and only
    carried here. A magnified optic reaches the result through `aimed_zoom`, which the caller fills
    (`mapgen.sim.jaxplay.prepare`). No optic narrows the field of view or changes spread or sway.

    `drops` (the curriculum's drops switch, `mapgen.sim.jaxdrops`) makes a dead agent's primary guns, each with its
    loaded rounds, and its grenades items at its death position, and lets an agent pick one up. The slot of each gun
    comes from the theater (`mapgen.sim.weapon_slots`), by the names in `bullet_weapons` and `secondary_weapons`; a gun
    with no name is a primary, and one of `secondaries` a secondary. An agent holds one gun in each slot, and with
    drawn kits what its gear lets it hold. An attacker that dies in its own spawn zone drops nothing: the game keeps a
    player's weapons there, but not those of the bot team. `spawn_drops` turns that off for a map whose zones only say
    where bots appear. It presses use with ``use_press``
    (A, in the core state, which a policy or level 0 writes), aims with ``view`` (the yaw and pitch after the turn
    limits that level 0 publishes; an agent with no view cannot use) from its eye, and an item the engine's area
    sight test hides from the eye is not found. The items are ``item_*`` in the hook state. Grenades drop only when
    the explosives hook comes before this one (its ``explosive_count``), and that hook takes the grenades dropped
    (below 0) and picked up from ``grenade_gain``. The kind of the item each agent took this tick is ``picked_kind``
    (-1 for none), which `Level0Hook` gives level 0 at the next tick. Drops need guns."""

    def __init__(
        self,
        weapons: Sequence[str],
        params: EngagementParams = DEFAULT_PARAMS,
        *,
        reactions: Sequence[float] | None = None,
        rate_scales: Sequence[float] | None = None,
        guns: Sequence[Gun] | None = None,
        held_weapons: Sequence[str] | None = None,
        kits: Sequence[Gun] = (),
        secondaries: Sequence[Gun | None] | None = None,
        ammo_noise: AmmoNoise = LEVEL0_AMMO_NOISE,
        health_noise: HealthNoise | None = None,
        optics: Sequence[str] | None = None,
        aimed_zoom: Sequence[float] | None = None,
        bullet_weapons: Sequence[str] | None = None,
        secondary_weapons: Sequence[str | None] | None = None,
        theater: str = "tug",
        suppression: bool = False,
        team_kill_credit: bool = False,
        count_rounds: bool = False,
        drops: bool = False,
        armour_rounds: np.ndarray[Any, Any] | None = None,
        aim_punch: Sequence[bool] | None = None,
        kit_table: KitTable | None = None,
        spawn_drops: bool = False,
        game_settings: GameSettings = ROUND_SERVER,
        spawn_areas: bool = True,
        waited: float = 0.0,
    ) -> None:
        known = {name for name, _ in params.base_rate}
        for weapon in weapons:
            if weapon not in known:
                raise ValueError(f"weapon class {weapon!r} is not one of {sorted(known)}")
        for name, values in (
            ("reactions", reactions),
            ("rate_scales", rate_scales),
            ("guns", guns),
            ("held_weapons", held_weapons),
            ("secondaries", secondaries),
            ("optics", optics),
            ("aimed_zoom", aimed_zoom),
            ("bullet_weapons", bullet_weapons),
            ("secondary_weapons", secondary_weapons),
            ("aim_punch", aim_punch),
        ):
            if values is not None and len(values) != len(weapons):
                raise ValueError(f"the engagement model needs one of {name} for each agent")
        if team_kill_credit and guns is None and kit_table is None:
            raise ValueError("crediting teammate kills needs guns")
        if drops and guns is None and kit_table is None:
            raise ValueError("drops need guns")
        self.drops, self.spawn_drops = drops, spawn_drops
        self._slot_names = (bullet_weapons, secondary_weapons)
        # The factors on the damage of a bullet to a teammate, outside and inside a spawn zone, and whether the spawn
        # zones of the map's stages are the game's (`mapgen.sim.jaxexplosives.JaxExplosives`).
        self.friendly_factors = (game_settings.friendly_fire_damage, game_settings.friendly_fire_damage_spawn_area)
        self.spawn_areas = spawn_areas
        # Seconds that the attackers had their first guns in hand before the rounds start: the game's freeze.
        self.waited = waited
        # The drawn kits (`mapgen.sim.kit_table`), which the `mapgen.sim.jaxkits.JaxKits` hook before this one deals.
        self.kit_table = kit_table
        if kit_table is not None:
            if guns is not None or kits or secondaries is not None or armour_rounds is not None:
                raise ValueError("drawn kits bring their own guns and armour")
            guns = kit_table.guns[:1] * len(weapons)
        # With it, the hook state counts the teammates each agent's rounds killed (``team_kills``). Off, the
        # state and the step function are those without the count.
        self.team_kill_credit = team_kill_credit
        # With it, the hook state holds ``rounds_fired`` and ``rounds_hit`` (A, running totals of the rounds each agent
        # fired and of those that hit), for the exam recordings. Off, the state and the step function are unchanged.
        self.count_rounds = count_rounds
        self.weapons = tuple(weapons)
        self.held_weapons = self.weapons if held_weapons is None else tuple(held_weapons)
        # The weapon of each row of the gun catalogue; nothing without bullet damage.
        self.gun_names: tuple[str, ...] = (
            _weapons_of(kit_table)
            if kit_table is not None
            else (*(bullet_weapons or ()), *(name for name in secondary_weapons or () if name is not None))
        )
        self._punched, self._recoils = self._punch_tables(aim_punch, () if guns is None else self.gun_names)
        self._sights_seconds = self._sights_table()
        self.params = params
        self.reactions = None if reactions is None else tuple(float(v) for v in reactions)
        self.rate_scales = None if rate_scales is None else tuple(float(v) for v in rate_scales)
        self.guns = None if guns is None else tuple(guns)
        self.optics = ("none",) * len(self.weapons) if optics is None else tuple(optics)
        if kits and guns is None:
            raise ValueError("kits to change to need guns")
        self.kits = tuple(kits)
        if any(g.rack is None for g in (*(guns or ()), *kits)):
            raise ValueError("the engagement model needs guns with a measured rack time")
        self.secondaries = None if secondaries is None else tuple(secondaries)
        self._secondary_rows = self._check_secondaries(guns, bullet_weapons, secondary_weapons)
        # R x A x G damage factors, one row per round: the armour each agent wears in that round, as its factor
        # for each hit group (`mapgen.sim.armour.group_factor`). It lives in the engagement's state
        # (``armour_groups``), so rounds differ.
        self.armour_rounds = armour_rounds
        self.aimed_zoom = None if aimed_zoom is None else tuple(float(v) for v in aimed_zoom)
        self._guns = (
            None
            if self.guns is None
            else _catalogue_guns(kit_table)
            if kit_table is not None
            else gun_tables(self.guns + self.kits + tuple(g for g in self.secondaries or () if g is not None))
        )
        self.ammo_noise = ammo_noise
        # The health-reading switch: with it, the observation holds an estimate (`_health_reading`).
        self.health_noise = health_noise
        # The bullet-damage switch: rounds hit by hitbox and take read health (`mapgen.sim.jaxbullets`).
        self._bullets = self._bullet_model(bullet_weapons, secondary_weapons, theater, suppression=suppression)
        self.suppression = suppression
        # Whether the kill-rate model has a gun with pellets (`_stray`). Without one nobody is hit next to a target, so
        # the loop leaves that rule out. Its guns never change: only an engagement with bullets takes other ones.
        self._sprays = (
            self._guns is not None and self._bullets is None and bool(np.any(np.asarray(self._guns.pellets) > 1))
        )

    def _sights_table(self) -> Any:
        """The seconds to raise and to lower the sights of each gun of the catalogue."""

        def made() -> Any:
            aimed = [sights_of(name) for name in self.gun_names]
            return jnp.asarray([(s.raise_seconds, s.lower_seconds) for s in aimed] or [(0.0, 0.0)], jnp.float32)

        return made() if self.kit_table is None else once(self.kit_table.names, "sights", made)

    def refill(self, table: KitTable, rows: Sequence[int]) -> None:
        """Plays `table`, which holds the catalogue of the old kit table with new guns in `rows` (`kit_table.write`). A
        larger table makes every device table again; a table of the same size changes only those rows, so the compiled
        steps stay."""
        old, self.kit_table = self.kit_table, table
        if old is None or self._guns is None or self._bullets is None:
            raise ValueError("only an engagement with drawn kits takes other ones")
        self.gun_names = _weapons_of(table)
        self._carry = self._slots_array()
        self._sights_seconds = self._sights_table()
        grown = len(old.guns) != len(table.guns)
        if not grown and not len(rows):
            return
        from mapgen.sim.kit_table import of_guns  # noqa: PLC0415 -- the kit table imports this module's hooks

        at = np.asarray(rows, np.int64)
        part = table if grown else of_guns(table, rows)
        self._guns = gun_tables(table.guns) if grown else put_guns(self._guns, table.guns, rows)
        # The bullet model stays the same object: the compiled steps read their inputs off it.
        cycles = [float(g.played_cycle or 0.0) for g in part.guns]
        self._bullets.put_rows(None if grown else at, part.bullets, cycles)
        if self._punched is not None:
            new = self._gun_recoils(tuple(gun.weapon for gun in part.names))

            def put(kept: Any, value: Any) -> Any:
                out = np.array(kept)
                out[at] = np.asarray(value)
                return jnp.asarray(out)

            self._recoils = new if grown else jax.tree.map(put, self._recoils, new)

    def _bullet_model(
        self,
        bullet_weapons: Sequence[str] | None,
        secondary_weapons: Sequence[str | None] | None,
        theater: str,
        *,
        suppression: bool,
    ) -> BulletHits | None:
        """The bullet damage of the guns or of the drawn kits; None with the switch off."""
        guns, kit_table = self.guns, self.kit_table
        if kit_table is not None:
            return BulletHits(
                ("",) * len(self.weapons),
                once(kit_table.names, "cycles", lambda: [float(g.played_cycle or 0.0) for g in kit_table.guns]),
                theater=theater,
                suppression=suppression,
                pellet_slots=[once(kit_table.names, "pellets", kit_table.most_pellets)] * len(self.weapons)
                if self.drops or kit_table.padded
                else kit_table.pellet_slots(),
                rows=kit_table.bullets,
            )
        if bullet_weapons is not None:
            if guns is None or self.kits:
                raise ValueError("bullet damage needs guns and no kits to change to")
            spares = [
                (name, gun)
                for name, gun in zip(secondary_weapons or (), self.secondaries or (), strict=True)
                if gun is not None and name is not None
            ]
            if any(g.cycle is None for g in (*guns, *(gun for _, gun in spares))):
                raise ValueError("bullet damage needs every gun's cycle")
            slots = [
                max(g.pellets, 1 if second is None else second.pellets)
                for g, second in zip(guns, self.secondaries or (None,) * len(guns), strict=True)
            ]
            # The secondaries' damage rows follow the primaries', in the order of their catalogue rows.
            return BulletHits(
                bullet_weapons,
                [float(g.played_cycle or 0.0) for g in guns],
                theater=theater,
                suppression=suppression,
                spare_weapons=[name for name, _ in spares],
                spare_cycles=[float(gun.played_cycle or 0.0) for _, gun in spares],
                # With drops an agent can hold any gun of the batch.
                pellet_slots=[max(slots)] * len(slots) if self.drops else slots,
            )
        if suppression:
            raise ValueError("suppression needs bullet damage")
        return None

    def setup(self, batch: JaxBatch) -> State:
        count = len(batch.agents)
        if len(self.weapons) != count:
            raise ValueError("the engagement model needs one weapon class for each agent")
        p = self.params
        f = jnp.float32
        stances = ["crouch" if spec.gait == "crouch" else "stand" for spec in batch.agents]
        scales = self.rate_scales or (1.0,) * count
        self._rate = jnp.asarray([p.lookup("base_rate", w) * k for w, k in zip(self.weapons, scales, strict=True)], f)
        self._half = jnp.asarray([p.lookup("half_distance", w) for w in self.weapons], f)
        # Without guns the weapon the agent holds still sets how far its rounds reach.
        self._max_range = jnp.asarray([max_range(w) or np.inf for w in self.held_weapons], f)
        if self.aimed_zoom is not None:
            self._half = self._half * jnp.asarray(self.aimed_zoom, f)
        self._shooter = jnp.asarray([p.lookup("shooter_stance", s) for s in stances], f)
        self._target = jnp.asarray([p.lookup("target_stance", s) for s in stances], f)
        # A player in a crouch-only area is crouched there, so it is a crouched target whatever its gait.
        self._crouch_only = jnp.asarray(batch.padded(crouch_only(batch.sim_map), False, (0,)))
        self._crouch_target = jnp.asarray(p.lookup("target_stance", "crouch"), f)
        reactions = self.reactions or (p.reaction_time,) * count
        self._ready_at = jnp.asarray([r - TICK / 2 for r in reactions], f)
        self._place_teams(batch)
        rounds = batch.alive.shape[0]
        own: State = {
            "visible_for": np.zeros((rounds, count, count), dtype=np.float32),
            # The enemies each agent's gunfire has killed, so a commander can credit a group for its members' kills.
            "kills": np.zeros((rounds, count), dtype=np.int32),
            # Who killed each agent in its last death (-1: nobody, or not an enemy's rounds), for the team exam.
            "killer": np.full((rounds, count), -1, dtype=np.int32),
            **self._punch_state(rounds, count),
        }
        own.update(self._armour_state(batch))
        if self.team_kill_credit:
            own["team_kills"] = np.zeros((rounds, count), dtype=np.int32)
        if self.count_rounds:
            own["rounds_fired"] = np.zeros((rounds, count), dtype=np.int32)
            own["rounds_hit"] = np.zeros((rounds, count), dtype=np.int32)
        if self.guns is not None and self._guns is not None:
            own.update(self._spawned_guns(batch, rounds))
        if self.guns is not None and self._guns is not None and self._guns.noise is not None:
            own.update({f"{_NOISE}{k}": v for k, v in noise_state((rounds, count)).items()})
            # What others hear of each agent's gun this tick (`mapgen.sim.soundevents`): its handling, and what its
            # swing hit.
            batch.state["gun_noise"] = np.zeros((rounds, count), np.float32)
            batch.state["melee_noise"] = np.zeros((rounds, count), np.float32)
        if self._bullets is not None:
            own.update(self._bullet_state(batch, self._bullets))
        if self.drops:
            own.update(self._item_state(batch))
        if self.health_noise is not None:
            # The true health last tick (to see a hit) and the seconds since the last hit.
            own["health_prev"] = np.full((rounds, count), FULL_HEALTH, dtype=np.float32)
            own["health_age"] = np.full((rounds, count), NO_HIT_AGO, dtype=np.float32)
        return own

    def _item_state(self, batch: JaxBatch) -> State:
        """An empty world of items, and what the drops and pickups of `_drops` read."""
        rounds, count = batch.state["alive"].shape
        packed, count_areas = batch.sim_map.ray_visibility, len(batch.geometry.ids)
        assert packed is not None
        self._could_see = shared_table(
            batch.sim_map,
            ("could_see", batch.size(count_areas)),
            lambda: batch.padded(could_see(batch.sim_map.visibility, packed), False, (0, 1)),
        )
        self._carry = self._slots_array()
        zone, self._side = spawn_zone_table(batch)
        attacks = np.asarray(batch.team) == batch.sim_map.attacking_team
        # An attacker's own zone in each stage; the bots of the other team drop everything everywhere.
        self._keep_zone = zone & (not self.spawn_drops)
        self._keeps = jnp.asarray(attacks)
        self._most: Any = NO_LIMIT
        if "explosive_count" in batch.state:
            from mapgen.sim.kit_table import most_carried  # noqa: PLC0415 - the kits are read only where needed

            self._most = jnp.asarray(most_carried()[: batch.state["explosive_count"].shape[-1]], jnp.int32)
        batch.state.setdefault("use_press", np.zeros((rounds, count), dtype=bool))
        batch.state["picked_kind"] = np.full((rounds, count), -1, dtype=np.int32)
        if "explosive_count" in batch.state:
            batch.state["grenade_gain"] = np.zeros_like(batch.state["explosive_count"])
        return initial_items(batch.state["alive"])

    def _armour_state(self, batch: JaxBatch) -> State:
        """The armour factors at the start of each round, when the agents wear armour."""
        if self.kit_table is not None:
            if "kit_guns" not in batch.state:
                raise ValueError("drawn kits need the JaxKits hook before the engagement")
            return {"armour_groups": np.asarray(batch.state["kit_armour"], dtype=np.float32)}
        if self.armour_rounds is not None:
            if self.armour_rounds.shape != (*batch.alive.shape, len(bullet_damage.HIT_GROUPS)):
                raise ValueError("the engagement model needs one armour factor for each round, agent and hit group")
            # Level 0's hook reads the same factors: a bot knows what it wears.
            worn = batch.state["worn_armour"] = np.asarray(self.armour_rounds, dtype=np.float32)
            return {"armour_groups": worn}
        return {}

    def _bullet_state(self, batch: JaxBatch, bullets: BulletHits) -> State:
        """The state of the bullet damage and the suppression, with the core entries they publish."""
        rounds, count = batch.alive.shape
        own = self._first_aim(bullets, rounds, count)
        if self.suppression:
            # Published for the policies: each agent's level, 0 to 100.
            batch.state["suppression"] = np.zeros((rounds, count), dtype=np.float32)
            # And who was hit by gunfire in the last tick, so a teammate who sees it can tell.
            batch.state["hit"] = np.zeros((rounds, count), dtype=np.bool_)
            own["suppression_hold"] = np.zeros((rounds, count), dtype=np.float32)
            # The last blast strike already turned into suppression.
            own["blast_seen"] = np.full((rounds, count), -1, dtype=np.int32)
        self._stance = jnp.asarray([2 if spec.gait == "prone" else int(spec.gait == "crouch") for spec in batch.agents])
        return own

    def _place_teams(self, batch: JaxBatch) -> None:
        """Each agent's team and the device tables of `_friendly_factors`."""
        self._team = jnp.asarray(batch.team)
        self._has_mates = len(batch.team) > len(set(np.asarray(batch.team).tolist()))
        self._friendly = jnp.asarray(self.friendly_factors, jnp.float32)
        zone, self._spawn_side = spawn_zone_table(batch)
        self._spawn_zone = zone & self.spawn_areas

    def _check_secondaries(
        self,
        guns: Sequence[Gun] | None,
        bullet_weapons: Sequence[str] | None,
        secondary_weapons: Sequence[str | None] | None,
    ) -> tuple[int, ...]:
        """Checks the secondary guns and returns each agent's catalogue row of its own (-1: it has none), after the
        guns and the kits. With bullet damage, each secondary needs its weapon name (`secondary_weapons`) for its
        damage row."""
        if self.secondaries is None:
            if secondary_weapons is not None:
                raise ValueError("secondary weapon names need secondary guns")
            return ()
        if guns is None or self.kits:
            raise ValueError("secondary guns need guns and no kits to change to")
        if bullet_weapons is not None and (
            secondary_weapons is None
            or any((g is None) != (n is None) for g, n in zip(self.secondaries, secondary_weapons, strict=True))
        ):
            raise ValueError("secondary guns with bullet damage need the weapon name of each secondary")
        if any(g.rack is None for g in self.secondaries if g is not None):
            raise ValueError("the engagement model needs guns with a measured rack time")
        rows = iter(range(len(guns), len(guns) + sum(g is not None for g in self.secondaries)))
        return tuple(-1 if g is None else next(rows) for g in self.secondaries)

    def _spawned_guns(self, batch: JaxBatch, rounds: int) -> State:
        """The state of every gun at the start, which the core state shows too: the policies read it before the first
        tick, and a bot must not believe that its full gun is dry."""
        assert self.guns is not None
        assert self._guns is not None
        state = {_GUN + k: v for k, v in gun_state(self.guns, self._guns, rounds).items()}
        state |= self._listed_guns(batch, rounds)
        stock = np.asarray(batch._stock_viewers)
        if stock.any():
            # The game's own bots do not rack a new gun.
            state[_GUN + "no_rack"] = np.tile(stock, (rounds, 1))
            own = agent_tables(self._guns, state[_GUN + "kit"], None, state[_GUN + "no_rack"])
            state[_GUN + "wait"] = np.array(own.rack, np.float32)
        bots = bot_team(batch.team, batch.sim_map.attacking_team)
        if bots.any():
            # The bot team draws and readies faster, the gun of the spawn too.
            deploy = np.tile(np.where(bots, BOT_DRAW_RATE, 1.0).astype(np.float32), (rounds, 1))
            state[_GUN + "deploy"] = deploy
            state[_GUN + "wait"] = (state[_GUN + "wait"] / deploy).astype(np.float32)
        if self.waited > 0:
            # The attackers' first draw began at the spawn and goes on through the freeze. The whole bot team spawns
            # again when the freeze ends, puppets on it too, so its first draw begins with the round. A round in the
            # middle of a life (`waited` is infinite) has no freeze and no new spawn: every gun is long drawn.
            anew = bots & math.isfinite(self.waited)
            waited = np.where(anew, np.float32(0.0), np.float32(self.waited))
            wait = np.maximum(state[_GUN + "wait"] - waited, np.float32(0.0))
            state[_GUN + "wait"] = wait
            state[_GUN + "racked"] = np.where(anew, state[_GUN + "racked"], wait <= 0)
        held = state[_GUN + "kit"]
        batch.state["gun_row"] = np.array(held, np.int32)
        batch.state["kit_used"] = np.zeros(held.shape, bool)
        batch.state["ammo_estimate"] = state[_GUN + "estimate"].astype(np.float32)
        batch.state["mode_seen"] = np.array(mode_seen(state[_GUN + "fire_mode"], state[_GUN + "changing"]))
        # Gathers on the device: a catalogue of chosen kits has too many rows to bring back.
        batch.state["magazine_size"] = np.array(self._guns.magazine[held], np.int32)
        if _GUN + "hand" in state:
            batch.state["best_gun"] = np.array(state[_GUN + "hand"], np.int32)
            reach = np.zeros(held.shape) if self._guns.melee is None else np.asarray(self._guns.melee[held, 0])
            batch.state["swing_reach"] = reach.astype(np.float32)
        return state

    def _arms(self, g: dict[str, Any], tables: GunTables) -> State:
        """What the scripted and the stock bots read of their weapons (`mapgen.sim.jaxmotor.armed_orders`); nothing
        for agents that never have more than one."""
        if "list_kit" not in g:
            return {}
        assert self._guns is not None
        none = jnp.zeros(g["kit"].shape, jnp.float32)
        return {
            "best_gun": best_gun(self._guns, g),
            "swing_reach": none if tables.melee is None else tables.melee[:, 0],
        }

    def _swings(self, core: State, *, fired: Any, tables: GunTables, target: Any, lines: Any) -> Any:
        """S x J: the health that the knife of agent s takes from agent j this tick, before the armour. The rule is
        level 0's (`mapgen.sim.jaxmotor.melee_hits`, `is_behind`). A swing sweeps its arc, so it meets each player in
        it with a free line (`lines`), a teammate too. An agent whose view no motor turns meets only the one it aims
        at (`target`), and only the back of an agent with such a view is known."""
        reach, damage, bonus = (row[:, None] for row in tables.melee.T)
        at, others = core["positions"], jnp.arange(reach.shape[0])
        aimed = others[None, :] == target[:, None]
        view = jnp.full((reach.shape[0], 2), jnp.nan, jnp.float32) if "view" not in core else core["view"]
        known = jnp.isfinite(view).all(axis=-1)[:, None]
        off = jnp.zeros((*aimed.shape, 2), jnp.float32)
        if "view" in core:
            turned = jax.vmap(lambda one: self._view_error(core, jnp.full_like(target, one)), out_axes=1)(others)
            off = jnp.where(known[..., None], jnp.degrees(turned), 0.0)
        distance = jnp.sqrt(agent_squared_distances(at))
        met = melee_hits(off[..., 0], off[..., 1], distance, reach) & (known | aimed)
        met = (
            met
            & (True if lines is None else lines)
            & core["alive"][None, :]
            & (others[:, None] != others[None, :])
            & ~self._inside_teammate(core)
        )
        yaw = view[:, 0]
        behind = jax.vmap(lambda a, y: jax.vmap(lambda b, z: is_behind(a, y, b, z))(at, yaw))(at, yaw)
        taken = damage + jnp.where(behind, bonus, 0.0)
        return jnp.where(fired[:, None] & (reach > 0) & met, taken, 0.0)

    def _listed_guns(self, batch: JaxBatch, rounds: int) -> State:
        """The gun lists at the start of each round (`mapgen.sim.jaxguns.gun_list`), with the first gun of each list in
        hand. Nothing for agents that never have more than one gun."""
        assert self._guns is not None
        if self.kit_table is not None:
            rows = np.asarray(batch.state["kit_guns"], np.int32)
        elif self.secondaries is not None or self.drops:
            count = len(self.weapons)
            rows = np.full((count, LIST_PLACES), -1, np.int32)
            rows[:, 0] = np.arange(count)
            rows[:, 1] = self._secondary_rows or -1
            rows = np.tile(rows, (rounds, 1, 1))
        else:
            return {}
        listed = {k: np.array(v) for k, v in gun_list(self._guns, rows).items()}
        first = np.maximum(np.take_along_axis(rows, listed["hand"][..., None], axis=-1)[..., 0], 0)
        t = agent_tables(self._guns, first)
        state = {
            **listed,
            "kit": first,
            "clip": np.array(t.start_rounds, np.int32),
            "mags": np.array(t.start_mags, np.int32),
            "wait": np.array(t.rack, np.float32),
            "estimate": np.array(t.start_rounds, np.float32),
            "fire_mode": np.array(t.start_mode, np.int32),
        }
        if self.drops:
            state["pack_kit"] = np.full(first.shape, -1, np.int32)
            state["pack_mags"] = np.zeros_like(state["mags"])
        if self.kit_table is None:
            # The guns that the agent gets at a respawn and at a resupply.
            state["issued"] = rows.copy()
        return {_GUN + k: v for k, v in state.items()}

    def _switch_guns(self, g: dict[str, Any], core: State) -> dict[str, Any]:
        """The gun state `g` after this tick's new kits and weapon switches: a fresh agent (respawned or resupplied)
        first gets the guns of its kit, all full, with the first one in hand. A gun it picked up is lost."""
        assert self._guns is not None
        if "list_kit" not in g:
            return g
        alive = core["alive"]
        fresh = alive & (core.get("respawned", False) | core.get("resupplied", False))
        if self.kit_table is None:
            # The gun it asked for replaces its first one.
            asked = fresh & (g["pending"] >= 0)
            g = {**g, "issued": g["issued"].at[:, 0].set(jnp.where(asked, g["pending"], g["issued"][:, 0]))}
        rows = g["issued"] if self.kit_table is None else core["kit_guns"]
        g = deal_guns(self._guns, g, fresh, rows)
        if "pack_kit" in g:
            # A new kit replaces the magazines that the bot carried for a gun it gave away.
            g = {**g, "pack_kit": jnp.where(fresh, -1, g["pack_kit"])}
        to = jnp.where(jnp.asarray(core.get("switch_weapon", False)), next_gun(g), -1)
        if "switch_to" in core:
            to = jnp.where(core["switch_to"] >= 0, core["switch_to"], to)
        may = alive & ~core["round_over"] & ~fresh
        in_zone = core.get("in_spawn_zone", jnp.asarray(False))
        return switch_guns(self._guns, g, jnp.where(may, to, -1), in_zone=in_zone)

    def _kit_used(self, core: State, after: State) -> Any:
        """Which agents a resupply would give rounds or another gun (`mapgen.sim.jaxresupply`)."""
        assert self._guns is not None
        g = {k[len(_GUN) :]: v for k, v in after.items() if k.startswith(_GUN)}
        rows = core["kit_guns"] if self.kit_table is not None else g.get("issued", g["kit"][:, None])
        return kit_used(self._guns, g, rows)

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        core, after = self._fight(batch, core, own, sight=sight, key=key, tick=tick)
        if self.drops:
            core, after = self._drops(batch, core, own, after)
        if self._guns is not None:
            core = {**core, "kit_used": self._kit_used(core, after)}
        if self.health_noise is not None:
            core, reading = self._health_reading(core, own, jax.random.fold_in(key, 3))
            after = {**after, **reading}
        return core, after

    def _drops(self, batch: JaxBatch, core: State, own: State, after: State) -> tuple[State, State]:
        """This tick's drops and pickups (`mapgen.sim.jaxdrops.play_tick`) after the kills, with the gun state the
        fight left and the observed ammunition and magazines made again from it."""
        assert self._guns is not None
        g = {k[len(_GUN) :]: v for k, v in after.items() if k.startswith(_GUN)}
        count = core["alive"].shape[0]
        nades = core.get("explosive_count")
        held = jnp.zeros((count, 1), jnp.int32) if nades is None else nades
        view = core.get("view")
        eyes = jnp.concatenate([core["positions"][:, :2], core["eye_z"][:, None] + EYE_HEIGHT], axis=-1)
        items, g, kept, gained, taken = play_tick(
            {k: v for k, v in own.items() if k.startswith(ITEM)},
            g,
            held,
            positions=core["positions"],
            eyes=eyes,
            view=jnp.full((count, 2), jnp.nan, jnp.float32) if view is None else view,
            alive=core["alive"],
            live=~core["round_over"],
            area=core["area_index"],
            want=core["use_press"],
            draw=self._guns.draw,
            sees_area=batch._vis,
            rules=self._carry_rules(core),
            hull=batch._hull_grid,
            near=self._could_see,
        )
        tables = agent_tables(self._guns, g["kit"], g.get("deploy"), g.get("no_rack"))
        core = {
            **core,
            "picked_kind": taken,
            "ammo_estimate": g["estimate"],
            "mode_seen": mode_seen(g["fire_mode"], g["changing"]),
            "magazines": magazines_carried(tables, g),
            "magazine_size": tables.magazine.astype(jnp.int32),
            "racking": racking_now(g),
            "round_by_round": jnp.asarray(tables.by_round, jnp.bool_),
            "draw_seconds": tables.draw,
            "gun_row": g["kit"],
            **self._arms(g, tables),
        }
        if nades is not None and "grenade_gain" in core:
            # The change of this tick: a dead agent's grenades lie on the ground, so they leave its count.
            core = {**core, "explosive_count": kept + gained, "grenade_gain": kept + gained - nades}
        return core, {**after, **items, **{_GUN + k: v for k, v in g.items()}}

    def _slots_array(self) -> Any:
        def made() -> Any:
            return jnp.asarray(self._gun_slots(), jnp.int32)

        return made() if self.kit_table is None else once(self.kit_table.names, "slots", made)

    def _gun_slots(self) -> list[int]:
        """The slot of each catalogue row."""
        if self.kit_table is not None:
            return self.kit_table.slots.tolist()
        doc = weapon_slots.load()
        first, second = (list(n) if n is not None else [None] * len(self.weapons) for n in self._slot_names)
        seconds = [n for n, g in zip(second, self.secondaries or (), strict=False) if g is not None]
        rows = [(n, PRIMARY) for n in (*first, *(None for _ in self.kits))] + [(n, SECONDARY) for n in seconds]
        return [
            GUN_SLOTS.index(weapon_slots.slot_of(doc, n)) if n is not None and n in doc["weapons"] else slot
            for n, slot in rows
        ]

    def _carry_rules(self, core: State) -> CarryRules:
        """What each agent can hold now, and who drops nothing if it is dead."""
        assert self._guns is not None
        count = len(self.weapons)
        if self.kit_table is None:
            capacity = jnp.full((count, len(GUN_SLOTS)), weapon_slots.BASE_CAPACITY, jnp.int32)
            explosives = jnp.full(count, NO_LIMIT, jnp.int32)
        else:
            capacity, explosives = core["kit_capacity"][:, : len(GUN_SLOTS)], core["kit_capacity"][:, -1]
        return CarryRules(
            slot=self._carry,
            fits=self._guns.fits,
            chamber=self._guns.chamber,
            start_mode=self._guns.start_mode,
            capacity=capacity,
            explosives=explosives,
            keeps=self._keeps & in_own_spawn_zone(self._keep_zone, self._side, core),
            most=self._most,
        )

    def _health_reading(self, core: State, own: State, key: Any) -> tuple[State, State]:
        """What each player knows of its health: in ``health_age`` the seconds since its last hit, which the
        observation shows only while the hit flash lasts. The flash does not depend on the size of the hit."""
        del key
        true, alive = core["health"], core["alive"]
        hit = (true < own["health_prev"]) & alive
        fresh = (true > own["health_prev"]) | ~alive
        age = jnp.where(hit, TICK, jnp.minimum(own["health_age"] + TICK, NO_HIT_AGO))
        age = jnp.where(fresh & ~hit, NO_HIT_AGO, age)
        reading = {"health_prev": true, "health_age": age}
        return core, reading

    def _fight(  # noqa: PLR0912, PLR0915
        self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any
    ) -> tuple[State, State]:
        own = self._worn(core, own)
        # A new life has no sighting from the old one, on either side of it.
        reborn = jnp.asarray(core.get("respawned", jnp.zeros(core["alive"].shape, bool)))
        seen_for = jnp.where(reborn[:, None] | reborn[None, :], 0.0, own["visible_for"])
        visible_for = jnp.where(sight, seen_for + TICK, 0.0)
        # The rounds leave from the places after this tick's moves, so a hit needs an open line there.
        lines = batch.shot_lines(core)
        ready = sight & lines & (visible_for >= self._ready_at[:, None])
        squared = agent_squared_distances(core["positions"])
        has, nearest, walls = self._triggers(batch, core, own, ready, lines=lines, squared=squared)
        # The square root of the one distance each shooter's rate needs, not of the whole matrix.
        d = jnp.sqrt(jnp.take_along_axis(squared, nearest[:, None], axis=1)[:, 0])
        target = jnp.where(self._crouch_only[core["area_index"]], self._crouch_target, self._target)
        rate = self._rate * self._shooter * target[nearest] / (1 + (d / self._half) ** 2)
        if "armour_groups" in own:
            # The factor of the group the shooter aims at.
            aimed = self._aim_group(core, own)
            aimed = jnp.where(aimed == bullet_hits.CENTRE_LINE, bullet_damage.HIT_GROUPS.index("stomach"), aimed)
            rate = rate * own["armour_groups"][nearest, aimed]
        # A blinded shooter aims worse by its flash strength.
        blind = (
            blind_strength(jnp, _flash_peak(core), core["blind_from"], core["blind_ticks"], tick)
            if "blind_peak" in core
            else None
        )
        if blind is not None:
            rate = rate * (1.0 - blind)
        after: State = {"visible_for": visible_for}
        if "armour_groups" in own:
            after["armour_groups"] = own["armour_groups"]
        count = len(self.weapons)
        if self._guns is None:
            exposure = jnp.full(len(self.weapons), TICK, jnp.float32)
            rate = jnp.where(d <= self._max_range, rate, 0.0)
        else:
            held = {k[len(_GUN) :]: v for k, v in own.items() if k.startswith(_GUN)}
            guns = gun_tick(
                self._guns,
                self._switch_guns(held, core),
                alive=core["alive"],
                respawned=core.get("respawned", False),
                resupplied=core.get("resupplied", False),
                aiming=has & ~core["round_over"],
                live=~core["round_over"],
                tick=tick,
                target=nearest,
                # The error stream is its own, so the kill rolls do not change with the noise.
                key=jax.random.fold_in(key, 2),
                noise=self.ammo_noise,
                noise_scale=habits.of(core, "ammo_error"),
                # A switch ends the old gun's reload in this tick: the press was not for the new gun.
                # Nor was it for the new gun of a bot that respawns in this tick: it asked for its old gun.
                reload_request=jnp.asarray(core.get("reload_request", False)) & (held["kind"] == NO_RELOAD) & ~reborn,
                burst=core.get("fire_burst", False),
                semi=core.get("fire_semi", False),
                cancel_reload=core.get("reload_cancel", False),
                hands_free_at=core.get("hands_free_at"),
                on_ladder=core.get("on_ladder"),
                bipod_down=core.get("bipod_down"),
                bipod_changed=core.get("bipod_changed", False),
                aim_held=core.get("aim_held", False),
                bipod_left=core.get("bipod_left", 0.0),
            )
            tables = agent_tables(self._guns, guns["kit"], guns.get("deploy"), guns.get("no_rack"))
            core = {
                **core,
                "ammo_estimate": guns["estimate"],
                "mode_seen": mode_seen(guns["fire_mode"], guns["changing"]),
                "magazines": magazines_carried(tables, guns),
                "magazine_size": tables.magazine.astype(jnp.int32),
                "racking": racking_now(guns),
                "reloading": guns["kind"] != NO_RELOAD,
                "round_by_round": jnp.asarray(tables.by_round, jnp.bool_),
                "draw_seconds": tables.draw,
                "siderail_kind": weaponlights.siderail_kind(tables),
                "gun_length": tables.length,
                "gun_row": guns["kit"],
                **self._arms(guns, tables),
            }
            core |= {"sights_seconds": self._sights_seconds[guns["kit"]]} if "sights_seconds" in core else {}
            if f"{_NOISE}phase" in own:
                core["gun_noise"], clock = gun_noise(
                    tables,
                    held,
                    guns,
                    {k[len(_NOISE) :]: v for k, v in own.items() if k.startswith(_NOISE)},
                    alive=core["alive"],
                    fresh=reborn | jnp.asarray(core.get("resupplied", False)),
                    aiming=has & ~core["round_over"],
                    bipod_down=core.get("bipod_down"),
                )
                after.update({_NOISE + k: v for k, v in clock.items()})
            on = core["siderail_order"] & (core["siderail_kind"] != weaponlights.NONE)
            core["siderail_on"] = on & core["alive"] & ~core["round_over"]
            after.update({_GUN + k: v for k, v in guns.items()})
            has = has | self._swinging(core, tables, ready)
            has = has & (guns["shots"] > 0)
            exposure = guns["shots"].astype(jnp.float32) * tables.cycle
            rate = jnp.where(d <= tables.cutoff, rate, 0.0)
        in_line = jnp.take_along_axis(ready, nearest[:, None], axis=1)[:, 0]
        hurtable = unshielded(core)
        chance = jnp.where(has & in_line & hurtable[nearest], 1 - jnp.exp(-rate * exposure), 0.0)
        shot = has & (jax.random.uniform(key, (len(self.weapons),)) < chance) & ~core["round_over"]
        hits = jnp.zeros(len(self.weapons), bool).at[nearest].max(shot)
        reached = shot[:, None] & (jnp.arange(count)[None, :] == nearest[:, None])
        # A swing of a knife is no shot: nobody hears it or sees a flash, and it has no recoil.
        shoots = has if self._guns is None or tables.melee is None else has & (tables.melee[:, 0] <= 0)
        core = {**core, "fired_at": jnp.where(shoots & ~core["round_over"], nearest, -1).astype(jnp.int32)}
        if self._guns is not None:
            offset = jnp.maximum(guns["shot_at"] - (jnp.asarray(tick) - 1).astype(jnp.float32) * TICK, 0.0)
            core = {
                **core,
                "shots_fired": jnp.where(shoots & ~core["round_over"], guns["shots"], 0).astype(jnp.int32),
                "shot_offset": jnp.where(shoots, offset, 0.0),
                "shot_silenced": jnp.asarray(tables.silenced, jnp.bool_),
                "shot_db": tables.shot_db,
                "shot_tracer": draws_line(tables.tracer, guns["clip"], guns["shots"]),
            }
            core = batch._shots_break(core, jnp.where(core["shots_fired"] > 0, core["fired_at"], -1), tables.cutoff)
        landed = shot.astype(jnp.int32)
        if self._bullets is not None:
            facing = self._facing(core, own, sight)
            after["facing"], after["facing_from"] = facing, core["positions"]
            core, hits, reached, struck_by = self._bullet_hits(
                core,
                own,
                key=key,
                guns=guns,
                tables=tables,
                has=has,
                target=nearest,
                distance=d,
                blind=blind,
                walls=walls,
                lines=lines,
                facing=facing,
                values=batch.play_values,
            )
            after["aim_group"] = own["aim_group"]
            gained, landed = struck_by.gained, struck_by.landed
            # A shooter that died first keeps the rounds it did not fire: its gun lies on the ground with them.
            unfired = jnp.where(shoots & ~core["round_over"], guns["shots"], 0) - struck_by.fired
            for part in ("clip", "estimate"):
                after[_GUN + part] = guns[part] + unfired.astype(guns[part].dtype)
            if gained is not None:
                # A dead agent starts again at 0 when it respawns.
                alive = core["alive"]
                kept = alive & ~reborn
                # A blast that struck an agent since this hook last looked suppresses it, whichever hook ran first.
                struck = core["blast_strike_tick"] if "blast_strike_tick" in core else own["blast_seen"]
                level, after["suppression_hold"] = jaxsuppression.step(
                    jnp.where(kept, core["suppression"], 0.0),
                    jnp.where(kept, own["suppression_hold"], 0.0),
                    jnp.where(alive, gained, 0.0),
                    TICK,
                    blast=jnp.where(alive & (struck > own["blast_seen"]), core["blast_rise"], 0.0)
                    if "blast_rise" in core
                    else None,
                )
                after["blast_seen"] = jnp.maximum(own["blast_seen"], struck)
                core = {**core, "suppression": level}
        if self.count_rounds:
            fired_now = core["shots_fired"] if self._guns is not None else landed
            after.update(self._round_totals(own, fired_now, landed))
        if self._sprays:
            # The kill-rate model has no bullets, so it needs a rule for the enemies next to the target. With bullets,
            # each pellet lands where it goes.
            strays = self._stray(
                core,
                sight & lines,
                key,
                tables=tables,
                squared=squared,
                target=target,
                nearest=nearest,
                d=d,
                exposure=exposure,
            )
            reached = reached | ((has & ~core["round_over"])[:, None] & strays & hurtable[None, :])
            hits = reached.any(axis=0)
        alive = core["alive"] & ~hits
        if self._bullets is None:
            killed = self._killers(reached, core["alive"] & ~alive, jax.random.fold_in(key, CREDIT_STREAM))
        else:
            # The shooter of the round that took the last health.
            killed = (jnp.arange(count)[:, None] == struck_by.killer[None, :]) & (core["alive"] & ~alive)[None, :]
        counts, friendly_kills = self._kill_counts(own, killed, core["alive"], alive)
        if "supply_score" in core:
            died = core["alive"] & ~alive
            bill = {
                **supply.owed(core),
                "dealt": jnp.where(killed, FULL_HEALTH, 0.0) if self._bullets is None else struck_by.dealt,
                "killer": jnp.where(died & killed.any(axis=0), jnp.argmax(killed, axis=0), -1).astype(jnp.int32),
            }
            core = supply.hit(core, self._team, bill, tick)
        after.update(counts)
        if "killed_by" in core:
            core = {**core, "killed_by": counts["killer"]}
        if self._bullets is not None:
            core = {**self._publish_hits(core), "health": jnp.where(alive, core["health"], 0.0)}
            if "blast_hit_tick" in core:
                core = self._mark_gunfire_hits(core, reached, tick)
        fought = {
            **core,
            "alive": alive,
            "friendly_kills": core["friendly_kills"] + friendly_kills,
            "reached": reached,
            "shot_end": self._shot_end(batch, core, nearest, reached),
        }
        return self._punch(fought, own, after, key), after

    @staticmethod
    def _killers(reached: Any, died: Any, key: Any) -> Any:
        """S x J: the shooter that killed each player in `died` (J), one of those whose rounds reached it
        (`reached`, S x J). Rounds that hit in one tick have no order here, so each of those shooters is as
        likely."""
        draws = jnp.where(reached, jax.random.uniform(key, reached.shape, minval=1e-6), 0.0)
        first = jnp.argmax(draws, axis=0)
        return reached & died[None, :] & (jnp.arange(reached.shape[0])[:, None] == first[None, :])

    def _shot_end(self, batch: JaxBatch, core: State, target: Any, reached: Any) -> Any:
        """A x 3: where each agent's rounds end (``shot_end``): at the nearest player they reached (`reached`, S x J),
        else at the first wall on their line."""
        line = self._shot_line(core, target)
        away = jnp.where(reached, agent_squared_distances(core["positions"]), jnp.inf)
        hit = core["positions"][jnp.argmin(away, axis=1)]
        return jnp.where(reached.any(axis=1)[:, None], hit, batch.shot_end(core, target, line))

    @staticmethod
    def _punch_tables(aim_punch: Sequence[bool] | None, guns: Sequence[str]) -> tuple[Any, Any]:
        """Which agents stand for the game's own bots, and the recoil of each gun of the catalogue. Only the bullets of
        those bots follow the aim punch of their earlier rounds. None and None without such a bot."""
        if aim_punch is None or not any(aim_punch):
            return None, None
        if not guns:
            raise ValueError("the aim punch needs guns and `bullet_weapons`")
        recoils = once(guns, "bot recoils", lambda: JaxEngagement._gun_recoils(guns))
        return jnp.asarray(np.asarray(aim_punch, bool)), recoils

    @staticmethod
    def _gun_recoils(guns: Sequence[str]) -> Any:
        """The recoil of each gun in the hands of one of the game's own bots."""
        # An empty hand, a launcher and a knife fire no bullets, so the recoil in their rows never plays.
        rows = weapon_stats.load()["weapons"]
        known = [w for w, row in rows.items() if row["class"] != weapon_stats.MELEE_CLASS]
        names = [w if w in known else min(known) for w in guns]
        row = {w: i for i, w in enumerate(dict.fromkeys(names))}
        at = np.asarray([row[w] for w in names], np.int64)
        return jax.tree.map(
            lambda *each: jnp.asarray(np.stack([np.asarray(r) for r in each])[at]),
            *(weapon_stats.bot_recoil(w) for w in row),
        )

    def _punch_state(self, rounds: int, count: int) -> State:
        """The aim punch of agents that have not fired."""
        if self._punched is None:
            return {}
        start = level0recoil.initial(count)._asdict()
        return {f"punch.{name}": np.tile(np.asarray(v), (rounds,) + (1,) * v.ndim) for name, v in start.items()}

    def _punch(self, core: State, own: State, after: State, key: Any) -> State:
        """The core with the aim punch that the rounds of this tick leave to the next ones of the game's own bots. The
        punch's state goes into `after`; a dead bot starts again without one."""
        if self._punched is None:
            return core
        old, tables, keys, crouched, prone, up = self._punch_inputs(core, own, key)
        new, turned = jax.vmap(
            lambda table, state, shots, k, down, flat, aimed: level0recoil.after_shots(
                table, state, shots, k, TICK, crouched=down & ~flat, prone=flat, aimed=aimed
            )
        )(
            tables,
            old,
            core["shots_fired"],
            keys,
            crouched,
            prone,
            up,
        )
        fresh = level0recoil.initial(len(self.weapons))
        for name, value, start in zip(level0recoil.RecoilState._fields, new, fresh, strict=True):
            lives = core["alive"].reshape(-1, *(1,) * (value.ndim - 1))
            after[f"punch.{name}"] = jnp.where(lives, value, start)
        core = {**core, "aim_punch": jnp.where(self._punched, after["punch.pitch"], 0.0)}
        if "kick_ahead" not in core:
            return core
        # A bot turns its view back between two rounds. While it holds its trigger the kick of the last tick is left.
        part = core["bot_view_kick"]
        share = jnp.stack([jnp.ones_like(part), part], axis=1)
        fires = self._punched & core["alive"] & (core["shots_fired"] > 0)
        left = level0recoil.last_turn(self._recoils.cycle[core["gun_row"]])[:, None] * after["punch.kick"] * share
        climb = jnp.where(self._punched & core["alive"], turned[:, 1] * part, 0.0)
        return {
            **core,
            "kick_ahead": jnp.where(self._punched[:, None], jnp.where(fires[:, None], left, 0.0), core["kick_ahead"]),
            "view_climb": climb.astype(jnp.float32),
        }

    def _punch_inputs(self, core: State, own: State, key: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        """What the recoil of the game's own bots reads in this tick: the state before its rounds, the gun in each
        hand, the keys of the kicks, and who crouches, lies and has the sights how far up."""
        old = level0recoil.RecoilState(*(own[f"punch.{name}"] for name in level0recoil.RecoilState._fields))
        tables = jax.tree.map(lambda leaf: leaf[core["gun_row"]], self._recoils)
        keys = jax.random.split(jax.random.fold_in(key, 3), len(self.weapons))
        nobody = jnp.zeros(len(self.weapons), jnp.bool_)
        crouched, prone = core.get("crouched", nobody), core.get("prone", nobody)
        # Without the sights in play these bots stand for the game's, which fire with theirs up at every range.
        up = core.get("sights", jnp.ones(len(self.weapons), jnp.float32))
        return old, tables, keys, crouched, prone, up

    def _kicks_between(self, core: State, own: State, key: Any) -> Any:
        """A x K x 2 (degrees), or None: what the rounds before it in this tick add to each round's direction. A level
        0 learner's come from `mapgen.sim.level0hook`; the game's own bots take the aim punch too
        (`mapgen.sim.level0recoil.bot_kick_between`)."""
        between = core.get("kick_between")
        # Without a motor's view no round takes a punch (`_view_error`).
        if self._punched is None or between is None or "view" not in core:
            return between
        old, tables, keys, crouched, prone, up = self._punch_inputs(core, own, key)
        share = core.get("bot_view_kick", jnp.full(len(self.weapons), level0recoil.BOT_VIEW_KICK[1]))
        mine = jax.vmap(
            lambda table, state, k, part, down, flat, aimed: level0recoil.bot_kick_between(
                table, state, k, between.shape[1], part, crouched=down & ~flat, prone=flat, aimed=aimed
            )
        )(tables, old, keys, share, crouched, prone, up)
        return jnp.where(self._punched[:, None, None], mine, between)

    @staticmethod
    def _mark_gunfire_hits(core: State, hit: Any, tick: Any) -> State:
        """Records where a round that hit an agent came from, in the place a blast's source goes
        (``blast_from``, ``blast_hit_tick``), so the damage mark has a side for gunfire too. `hit` (S x J) is
        which shooter's rounds hit which agent; with several shooters the lowest-numbered one counts. Only the
        place is kept, never who it was."""
        struck = hit.any(axis=0) & core["alive"]
        shooter = jnp.argmax(hit, axis=0)
        return {
            **core,
            "blast_from": jnp.where(struck[:, None], core["positions"][shooter], core["blast_from"]),
            "blast_hit_tick": jnp.where(struck, tick, core["blast_hit_tick"]),
        }

    @staticmethod
    def _round_totals(own: State, fired: Any, landed: Any) -> State:
        """The running totals of the rounds each agent fired and of those that hit."""
        return {
            "rounds_fired": own["rounds_fired"] + fired.astype(jnp.int32),
            "rounds_hit": own["rounds_hit"] + landed.astype(jnp.int32),
        }

    @staticmethod
    def _first_aim(bullets: BulletHits, rounds: int, count: int) -> dict[str, Any]:
        """What the bullets keep of each agent, before the first tick: the hit group it aims at
        (`mapgen.sim.bullet_damage.HIT_GROUPS`; a policy may write it), which way it faces with no motor (radians) and
        where it stood last tick (`_facing`)."""
        return {
            "aim_group": bullets.initial_aim(rounds, count),
            "facing": np.zeros((rounds, count), dtype=np.float32),
            "facing_from": np.full((rounds, count, 3), np.nan, dtype=np.float32),
        }

    @staticmethod
    def _facing(core: State, own: State, sight: Any) -> Any:
        """The yaw (A, radians) each agent's body faces. A bot its own motor drives publishes it (``body_yaw``). Any
        other faces the nearest enemy it sees, else the way it last moved."""
        stand_in = stand_in_yaw(jnp, own["facing"], own["facing_from"], core["positions"], sight)
        if "body_yaw" not in core:
            return stand_in
        return jnp.where(jnp.isnan(core["body_yaw"]), stand_in, jnp.radians(core["body_yaw"]))

    def _bullet_hits(
        self,
        core: State,
        own: State,
        *,
        key: Any,
        guns: State,
        tables: GunTables,
        has: Any,
        target: Any,
        distance: Any,
        walls: Any,
        lines: Any = None,
        blind: Any = None,
        facing: Any = None,
        values: settings.PlayValues = settings.GAME_VALUES,
    ) -> tuple[State, Any, Any, Hits]:
        """The switch's hits: each round takes read health from the players on its line that it can reach (`walls`,
        A x A: `JaxBatch.shot_walls`), a teammate too; a player at 0 dies. Gives the core with the new health, who died
        (A), which shooter's rounds hurt which agent (A x A) and the `Hits` of the tick. The rounds of a tick play in
        their order, so a player that an earlier round killed fires no more, and swings no knife. `lines` (A x A, or
        None for no wall) are the free lines that a swing needs. `facing` (A, radians) is the way each agent's body
        faces."""
        assert self._bullets is not None
        fired = has & ~core["round_over"]
        crouched = self._crouch_only[core["area_index"]]
        stance = jnp.where(crouched & (self._stance == 0), 1, self._stance)
        if "crouched" in core:
            # The stance a level 0 carries out (`mapgen.sim.level0hook.Level0Hook`).
            stance = jnp.where(core["crouched"] & (stance == 0), 1, stance)
        if "prone" in core:
            stance = jnp.where(core["prone"], STANCES.index("prone"), stance)
        aim_group = self._aim_group(core, own)
        swings = jnp.zeros(fired.shape, jnp.bool_) if tables.melee is None else tables.melee[:, 0] > 0
        # Nobody else can hurt a player under spawn protection.
        friendly = self._friendly_factors(core) * unshielded(core)[None, :]
        mates = self._team[:, None] == self._team[None, :]
        cuts = None
        if tables.melee is not None:
            cuts = self._swings(core, fired=fired, tables=tables, target=target, lines=lines)
            if "melee_noise" in core:
                core = {**core, "melee_noise": jnp.where((cuts > 0.0).any(axis=1), tables.hit_noise, 0.0)}
            cuts = cuts * friendly
            if "armour_groups" in own:
                cuts = cuts * own["armour_groups"][None, :, bullet_damage.HIT_GROUPS.index("chest")]
        between = self._kicks_between(core, own, key)
        hits = self._bullets.tick(
            key=key,
            shots=jnp.where(fired & ~swings, guns["shots"], 0),
            target=target,
            distance=distance,
            stance=stance,
            aim_group=aim_group,
            spread_tan=tables.spread_tan,
            spread_pitch=tables.spread_pitch,
            pellets=tables.pellets,
            blind=blind,
            view_error=self._view_error(core, target),
            armour=own.get("armour_groups"),
            positions=core["positions"],
            bodies=jnp.isfinite(walls) & ~self._inside_teammate(core),
            walls=walls,
            friendly=friendly,
            mates=mates,
            facing=facing,
            # The rounds are those of the gun in hand: from the kit, after a switch or picked up.
            weapon_rows=guns["kit"],
            kicks=None if between is None else jnp.radians(between),
            health=core["health"],
            first_at=guns["shot_at"],
            cycle=tables.cycle,
            cuts=cuts,
        )
        if "bullet_punch" in core:
            core = {**core, "bullet_punch": hits.punch}
        health = jnp.maximum(core["health"] - hits.lost, 0.0)
        hurt, in_head = health < core["health"], hits.group == bullet_damage.HIT_GROUPS.index("head")
        core = {
            **core,
            "pain_head": hurt & in_head,
            "pain_bullet": hurt & (hits.group >= 0) & ~in_head,
            "pain_blow": hurt & (hits.group < 0),
        }
        if "slowed" in core:
            # A bullet slows the bot it hits, also when its armour stops the damage.
            core = {**core, "slowed": speedfactors.after_hit(core["slowed"], hits.group, values)}
        if self.suppression:
            core = {**core, "wounded": health < core["health"]}
        died = core["alive"] & (health <= 0.0)
        # Nobody sees or hears the shot of a player that died before it.
        silent = (hits.fired == 0) & (guns["shots"] > 0)
        nothing = {"fired_at": -1, "shot_tracer": False}
        shown = {name: jnp.where(silent, none, core[name]) for name, none in nothing.items() if name in core}
        return {**core, **shown, "health": health, "shots_fired": hits.fired}, died, hits.dealt > 0.0, hits

    def _inside_teammate(self, core: State) -> Any:
        """A x A: the teammates whose hull overlaps the shooter's. In the game two players never overlap, so a round
        never starts inside a teammate. Bots of a world without motors all stand on the middle of their area."""
        apart = jnp.abs(core["positions"][:, None, :2] - core["positions"][None, :, :2]).max(axis=-1)
        return (self._team[:, None] == self._team[None, :]) & (apart < 2 * HULL_HALF_WIDTH)

    def _triggers(
        self, batch: JaxBatch, core: State, own: State, ready: Any, *, lines: Any, squared: Any
    ) -> tuple[Any, Any, Any]:
        """Who holds the trigger this tick (A), the agent each one's line of fire goes to or passes nearest (A), and the
        power the walls before each agent take from a round (A x A: `JaxBatch.shot_walls`).

        A scripted or stock agent fires at the nearest enemy that it has seen for its reaction time (`ready`, A x A). An
        agent whose level 0 pulls the trigger (``own_trigger``, `mapgen.sim.level0hook.Level0Hook`) fires whenever it
        does, along its view, with or without an enemy there. A teammate in the way holds the fire
        (`_mate_in_line`)."""
        # A player on a ladder, with the eyes under water or too long in the enemy's spawn area cannot fire, and an
        # agent whose level 0 holds its fire fires no round.
        free = ~core["climbing"] & (core["under_water"] == 0.0) & ~core.get("fire_hold", jnp.asarray(False))
        free = free & ~core.get("weapon_locked", jnp.asarray(False))
        nearest = jnp.argmin(jnp.where(ready, squared, jnp.inf), axis=1)
        has = ready.any(axis=1) & free
        pulls = core.get("own_trigger", jnp.zeros_like(has))
        has = jnp.where(pulls, core["alive"] & free, has)
        if self._bullets is not None and self._has_mates and "motor_driven" in core:
            # Without the bullet damage a shot reaches no one but its target, and its hit rate is a fitted one.
            has = has & ~self._mate_in_line(batch, core, own, nearest, lines)
        if "own_trigger" not in core and not batch.reads_walls:
            # Nobody asks how far a player is off a line of fire, which costs a root for each pair of players.
            return has, nearest, jnp.where(lines, 0.0, jnp.inf)
        off = self._off_line(core, nearest)
        walls = batch.shot_walls(core, lines, jnp.where(has[:, None], off, jnp.inf))
        # Any player when a round of the agent can reach none.
        return has, jnp.where(pulls, jnp.argmin(off + jnp.where(jnp.isfinite(walls), 0.0, 1e6), axis=1), nearest), walls

    def _mate_in_line(self, batch: JaxBatch, core: State, own: State, nearest: Any, lines: Any) -> Any:
        """Who has a teammate in its line of fire (A), as the places are after the moves of the tick.

        One of our bots, scripted or learned, plays the check of the plugin that drives it in the game: a teammate
        whose feet, eyes or the point between come within `HOLD_RADIUS` (`HOLD_RADIUS_SHOTGUN` with pellets) of the
        line from its eye to its target, or of the way its rounds leave, as far as the target. A bot that aims at no
        enemy it has an open line to is not checked. A bot of the game has the library's one thin line to its target,
        which passes enemies and stops at the body of a teammate.

        A teammate behind a wall, and one whose body overlaps the shooter's (no round hits it), are not in the way."""
        same = self._team[:, None] == self._team[None, :]
        eyes = batch._eyes(core)
        toward = eyes[None, :, :] - eyes[:, None, :]
        yaw, pitch = jnp.radians(self._shot_line(core, nearest)).T
        level = jnp.cos(pitch)
        leaves = jnp.stack([level * jnp.cos(yaw), level * jnp.sin(yaw), jnp.sin(pitch)], axis=-1)
        along = jnp.sum(toward * leaves[:, None], axis=-1)
        # A bot that pulls its own trigger names no target here: it is the enemy closest to its line. The squared cosine
        # of the angle keeps the root of the whole matrix away.
        cosine = along * jnp.abs(along) / jnp.maximum(jnp.sum(toward**2, axis=-1), 1.0)
        cosine = jnp.where(~same & lines, cosine, -1.0)
        pulls = core.get("own_trigger", jnp.zeros(nearest.shape, jnp.bool_))
        target = jnp.where(pulls, jnp.argmax(cosine, axis=1), nearest)
        shooter = jnp.arange(nearest.shape[0])
        aims = ~pulls | (cosine[shooter, target] > jnp.cos(jnp.radians(HOLD_CONE)) ** 2)
        length = jnp.maximum(along[shooter, target], 0.0)
        ends = jnp.stack([toward[shooter, target], leaves * length[:, None]])  # 2 x A x 3
        miss = bodies_beside_lines(core["positions"], eyes, eyes, ends)  # 2 x A x A
        radius = jnp.full(nearest.shape, HOLD_RADIUS, jnp.float32)
        if self._guns is not None:
            radius = jnp.where(self._guns.pellets[own[_GUN + "kit"]] > 1, HOLD_RADIUS_SHOTGUN, radius)
        near = miss < radius[:, None] ** 2
        blocks = near.any(axis=0)
        if self._punched is not None:
            blocks = jnp.where(self._punched[:, None], miss[0] < BODY_RADIUS**2, blocks)
        return aims & (blocks & same & lines & ~self._inside_teammate(core)).any(axis=1)

    @staticmethod
    def _swinging(core: State, tables: GunTables, ready: Any) -> Any:
        """Who may hit with a swing under way (A), also when the bot let go of the trigger. `ready` is that of
        `_triggers`."""
        if tables.melee is None:
            return jnp.bool_(False)
        aims = ready.any(axis=1) | core.get("own_trigger", jnp.bool_(False))
        free = ~core["climbing"] & (core["under_water"] == 0.0) & ~core.get("weapon_locked", jnp.asarray(False))
        return aims & free & core["alive"] & (tables.melee[:, 0] > 0)

    def _kill_counts(self, own: State, killed: Any, before: Any, after: Any) -> tuple[State, Any]:
        """The new ``kills``, ``killer`` and (with the count on) ``team_kills``, and how many players a teammate killed:
        `killed` (S x J) is who killed whom, `before` and `after` (A) who lived before and after."""
        enemy = self._team[:, None] != self._team[None, :]
        counts: State = {
            "kills": own["kills"] + (killed & enemy).sum(axis=1).astype(jnp.int32),
            "killer": self._killer_of(killed & enemy, before, after, own["killer"]),
        }
        if self.team_kill_credit:
            counts["team_kills"] = own["team_kills"] + (killed & ~enemy).sum(axis=1).astype(jnp.int32)
        return counts, (killed & ~enemy).sum().astype(jnp.int32)

    def _friendly_factors(self, core: State) -> Any:
        """S x J: the factor on the damage of shooter s's rounds to agent j (`jaxresupply.friendly_factor`)."""
        in_spawn = in_own_spawn_zone(self._spawn_zone, self._spawn_side, core)
        return jax.vmap(lambda shooter: friendly_factor(self._team, in_spawn, self._friendly, shooter))(
            jnp.arange(self._team.shape[0])
        )

    @staticmethod
    def _aim_group(core: State, own: State) -> Any:
        """The hit group each agent aims at (A): a learned agent's own aim output wins over the default chest. Without
        a bullet model (no ``aim_group`` in `own`), the chest."""
        if "aim_group" not in own:
            return jnp.full(core["health"].shape, bullet_damage.HIT_GROUPS.index("chest"), jnp.int32)
        asked = core.get("aim_request")
        return own["aim_group"] if asked is None else jnp.where(asked >= 0, asked, own["aim_group"])

    @staticmethod
    def _view_error(core: State, target: Any) -> Any:
        """A x 2: how far, in radians, the rounds of each agent its motor turns (``view`` in the core state, NaN for
        the others) is off the line to its target, in yaw and pitch, measured as the motor aims (from the agent's
        position to the target's, or from a leaning agent's shot start, ``shot_from``); None when no motor turns a
        view."""
        if "view" not in core:
            return None
        view = JaxEngagement._leaves(core)
        line = core["positions"][target] - core.get("shot_from", core["positions"])
        yaw = jnp.degrees(jnp.arctan2(line[:, 1], line[:, 0]))
        pitch = jnp.degrees(jnp.arctan2(line[:, 2], jnp.hypot(line[:, 0], line[:, 1])))
        error = view - jnp.stack([yaw, pitch], axis=-1)
        return jnp.radians((error + 180.0) % 360.0 - 180.0)

    def _publish_hits(self, core: State) -> State:
        """With suppression on, the core with ``hit`` (A): the living agents that a round wounded or killed this
        tick, ``wounded`` (from `_bullet_hits`)."""
        if not self.suppression:
            return core
        others = {name: value for name, value in core.items() if name != "wounded"}
        return {**others, "hit": core["alive"] & core["wounded"] & ~core["round_over"]}

    @staticmethod
    def _killer_of(killed: Any, before: Any, after: Any, previous: Any) -> Any:
        """The enemy that made each agent's last death (A), from `killed` (S x J, `_killers` without the teammates). An
        agent that died of anything else has -1; a living agent has -1 too, so a respawned one that dies to a blast,
        fire or a fall does not keep its old killer; a dead agent keeps `previous`."""
        killer = jnp.where(killed.any(axis=0), jnp.argmax(killed, axis=0), -1).astype(jnp.int32)
        return jnp.where(before & ~after, killer, jnp.where(after, -1, previous)).astype(jnp.int32)

    def _worn(self, core: State, own: State) -> State:
        """`own` with the armour of each agent's kit of this life, when the kits are drawn."""
        return own if self.kit_table is None else {**own, "armour_groups": core["kit_armour"]}

    @staticmethod
    def _leaves(core: State) -> Any:
        """A x 2: the yaw and pitch (degrees) by which the rounds of each agent its motor turns leave (NaN for the
        others): its view with its aim error, the rest of the last round's kick, which turns the view before the next
        round leaves, and a stock bot's aim punch by its earlier rounds."""
        view = core["view"] + core.get("shot_error", 0.0) + core.get("kick_ahead", 0.0)
        return view.at[:, 1].add(core.get("aim_punch", 0.0))

    def _shot_line(self, core: State, target: Any) -> Any:
        """A x 2: the yaw and pitch (degrees) each agent's rounds leave by, before the spread: its view and its aim
        error when a motor turns it, else the line to its `target`."""
        line = core["positions"][target] - core.get("shot_from", core["positions"])
        yaw = jnp.degrees(jnp.arctan2(line[:, 1], line[:, 0]))
        pitch = jnp.degrees(jnp.arctan2(line[:, 2], jnp.hypot(line[:, 0], line[:, 1])))
        straight = jnp.stack([yaw, pitch], axis=-1)
        if "view" not in core:
            return straight
        view = self._leaves(core)
        return jnp.where(jnp.isnan(view), straight, view)

    def _off_line(self, core: State, target: Any) -> Any:
        """A x A: how far each agent is off the line of fire of each shooter (its view, else the line to its `target`),
        in degrees past the agent's half width; 180 for one behind the shooter, inf for the shooter itself."""
        way = core["positions"][None, :, :] - core.get("shot_from", core["positions"])[:, None, :]
        yaw, pitch = jnp.radians(self._shot_line(core, target)).T
        level = jnp.cos(pitch)
        line = jnp.stack([level * jnp.cos(yaw), level * jnp.sin(yaw), jnp.sin(pitch)], axis=-1)[:, None]
        along = jnp.sum(way * line, axis=-1)
        # The one root of a whole matrix in the loop: the distance from the line.
        beside = jnp.sqrt(jnp.sum(jnp.cross(way, line) ** 2, axis=-1))
        off = jnp.where(along > 0.0, jnp.degrees(jnp.arctan2(beside - BODY_RADIUS, along)), 180.0)
        return jnp.where(jnp.eye(off.shape[0], dtype=jnp.bool_), jnp.inf, off)

    def _stray(
        self,
        core: State,
        sight: Any,
        key: Any,
        *,
        tables: GunTables,
        squared: Any,
        target: Any,
        nearest: Any,
        d: Any,
        exposure: Any,
    ) -> Any:
        """A x A: whether shooter s's rounds this tick hit enemy j besides its target, in the kill-rate model. They are
        drawn from a key of their own, so the target's draw keeps its bytes."""
        t = tables
        reach = jnp.minimum(d + BODY_RADIUS, t.cutoff)
        closeness = cone_closeness(core["positions"], nearest, reach, t.spread_tan)
        rate = (self._rate * self._shooter)[:, None] * target[None, :] / (1 + squared / self._half[:, None] ** 2)
        chance = stray_chances(t, closeness=closeness, rate=rate, exposure=exposure, enemy=sight)
        count = len(self.weapons)
        draws = jax.random.uniform(jax.random.fold_in(key, 1), (count, count))
        return core["alive"][None, :] & (draws < chance)

    def trace_key(self) -> Hashable:
        return (
            len(self.weapons),
            self._guns is not None,
            self._sprays,
            self.ammo_noise,
            self.aimed_zoom,
            self.suppression,
            self.team_kill_credit,
            *(() if self.health_noise is None else (self.health_noise,)),
            *(("drops",) if self.drops else ()),
            *(("armour_rounds",) if self.armour_rounds is not None else ()),
            *(("aim_punch",) if self._punched is not None else ()),
            *(() if self.secondaries is None else (self._secondary_rows,)),
            *(() if self.kit_table is None else ("kits",)),
            *(() if self._bullets is None else ("bullets", *self._bullets.trace_key())),
            # Only a batch with teammates looks for one in the line of fire.
            getattr(self, "_has_mates", None),
        )

    def inner_owners(self) -> tuple[object, ...]:
        """The bullets, whose tables (damage, range, pierce, suppression) are inputs of the loop."""
        return () if self._bullets is None else self._bullets.inner_owners()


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


def _padded_bound(batch: JaxBatch, arg: Any) -> Any:
    """A policy's bound table padded to the batch's buckets when it knows how (a `padded` method taking the
    batch's `padded`), else as it is."""
    method = getattr(arg, "padded", None)
    return arg if method is None else jax.tree_util.tree_map(jnp.asarray, method(batch.padded))


def _unbind(fn: Callable[..., Any]) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """A policy function and the device arrays bound to it as leading arguments (none for other functions)."""
    if isinstance(fn, functools.partial) and not fn.keywords and all(_is_device_tree(a) for a in fn.args):
        return fn.func, tuple(fn.args)
    return fn, ()


@dataclass(frozen=True)
class JaxTeam:
    """One team's JAX policy (`mapgen.sim.policy`): the function, its state for P players, and its params."""

    fn: Callable[[TeamObservations, Any, Any, Any], tuple[TeamOrders, Any]]
    init: Callable[..., Any]
    params: Any


# The prefix of the fire-perception state in `JaxPolicies`'s own state, and its random stream.
_FIRE = "perceived."
_STOCK = "stock."
_FIRE_STREAM = 1000
# The prefix of the heard steps in `JaxPolicies`'s own state, and their random stream.
_STEPS = "steps."
_STEP_STREAM = 3000
_POSITION_STREAM = 2000
# The prefix of the teammate hits each player has seen, in `JaxPolicies`'s own state.
_MATES = "teammates."
# The prefix of each team's recent fire per area (A), in `JaxPolicies`'s own state.
_AREA_FIRE = "area_fire."
# How often a team's bots were sent to an area without a row in the walk table, in `JaxPolicies`'s own state.
IGNORED_GOALS: Final = "ignored_goals"
# The same for the rounds that passed close to its players and for the enemy steps they heard.
_AREA_PASS = "area_pass."
_AREA_STEP = "area_step."
_AREA_SOUND = "area_sound."  # the class of the last sound of a player heard in an area (`stepperception.SOUND_CLASSES`)
# What an enemy whose steps were heard adds to its area, once per this many seconds, where a shot adds 1: fire matters
# more. Both are choices.
_STEP_AMOUNT = 0.2
_STEP_WINDOW = 1.0


class JaxPolicies:
    """The policies of every team as a JAX hook: the policies' observation and command loop on the device.

    Every decision step each team's policy gets its players' observations, built from the core state, the
    sight matrix and the stage the checkpoint rules publish, and its `PathToArea` moves are applied: a new
    target sends the agent on the quickest walk from its area. Stance, aim and fire are kept in the hook's
    state (with each team's policy state) but not applied: the engagement model decides shooting. The walks
    are looked up in a table built before play with networkx, one shortest-path tree into each of
    `targets`, so a move to an area outside `targets` changes nothing: it is counted (`IGNORED_GOALS`).
    `stock_targets` are further areas that only stock bots go to. Each team walks the graph of its
    movement class, which its policy decides (`mapgen.sim.climbs.movement_of`): when a stock-bot team
    plays a map with edges stock bots do not use, the table holds the stock bots' walks after the
    human-like ones. A team's key is the hook's tick key
    folded with the team. Put the hook before the checkpoint rules; create one for each batch.

    A team function that is a `functools.partial` of device arrays (a policy bound to its map's tables)
    gets those arrays as loop inputs, with its params, so another table or param value reuses the loop.

    With `fire_perception` on, each player also perceives the gunfire the engagement model publishes
    (``fired_at`` in the core state), every tick, in the fields of `mapgen.sim.fireperception`: heard within
    the hearing range of the shot (shorter for a gun with a silencer), and seen when the round's
    end, at its target, is in the player's view and its area sees the target's area. The view is the one the
    bot's motor turns, and for a bot without a motor the flash's stand-in (`mapgen.sim.explosive_use.stand_in_yaw`).

    With `footsteps` on (it needs fire perception), each player also keeps the last step it heard of every other agent
    (`mapgen.sim.stepperception`), every tick.

    With the engagement model's suppression on, each player also sees the suppression level of the teammates
    it sees and, every tick, takes in the hits they take (`teammate_suppression` and `teammate_hit_time`).
    """

    def __init__(
        self,
        sim_map: SimMap,
        teams: Mapping[int, JaxTeam],
        targets: Sequence[int],
        *,
        stock_targets: Sequence[int] = (),
        fire_perception: bool = False,
        recent_fire: bool = False,
        position_noise: PositionNoise | None = None,
        footsteps: bool = False,
    ) -> None:
        if (recent_fire or footsteps) and not fire_perception:
            raise ValueError("the recent-fire summary and the footsteps need fire perception")
        self.fire_perception = fire_perception
        self.footsteps = footsteps
        # The position-reading switch: seen enemies and seen fire are observed with an error.
        self.position_noise = position_noise
        # The batch's low light (`Darkness`), which adds to the error; set when the batch is known.
        self._low_light: Darkness | None = None
        # Whether any gun has a flashlight or a laser, and whether any has rounds that draw a line; set when the batch
        # is known.
        self._lights = self._tracers = False
        self.recent_fire = recent_fire
        self.sim_map = sim_map
        self.teams = dict(sorted(teams.items()))
        # The areas that human-like bots go to, and those of all bots.
        self._human_targets = tuple(sorted({int(t) for t in targets}))
        self.targets = tuple(sorted({*self._human_targets, *(int(t) for t in stock_targets)}))
        self.movements: dict[int, Movement] = {team: movement_of(spec.fn) for team, spec in self.teams.items()}
        self._fns = {team: _unbind(spec.fn) for team, spec in self.teams.items()}
        self._team_inputs = {
            team: jax.tree_util.tree_map(jnp.asarray, (self._fns[team][1], spec.params))
            for team, spec in self.teams.items()
        }

    def trace_key(self) -> Hashable:
        return (
            self._every,
            self._by_class,
            self._stock_teams,
            self._loadout is not None,
            tuple((team, tuple(int(p) for p in players)) for team, players in self._players.items()),
            tuple((team, fn) for team, (fn, _) in self._fns.items()),
            self.fire_perception,
            self._tracers,
            self.footsteps,
            self._mates_under_fire,
            self._reloads_on_order,
            self.recent_fire,
            *(() if self.position_noise is None else (self.position_noise, self._low_light)),
        )

    def _movement_classes(self) -> list[Movement]:
        return ["human", "stock_bot"] if self._by_class else ["human"]

    def _padded_walks(self, batch: JaxBatch) -> tuple[Any, ...]:
        """The walk tables: the first edge from each area towards each target (-1 at the target or with no
        walk) and the edges of the walk (-1 with no walk), then for each stage and movement class one row of
        the walks to the area nearest the objective (`SimMap.objective_walks`), and those walks' edge counts and
        end areas. The first-edge table holds both kinds of rows, the edge-count table only the target rows.

        The target rows come in blocks, one for each set of areas that stages have lost (`broken_areas`) and links
        that they have won (`opened_links`), the map's own walks first; within a block each movement class's rows are
        padded to the bucket of the targets. Every table's areas are padded to their bucket; padded entries hold -1, no
        walk. Also returned: the block's first row for each stage, the rows of a block and the first objective row."""
        g = batch.geometry
        unknown = [t for t in self.targets if t not in g.index]
        if unknown:
            raise SimCoreError(f"policy targets {unknown} are not areas of the map")
        sim = batch.sim_map
        if len(g.ids) > np.iinfo(np.int16).max:
            raise SimCoreError(f"{len(g.ids)} areas: a walk can have more edges than its two bytes hold")
        stages = len(sim.stages)
        classes = self._movement_classes()

        def pad(table: np.ndarray[Any, Any], axes: tuple[int, ...] = (0, 1)) -> np.ndarray[Any, Any]:
            return table if batch.bucket is None else batch.padded(table, -1, axes)

        # A stock bot on a surface outside the nav, or on its way to one, walks as from and to the nav area there.
        everywhere = np.arange(len(g.ids))
        under = {m: botpath.nav_areas_under(sim) if m == "stock_bot" else everywhere for m in classes}

        def block(stage: int | None) -> list[np.ndarray[Any, Any]]:
            parts = []
            for m in classes:
                goals = self._human_targets if self._by_class and m == "human" else self.targets
                if goals:
                    goals = [int(g.ids[under[m][g.index[t]]]) for t in goals]
                    walks = sim.next_hops(goals, m) if stage is None else sim.stage_next_hops(goals, stage, m)
                    parts.append((walks[0][:, under[m]], walks[1][:, under[m]]))
                else:
                    parts.append((np.full((1, len(g.ids)), -1, np.int32),) * 2)
            # Two bytes hold the edges of any walk, which passes each area once.
            return [
                np.concatenate([pad(p[0]) for p in parts]),
                np.concatenate([pad(p[1]) for p in parts]).astype(np.int16),
            ]

        blocks = [block(None)]
        changes: list[tuple[frozenset[int], frozenset[tuple[int, int]]]] = [(frozenset(), frozenset())]
        stage_block = np.zeros(max(1, stages), dtype=np.int32)
        for stage in range(stages):
            change = frozenset(sim.stages[stage].broken_areas), sim.stages[stage].opened_links
            if change not in changes:
                changes.append(change)
                blocks.append(block(stage))
            stage_block[stage] = changes.index(change)
        none = np.full((1, len(g.ids)), -1, dtype=np.int32)
        objective: list[tuple[np.ndarray[Any, Any], ...]] = []
        for stage in range(max(1, stages)):
            for m in classes:
                walks = sim.objective_walks(stage, m) if stage < stages else None
                objective.append((none[0],) * 3 if walks is None else tuple(w[under[m]] for w in walks))
        rows = blocks[0][0].shape[0]
        toward = [pad(np.stack([w[k] for w in objective]).astype(np.int32), (1,)) for k in range(3)]
        first = np.concatenate([*(b[0] for b in blocks), toward[0]])
        hops = np.concatenate([b[1] for b in blocks])
        start = rows * len(blocks)
        stage_rows = (stage_block * rows).astype(np.int32)
        return first, hops, toward[1], toward[2], stage_rows, np.int32(rows), np.int32(start)

    def setup(self, batch: JaxBatch) -> State:  # noqa: PLR0915
        g = batch.geometry
        rounds = batch.alive.shape[0]
        self._players = {team: np.flatnonzero(batch.team == team).astype(np.int32) for team in self.teams}
        self._loadout = self._observed_loadout(batch)
        # The walks are split by movement class only when a stock-bot team plays edges stock bots do not use.
        stock_teams = [team for team, movement in self.movements.items() if movement == "stock_bot"]
        self._stock_teams = tuple(stock_teams)
        if stock_teams:
            # The distance to its goal beyond which each agent sprints (`TeamOrders.hurry_over`).
            batch.state["hurry_over"] = np.full(batch.alive.shape, np.inf, np.float32)
            # The game killed this bot for its idle time and brings it back: 1 until it is dead, 2 then, and the rules
            # respawn it in the next tick, after all hooks saw its death.
            batch.state["instant_spawn"] = np.zeros(batch.alive.shape, np.int8)
            # The way each stock bot goes: the edges at its start, last one first, its areas, and when it asks for
            # another one (`mapgen.sim.botpath`).
            shape = batch.alive.shape
            batch.state["path_edges"] = np.full((*shape, botpath.ROUNDS), -1, np.int32)
            batch.state["path_areas"] = np.full((*shape, botpath.ROUNDS + botpath.AFTER), -1, np.int32)
            batch.state["path_due"] = np.zeros(shape, np.float32)
            # A flash stops a stock bot, but does not dim its sight or its aim.
            batch.state["sees_in_flash"] = np.broadcast_to(np.isin(batch.team, stock_teams), batch.alive.shape).copy()
        closed = room(batch.hull_field, "closed", sum(not e.stock_bots for e in batch.sim_map.edges))
        self._by_class = bool(stock_teams and self.targets and closed)
        targets = batch.size(len(self.targets) or 1)
        if self._by_class:
            # Each target's row in the walks of each movement class, -1 for none. The stock bots' rows start after
            # the padded rows of the others.
            rows = np.full((2, len(self.targets)), -1, np.int32)
            human = np.isin(self.targets, self._human_targets)
            rows[0, human] = np.arange(human.sum())
            rows[1] = batch.size(len(self._human_targets) or 1) + np.arange(len(self.targets))
            self._class_rows = jnp.asarray(batch.padded(rows, -1, (1,)))
            self._class_index = jnp.asarray(np.isin(batch.team, stock_teams).astype(np.int32))
        first, hops, objective_hops, ends, stage_rows, block_rows, objective_row = shared_table(
            batch.sim_map,
            ("walks", self.targets, self._human_targets, self._by_class, targets, batch.size(len(g.ids))),
            lambda: self._padded_walks(batch),
        )
        batch.use_walks(first)
        self._hops = hops
        # How long each walk to a target is, which only the stock bots ask for.
        self._walk_units: Any = (
            shared_table(
                batch.sim_map,
                ("walk_units", self.targets, self._human_targets, self._by_class, targets, batch.size(len(g.ids))),
                lambda: walk_units(np.asarray(first)[: hops.shape[0]], counted_in(batch.sim_map)[g.target], g.distance),
            )
            if stock_teams
            else None
        )
        self._paths: Any = (
            shared_table(
                batch.sim_map,
                ("bot_paths", batch.size(len(g.ids)), batch.size(max(1, len(g.seconds)))),
                lambda: botpath.path_tables(batch.sim_map, batch.padded),
            )
            if stock_teams
            else None
        )
        self._objective_hops = objective_hops
        self._objective_ends = ends
        self._stage_rows = stage_rows
        self._block_rows = block_rows
        self._objective_row = objective_row
        # Padded targets have the largest id, which keeps the ids sorted and matches no area.
        ids = np.array(self.targets or (-1,), dtype=np.int32)
        self._target_ids = jnp.asarray(batch.padded(ids, np.iinfo(np.int32).max, (0,)))
        index = np.array([g.index[t] for t in self.targets] or [0], dtype=np.int32)
        under = botpath.nav_areas_under(batch.sim_map) if self._by_class else np.arange(len(g.ids))
        if self._by_class:
            # Where the walk of each movement class to each target ends.
            index = np.stack([index, under[index].astype(np.int32)])
        self._target_index = jnp.asarray(batch.padded(index, 0, (index.ndim - 1,)))
        self._ids = jnp.asarray(batch.padded(g.ids.astype(np.int32), -1, (0,)))
        # The id of the area that the stock bots count each area as.
        self._nav_ids = jnp.asarray(batch.padded(g.ids[under].astype(np.int32), -1, (0,)))
        self._low_light = batch.low_light
        self._light = jnp.asarray(batch.padded(np.array([a.light for a in self.sim_map.areas], np.float32), 0.0, (0,)))
        if batch.bucket is not None:
            self._team_inputs = {
                team: (tuple(_padded_bound(batch, arg) for arg in self._fns[team][1]), params)
                for team, (_, params) in self._team_inputs.items()
            }
        self._has_objective = jnp.asarray([st.objective is not None for st in self.sim_map.stages] or [False])
        self._every = max(1, round(DECISION_STEP / TICK))
        order = np.concatenate([np.zeros(0, np.int32), *self._players.values()])
        slot = np.full(batch.alive.shape[1], len(order), dtype=np.int32)
        slot[order] = np.arange(len(order), dtype=np.int32)
        self._slot = jnp.asarray(slot)
        self._in_team = jnp.asarray(slot < len(order))
        self._tree: dict[int, Any] = {}
        # The respawn counts at the last decision, so the next one tells each player's policy of its new life.
        own: State = {"lives": np.asarray(batch.state["respawns"]).copy()}
        for team, players in self._players.items():
            # The stock bots keep what they know of every agent.
            sizes = (len(players), batch.alive.shape[1]) if team in stock_teams else (len(players),)
            leaves, self._tree[team] = jax.tree_util.tree_flatten(self.teams[team].init(*sizes))
            for k, leaf in enumerate(leaves):
                value = np.asarray(leaf)
                own[f"state.{team}.{k}"] = np.broadcast_to(value, (rounds, *value.shape)).copy()
            p = len(players)
            own[f"move_area.{team}"] = np.full((rounds, p), -1, dtype=np.int32)
            own[f"{IGNORED_GOALS}.{team}"] = np.zeros(rounds, dtype=np.int32)
            own[f"stance.{team}"] = np.zeros((rounds, p), dtype=np.int32)
            own[f"aim_agent.{team}"] = np.full((rounds, p), -1, dtype=np.int32)
            own[f"fire.{team}"] = np.zeros((rounds, p), dtype=bool)
            own[f"reload.{team}"] = np.zeros((rounds, p), dtype=bool)
            own[f"aim_group.{team}"] = np.full((rounds, p), -1, dtype=np.int32)
            if team in stock_teams:
                own[f"aim_error.{team}"] = np.zeros((rounds, p, 2), dtype=np.float32)
                own[f"aim_path.{team}"] = np.zeros((rounds, p, HEAD_TICKS, 2), dtype=np.float32)
                own[f"turn_rate.{team}"] = np.zeros((rounds, p), dtype=np.float32)
                own[f"hip.{team}"] = np.zeros((rounds, p), dtype=bool)
                own[f"look.{team}"] = np.zeros((rounds, p, 4), dtype=np.float32)
                own[f"suppress_at.{team}"] = np.full((rounds, p, 3), np.nan, dtype=np.float32)
                own[f"throw_at.{team}"] = np.full((rounds, p, 4), np.nan, dtype=np.float32)
            own.update({f"{name}.{team}": np.full((rounds, p), -1, dtype=np.int32) for name in _THROW_FIELDS})
            own[f"event_kind.{team}"] = np.full((rounds, p, EVENT_HISTORY), -1, dtype=np.int32)
            own[f"event_time.{team}"] = np.zeros((rounds, p, EVENT_HISTORY), dtype=np.float32)
            own[f"event_position.{team}"] = np.full((rounds, p, EVENT_HISTORY, 3), np.nan, dtype=np.float32)
            own[f"event_source.{team}"] = np.full((rounds, p, EVENT_HISTORY), -1, dtype=np.int32)
        # No gun reloads by itself: scripted teams order their reloads and read the size of a magazine for it.
        self._reloads_on_order = any(isinstance(h, JaxEngagement) and h.guns is not None for h in batch.hooks)
        self._publish_requests(batch, rounds)
        if self._stock_teams:
            batch.state["throw_request_at"] = np.full((*batch.alive.shape, 4), np.nan, dtype=np.float32)
        if self.fire_perception and self.position_noise is not None:
            # Nobody has heard fire yet (`_heard_points`).
            batch.state["view_heard_point"] = np.zeros((*batch.alive.shape, 3), np.float32)
            batch.state["view_heard_tick"] = np.full(batch.alive.shape, -1, np.int32)
        self._setup_lights(batch, rounds)
        return {
            **own,
            **self._fire_state(rounds, batch.alive.shape[1]),
            **self._mates_state(batch, rounds),
            **self._area_fire_state(batch, rounds),
            **self._stock_facts_state(batch, rounds),
        }

    def _gun_facts(self, weapons: Sequence[str | None]) -> None:
        """How far a stock bot hears a shot of each weapon, from where it fires each one from the hip at the place of a
        lost enemy (NaN for a weapon it does not use that way), and the ranges by which and how it attacks with each."""
        self._gun_range, self._gun_suppresses, self._gun_attacks, self._gun_moves = once(
            weapons, "stock facts", lambda: self._weapon_facts(weapons)
        )

    @staticmethod
    def _weapon_facts(weapons: Sequence[str | None]) -> tuple[Any, Any, Any, Any]:
        table = weapon_stats.load()["weapons"]
        classes = [table.get(w or "", {}).get("class") or "" for w in weapons]
        other = fireperception.BOT_SHOT_RADIUS["rifle_automatic_fire"]
        reach = jnp.asarray([fireperception.BOT_SHOT_RADIUS.get(c, other) for c in classes], jnp.float32)
        suppresses = jnp.asarray([fireperception.BOT_SUPPRESSES.get(c, np.nan) for c in classes], jnp.float32)
        ranges = fireperception.BOT_ATTACK_RANGES
        # "none" is the row of an empty hand, which fires nothing.
        unknown = sorted({w for w, c in zip(weapons, classes, strict=True) if w and w != "none" and c not in ranges})
        if unknown:
            raise ValueError(f"the game's bots have no attack ranges for {unknown}: their class is not known")
        # A bot does not attack with a launcher or a knife this way.
        moves = fireperception.BOT_ATTACK_MOVES
        moving = jnp.asarray([moves.get(c, moves["rifle_controlled_fire"]) for c in classes], jnp.float32)
        attacks = jnp.asarray([ranges[c or "rifle_controlled_fire"] for c in classes], jnp.float32)
        return reach, suppresses, attacks, moving

    def refill(self, weapons: Sequence[str]) -> None:
        """The guns of the catalogue changed (`JaxEngagement.refill`)."""
        if self._stock_teams:
            self._gun_facts(weapons)

    def _stock_facts_state(self, batch: JaxBatch, rounds: int) -> State:
        """No shot yet of any agent, and the loudness of each gun of the catalogue to a stock bot; none without stock
        bots."""
        if not self._stock_teams:
            return {}
        agents = batch.alive.shape[1]
        engagement = next((h for h in batch.hooks if isinstance(h, JaxEngagement)), None)
        weapons = engagement.gun_names if engagement is not None else ()
        light = np.array([np.mean(a.corner_light) for a in self.sim_map.areas], np.float32)
        self._nav_light = jnp.asarray(batch.padded(light, 1.0, (0,)))
        corners = np.array([a.corners for a in self.sim_map.areas], np.float32).reshape(-1, 4, 3)[:, :, :2]
        shade = np.array([a.corner_light for a in self.sim_map.areas], np.float32).reshape(-1, 4)
        self._shade = jnp.asarray(batch.padded(shade, 1.0, (0,)))
        self._shade_low = jnp.asarray(batch.padded(corners.min(axis=1), 0.0, (0,)))
        self._shade_high = jnp.asarray(batch.padded(corners.max(axis=1), 1.0, (0,)))
        self._low = jnp.asarray(batch.padded(crouch_only(self.sim_map), False, (0,)))
        self._gun_facts(weapons or [None] * agents)
        # A stock bot asks for the line to an enemy it does not look at.
        batch.state["clear_sight"] = np.zeros((rounds, agents, agents), dtype=bool)
        # `JaxEngagement` writes it, for a bot that names the place of its killer.
        batch.state["killed_by"] = np.full((rounds, agents), -1, dtype=np.int32)
        self._home = spawn_zone_table(batch)
        return {
            f"{_STOCK}shot_time": np.full((rounds, agents), -np.inf, dtype=np.float32),
            f"{_STOCK}shot_target": np.full((rounds, agents), -1, dtype=np.int32),
            f"{_STOCK}view": np.zeros((rounds, agents), dtype=np.float32),
            f"{_STOCK}body": np.zeros((rounds, agents), dtype=np.float32),
            f"{_STOCK}stood": np.full((rounds, agents, 3), np.inf, dtype=np.float32),
            f"{_STOCK}sprints": np.zeros((rounds, agents), dtype=bool),
        }

    def _stock_bodies(self, core: State, own: State, sight: Any) -> State:
        """The way every agent looks and the way its body faces, radians, and who sprints, under their
        `own` names. An agent with no view of its own looks at the nearest enemy it sees, else the way it last moved."""
        at, last = core["positions"], own[f"{_STOCK}stood"]
        first = jnp.isinf(last[:, 0])
        came = jnp.where(first[:, None], at, last)
        view = driven_yaw(jnp, core.get("view"), stand_in_yaw(jnp, own[f"{_STOCK}view"], came, at, sight))
        # On its first tick an agent's body faces the way it looks.
        speed = jnp.where(first, jnp.inf, jnp.linalg.norm((at - came)[:, :2], axis=1) / TICK)
        body = body_behind(jnp, own[f"{_STOCK}body"], view, speed)
        sprints = ~first & (speed > SPRINT_ABOVE)
        return {f"{_STOCK}view": view, f"{_STOCK}body": body, f"{_STOCK}stood": at, f"{_STOCK}sprints": sprints}

    def _stock_shots(self, core: State, own: State, tick: Any) -> State:
        """Every agent's last shot after the engagement's shots of the last tick, under their `own` names."""
        fired = core["fired_at"] >= 0
        now = jnp.asarray(tick, jnp.float32) * jnp.float32(TICK)
        return {
            f"{_STOCK}shot_time": jnp.where(fired, now, own[f"{_STOCK}shot_time"]),
            f"{_STOCK}shot_target": jnp.where(fired, core["fired_at"], own[f"{_STOCK}shot_target"]),
        }

    def _path_left(self, core: State) -> Any:
        """The units of walk from each agent's area to the end of its walk, NaN without a walk to a target."""
        walk = core["walk"]
        known = (walk >= 0) & (walk < self._objective_row)
        units = self._walk_units[jnp.where(known, walk, 0), core["area_index"]]
        return jnp.where(known, units.astype(jnp.float32), jnp.nan)

    @staticmethod
    def _leaps(batch: JaxBatch, core: State) -> Any:
        """Whether each agent's walk leaves the area it is in with a jump."""
        walk = core["walk"]
        edge = batch.walk_edge(core, jnp.arange(walk.shape[0]), core["area_index"])
        return (walk >= 0) & (edge >= 0) & batch._jump[jnp.maximum(edge, 0)]

    def _stock_facts(  # noqa: PLR0917 - the pieces of one tick
        self, batch: JaxBatch, core: State, own: State, mates: Any, team: int, tick: Any
    ) -> StockFacts | None:
        """What the engine tells the bots of `team`; None for a team of ours."""
        if team not in self._stock_teams:
            return None
        players = jnp.asarray(self._players[team])
        never = jnp.full(core["alive"].shape[0], -1, jnp.int32)
        here = self._nav_ids[core["area_index"]]
        return StockFacts(
            agent_alive=core["alive"],
            agent_spawns=core["respawns"],
            agent_sprints=own[f"{_STOCK}sprints"],
            agent_home=in_own_spawn_zone(*self._home, core),
            killed_by=core["killed_by"][players],
            walls=batch._solid_grid,
            agent_eyes=batch._eyes(core),
            agent_area=here,
            health=core["health"][players],
            shot_time=own[f"{_STOCK}shot_time"],
            shot_target=own[f"{_STOCK}shot_target"],
            gun_range=self._gun_range[core["gun_row"]] if "gun_row" in core else self._gun_range,
            gun_silenced=core.get("shot_silenced", jnp.zeros(core["alive"].shape[0], jnp.bool_)),
            agent_ahead=batch.ahead(core)[players],
            agent_open=core["clear_sight"][players],
            sees_teammate=mates[players][:, players],
            agent_light=self._nav_light[core["area_index"]],
            agent_shade=silhouettes.light_at(
                self._shade[core["area_index"]],
                self._shade_low[core["area_index"]],
                self._shade_high[core["area_index"]],
                core["positions"],
            ),
            agent_stance=jnp.where(
                core.get("prone", False),
                STANCES.index("prone"),
                core.get("crouched", False) | self._low[core["area_index"]],
            ).astype(jnp.int32),
            agent_body=own[f"{_STOCK}body"],
            lit_time=core.get("light_noticed_tick", never)[players] * jnp.float32(TICK),
            lit_user=core.get("light_noticed_user", never)[players],
            flashed=core["flashed_until"][players] > tick if "flashed_until" in core else None,
            halt=jnp.where(core.get("motor_driven", False), -1, here)[players],
            kit_class=core.get("kit_class", never)[players],
            path_left=self._path_left(core)[players],
            leaps=self._leaps(batch, core)[players],
            gun_suppresses=self._gun_suppresses[core["gun_row"]] if "gun_row" in core else self._gun_suppresses,
            gun_attacks=self._gun_attacks[core["gun_row"]] if "gun_row" in core else self._gun_attacks,
            gun_moves=self._gun_moves[core["gun_row"]] if "gun_row" in core else self._gun_moves,
            view=core["view"][players] if "view" in core else None,
            view_walled=self._view_walled(batch, core, players),
            aim_punch=core["aim_punch"][players] if "aim_punch" in core else None,
            view_climb=core["view_climb"][players] if "view_climb" in core else None,
            round_key=core["sight_key"],
            **self._dangers(core, players),
        )

    @staticmethod
    def _view_walled(batch: JaxBatch, core: State, players: Any) -> Any:
        """`StockFacts.view_walled` of the `players`; None without a view or without walls."""
        if "view" not in core or batch._sight_grid is None:
            return None
        return walled_ahead(batch._sight_grid, batch._eyes(core)[players], core["view"][players], VIEW_AHEAD)

    @staticmethod
    def _dangers(core: State, players: Any) -> dict[str, Any]:
        """`StockFacts.danger_seen` and `danger_away`: what lies on the ground near each of the `players`."""
        if "danger_at" not in core:
            shape = (players.shape[0], DANGERS * core["alive"].shape[0])
            return {"danger_seen": jnp.zeros(shape, jnp.bool_), "danger_away": jnp.full(shape, jnp.inf, jnp.float32)}
        line = core["danger_at"][None] - core["positions"][players][:, None]
        yaw = jnp.degrees(jnp.arctan2(line[..., 1], line[..., 0]))
        off = jnp.abs((yaw - core["view"][players, :1] + 180.0) % 360.0 - 180.0)
        lies = ~jnp.isnan(core["danger_at"][:, 0])
        away = jnp.linalg.norm(line, axis=-1) / jnp.maximum(core["danger_radius"], 1.0)
        return {
            "danger_seen": lies & core["danger_open"][players] & (off <= core["view_cone"][players, None] / 2.0),
            "danger_away": jnp.where(lies, away, jnp.inf),
        }

    def _area_fire_state(self, batch: JaxBatch, rounds: int) -> State:
        """Each team's empty recent fire per area; none with the summary off."""
        if not self.recent_fire:
            return {}
        # An attribute, so it is an input of the program: maps with as many areas share one program.
        # Beside a larger map the areas that this one lacks are nowhere, so nothing is ever heard in them.
        areas = len(batch.geometry.ids)
        rows = room(batch.hull_field, "areas", areas)
        centers = np.pad(np.asarray(batch.geometry.centers), [(0, rows - areas), (0, 0)], constant_values=np.inf)
        self._area_centers = jnp.asarray(centers, jnp.float32)
        empty = np.asarray(fireperception.empty_area_fire(rows))
        kinds = [_AREA_FIRE, _AREA_PASS] + ([_AREA_STEP] if self.footsteps else [])
        names = [f"{kind}{team}" for kind in kinds for team in self._players]
        heard = {name: np.broadcast_to(empty, (rounds, *empty.shape)).copy() for name in names}
        if self.footsteps:
            blank = np.zeros((rounds, rows), np.int8)
            heard |= {f"{_AREA_SOUND}{team}": blank.copy() for team in self._players}
        return heard | {
            f"{name}.{team}": np.zeros((rounds, *np.shape(value)), np.float32)
            for team in self._players
            for name, value in self._loudest_areas({n: v[0] for n, v in heard.items()}, team).items()
        }

    def _loudest_areas(self, heard: Mapping[str, Any], team: int) -> State:
        """The loudest of the areas in which `team` heard something (one round of `mapgen.sim.soundreport.loudest`). The
        host reads these few numbers every tick, and not every area of the map."""
        from mapgen.sim import soundreport  # noqa: PLC0415 - it imports this module

        last = heard.get(f"{_AREA_SOUND}{team}")
        sounds = soundreport.loudest(
            soundreport.all_kinds(heard, team)[None], self._area_centers, None if last is None else last[None]
        )
        return {name: value[0] for name, value in zip(soundreport.LOUDEST, sounds, strict=True)}

    def _mates_state(self, batch: JaxBatch, rounds: int) -> State:
        """Each team's empty buffers of seen teammate hits; none where teammates under fire are not observed."""
        # Teammates under fire are observed only where the engagement model has suppression.
        self._mates_under_fire = any(isinstance(h, JaxEngagement) and h.suppression for h in batch.hooks)
        own: State = {}
        if self._mates_under_fire:
            for team, players in self._players.items():
                empty = np.asarray(fireperception.empty_teammate_hits(len(players)))
                own[f"{_MATES}hit_time.{team}"] = np.broadcast_to(empty, (rounds, *empty.shape)).copy()
        return own

    @staticmethod
    def _observed_loadout(batch: JaxBatch) -> LoadoutArrays | None:
        """Every agent's kit as it observes it; None when no agent has a known kit."""
        views = [spec.loadout for spec in batch.agents]
        if all(v is None for v in views):
            return None
        return LoadoutArrays(*(jnp.asarray(f) for f in device_loadout(loadout_arrays(views))))

    @staticmethod
    def _publish_requests(batch: JaxBatch, rounds: int) -> None:
        """Add to the core state what the hooks after this one read: the requests made at the last decision
        step, per agent."""
        agents = batch.alive.shape[1]
        batch.state["reload_request"] = np.zeros((rounds, agents), dtype=bool)
        batch.state["throw_request_kind"] = np.full((rounds, agents), -1, dtype=np.int32)
        batch.state["throw_request_area"] = np.full((rounds, agents), -1, dtype=np.int32)
        batch.state["switch_to"] = np.full((rounds, agents), -1, dtype=np.int32)
        if any(isinstance(h, JaxEngagement) and h._bullets is not None for h in batch.hooks):
            # The hit group each learned agent aims at, -1 for a scripted one (the engagement keeps its own).
            batch.state["aim_request"] = np.full((rounds, agents), -1, dtype=np.int32)

    def _events(self, core: State, own: State, tick: Any, team: int) -> State:
        """The team's event histories with this tick's events pushed on the front, as the one-round
        observation lists them: a counterattack, to every player alive while the round is played."""
        players = jnp.asarray(self._players[team])
        history = {
            name: own[f"{name}.{team}"] for name in ("event_kind", "event_time", "event_position", "event_source")
        }
        seen = core["counterattack"] & ~core["round_over"] & core["alive"][players]
        count = len(self._players[team])
        new = {
            "event_kind": jnp.full(count, EVENT_KINDS.index("counterattack"), jnp.int32),
            "event_time": jnp.full(count, jnp.asarray(tick, jnp.float32) * jnp.float32(TICK), jnp.float32),
            "event_position": jnp.full((count, 3), jnp.nan, jnp.float32),
            "event_source": jnp.full(count, -1, jnp.int32),
        }
        pushed = {name: jnp.concatenate([new[name][:, None], history[name][:, :-1]], axis=1) for name in history}
        return {
            name: jnp.where(seen.reshape(-1, *([1] * (history[name].ndim - 1))), pushed[name], history[name])
            for name in history
        }

    def _noisy_enemies(
        self,
        core: State,
        sight: Any,
        players: Any,
        squared: Any,
        key: Any,
        *,
        tick: Any,
        smoke_radius: float | None = None,
        smoke_life: int = DEFAULT_SMOKE_LIFE_TICKS,
    ) -> tuple[Any, Any]:
        """The team's positions of the agents it sees, with the error of `position_noise`, and the squared
        distance from each player to each agent as those positions give it. What hides an agent altogether is
        decided in the batch's sight (`JaxBatch._viewers`), before this. The error of an agent grows with
        its distance from the nearest player of the team that sees it; an agent no player sees, and the
        team's own players, keep their true positions (nothing reads an unseen position)."""
        noise = self.position_noise
        assert noise is not None
        positions = core["positions"]
        seen_by = sight[players]
        away = jnp.where(seen_by, jnp.sqrt(squared[players]), jnp.inf).min(axis=0)
        # The error is that of the player whose place for the agent is the best: with one habit, the nearest one's.
        off = (noise.near + noise.per_range * jnp.sqrt(squared[players])) * _per_viewer(core, "place_error", players)
        sd = jnp.where(jnp.isfinite(away), jnp.where(seen_by, off, jnp.inf).min(axis=0), 0.0)
        if noise.concealment is not None:
            depth = self._concealment_depth(core, players, smoke_radius, tick, smoke_life)
            nearest = jnp.argmin(jnp.where(seen_by, squared[players], jnp.inf), axis=0)
            sd = sd + noise.concealment.per_depth * depth[nearest, jnp.arange(depth.shape[1])]
        dark = self._low_light
        if dark is not None:
            light = self._light[core["area_index"]]
            if self._lights:
                light = light + dark.full_light * core["beam_light"][players]
            if noise.glare is not None and noise.glare.lit:
                # A lit flashlight shows its bearer.
                lit = jnp.zeros(light.shape, jnp.bool_).at[jnp.asarray(noise.glare.lit)].set(True)
                light = glare_module.lit_light(noise.glare, light, lit, dark.full_light, jnp)
            shows = core["light_shows"][players] if self._lights else jnp.zeros(seen_by.shape, jnp.bool_)
            goggles = core["night_vision_order"] & core["night_vision_gear"]
            share = weaponlights.dark_share(light, dark.full_light, shows, goggles[players])
            # The team places a target as well as the player that sees it best in the dark.
            strength = core["low_light_strength"] * dark.per_dark
            share = share * _per_viewer(core, "poor_light", players)
            sd = sd + jnp.where(jnp.isfinite(away), strength * jnp.where(seen_by, share, jnp.inf).min(axis=0), 0.0)
        noisy = positions + sd[:, None] * jax.random.normal(key, positions.shape, jnp.float32)
        mine = jnp.zeros(positions.shape[0], jnp.bool_).at[players].set(True)
        shown = jnp.where(mine[:, None], positions, noisy)
        delta = shown[None, :, :] - positions[players][:, None, :]
        return shown, jnp.where(seen_by, (delta * delta).sum(axis=-1), squared[players])

    def _concealment_depth(
        self, core: State, players: Any, smoke_radius: float | None, tick: Any, smoke_life: int
    ) -> Any:
        """P x A: the depth of cover (`mapgen.sim.concealment`) from each player's eye to each agent's body, the
        smoke clouds still up plus the foliage, less for an agent that is moving."""
        noise = self.position_noise
        assert noise is not None
        assert noise.concealment is not None
        cover = noise.concealment
        eye = jnp.array([0.0, 0.0, EYE_HEIGHT], jnp.float32)
        volumes = cover_volumes(
            jnp,
            cover.foliage,
            smoke_center=core.get("smoke_center"),
            smoke_until=core.get("smoke_until"),
            smoke_radius=smoke_radius,
            smoke_life=smoke_life,
            smoke_density=cover.smoke_density,
            dust=core.get("dust"),
            tick=tick,
        )
        depth = depth_through(jnp, core["positions"][players] + eye, core["positions"] + eye, **volumes)
        still = core["holding"]
        return depth * jnp.where(still, 1.0, cover.moving_scale)[None, :]

    def observations(
        self,
        core: State,
        sight: Any,
        tick: Any,
        team: int,
        squared: Any,
        *,
        events: State | None = None,
        fire: State | None = None,
        mates: State | None = None,
        key: Any = None,
        smoke_radius: float | None = None,
        smoke_life: int = DEFAULT_SMOKE_LIFE_TICKS,
        lives: Any = None,
    ) -> TeamObservations:
        """What one team's players observe in one round; `squared` is `agent_squared_distances` of the
        positions. `lives` (A) is the respawn counts at the last decision. `mates` holds the teammate sight
        (A x A) and the team's seen hits, when observed."""
        players = jnp.asarray(self._players[team])
        positions, squared_seen = core["positions"], squared[players]
        enemies = sight[players]
        if self.position_noise is not None and key is not None:
            positions, squared_seen = self._noisy_enemies(
                core, sight, players, squared, key, tick=tick, smoke_radius=smoke_radius, smoke_life=smoke_life
            )
        stage = core["stage"]
        events = events or {}
        under_fire: dict[str, Any] = {}
        if mates is not None:
            sees = mates["sight"][players][:, players]
            level = core["suppression"][players]
            under_fire = {
                "teammate_suppression": jnp.where(sees, level[None, :], jnp.nan),
                "teammate_hit_time": mates[f"{_MATES}hit_time.{team}"],
            }
        return TeamObservations(
            time=jnp.asarray(tick, jnp.float32) * jnp.float32(TICK),
            players=players,
            active=~core["round_over"],
            alive=core["alive"][players],
            health=health_bit(jnp, core["health"][players], core["alive"][players]),
            positions=positions,
            nav_area=(self._nav_ids if team in self._stock_teams else self._ids)[core["area_index"][players]],
            enemies=enemies,
            squared_distance=squared_seen,
            objective_index=jnp.where(self._has_objective[stage], stage, -1).astype(jnp.int32),
            counterattack=core["counterattack"],
            ammo_estimate=core["ammo_estimate"][players],
            magazines=core["magazines"][players],
            # A bot that respawns in this tick knows its new gun only from the next one on.
            magazine_size=jnp.where(core["respawned"], 0, core["magazine_size"])[players]
            if self._reloads_on_order
            else None,
            reloading=core["reloading"][players] if self._reloads_on_order else None,
            racking=core["racking"][players],
            best_gun=core["best_gun"][players] if "best_gun" in core else None,
            swing_reach=core["swing_reach"][players] if "best_gun" in core else None,
            agent_area=self._ids[core["area_index"]] if "best_gun" in core else None,
            suppression=core["suppression"][players] if "suppression" in core else None,
            event_kind=events.get("event_kind"),
            event_time=events.get("event_time"),
            event_position=events.get("event_position"),
            event_source=events.get("event_source"),
            loadout=None if self._loadout is None else LoadoutArrays(*(f[players] for f in self._loadout)),
            explosives=core["explosive_count"][players] if "explosive_count" in core else None,
            respawned=None if lives is None else (core["respawns"] != lives)[players],
            own_charge=core["charge_lies"][players] if "charge_lies" in core else None,
            own_charge_at=core["charge_point"][players] - jnp.asarray([0.0, 0.0, CHARGE_REST_HEIGHT])
            if "charge_lies" in core
            else None,
            **(fire or {}),
            **under_fire,
        )

    def _walk(self, core: State, move: Any) -> tuple[State, Any]:
        """Send every agent towards its area id in `move`, as `JaxBatch.set_route` does. A bot that a motor moves
        stops where it is told to stay (`_stay`); any other agent walks on with -1. Also returned: whose goal has
        no row in the table, so that it does not go there.

        The walk is a row of the batch's next-hop table, read one edge at a time as the agent moves. The
        search over the targets is unrolled: a loop inside the tick costs the GPU a host round trip a pass."""
        ids = whole(self._target_ids, np.iinfo(np.int32).max)
        searched = jnp.clip(jnp.searchsorted(ids, move, method="scan_unrolled"), 0, len(ids) - 1)
        start = core["area_index"]
        found = ids[searched] == move
        row = self._class_rows[self._class_index, searched] if self._by_class else searched
        found &= row >= 0
        row = jnp.maximum(row, 0)
        # The rows of the round's stage: its walks leave out the areas the stage has lost.
        stage = jnp.clip(core["stage"], 0, self._stage_rows.shape[0] - 1)
        row = row + self._stage_rows[stage]
        length = self._hops[row, start].astype(jnp.int32)
        # No walk to the goal: the walk to the area nearest the objective instead.
        classes = 2 if self._by_class else 1
        objective = stage * classes + (self._class_index if self._by_class else 0)
        lost = length < 0
        row = jnp.where(lost, self._objective_row + objective, row)
        length = jnp.where(lost, self._objective_hops[objective, start], length)
        ends = self._target_index[self._class_index, searched] if self._by_class else self._target_index[searched]
        target = jnp.where(lost, self._objective_ends[objective, start], ends)
        live = core["alive"] & ~core["round_over"]
        change = live & (move >= 0) & found & (length >= 0)
        ignored = live & (move >= 0) & ~found & (move != self._stands_in(start))
        # A walk read from another stage's rows is picked again from the agent's area, so a stage that loses
        # an area turns aside an agent already walking towards the same goal.
        walk = core["walk"]
        on_objective = walk >= self._objective_row
        walk_stage = (walk - self._objective_row) // classes
        moved_on = jnp.where(
            on_objective, walk_stage != stage, walk // self._block_rows != self._stage_rows[stage] // self._block_rows
        )
        change &= (target != core["goal"]) | ((walk >= 0) & moved_on)

        def put(name: str, value: Any) -> Any:
            return jnp.where(change, value, core[name])

        count = move.shape[0]
        walked = {
            **core,
            "walk": put("walk", row.astype(jnp.int32)),
            "walk_from": put("walk_from", start),
            "route_length": put("route_length", length),
            "goal": put("goal", target),
            "step_index": put("step_index", jnp.zeros(count, jnp.int32)),
            "progress": put("progress", jnp.zeros(count, jnp.float32)),
        }
        return (self._stay(core, walked, move) if "motor_driven" in core else walked), ignored

    def _stands_in(self, area: Any) -> Any:
        """The id of the area that each agent counts as standing in, from the one under it (`area`)."""
        ids = self._ids[area]
        return jnp.where(self._class_index == 1, self._nav_ids[area], ids) if self._by_class else ids

    def _choose_paths(self, batch: JaxBatch, before: State, core: State, kinds: Any, tick: Any) -> State:
        """`core` with the paths of the stock bots that ask for one now (`mapgen.sim.botpath`): each bot at the start
        of a walk, then again in its time. The bots of a team that wait longest come first, as many in one decision as
        keep up with a team of guards."""
        now = jnp.asarray(tick, jnp.float32) * jnp.float32(TICK)
        walk, every = core["walk"], self._every * TICK
        for team in self._stock_teams:
            p = jnp.asarray(self._players[team])
            count = p.shape[0]
            going = (kinds[p] > 0) & (walk[p] >= 0) & (walk[p] < self._objective_row)
            going &= core["alive"][p] & core["motor_driven"][p] & ~core["round_over"]
            starts = (core["goal"][p] != before["goal"][p]) | (walk[p] != before["walk"][p])
            due = jnp.where(starts | ~going, now, core["path_due"][p])
            keeps = (going & ~starts)[:, None]
            edges = jnp.where(keeps, core["path_edges"][p], -1)
            areas = jnp.where(keeps, core["path_areas"][p], -1)
            most = min(count, math.ceil(count * every / botpath.GUARD_EVERY) + 1)
            late, chosen = jax.lax.top_k(-jnp.where(going & (due <= now), due, jnp.inf), most)
            size = most_rows(self._paths.edges)
            here = core["area_index"][p]
            mates = jnp.zeros(size, jnp.int32).at[here].add(core["alive"][p].astype(jnp.int32))
            paths = jnp.zeros(size + 1, jnp.int32).at[jnp.where(areas >= 0, areas, size).ravel()].add(1)

            def search(  # noqa: PLR0917 - the values of this team
                k: Any, p: Any = p, here: Any = here, mates: Any = mates, paths: Any = paths, areas: Any = areas
            ) -> Any:
                row = jnp.maximum(walk[p[k]], 0)

                def left(area: Any) -> Any:
                    units = self._walk_units[row, area].astype(jnp.float32)
                    return jnp.where(self._hops[row, area] >= 0, units, jnp.inf)

                def others(area: Any) -> Any:
                    return paths[area] - (area[..., None] == areas[k]).any(axis=-1)

                return botpath.first_edges(
                    self._paths,
                    left,
                    lambda area: batch.next_edge(row, area),
                    here[k],
                    kinds[p[k]],
                    p[k] + 1,
                    now,
                    lambda area: mates[area],
                    others,
                )

            found, through = jax.vmap(search)(chosen)
            works = jnp.isfinite(late)
            again = jnp.where(
                (kinds[p] == botpath.DEFAULT) | (kinds[p] == botpath.HELD), botpath.GUARD_EVERY, botpath.PATH_FOR
            )
            edges = edges.at[chosen].set(jnp.where(works[:, None], found, edges[chosen]))
            areas = areas.at[chosen].set(jnp.where(works[:, None], through, areas[chosen]))
            due = due.at[chosen].set(jnp.where(works, now + again[chosen], due[chosen]))
            core = {
                **core,
                "path_edges": core["path_edges"].at[p].set(edges),
                "path_areas": core["path_areas"].at[p].set(areas),
                "path_due": core["path_due"].at[p].set(due),
            }
        return core

    def _count_ignored(self, own: State, ignored: Any) -> State:
        """Each team's count of ignored goals with the bots of `ignored` added."""
        names = {f"{IGNORED_GOALS}.{team}": jnp.asarray(players) for team, players in self._players.items()}
        return {name: own[name] + ignored[players].sum().astype(jnp.int32) for name, players in names.items()}

    def _stay(self, core: State, walked: State, move: Any) -> State:
        """`walked` with the walk of each bot that is told to stay ended where the bot stands: a move to the area it
        stands in, or no move (-1) while on a walk. A bot whose walk goes to the area it stands in keeps it, so it
        ends at the area's centre. A route the host set goes on with -1."""
        here = core["area_index"]
        stays = (move == self._stands_in(here)) & (core["goal"] != here)
        stops = (move < 0) & (core["walk"] >= 0)
        ends = core["motor_driven"] & core["alive"] & ~core["round_over"] & (stays | stops)
        still = {"walk": -1, "walk_from": here, "route_length": 0, "goal": here, "step_index": 0, "progress": 0.0}
        return {**walked, **{name: jnp.where(ends, value, walked[name]) for name, value in still.items()}}

    def _fire_state(self, rounds: int, agents: int) -> State:
        """The empty fire buffers of each team and the stand-in views of every agent; none with fire perception
        off."""
        if not self.fire_perception:
            return {}
        own: State = {
            f"{_FIRE}view_yaw": np.zeros((rounds, agents), dtype=np.float32),
            f"{_FIRE}view_from": np.full((rounds, agents, 3), np.nan, dtype=np.float32),
        }
        for team, players in self._players.items():
            for name, value in fireperception.empty_buffers(len(players))._asdict().items():
                own[f"{_FIRE}{name}.{team}"] = np.broadcast_to(np.asarray(value), (rounds, *value.shape)).copy()
        if self.footsteps:
            own[f"{_STEPS}left"] = np.zeros((rounds, agents), dtype=np.float32)
            own[f"{_STEPS}airborne"] = np.zeros((rounds, agents), dtype=bool)
            own[f"{_STEPS}walked"] = np.zeros((rounds, agents), dtype=bool)
            for name, value in soundevents.STATES.items():
                own[f"{_STEPS}was.{name}"] = np.full((rounds, agents), value, dtype=np.float32)
            for team, players in self._players.items():
                for name, value in stepperception.empty_buffers(len(players), agents)._asdict().items():
                    own[f"{_STEPS}{name}.{team}"] = np.broadcast_to(np.asarray(value), (rounds, *value.shape)).copy()
        return own

    def _hear_steps(self, core: State, own: State, *, walled: Any, hearing: Any, key: Any, now: Any) -> State:
        """Each team's heard steps after this tick, and the pause of every walker, under their `own` names."""
        positions = core["positions"]
        # The first tick has no place before it.
        velocity = jnp.nan_to_num((positions - own[f"{_FIRE}view_from"]) / TICK)
        still = jnp.zeros(positions.shape[0], jnp.bool_)
        climbing = core["climbing"]
        volume = stepperception.step_volume(
            velocity,
            crouched=core.get("crouched", still),
            prone=core.get("prone", still),
            climbing=climbing,
            aims=core["sights"] > 0.0 if "sights" in core else still,
            airborne=core.get("airborne", still),
        )
        walks = core["alive"] & ~core["round_over"]
        made, left = stepperception.steps_made(own[f"{_STEPS}left"], volume, walks)
        airborne = core.get("airborne", still) & walks
        jump = stepperception.jump_volume(own[f"{_STEPS}airborne"], airborne, velocity[:, 2] > 0.0)
        # A step in the same tick drowns the landing. The sounds of a jump have the level of a ladder step.
        jumps = walks & ~made & (jump > 0.0)
        made, volume, quiet = made | jumps, jnp.where(jumps, jump, volume), climbing | jumps
        # Every sound as a share of a step's gain; of two in a tick the louder one is heard.
        volume = volume * jnp.where(quiet, 10.0 ** ((stepperception.LADDER_DB - stepperception.STEP_DB) / 20.0), 1.0)
        event, sound, was = soundevents.made(
            core,
            {name: own[f"{_STEPS}was.{name}"] for name in soundevents.STATES},
            walks & own[f"{_STEPS}walked"],
            dying=own[f"{_STEPS}walked"] & ~core["round_over"],
        )
        volume = jnp.where(made, volume, 0.0)
        sound = jnp.where(event > volume, sound, stepperception.STEP_CLASS)
        volume = jnp.maximum(volume, event)
        made = made | (event > 0.0)
        out: State = {f"{_STEPS}left": left, f"{_STEPS}airborne": airborne, f"{_STEPS}walked": walks}
        out.update({f"{_STEPS}was.{name}": value for name, value in was.items()})
        for team, players in self._players.items():
            p = jnp.asarray(players)
            heard = stepperception.hear_steps(
                stepperception.StepBuffers(
                    *(own[f"{_STEPS}{name}.{team}"] for name in stepperception.StepBuffers._fields)
                ),
                made=made,
                volume=volume,
                sound=sound,
                climbing=still,
                now=now,
                players=p,
                positions=positions,
                alive=walks[p],
                walled=walled[p],
                place_error=_per_viewer(core, "place_error", p),
                key=jax.random.fold_in(key, _STEP_STREAM + team),
                hearing=None if hearing is None else hearing[p],
            )
            out.update({f"{_STEPS}{name}.{team}": value for name, value in heard._asdict().items()})
        return out

    def _heard_points(self, core: State, own: State) -> tuple[Any, Any]:
        """The newest heard shot of every agent as a point (A x 3, at its noisy bearing and distance) and the
        tick it was heard (A); -1 for an agent that heard nothing or is on no team."""
        agents = core["alive"].shape[0]
        point = jnp.zeros((agents, 3), jnp.float32)
        heard_tick = jnp.full(agents, -1, jnp.int32)
        for team, players in self._players.items():
            p = jnp.asarray(players)
            time = own[f"{_FIRE}heard_time.{team}"][:, 0]
            yaw = jnp.radians(own[f"{_FIRE}heard_yaw.{team}"][:, 0])
            reach = own[f"{_FIRE}heard_distance.{team}"][:, 0, None]
            toward = jnp.stack([jnp.cos(yaw), jnp.sin(yaw), jnp.zeros_like(yaw)], axis=-1)
            point = point.at[p].set(jnp.nan_to_num(core["positions"][p] + reach * toward))
            heard_tick = heard_tick.at[p].set(jnp.where(jnp.isnan(time), -1, jnp.round(time / TICK)).astype(jnp.int32))
        return point, heard_tick

    def _perceive_fire(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> State:
        """Each team's fire buffers after this tick's shots, and the views, under their `own` names."""
        positions = core["positions"]
        if self.position_noise is not None and "view_memory_tick" in core:
            # The view of the explosives hook: toward the nearest seen enemy, else where an enemy was last seen or
            # heard, else the move, at the motor's turn limit.
            heard_point, heard_tick = self._heard_points(core, own)
            point, remembered = remembered_view_point(
                jnp,
                tick,
                VIEW_MEMORY,
                seen_tick=core["view_memory_tick"],
                seen_point=core["view_memory_point"],
                heard_tick=heard_tick,
                heard_point=heard_point,
            )
            yaw = turned_view(
                jnp,
                own[f"{_FIRE}view_yaw"],
                own[f"{_FIRE}view_from"],
                positions,
                sight,
                point=point,
                remembered=remembered,
                max_turn=jnp.radians(turning.turn_limit("stand").yaw) * TICK,
            )
        else:
            yaw = stand_in_yaw(jnp, own[f"{_FIRE}view_yaw"], own[f"{_FIRE}view_from"], positions, sight)
        yaw = driven_yaw(jnp, core.get("view"), yaw)
        fired, line = core["fired_at"] >= 0, core["shot_tracer"]
        aimed = positions[jnp.maximum(core["fired_at"], 0)] - positions
        past = positions + LONGEST_SHOT * aimed / jnp.maximum(jnp.linalg.norm(aimed, axis=-1, keepdims=True), 1.0)
        shots = fireperception.shots_of(fired, positions, core["shot_end"], core["shot_db"], line, past=past)
        ends = core["shot_end"]
        end = fireperception.nearest_area(ends, batch._centers)
        seen_from = batch.point_sight(core, shots.impact, end, tick)
        walled = batch.muffled(core, batch._eyes(core), core["area_index"])
        # Who sees each gun, for the line of a tracer: by the walls that the sight of this tick has read.
        guns_seen = jnp.zeros_like(seen_from)
        if self._tracers:
            guns_seen = batch.through_smoke(core, batch._eyes(core), core["open_line"], tick)
        now = jnp.asarray(tick, jnp.float32) * jnp.float32(TICK)
        hearing = deafness.hearing(jnp, core, tick)
        out: State = {f"{_FIRE}view_yaw": yaw, f"{_FIRE}view_from": positions}
        for team, players in self._players.items():
            p = jnp.asarray(players)
            names = fireperception.FireBuffers._fields
            buffers = fireperception.FireBuffers(*(own[f"{_FIRE}{name}.{team}"] for name in names))
            visible = seen_from[p]
            updated = fireperception.observe_fire(
                buffers,
                shots,
                now=now,
                players=p,
                positions=positions,
                yaw=jnp.degrees(yaw[p]),
                alive=core["alive"][p] & ~core["round_over"],
                impact_visible=visible,
                origin_visible=guns_seen[p],
                walled=walled[p],
                key=jax.random.fold_in(key, _FIRE_STREAM + team),
                noise=self.position_noise,
                hearing=None if hearing is None else hearing[p],
                place_error=jnp.broadcast_to(habits.of(core, "place_error"), core["alive"].shape)[p],
                memory=jnp.broadcast_to(habits.of(core, "fire_memory"), core["alive"].shape)[p],
            )
            out.update({f"{_FIRE}{name}.{team}": value for name, value in updated._asdict().items()})
        if self.footsteps:
            out.update(self._hear_steps(core, own, walled=walled, hearing=hearing, key=key, now=now))
        return out

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:  # noqa: PLR0912, PLR0915
        decide = tick % self._every == 0
        # Fire is perceived every tick, not only at a decision step, so a burst between two decisions counts.
        fire = self._perceive_fire(batch, core, own, sight=sight, key=key, tick=tick) if self.fire_perception else {}
        mates = self._watch_mates(batch, core, own, tick=tick) if self._mates_under_fire else {}
        stock = (
            {**self._stock_shots(core, own, tick), **self._stock_bodies(core, own, sight)} if self._stock_teams else {}
        )
        # The sight is for this tick alone: kept, it would change the shape of the state after the first tick.
        hits = {name: value for name, value in mates.items() if name != "sight"}
        own = {**own, **fire, **hits, **stock}
        if self._lights:
            core = {**core, **self._shine(batch, core, own, sight=sight, tick=tick)}
        goggles = core["night_vision_order"] & core["night_vision_gear"]
        core = {**core, "night_vision_worn": jnp.where(goggles, core["night_vision_worn"] + 1, 0)}
        area_fire = self._summarise_fire(batch, core, own, tick=tick) if self.recent_fire else {}
        new_own = {**own, "lives": core["respawns"]}
        moves: list[Any] = []
        stays: list[Any] = []
        agents = core["alive"].shape[0]
        reloads = jnp.zeros(agents, jnp.bool_)
        throw_kinds = jnp.full(agents, -1, jnp.int32)
        throw_areas = jnp.full(agents, -1, jnp.int32)
        throw_points = jnp.full((agents, 4), jnp.nan, jnp.float32)
        aims = jnp.full(agents, -1, jnp.int32)
        switches = jnp.full(agents, -1, jnp.int32)
        hurries = jnp.full(agents, jnp.inf, jnp.float32)
        route_kinds = jnp.zeros(agents, jnp.int32)
        view_kick = core.get("bot_view_kick")
        view_kicks = jnp.zeros(agents, jnp.float32) if view_kick is None else view_kick
        charge_asks = {name: jnp.zeros(agents, jnp.bool_) for name in _CHARGE_ASKS}
        idles_out = jnp.zeros(agents, jnp.bool_)
        squared = agent_squared_distances(core["positions"])
        seen_mates = (mates["sight"] if mates else batch.teammate_sight(core, tick)) if self._stock_teams else None
        team_keys = jax.random.split(key, len(self.teams))
        for t, team in enumerate(self.teams):
            names = [f"state.{team}.{k}" for k in range(self._tree[team].num_leaves)]
            state = jax.tree_util.tree_unflatten(self._tree[team], [own[n] for n in names])
            events = self._events(core, own, tick, team)
            observed = self.observations(
                core,
                sight,
                tick,
                team,
                squared,
                events=events,
                fire={name: fire[f"{_FIRE}{name}.{team}"] for name in fireperception.FireBuffers._fields}
                if fire
                else None,
                mates=mates or None,
                key=jax.random.fold_in(key, _POSITION_STREAM + team),
                smoke_radius=batch.smoke_radius,
                smoke_life=batch.smoke_life_ticks,
                lives=own["lives"],
            )
            observed = observed._replace(stock=self._stock_facts(batch, core, own, seen_mates, team, tick))
            for name, value in events.items():
                new_own[f"{name}.{team}"] = value
            bound, params = self._team_inputs[team]
            fn = self._fns[team][0]
            orders, state = fn(*bound, observed, state, params, team_keys[t])
            for n, leaf in zip(names, jax.tree_util.tree_leaves(state), strict=True):
                new_own[n] = leaf
            for field in TeamOrders._fields:
                value = getattr(orders, field)
                # A weapon switch or a trigger is a request of one tick: it lives in the core state only.
                if value is not None and field not in _TO_THE_CORE:
                    new_own[f"{field}.{team}"] = value.astype(own[f"{field}.{team}"].dtype)
            players = jnp.asarray(self._players[team])
            if orders.switch_to is not None:
                switches = switches.at[players].set(jnp.where(observed.alive, orders.switch_to, -1).astype(jnp.int32))
            charge_asks = {n: _with_ask(a, players, getattr(orders, n), observed) for n, a in charge_asks.items()}
            idles_out = _with_ask(idles_out, players, orders.suicide, observed)
            hurries = hurries if orders.hurry_over is None else hurries.at[players].set(orders.hurry_over)
            if orders.view_kick is not None:
                view_kicks = view_kicks.at[players].set(orders.view_kick)
            if orders.route_kind is not None:
                route_kinds = route_kinds.at[players].set(orders.route_kind.astype(jnp.int32))
            reload = scripted_reload(observed) if orders.reload is None else orders.reload
            if reload is not None:
                reloads = reloads.at[players].set(reload & observed.alive)
            if orders.throw_kind is not None and orders.throw_area is not None:
                throw_kinds = throw_kinds.at[players].set(orders.throw_kind.astype(jnp.int32))
                throw_areas = throw_areas.at[players].set(orders.throw_area.astype(jnp.int32))
                if orders.throw_at is not None:
                    throw_points = throw_points.at[players].set(orders.throw_at)
            if orders.aim_group is not None:
                aims = aims.at[players].set(orders.aim_group.astype(jnp.int32))
            moves.append(orders.move_area.astype(jnp.int32))
            stays.append((orders.move_area == observed.nav_area) & observed.alive)
        # The teams' orders in agent order, gathered once rather than scattered team by team; an agent of no
        # team keeps walking and keeps its holding flag.
        move = jnp.concatenate([*moves, jnp.full(1, -1, jnp.int32)])[self._slot]
        held = jnp.concatenate([*stays, jnp.zeros(1, jnp.bool_)])[self._slot]
        new_core, ignored = self._walk(core, move)
        if self._stock_teams and "motor_driven" in core:
            new_core = self._choose_paths(batch, core, new_core, route_kinds, tick)
        new_own |= self._count_ignored(own, ignored)
        new_core = {**new_core, "holding": jnp.where(self._in_team, held, core["holding"])}
        new_core = jax.tree_util.tree_map(lambda new, old: jnp.where(decide, new, old), new_core, core)
        # A request is made once, at the decision step, and is gone the next tick.
        new_core = {
            **new_core,
            "reload_request": decide & reloads,
            "throw_request_kind": jnp.where(decide, throw_kinds, -1),
            "throw_request_area": jnp.where(decide, throw_areas, -1),
            **({"throw_request_at": throw_points} if "throw_request_at" in core else {}),
            "switch_to": jnp.where(decide, switches, -1),
            # The hook of the explosives puts it into the state when charges are on.
            **({"detonate_request": decide & charge_asks["detonate"]} if "detonate_request" in core else {}),
            # These two are buttons that a bot holds down until its next decision.
            **{
                f"{name}_request": jnp.where(decide, charge_asks[name], core[f"{name}_request"])
                for name in ("plant", "take_back")
                if f"{name}_request" in core
            },
            **({"bot_view_kick": jnp.where(decide, view_kicks, view_kick)} if view_kick is not None else {}),
            **({"hurry_over": jnp.where(decide, hurries, core["hurry_over"])} if "hurry_over" in core else {}),
        }
        if self._stock_teams:
            kills = decide & idles_out
            new_core["suicide_order"] = core["suicide_order"] | kills
            new_core["instant_spawn"] = jnp.where(kills, 1, core["instant_spawn"]).astype(jnp.int8)
        if "aim_request" in core:
            # An aim stays until the next decision.
            new_core["aim_request"] = jnp.where(decide, aims, core["aim_request"])
        new_own = jax.tree_util.tree_map(lambda new, old: jnp.where(decide, new, old), new_own, own)
        # The way of a head within a step belongs to the step of its decision.
        paths = {name: value for name, value in new_own.items() if name.startswith("aim_path.")}
        new_own |= {name: jnp.where(decide, value, 0.0) for name, value in paths.items()}
        kept = {name: value for name, value in mates.items() if name.startswith(_MATES)}
        if self.fire_perception and self.position_noise is not None:
            # Where each agent last heard fire, for the view of the explosives hook.
            heard_point, heard_tick = self._heard_points(new_core, {**new_own, **fire})
            new_core = {**new_core, "view_heard_point": heard_point, "view_heard_tick": heard_tick}
        return {**new_core, **self._look(fire)}, {**new_own, **fire, **kept, **area_fire, **stock}

    @staticmethod
    def _look(fire: State) -> State:
        """The view yaw that the fire perception gave each agent in this tick, in degrees, for glare."""
        return {"look_yaw": jnp.degrees(fire[f"{_FIRE}view_yaw"]).astype(jnp.float32)} if fire else {}

    def _shine(self, batch: JaxBatch, core: State, own: State, *, sight: Any, tick: Any) -> State:
        """What the weapon lights and lasers that are on do in this tick: the light they throw on each agent for each
        viewer, who sees whose lamp, and which stock bots notice one (`mapgen.sim.weaponlights`)."""
        positions, kind, on = core["positions"], core["siderail_kind"], core["siderail_on"]
        yaw, pitch = jnp.degrees(own[f"{_FIRE}view_yaw"]), jnp.zeros(on.shape, jnp.float32)
        if "view" in core:
            known = jnp.isfinite(core["view"]).all(axis=-1)
            yaw = jnp.where(known, core["view"][:, 0], yaw)
            pitch = jnp.where(known, core["view"][:, 1], pitch)
        eyes = jnp.concatenate([positions[:, :2], core["eye_z"][:, None] + EYE_HEIGHT], axis=-1)
        out: State = {
            "beam_light": weaponlights.beam_light(
                eyes, yaw, pitch, sight=core["open_line"], lit=on & (kind == weaponlights.FLASHLIGHT)
            ),
            "light_shows": core["open_line"] & weaponlights.shows_to(eyes, yaw, pitch, kind, on),
        }
        centers, area = batch._centers, core["area_index"]
        spot = weaponlights.spot_area(positions, yaw, whole(centers, jnp.inf), rows_of(batch._vis, area, False), area)
        due = tick % max(1, round(weaponlights.NOTICE_SECONDS / TICK)) == 0
        user = weaponlights.noticed(
            kind=kind,
            on=on,
            positions=positions,
            enemy=self._enemies,
            user_in_view=sight & fireperception.in_view(yaw, positions, positions),
            spot_in_view=(batch._vis[area[:, None], spot] | (area[:, None] == spot[None, :]))
            & fireperception.in_view(yaw, positions, centers[spot]),
            bots=self._stock_bot & core["alive"],
        )
        seen = due & (user >= 0)
        out["light_noticed_tick"] = jnp.where(seen, jnp.asarray(tick, jnp.int32), core["light_noticed_tick"])
        out["light_noticed_user"] = jnp.where(seen, user, core["light_noticed_user"])
        return out

    def _setup_lights(self, batch: JaxBatch, rounds: int) -> None:
        """Whether any gun of the batch has a flashlight or a laser, and then the fields they publish. With none, no
        light is computed. In the same way, whether any gun has rounds that draw a line."""
        tables = [h._guns for h in batch.hooks if isinstance(h, JaxEngagement) and h._guns is not None]
        # A hook that changes kits during a round can bring in a gun that the batch did not have at first.
        changes = any(getattr(h, "changes", False) for h in batch.hooks)
        self._lights = self.fire_perception and (
            changes or any(bool(np.any(np.asarray(t.flashlight)) or np.any(np.asarray(t.laser))) for t in tables)
        )
        self._tracers = self.fire_perception and (changes or any(np.any(np.asarray(t.tracer)) for t in tables))
        if self._lights or self._tracers:
            # Lights, and the line of a tracer, are seen along open lines, whatever hides the body of their user.
            batch.state["open_line"] = np.zeros((rounds, len(batch.team), len(batch.team)), dtype=bool)
        if not self._lights:
            return
        team = np.asarray(batch.team)
        self._enemies = jnp.asarray(team[:, None] != team[None, :])
        self._stock_bot = jnp.asarray(np.isin(team, [t for t, m in self.movements.items() if m == "stock_bot"]))
        shape = (rounds, len(team))
        batch.state["beam_light"] = np.zeros((*shape, len(team)), dtype=np.float32)
        batch.state["light_shows"] = np.zeros((*shape, len(team)), dtype=bool)
        batch.state["light_noticed_tick"] = np.full(shape, -1, dtype=np.int32)
        batch.state["light_noticed_user"] = np.full(shape, -1, dtype=np.int32)

    def _summarise_fire(self, batch: JaxBatch, core: State, own: State, *, tick: Any) -> State:
        """Each team's recent fire per area after this tick, from the fire its players perceived this tick: the
        nearest heard shot (at its noisy bearing and distance from the player), the nearest seen fire (at its
        position) and each seen teammate hit (at the teammate). Nothing reaches it that no player perceived.
        Apart from it, the rounds that passed close (at the player, because the sound has no distance) and the heard
        steps of enemies (once a second, at their noisy place), with the class of the last sound in each area."""
        from mapgen.sim import soundreport  # noqa: PLC0415 - it imports this module

        centers = self._area_centers
        now = jnp.asarray(tick, jnp.float32) * jnp.float32(TICK)
        out: State = {}
        for team, players in self._players.items():
            p = jnp.asarray(players)
            buffers = {name: own[f"{_FIRE}{name}.{team}"] for name in fireperception.FireBuffers._fields}
            fresh_heard = buffers["heard_time"][:, 0] == now
            yaw = jnp.radians(buffers["heard_yaw"][:, 0])
            at = core["positions"][p]
            heard = at + buffers["heard_distance"][:, 0, None] * jnp.stack(
                [jnp.cos(yaw), jnp.sin(yaw), jnp.zeros_like(yaw)], axis=-1
            )
            new = buffers["seen_fire_time"] == now
            passed = buffers["seen_fire_kind"] == fireperception.NEAR_MISS
            seen = jnp.argmax(new & ~passed, axis=1)  # the first one that is no passing round
            seen_at = jnp.take_along_axis(buffers["seen_fire_position"], seen[:, None, None], axis=1)[:, 0]
            areas = [
                jnp.where(fresh_heard, fireperception.nearest_area(heard, centers), -1),
                jnp.where((new & ~passed).any(axis=1), fireperception.nearest_area(seen_at, centers), -1),
            ]
            if self._mates_under_fire:
                # One entry for each teammate that a player saw take a hit this tick.
                struck = (own[f"{_MATES}hit_time.{team}"][..., 0] == now).any(axis=0)
                areas.append(jnp.where(struck, core["area_index"][p], -1))
            name = f"{_AREA_FIRE}{team}"
            out[name] = fireperception.observe_area_fire(own[name], dt=jnp.float32(TICK), areas=jnp.concatenate(areas))
            name = f"{_AREA_PASS}{team}"
            listeners = jnp.where((new & passed).any(axis=1), core["area_index"][p], -1)
            out[name] = fireperception.observe_area_fire(own[name], dt=jnp.float32(TICK), areas=listeners)
            if self.footsteps:
                name = f"{_AREA_STEP}{team}"
                steps = stepperception.StepBuffers(
                    *(own[f"{_STEPS}{n}.{team}"] for n in stepperception.StepBuffers._fields)
                )
                mates = jnp.zeros(core["alive"].shape[0], jnp.bool_).at[p].set(True)
                # Once per `_STEP_WINDOW`: the search over all areas of a map is too dear for every tick.
                last = own[f"{_AREA_SOUND}{team}"]

                def place(b: Any = steps, at: Any = at, mates: Any = mates, last: Any = last) -> tuple[Any, Any]:
                    places, sound = stepperception.heard_places(b, at, now=now, window=_STEP_WINDOW, skip=mates)
                    found = fireperception.nearest_area(places, centers)
                    return found, soundreport.last_sound(last, found, sound)

                areas, out[f"{_AREA_SOUND}{team}"] = jax.lax.cond(
                    tick % round(_STEP_WINDOW / TICK) == 0,
                    place,
                    lambda count=mates.shape[0], last=last: (jnp.full(count, -1, jnp.int32), last),
                )
                out[name] = fireperception.observe_area_fire(
                    own[name], dt=jnp.float32(TICK), areas=areas, adds=_STEP_AMOUNT
                )
        for team in self._players:
            out |= {f"{name}.{team}": value for name, value in self._loudest_areas(out, team).items()}
        return out

    def _watch_mates(self, batch: JaxBatch, core: State, own: State, *, tick: Any) -> State:
        """The teammate sight (under ``sight``) and each team's seen teammate hits after this tick, under their
        `own` names. A hit is the engagement model's of the last tick, seen if the teammate is in sight now; a
        teammate the hit killed is still seen where it fell."""
        hit = core["hit"]
        alive = core["alive"]
        # Sight depends on who is alive only through the living pairs, so one call serves both tests.
        seen_or_hit = batch.teammate_sight({**core, "alive": alive | hit}, tick)
        sight = seen_or_hit & alive[:, None] & alive[None, :]
        now = jnp.asarray(tick, jnp.float32) * jnp.float32(TICK)
        out: State = {"sight": sight}
        for team, players in self._players.items():
            p = jnp.asarray(players)
            name = f"{_MATES}hit_time.{team}"
            out[name] = fireperception.observe_teammates(
                own[name],
                now=now,
                sees=seen_or_hit[p][:, p],
                hit=hit[p],
                alive=core["alive"][p] & ~core["round_over"],
            )
        return out


__all__ = [
    "TIME_DIGITS",
    "FramesTogether",
    "JaxBatch",
    "JaxCheckpointRules",
    "JaxEngagement",
    "JaxHook",
    "JaxPolicies",
    "JaxTeam",
    "agent_squared_distances",
    "clear_loop_cache",
    "forget_stacked_inputs",
    "loop_traces",
    "next_power_of_two",
    "peek",
    "play_together",
    "round_keys",
    "run_jax_batch",
    "shared_table",
    "show_together",
    "step_together",
    "step_traces",
    "teammate_sight_together",
    "unkeyed_hooks",
]
