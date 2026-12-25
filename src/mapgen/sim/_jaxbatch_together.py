"""Multi-batch stepping, `FramesTogether`, loop sizing and `JaxCheckpointRules` for `mapgen.sim.jaxbatch`."""

from __future__ import annotations

import contextlib
import functools
import time
from collections.abc import (
    Callable,
    Generator,
    Hashable,
    Iterator,
    Mapping,
    Sequence,
)
from typing import (
    TYPE_CHECKING,
    Any,
    cast,
)

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim import (
    breakage,
    supply,
)
from mapgen.sim._jaxbatch_runtime import (
    _CAPTURING,
    _COUNTER,
    _DONE,
    _IDLE_STREAM,
    _JOINED_SIZE,
    _LARGE,
    _LIST_LENGTH,
    _NEVER_TICK,
    _SPAWN_STREAM,
    _STACKED_INPUTS_SIZE,
    DeviceState,
    JaxHook,
    State,
    _bound,
    _BoundStatic,
    _cache_lock,
    _core_probe,
    _device_inputs,
    _device_value,
    _dtype_name,
    _facade_attr,
    _InputsMemo,
    _jit_vmap_loop,
    _joined_tables,
    _kept,
    _Key,
    _loops,
    _map_tables,
    _Row,
    _row_of,
    _row_size,
    _shapes,
    _shared_step,
    _spec,
    _Stacked,
    _stacked_inputs,
    _StepKey,
    _ticks,
    _time,
    keep_loop,
    to_host,
)
from mapgen.sim.agentspec import SimCoreError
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
from mapgen.sim.checkpoint import (
    SCHEMA_NAME as RULES_SCHEMA_NAME,
)
from mapgen.sim.checkpoint import (
    SCHEMA_VERSION as RULES_SCHEMA_VERSION,
)
from mapgen.sim.constants import (
    FULL_HEALTH,
    TICK,
)
from mapgen.sim.jaxmotor import loop_values
from mapgen.sim.joined import (
    Joined,
    join_tables,
    rows_of,
)
from mapgen.sim.map import SimMap
from mapgen.sim.mapshare import (
    map_group,
    shared_ids,
)
from mapgen.sim.settings import (
    ROUND_SERVER,
    TRAINING_WAVE_RANGES,
    GameSettings,
    TrainingWaves,
)
from mapgen.sim.spawnplaces import (
    PLAYER_HEIGHT,
    PLAYER_WIDTH,
    TURN_STEPS,
    TurnList,
)

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch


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
        to_host_fn = _facade_attr("to_host", to_host)
        seen, last = to_host_fn(rows), to_host_fn(after)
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
