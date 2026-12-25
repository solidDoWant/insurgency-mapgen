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

import functools
import itertools
from collections.abc import (
    Callable,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from typing import (
    Any,
    Final,
    Literal,
)

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim import (
    areagrid,
    botpath,
    breakage,
    bullet_pierce,
    drowning,
    fireperception,
    foliage,
    hurt,
    jumping,
    level0recoil,
    roundfield,
    suicide,
    water,
)
from mapgen.sim._jaxbatch_engagement import (
    _GUN,  # noqa: F401
    _NOISE,  # noqa: F401
    CREDIT_STREAM,  # noqa: F401
    HOLD_CONE,  # noqa: F401
    HOLD_RADIUS,  # noqa: F401
    HOLD_RADIUS_SHOTGUN,  # noqa: F401
    NO_HIT_AGO,  # noqa: F401
    JaxEngagement,
    bodies_beside_lines,  # noqa: F401
)
from mapgen.sim._jaxbatch_policies import (
    _AREA_FIRE,  # noqa: F401
    _AREA_PASS,  # noqa: F401
    _AREA_SOUND,  # noqa: F401
    _AREA_STEP,  # noqa: F401
    _FIRE,  # noqa: F401
    _FIRE_STREAM,  # noqa: F401
    _MATES,  # noqa: F401
    _POSITION_STREAM,  # noqa: F401
    _STEP_AMOUNT,  # noqa: F401
    _STEP_STREAM,  # noqa: F401
    _STEP_WINDOW,  # noqa: F401
    _STEPS,  # noqa: F401
    _STOCK,  # noqa: F401
    IGNORED_GOALS,  # noqa: F401
    JaxPolicies,
    JaxTeam,
    _padded_bound,  # noqa: F401
    _unbind,  # noqa: F401
)
from mapgen.sim._jaxbatch_runtime import (
    _CAPTURING,  # noqa: F401
    _CHARGE_ASKS,  # noqa: F401
    _CHEST,  # noqa: F401
    _COUNTER,  # noqa: F401
    _DONE,  # noqa: F401
    _EYE_KEYS,  # noqa: F401
    _IDLE_STREAM,  # noqa: F401
    _JOINED_SIZE,  # noqa: F401
    _LARGE,  # noqa: F401
    _LIST_LENGTH,  # noqa: F401
    _LOOP_CACHE_SIZE,  # noqa: F401
    _NEVER_TICK,  # noqa: F401
    _NEW,  # noqa: F401
    _NO_EDGE,
    _SPAWN_STREAM,  # noqa: F401
    _STACKED_INPUTS_SIZE,  # noqa: F401
    _START_STATE,
    _START_TABLES,
    _THROW_FIELDS,  # noqa: F401
    _TO_THE_CORE,  # noqa: F401
    CACHE_HEALTH,  # noqa: F401
    FLOOR_LINES,  # noqa: F401
    LONGEST_SHOT,  # noqa: F401
    STEP_ROOM,  # noqa: F401
    TIME_DIGITS,
    WALL_ANGLE,  # noqa: F401
    WALL_LINES,  # noqa: F401
    DeviceState,
    JaxHook,
    MemoryHook,  # noqa: F401
    State,
    TickHook,
    _apart,  # noqa: F401
    _areas_under,
    _as_bytes,  # noqa: F401
    _bound,
    _BoundStatic,
    _cache_lock,  # noqa: F401
    _catalogue_guns,  # noqa: F401
    _clear_eyes,  # noqa: F401
    _core_probe,  # noqa: F401
    _device_inputs,  # noqa: F401
    _device_value,  # noqa: F401
    _draw_routes,
    _drop_old_steps,  # noqa: F401
    _drop_old_tables,  # noqa: F401
    _dtype_name,  # noqa: F401
    _every_eye,  # noqa: F401
    _flash_peak,  # noqa: F401
    _flatten_state,  # noqa: F401
    _Held,
    _held_maps,  # noqa: F401
    _held_on_device,  # noqa: F401
    _holds_state,  # noqa: F401
    _InputsMemo,
    _is_device_tree,  # noqa: F401
    _is_input,  # noqa: F401
    _is_memory,
    _jit_call,
    _jit_floor_lines,  # noqa: F401
    _jit_loop,  # noqa: F401
    _jit_shared_step,  # noqa: F401
    _jit_vmap_loop,  # noqa: F401
    _joined_tables,  # noqa: F401
    _kept,  # noqa: F401
    _Key,  # noqa: F401
    _loops,  # noqa: F401
    _map_tables,  # noqa: F401
    _map_tables_owner,  # noqa: F401
    _per_viewer,  # noqa: F401
    _Place,
    _record,  # noqa: F401
    _Row,
    _row_of,  # noqa: F401
    _row_size,  # noqa: F401
    _shapes,  # noqa: F401
    _shared_step,
    _shared_step_calling,  # noqa: F401
    _SharedStep,  # noqa: F401
    _spec,  # noqa: F401
    _split_row,  # noqa: F401
    _Stacked,  # noqa: F401
    _stacked_inputs,  # noqa: F401
    _step_builds,  # noqa: F401
    _step_room,  # noqa: F401
    _StepKey,
    _steps,  # noqa: F401
    _ticks,
    _time,  # noqa: F401
    _trace_key,  # noqa: F401
    _traces,  # noqa: F401
    _type_name,  # noqa: F401
    _unflatten_state,  # noqa: F401
    _weapons_of,  # noqa: F401
    _with_ask,  # noqa: F401
    agent_squared_distances,
    as_held,  # noqa: F401
    clear_loop_cache,
    device_tree,  # noqa: F401
    eyes_of,  # noqa: F401
    forget_stacked_inputs,
    hold_map_tables,  # noqa: F401
    keep_loop,  # noqa: F401
    keep_steps,  # noqa: F401
    loop_traces,
    next_power_of_two,
    own_programs,  # noqa: F401
    peek,
    round_keys,
    shared_table,
    show_together,
    step_traces,
    to_host,
    unkeyed_hooks,
    walk_units,  # noqa: F401
)
from mapgen.sim._jaxbatch_sight import (
    _jb__after,
    _jb__asked,
    _jb__before,
    _jb__chooser,
    _jb__compile_loop,
    _jb__dark_share,
    _jb__dazzled,
    _jb__eyes,
    _jb__finish,
    _jb__frame_fn,
    _jb__frames_fn,
    _jb__hook_fn,
    _jb__joined_fn,
    _jb__kept_loop,
    _jb__layout,
    _jb__lines_of_sight,
    _jb__lit,
    _jb__looks,
    _jb__loop,
    _jb__loop_args,
    _jb__loop_key,
    _jb__mark_new_lives,
    _jb__nothing_broken,
    _jb__obscurants,
    _jb__panes_read,
    _jb__past_boards,
    _jb__plain_loop,
    _jb__play_fn,
    _jb__sense,
    _jb__shots_break,
    _jb__show,
    _jb__show_frames,
    _jb__sight,
    _jb__solids_read,
    _jb__turns,
    _jb__viewers,
    _jb_ahead,
    _jb_breaking,
    _jb_broken,
    _jb_document,
    _jb_eyes,
    _jb_eyes_held,
    _jb_eyes_to_floor,
    _jb_falling,
    _jb_forget_loops,
    _jb_frames,
    _jb_loop_text,
    _jb_lowered_loop_text,
    _jb_muffled,
    _jb_no_wall,
    _jb_pair_sight,
    _jb_place,
    _jb_place_round,
    _jb_play,
    _jb_point_sight,
    _jb_prepare_play,
    _jb_read_each_tick,
    _jb_reads_walls,
    _jb_run,
    _jb_set_route,
    _jb_shot_end,
    _jb_shot_lines,
    _jb_shot_walls,
    _jb_step,
    _jb_teammate_sight,
    _jb_through_smoke,
    _jb_widen_routes,
    _jb_with_kits,
)
from mapgen.sim._jaxbatch_together import (
    FramesTogether,
    JaxCheckpointRules,
    _axes_of,  # noqa: F401
    _games,  # noqa: F401
    _input_kinds,  # noqa: F401
    _joined_once,  # noqa: F401
    _keep_finished,  # noqa: F401
    _logged_compile,  # noqa: F401
    _next_bit,  # noqa: F401
    _patched_tree,  # noqa: F401
    _put_rows,  # noqa: F401
    _rows,  # noqa: F401
    _shared_leaves,  # noqa: F401
    _side_by_side,  # noqa: F401
    _stacked_sight,  # noqa: F401
    _stacked_tree,  # noqa: F401
    _StepTogether,  # noqa: F401
    _together,  # noqa: F401
    _together_loop,  # noqa: F401
    loop_bytes,  # noqa: F401
    loop_shape,  # noqa: F401
    lower_together,  # noqa: F401
    planned_bytes,  # noqa: F401
    play_together,
    run_together,  # noqa: F401
    step_together,
    teammate_sight_together,
)
from mapgen.sim.agentspec import (
    AgentSpec,
    SimCoreError,
    _check_settings,
    expand_route,
)
from mapgen.sim.areageometry import (
    _Geometry,
    distance_travelled,
    jump_edges,
)
from mapgen.sim.climbs import movement_of  # noqa: F401
from mapgen.sim.constants import (
    FULL_HEALTH,
    TICK,
)
from mapgen.sim.countedareas import counted_in
from mapgen.sim.explosive_use import DEFAULT_SMOKE_LIFE_TICKS
from mapgen.sim.fogsight import master_fog
from mapgen.sim.hullfield import HullField
from mapgen.sim.jaxguns import MODE_FEATURES
from mapgen.sim.jaxmotor import (
    STAND_EYE_HEIGHT,  # noqa: F401
    is_behind,  # noqa: F401
    loop_values,
)
from mapgen.sim.level0guns import ROUNDS_PER_STEP
from mapgen.sim.map import (
    Movement,
    SimMap,
)
from mapgen.sim.mapshare import (
    by_map,
    fields_with,
    hull_grid_of,
    map_arrays,
)
from mapgen.sim.movement import (
    GAIT_SPEEDS,
    RUN_SPEED,
    SPRINT_SPEED,
)
from mapgen.sim.policy import TeamOrders  # noqa: F401
from mapgen.sim.settings import (
    OWNER_SERVER,
    Darkness,
    GameSettings,
    Glare,
    PositionNoise,
)
from mapgen.sim.sight import (
    IDLE_CONE,
    LOW_LIGHT_SEED,
    Obscurants,
    Viewers,
)
from mapgen.sim.sightfield import (
    RISE,
    blast_grid_of,
    grid_of,
    solid_grid_of,
    view_grid_of,
    walled_ahead,  # noqa: F401
)
from mapgen.sim.spawnplaces import (
    PLAYER_WIDTH,
    TurnList,
)
from mapgen.sim.spawnpoints import hurts_of


# One compiled program for every batch of one shape, as for the steps: an exam builds a batch for each cell.
@jax.jit
def _starts(tables: State, state: State, points: Any) -> Any:
    """`JaxBatch.start_positions` from the batch's `tables` and `state` and the start `points` of its agents."""
    batch = object.__new__(JaxBatch)
    batch.__dict__.update(tables)
    placed = jax.vmap(batch._place)(state)
    xy = jnp.where(jnp.isnan(points[..., :2]), placed["positions"][..., :2], points[..., :2])
    return jnp.concatenate([xy, batch._height_at(placed["area_index"], xy)[..., None]], axis=-1)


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
        return _jb_eyes(self)

    def eyes_held(self) -> Any:
        return _jb_eyes_held(self)

    def _eyes(self, s: State) -> Any:
        return _jb__eyes(self, s)

    @staticmethod
    def _looks(s: State) -> Any:
        return _jb__looks(s)

    def _lines_of_sight(self, s: State, tick: Any) -> tuple[Any, Any, Any]:
        return _jb__lines_of_sight(self, s, tick)

    def ahead(self, s: State) -> Any:
        return _jb_ahead(self, s)

    def _obscurants(self, s: State, tick: Any) -> Obscurants:
        return _jb__obscurants(self, s, tick)

    def _viewers(self, s: State) -> Viewers:
        return _jb__viewers(self, s)

    def _dark_share(self, s: State, glare: Glare | None, dark: Darkness) -> Any:
        return _jb__dark_share(self, s, glare, dark)

    def _lit(self, glare: Glare) -> Any:
        return _jb__lit(self, glare)

    def _dazzled(self, s: State, glare: Glare) -> Any:
        return _jb__dazzled(self, s, glare)

    def shot_lines(self, s: State) -> Any:
        return _jb_shot_lines(self, s)

    @property
    def reads_walls(self) -> bool:
        return _jb_reads_walls(self)

    def shot_walls(self, s: State, lines: Any, off: Any) -> Any:
        return _jb_shot_walls(self, s, lines, off)

    def _panes_read(self, s: State, power: Any, off: Any) -> Any:
        return _jb__panes_read(self, s, power, off)

    def _solids_read(self, s: State, power: Any, off: Any, asked: Any, *, shut: bool) -> Any:
        return _jb__solids_read(self, s, power, off, asked, shut=shut)

    def shot_end(self, s: State, target: Any, line: Any) -> Any:
        return _jb_shot_end(self, s, target, line)

    def pair_sight(self, s: State, tick: Any) -> Any:
        return _jb_pair_sight(self, s, tick)

    def teammate_sight(self, s: State, tick: Any) -> Any:
        return _jb_teammate_sight(self, s, tick)

    def point_sight(self, s: State, points: Any, areas: Any, tick: Any) -> Any:
        return _jb_point_sight(self, s, points, areas, tick)

    def through_smoke(self, s: State, points: Any, clear: Any, tick: Any) -> Any:
        return _jb_through_smoke(self, s, points, clear, tick)

    def _nothing_broken(self, rounds: int) -> State:
        return _jb__nothing_broken(self, rounds)

    @property
    def breaking(self) -> breakage.Breakables | None:
        return _jb_breaking(self)

    def falling(self, stages: Sequence[Any]) -> Any:
        return _jb_falling(self, stages)

    def broken(self, s: State) -> Any:
        return _jb_broken(self, s)

    def _shots_break(self, s: State, targets: Any, reach: Any) -> State:
        return _jb__shots_break(self, s, targets, reach)

    def _past_boards(self, s: State, eyes: Any, points: Any, grid: Any) -> Any:
        return _jb__past_boards(self, s, eyes, points, grid)

    def muffled(self, s: State, points: Any, areas: Any) -> Any:
        return _jb_muffled(self, s, points, areas)

    def no_wall(self, s: State, points: Any, areas: Any, *, glass: bool = False) -> Any:
        return _jb_no_wall(self, s, points, areas, glass=glass)

    def eyes_to_floor(self, points: Any, wanted: Any = None, *, above: float = RISE) -> np.ndarray[Any, Any] | None:
        return _jb_eyes_to_floor(self, points, wanted, above=above)

    def _sight(self, s: State, tick: Any) -> tuple[State, Any]:
        # A bot is in an attack while its gun fires (the shots of the last tick), and its cone is narrower then.
        return _jb__sight(self, s, tick)

    def _turns(self, s: State, line: Any, sight: Any, tick: Any) -> State:
        return _jb__turns(self, s, line, sight, tick)

    def _sense(self, s: State, tick: Any, passes: int | None = None) -> tuple[State, Any, Any]:
        return _jb__sense(self, s, tick, passes)

    @staticmethod
    def _mark_new_lives(s: State) -> State:
        return _jb__mark_new_lives(s)

    def _hook_fn(self, i: int) -> Callable[..., tuple[State, State]]:
        return _jb__hook_fn(self, i)

    def _joined_fn(self, i: int) -> Callable[..., tuple[State, list[State]]]:
        return _jb__joined_fn(self, i)

    def _before(self, core: State, owns: list[State], tick: Any) -> tuple[State, list[State]]:
        return _jb__before(self, core, owns, tick)

    def _after(self, core: State, owns: list[State], seen: State, tick: Any) -> list[State]:
        return _jb__after(self, core, owns, seen, tick)

    def _finish(self, s: State, tick: Any) -> State:
        return _jb__finish(self, s, tick)

    def place_round(self, s: State, mask: Any, area_index: Any, points: Any = None) -> State:
        return _jb_place_round(self, s, mask, area_index, points)

    def step(self) -> None:
        _jb_step(self)

    def read_each_tick(
        self, core: Iterable[str], hooks: Mapping[int, Iterable[str]], *, mates: bool = False, most: int = FRAMES
    ) -> None:
        _jb_read_each_tick(self, core, hooks, mates=mates, most=most)

    def _asked(self) -> tuple[Any, ...]:
        return _jb__asked(self)

    def frames(self, count: int) -> Iterator[int]:
        return _jb_frames(self, count)

    def forget_loops(self) -> None:
        _jb_forget_loops(self)

    def play(self, count: int) -> None:
        _jb_play(self, count)

    def prepare_play(self, count: int) -> Callable[[], Any]:
        return _jb_prepare_play(self, count)

    def _chooser(self) -> Any:
        return _jb__chooser(self)

    def with_kits(self, chooser: Any, core: State, owns: list[State], tick: Any) -> tuple[State, list[State]]:
        return _jb_with_kits(self, chooser, core, owns, tick)

    def _play_fn(self) -> Callable[..., Any]:
        return _jb__play_fn(self)

    def _show_frames(
        self, seen: np.ndarray[Any, Any], layout: Sequence[_Place], state: State, own: Sequence[State], ticks: range
    ) -> Iterator[int]:
        return _jb__show_frames(self, seen, layout, state, own, ticks)

    def _layout(self, state: State, own: Sequence[State]) -> list[_Place]:
        return _jb__layout(self, state, own)

    def _frames_fn(self) -> Callable[..., Any]:
        return _jb__frames_fn(self)

    def _frame_fn(self, mates: bool | None = None) -> Callable[..., Any]:
        return _jb__frame_fn(self, mates)

    def _show(self) -> None:
        _jb__show(self)

    def run(
        self,
        record: np.ndarray[Any, np.dtype[np.bool_]] | None = None,
        probe: Callable[[State, list[State]], Any] | None = None,
        probe_key: Hashable | None = None,
    ) -> Any:
        return _jb_run(self, record, probe, probe_key)

    def _loop(
        self,
        chosen: np.ndarray[Any, Any],
        probe: Callable[[State, list[State]], Any],
        probe_key: Hashable | None,
    ) -> Any:
        return _jb__loop(self, chosen, probe, probe_key)

    def _kept_loop(
        self,
        cache_key: Hashable | None,
        rows: tuple[jax.Array] | tuple[()],
        probe: Callable[[State, list[State]], Any],
        chunked: bool,
    ) -> tuple[Any, float]:
        return _jb__kept_loop(self, cache_key, rows, probe, chunked)

    def _plain_loop(self) -> Any:
        return _jb__plain_loop(self)

    def _loop_key(self, recorded: Hashable, chunked: bool, args: Any) -> Hashable | None:
        return _jb__loop_key(self, recorded, chunked, args)

    def _loop_args(self) -> tuple[list[dict[str, Any]], Any, tuple[Any, State, list[State]]]:
        return _jb__loop_args(self)

    def loop_text(self) -> tuple[str, str]:
        return _jb_loop_text(self)

    def lowered_loop_text(self, platform: str) -> str:
        return _jb_lowered_loop_text(self, platform)

    def _compile_loop(self, probe: Callable[[State, list[State]], Any], chunked: bool) -> Any:
        return _jb__compile_loop(self, probe, chunked)

    def place(self, mask: np.ndarray[Any, Any], area_ids: np.ndarray[Any, Any]) -> None:
        _jb_place(self, mask, area_ids)

    def widen_routes(self, width: int) -> None:
        _jb_widen_routes(self, width)

    def set_route(self, r: int, a: int, target: int, movement: Movement = "human") -> bool:
        return _jb_set_route(self, r, a, target, movement)

    def document(self) -> dict[str, object]:
        return _jb_document(self)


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
