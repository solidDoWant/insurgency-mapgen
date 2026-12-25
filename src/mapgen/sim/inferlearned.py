"""The learned networks of the inference benchmark: sizes, loops, input building and the profile.

The weights are random: speed does not depend on training. The three levels run as three loops at once, as they do
live. Level 0 runs once per tick on the calling thread: it packs its input (the base features and the ray
distances that the plugin's engine traces supply) and runs its network; a tick over the budget is a missed tick.
Level 1 and level 2 each loop on a thread of their own: their input building and their network, paced at their
interval (100 ms and 1 s). A second, labelled stress run loops them back to back, which is more load than they need.
A new order takes effect on the next level-0 tick, so the order delay
is the loop's cycle, in ticks, plus that tick. All loops share the 2 CPU threads that JAX is pinned to; nothing is
split between them, so level 0 sees the others' contention.

The input building of levels 1 and 2 is the simulator's own observation on the map you give (Python and JAX, an
upper bound on a compiled plugin builder). Level 0's ray casting is the simulator's JAX cast on a synthetic open
field, because the real hull field needs the BSP; it is reported apart as a simulator cost, and the cost in the game
is the engine's traces per ray refresh (10 Hz), on the game thread and outside the 2 ms (`engine_traces_per_refresh`,
`engine_traces_per_second`).
"""

from __future__ import annotations

import cProfile
import functools
import math
import pstats
import threading
import time
from pathlib import Path
from typing import Any, Final

import jax
import numpy as np

from mapgen.sim.inferbench import DEFAULT_LOOP_SECONDS, InferBenchError

TICK_MS: Final = 1000.0 / 64.0
L0_HIDDEN: Final = 128
L0_RAYS: Final = 32
L1_AREA_ROWS: Final = 20  # the design's area set: 16 nearest, the goal and the next waypoints
L1_ENTITY_ROWS: Final = 25  # 4 enemy slots, 5 ally slots and 16 event rows
L1_ENTITY_FEATURES: Final = 12
L0_RAY_REFRESH: Final = 8  # each decision casts 1/8 of the ring
L2_DESIGN_WIDTH: Final = 1000  # about 5 million parameters in the commander's one transformer layer
L2_DESIGN_HEADS: Final = 8
L1_BUDGET_MS: Final = 100.0  # level 1's decision interval
L2_BUDGET_MS: Final = 1000.0  # level 2's re-plan interval
STRESS_FRACTION: Final = 0.25  # the stress run lasts this share of the paced run
CYCLE_SHARE: Final = 0.5  # a worker must finish at least this share of the cycles its interval allows
WORKER_WAIT_S: Final = 60.0
PROFILE_CALLS: Final = 20


def _param_count(params: Any) -> int:
    import jax  # noqa: PLC0415

    return int(sum(leaf.size for leaf in jax.tree_util.tree_leaves(params)))


def _block(value: Any) -> None:
    import jax  # noqa: PLC0415

    jax.block_until_ready(value)


def _stats(samples: list[float]) -> dict[str, float]:
    data = np.asarray(samples)
    return {
        "p50_ms": float(np.percentile(data, 50)),
        "p99_ms": float(np.percentile(data, 99)),
        "max_ms": float(data.max()),
    }


def _time_each(calls: dict[str, Any], repetitions: int, warmup: int) -> dict[str, list[float]]:
    """Milliseconds of each named call, run in order once per repetition after the warm-up."""
    for _ in range(warmup):
        for call in calls.values():
            _block(call())
    samples: dict[str, list[float]] = {name: [] for name in calls}
    for _ in range(repetitions):
        for name, call in calls.items():
            start = time.perf_counter()
            _block(call())
            samples[name].append((time.perf_counter() - start) * 1000.0)
    return samples


def _sum(*parts: list[float]) -> list[float]:
    return [float(sum(row)) for row in zip(*parts, strict=True)]


def _tables(sim_map: Any, stage: Any) -> Any:
    """Explosive tables for the stages that throw. A simulator map file holds no walls, so nothing blocks a blast."""
    import numpy as np_  # noqa: PLC0415

    from mapgen.geometry.collision import CollisionMesh  # noqa: PLC0415
    from mapgen.sim.explosives import build_tables  # noqa: PLC0415

    return build_tables(
        stage.features.play_map(sim_map), CollisionMesh(np_.zeros((0, 3)), np_.zeros((0, 3), dtype=int))
    )


def _design_level1_net(stop: str = "all") -> Any:
    """The level-1 network at its design size.

    One attention layer reads the area rows, one the enemy and ally slots and one the event rows (each 64 wide, 4
    heads). The design text gives the event rows a layer of their own, so the entity set of 25 rows is read as these
    two. The pooled results go through a two-layer MLP of 128 units, then the action heads. `stop` ends the network
    early (`encode`: after the row encoders; `attend`: after the attention layers), to time each part.
    """
    import flax.linen as nn  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    from mapgen.sim.level1heads import HEAD_SIZES  # noqa: PLC0415

    class DesignLevel1Net(nn.Module):
        stop: str = "all"

        @nn.compact
        def __call__(self, areas: Any, area_mask: Any, entities: Any, entity_mask: Any, flat: Any) -> Any:
            # Rows 0-8 of the entity set are the 4 enemy and 5 ally slots; rows 9-24 are the event history.
            def pool(x: Any, mask: Any) -> Any:
                weight = mask[..., None].astype(x.dtype)
                return (x * weight).sum(axis=-2) / jnp.maximum(weight.sum(axis=-2), 1.0)

            def read(rows: Any, mask: Any) -> Any:
                x = nn.relu(nn.Dense(64)(rows))
                if self.stop == "encode":
                    return pool(x, mask), x
                keep = (mask[..., None, :] & mask[..., :, None])[..., None, :, :]
                x = nn.LayerNorm()(x + nn.MultiHeadDotProductAttention(num_heads=4)(x, x, mask=keep))
                x = nn.LayerNorm()(x + nn.relu(nn.Dense(64)(x)))
                return pool(x, mask), x

            pooled_areas, rows = read(areas, area_mask)
            pooled_slots, _ = read(entities[..., :9, :], entity_mask[..., :9])
            pooled_events, _ = read(entities[..., 9:, :], entity_mask[..., 9:])
            h = jnp.concatenate([pooled_areas, pooled_slots, pooled_events, flat], axis=-1)
            if self.stop != "all":
                return h
            h = nn.relu(nn.Dense(128)(h))
            h = nn.relu(nn.Dense(128)(h))
            slot = nn.Dense(1)(nn.relu(nn.Dense(64)(h)[..., None, :] + rows))[..., 0]
            heads = {n: nn.Dense(size, name=f"head_{n}")(h) for n, size in HEAD_SIZES.items()}
            return slot, nn.Dense(1, name="value")(h)[..., 0], heads

    return DesignLevel1Net(stop=stop)


class _BoundJit:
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


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_apply(apply_fn: Any, params: Any, *args: Any) -> Any:
    return apply_fn(params, *args)


@functools.partial(jax.jit, static_argnums=(0, 4))
def _jit_cast_batch(  # noqa: PLR0917 - positional, so `jax.jit` can mark them static or traced
    cast_fn: Any,
    grid: Any,
    position: Any,
    yaw: Any,
    ray_count: int,
    slots: Any,
    reach: Any,
    heights: Any,
) -> Any:
    return jax.vmap(
        lambda p, y: cast_fn(grid, p, y, ray_count, slots=slots, reach=reach, heights=heights),
        in_axes=(0, 0),
    )(position, yaw)


class _Level0:
    def __init__(self, team_size: int) -> None:
        import jax  # noqa: PLC0415
        import jax.numpy as jnp  # noqa: PLC0415

        from mapgen.sim import hullfield, rays  # noqa: PLC0415
        from mapgen.sim.trainer import FEATURES, Level0Net  # noqa: PLC0415

        net = Level0Net(hidden=L0_HIDDEN, rays=L0_RAYS, ring_encoder="conv")
        width = FEATURES + rays.ray_features(L0_RAYS)
        x = jnp.zeros((team_size, width), jnp.float32)
        self.params = net.init(jax.random.key(0), x)
        self.parameters = _param_count(self.params)
        forward = _BoundJit(_jit_apply, net.apply)
        shape = (1, 64, 64, hullfield.LAYERS)
        floors = np.full(shape, -np.inf, np.float32)
        floors[..., 0] = 0.0
        table, corners = hullfield.pack_fields(floors, np.full(shape, 100.0, np.float32), np.zeros((1, 2), np.float32))
        grid = (jnp.asarray(table), None, jnp.asarray(corners[0]), jnp.int32(0))
        position = jnp.full((team_size, 3), 1000.0, jnp.float32)
        yaw = jnp.zeros(team_size, jnp.float32)
        from mapgen.sim.level0env import DEFAULT_RAY_STEP  # noqa: PLC0415

        # The configured ring: a decision casts 4 of the 32 slots, with the standing hull, at 32-unit steps.
        slots = rays.due(rays.stride(L0_RAYS, L0_RAY_REFRESH), L0_RAY_REFRESH, 0)
        reach = rays.reach_samples(DEFAULT_RAY_STEP)
        heights = rays.stance_heights(crouch=False)
        cast_fn = rays.cast
        self.inputs: Any = lambda: _jit_cast_batch(cast_fn, grid, position, yaw, L0_RAYS, slots, reach, heights)
        self.network: Any = lambda: forward(self.params, x)
        self.forward = forward
        self.x = x
        # The live loop: the engine's traces give the distances of the refreshed slots, the brain packs them into the
        # ring and the base features, and the network runs. Here a refresh comes every tick, the worst case.
        rng = np.random.default_rng(0)
        self._base = rng.random((team_size, FEATURES), dtype=np.float32)
        self._ring = rng.random((team_size, 3, L0_RAYS), dtype=np.float32)
        self._traced = rng.random((team_size, 3, L0_RAYS // L0_RAY_REFRESH), dtype=np.float32)
        self._tick = 0
        self.team_size = team_size

    def traces_per_refresh(self) -> int:
        """The engine traces the plugin runs for one ray refresh of the team: refreshed rays x traces per ray x bots.
        The standing hull has no crouch trace, so a ray is `TRACES_PER_RAY` minus that one."""
        from mapgen.sim import rays  # noqa: PLC0415

        return (L0_RAYS // L0_RAY_REFRESH) * rays.traces_per_ray(crouch=False) * self.team_size

    def traces_per_second(self) -> float:
        """The engine traces a second for the team: a refresh every decision (10 Hz), not every tick."""
        from mapgen.sim import rays  # noqa: PLC0415

        return rays.traces_per_second(L0_RAYS, L0_RAY_REFRESH, self.team_size, crouch=False)

    def live(self) -> Any:
        """One level-0 tick as the brain runs it: pack the input, run the network, read the outputs back."""
        slots = np.arange(self._tick % L0_RAY_REFRESH, L0_RAYS, L0_RAY_REFRESH)
        self._ring[:, :, slots] = self._traced
        self._tick += 1
        packed = np.concatenate([self._base, self._ring.reshape(self.team_size, -1)], axis=1)
        return [np.asarray(o) for o in self.forward(self.params, packed)]


class _Level1:
    def __init__(self, sim_map: Any, team_size: int) -> None:
        import jax  # noqa: PLC0415
        import jax.numpy as jnp  # noqa: PLC0415

        from mapgen.sim.level1areanet import AreaNet  # noqa: PLC0415
        from mapgen.sim.level1env import Level1Config, Level1Env  # noqa: PLC0415
        from mapgen.sim.level1learned import network_input  # noqa: PLC0415

        config = Level1Config(
            learners=team_size,
            opponents_count=team_size,
            rounds=1,
            area_rows=L1_AREA_ROWS,
            heads=True,
            # The design's input: the order's goal and utility rows, the reserved columns, and the goal and
            # waypoint areas in the area set. The urgency is then an input, so the net has no urgency head.
            contract=True,
        )
        self.env = Level1Env(sim_map, config, 0, explosive_tables=_tables(sim_map, config.stage))
        self.net = AreaNet(action_heads=True)
        obs = self.env.observation()
        self.params = self.net.init(jax.random.key(0), obs.area_features, obs.area_mask, network_input(obs))
        self.parameters = _param_count(self.params)
        self.forward = _BoundJit(_jit_apply, self.net.apply)
        self.arrays = (obs.area_features, obs.area_mask, network_input(obs))
        self.network_input = network_input
        design = _design_level1_net()
        rows = obs.area_features.shape[:2]
        entities = jnp.zeros((*rows, L1_ENTITY_ROWS, L1_ENTITY_FEATURES), jnp.float32)
        entity_mask = jnp.ones((*rows, L1_ENTITY_ROWS), jnp.bool_)
        self.design_arrays = (obs.area_features, obs.area_mask, entities, entity_mask, network_input(obs))
        self.design_params = design.init(jax.random.key(0), *self.design_arrays)
        self.design_parameters = _param_count(self.design_params)
        self.design_forward = _BoundJit(_jit_apply, design.apply)
        self.stops = {}
        for stop in ("encode", "attend"):
            part = _design_level1_net(stop)
            self.stops[stop] = (_BoundJit(_jit_apply, part.apply), part.init(jax.random.key(0), *self.design_arrays))
        self.team_size = team_size

    def inputs(self) -> Any:
        obs = self.env.observation()
        return self.network_input(obs), obs.area_features

    def design_network(self, bots: int | None = None) -> Any:
        k = self.team_size if bots is None else bots
        return self.design_forward(self.design_params, *(a[:, :k] for a in self.design_arrays))

    def network(self, bots: int | None = None) -> Any:
        k = self.team_size if bots is None else bots
        return self.forward(self.params, *(a[:, :k] for a in self.arrays))


class _Level2:
    def __init__(self, sim_map: Any, team_size: int, width: int, heads: int) -> None:
        import jax  # noqa: PLC0415
        import jax.numpy as jnp  # noqa: PLC0415

        from mapgen.sim.level2env import Level2Config, Level2Env  # noqa: PLC0415
        from mapgen.sim.level2policy import Net, features, open_masks  # noqa: PLC0415

        config = Level2Config(attackers=team_size, defenders=team_size, rounds=1)
        self.env = Level2Env(sim_map, config, 0, explosive_tables=_tables(sim_map, config.stage))
        self.features = features
        self.limit = float(self.env.config.time_limit or 600.0)
        obs = self.env.observation("attack")
        inputs = features(obs, self.limit)
        self.alive = jnp.asarray(obs.alive)
        self.masks = open_masks(1, self.alive.shape[1])
        net = Net(width=width, heads=heads)
        self.params = net.init(jax.random.key(0), inputs, self.alive, self.masks)
        self.parameters = _param_count(self.params)
        self.forward = _BoundJit(_jit_apply, net.apply)
        self.held = inputs

    def inputs(self) -> Any:
        return self.features(self.env.observation("attack"), self.limit)

    def network(self) -> Any:
        return self.forward(self.params, self.held, self.alive, self.masks)


def _level_report(parts: dict[str, list[float]], parameters: int) -> dict[str, Any]:
    return {
        "parameters": parameters,
        "network": _stats(parts["network"]),
        "inputs": _stats(parts["inputs"]),
        "total": _stats(_sum(parts["network"], parts["inputs"])),
    }


def _delay_ticks(ms: float) -> int:
    """The ticks after which a worker's order applies: the whole ticks its cycle spans, plus the level-0 tick that
    picks the order up."""
    return math.ceil(ms / TICK_MS) + 1


def _run_loops(
    l0: _Level0, workers: dict[str, tuple[list[Any], float]], seconds: float, warmup: int, paced: bool
) -> tuple[list[float], dict[str, list[float]]]:
    """Level 0's ticks, paced at the tick rate for `seconds`, while each worker loops on its own thread; and each
    worker's cycle times (all its calls once). A worker starts a cycle every interval when `paced`, and starts the
    next at once otherwise (the stress run). A paced worker must finish a share of the cycles its interval allows."""
    for _ in range(warmup):
        l0.live()
    for calls, _ in workers.values():
        for call in calls:
            _block(call())
    stop = threading.Event()
    cycles: dict[str, list[float]] = {name: [] for name in workers}

    def loop(name: str, calls: list[Any], interval_ms: float) -> None:
        due = time.perf_counter()
        while not stop.is_set():
            start = time.perf_counter()
            for call in calls:
                _block(call())
            now = time.perf_counter()
            cycles[name].append((now - start) * 1000.0)
            if paced:
                due = max(due + interval_ms / 1000.0, now)
                stop.wait(max(0.0, due - time.perf_counter()))

    threads = [
        threading.Thread(target=loop, args=(name, calls, interval), daemon=True)
        for name, (calls, interval) in workers.items()
    ]
    for thread in threads:
        thread.start()
    samples: list[float] = []
    try:
        due = time.perf_counter()
        for _ in range(math.ceil(seconds * 1000.0 / TICK_MS)):
            start = time.perf_counter()
            l0.live()
            samples.append((time.perf_counter() - start) * 1000.0)
            due = max(due + TICK_MS / 1000.0, time.perf_counter())
            time.sleep(max(0.0, due - time.perf_counter()))
    finally:
        stop.set()
        for thread in threads:
            thread.join()
    for name, (_, interval) in workers.items():
        needed = max(1, math.floor(seconds * 1000.0 / interval * CYCLE_SHARE)) if paced else 1
        if len(cycles[name]) < needed:
            raise InferBenchError(
                f"the {name} loop finished {len(cycles[name])} cycles in {seconds:.0f} s, {needed} needed"
            )
    return samples, cycles


def _level0_report(ticks: list[float], budget_ms: float) -> dict[str, Any]:
    missed = sum(1 for v in ticks if v > budget_ms)
    stats = _stats(ticks)
    return {
        "tick": stats,
        "ticks": len(ticks),
        "budget_ms": budget_ms,
        "missed_ticks": missed,
        "miss_rate": missed / len(ticks),
        "within_budget": bool(stats["p99_ms"] <= budget_ms),
    }


def _peak_gflops(threads: int) -> float:
    """A nominal fp32 peak of `threads` cores: clock x 32 flops per cycle (AVX2 fused multiply-add; 64 with AVX-512)."""
    mhz, wide = 0.0, False
    try:
        with Path("/proc/cpuinfo").open(encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("cpu MHz") and not mhz:
                    mhz = float(line.split(":")[1])
                if line.startswith("flags") and "avx512f" in line:
                    wide = True
    except OSError:
        return 0.0
    return threads * mhz / 1000.0 * (64 if wide else 32)


def _program_profile(fn: Any, args: tuple[Any, ...], p50_ms: float, peak: float) -> dict[str, Any]:
    """The compiled program of `fn(*args)`: its ops, multiply-adds and the rate it reaches."""
    from mapgen.sim.hlocount import count_ops  # noqa: PLC0415

    ops = count_ops(fn, *args)
    cost = fn.lower(*args).compile().cost_analysis()
    cost = cost[0] if isinstance(cost, list) else cost
    flops = float(cost.get("flops", 0.0))
    rate = flops / (p50_ms * 1e6) if p50_ms > 0 else 0.0
    top = sorted(ops.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    return {
        "hlo_ops": int(sum(ops.values())),
        "top_ops_by_count": dict(top),
        "multiply_adds": flops / 2.0,
        "p50_ms": p50_ms,
        "achieved_gflops": rate,
        "share_of_peak": rate / peak if peak else 0.0,
    }


def _host_profile(call: Any) -> dict[str, Any]:
    """Where a host-side builder spends its time: function calls per call and the top functions by own time."""
    _block(call())
    profiler = cProfile.Profile()
    profiler.enable()
    for _ in range(PROFILE_CALLS):
        _block(call())
    profiler.disable()
    stats = pstats.Stats(profiler).stats  # ty: ignore[missing-attribute]
    rows = sorted(
        ((f"{key[0].rsplit('/', 1)[-1]}:{key[2]}", entry[2]) for key, entry in stats.items()),
        key=lambda row: (-row[1], row[0]),
    )[:5]
    return {
        "function_calls_per_call": sum(entry[1] for entry in stats.values()) / PROFILE_CALLS,
        "top_functions_ms_per_call": {name: tt * 1000.0 / PROFILE_CALLS for name, tt in rows},
    }


def _l1_split(l1: _Level1) -> dict[str, float]:
    """Level 1's time (p50, ms) after the row encoders, after the attention layers and in all; each part is the
    difference to the one before."""
    parts = {}
    for stop, (fn, params) in l1.stops.items():
        parts[stop] = float(
            np.percentile(_time_each({"x": lambda fn=fn, params=params: fn(params, *l1.design_arrays)}, 30, 3)["x"], 50)
        )
    whole = float(np.percentile(_time_each({"x": l1.design_network}, 30, 3)["x"], 50))
    encode, attend = parts["encode"], max(parts["attend"], parts["encode"])
    return {
        "row_encoders_ms": encode,
        "attention_layers_ms": attend - encode,
        "mlp_and_heads_ms": max(whole, attend) - attend,
    }


def run_learned(
    sim_map: Any,
    team_size: int,
    repetitions: int,
    warmup: int,
    budget_ms: float = 2.0,
    *,
    loop_seconds: float = DEFAULT_LOOP_SECONDS,
) -> dict[str, Any]:
    """Time the learned networks and their input building, run the three loops together and profile the programs."""
    l0 = _Level0(team_size)
    l1 = _Level1(sim_map, team_size)
    l2 = _Level2(sim_map, team_size, 64, 4)
    l2_design = _Level2(sim_map, team_size, L2_DESIGN_WIDTH, L2_DESIGN_HEADS)
    calls: dict[str, Any] = {
        "l0_inputs": l0.inputs,
        "l0_live": l0.live,
        "l0_network": l0.network,
        "l1_inputs": l1.inputs,
        "l1_network": l1.network,
        "l1_design_network": l1.design_network,
        "l2_inputs": l2.inputs,
        "l2_network": l2.network,
        "l2_design_network": l2_design.network,
    }
    t = _time_each(calls, repetitions, warmup)
    levels = {
        "L0": _level_report({"network": t["l0_network"], "inputs": t["l0_inputs"]}, l0.parameters),
        "L1": _level_report({"network": t["l1_network"], "inputs": t["l1_inputs"]}, l1.parameters),
        "L1_design": _level_report({"network": t["l1_design_network"], "inputs": t["l1_inputs"]}, l1.design_parameters),
        "L2": _level_report({"network": t["l2_network"], "inputs": t["l2_inputs"]}, l2.parameters),
        "L2_design": _level_report({"network": t["l2_design_network"], "inputs": t["l2_inputs"]}, l2_design.parameters),
    }
    baseline = _sum(t["l0_live"], t["l1_design_network"], t["l1_inputs"], t["l2_design_network"], t["l2_inputs"])
    workers = {
        "level1": ([l1.inputs, l1.design_network], L1_BUDGET_MS),
        "level2": ([l2_design.inputs, l2_design.network], L2_BUDGET_MS),
    }
    ticks, cycles = _run_loops(l0, workers, loop_seconds, warmup, paced=True)
    stress_ticks, stress_cycles = _run_loops(l0, workers, loop_seconds * STRESS_FRACTION, warmup, paced=False)
    loops = {
        "level0": {
            **_level0_report(ticks, budget_ms),
            "tick_alone": _stats(t["l0_live"]),
            "simulator_ray_cast": _stats(t["l0_inputs"]),
            "engine_traces_per_refresh": l0.traces_per_refresh(),
            "engine_traces_per_second": l0.traces_per_second(),
        },
        "level1": _loop_report(cycles["level1"], L1_BUDGET_MS),
        "level2": _loop_report(cycles["level2"], L2_BUDGET_MS),
    }
    stress = {
        "level0": _level0_report(stress_ticks, budget_ms),
        "level1": _loop_report(stress_cycles["level1"], L1_BUDGET_MS),
        "level2": _loop_report(stress_cycles["level2"], L2_BUDGET_MS),
    }
    peak = _peak_gflops(2)
    profile = {
        "peak_gflops_nominal": peak,
        "L0_network": _program_profile(l0.forward, (l0.params, l0.x), levels["L0"]["network"]["p50_ms"], peak),
        "L1_design_network": _program_profile(
            l1.design_forward, (l1.design_params, *l1.design_arrays), levels["L1_design"]["network"]["p50_ms"], peak
        ),
        "L2_design_network": _program_profile(
            l2_design.forward,
            (l2_design.params, l2_design.held, l2_design.alive, l2_design.masks),
            levels["L2_design"]["network"]["p50_ms"],
            peak,
        ),
        "L1_design_split": _l1_split(l1),
        "L1_inputs": _host_profile(l1.inputs),
        "L2_inputs": _host_profile(l2_design.inputs),
    }
    return {
        "level0": {"hidden": L0_HIDDEN, "rays": L0_RAYS, "ray_refresh": L0_RAY_REFRESH},
        "level1": {"area_rows": L1_AREA_ROWS, "entity_rows": L1_ENTITY_ROWS},
        "level2_design": {"width": L2_DESIGN_WIDTH, "heads": L2_DESIGN_HEADS},
        "loop_sizes": {"L1": "L1_design", "L2": "L2_design"},
        "levels": levels,
        "loops": loops,
        "stress_back_to_back": stress,
        "baseline_all_in_one_tick": {"worst_tick": _stats(baseline)},
        "profile": profile,
    }


def _loop_report(cycle: list[float], budget_ms: float) -> dict[str, Any]:
    stats = _stats(cycle)
    return {
        "cycle": stats,
        "cycles": len(cycle),
        "budget_ms": budget_ms,
        "within_budget": bool(stats["p99_ms"] <= budget_ms),
        "order_delay_ticks": _delay_ticks(stats["p99_ms"]),
        "order_delay_ms": _delay_ticks(stats["p99_ms"]) * TICK_MS,
    }


def loops_within_budget(learned: dict[str, Any]) -> bool:
    """Whether every loop met its budget while the loops ran together."""
    return all(loop["within_budget"] for loop in learned["loops"].values())
