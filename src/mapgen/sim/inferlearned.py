"""The learned networks of the inference benchmark: sizes, input building and the schedules.

The weights are random: speed does not depend on training. Each level is timed at its design size, in two parts:
the network (a jitted forward pass) and the input building (what the host does before the network can run). The
input building of levels 1 and 2 is the simulator's own observation on the map you give; level 0 casts its 32
rays per bot on a synthetic open field, because the real hull field needs the BSP. A real host reads the game
state in place of the simulator, so these input times are a proxy, not a measure of the plugin.

A schedule says when each level runs. The worst tick of a schedule is the tick on which the most work coincides,
so it is a sum of per-call samples, never an average over ticks.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Final

import numpy as np

TICK_MS: Final = 1000.0 / 64.0
L0_HIDDEN: Final = 128
L0_RAYS: Final = 32
L1_AREA_ROWS: Final = 20  # the design's area set: 16 nearest, the goal and the next waypoints
L1_ENTITY_ROWS: Final = 25  # 4 enemy slots, 5 ally slots and 16 event rows
L1_ENTITY_FEATURES: Final = 12
L0_RAY_REFRESH: Final = 8  # each decision casts 1/8 of the ring
L2_DESIGN_WIDTH: Final = 1000  # about 5 million parameters in the commander's one transformer layer
L2_DESIGN_HEADS: Final = 8
STAGGER_BOTS: Final = (2, 3)


def _param_count(params: Any) -> int:
    import jax  # noqa: PLC0415

    return int(sum(leaf.size for leaf in jax.tree_util.tree_leaves(params)))


def _block(value: Any) -> None:
    import jax  # noqa: PLC0415

    jax.block_until_ready(value)  # type: ignore[no-untyped-call]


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


def _design_level1_net() -> Any:
    """The level-1 network at its design size.

    One attention layer reads the area rows, one the enemy and ally slots and one the event rows (each 64 wide, 4
    heads). The pooled results go through a two-layer MLP of 128 units, then the action heads.
    """
    import flax.linen as nn  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    from mapgen.sim.level1heads import HEAD_SIZES  # noqa: PLC0415

    class DesignLevel1Net(nn.Module):
        @nn.compact
        def __call__(self, areas: Any, area_mask: Any, entities: Any, entity_mask: Any, flat: Any) -> Any:
            # Rows 0-8 of the entity set are the 4 enemy and 5 ally slots; rows 9-24 are the event history.
            def read(rows: Any, mask: Any) -> Any:
                x = nn.relu(nn.Dense(64)(rows))
                keep = (mask[..., None, :] & mask[..., :, None])[..., None, :, :]
                x = nn.LayerNorm()(x + nn.MultiHeadDotProductAttention(num_heads=4)(x, x, mask=keep))
                x = nn.LayerNorm()(x + nn.relu(nn.Dense(64)(x)))
                weight = mask[..., None].astype(x.dtype)
                return (x * weight).sum(axis=-2) / jnp.maximum(weight.sum(axis=-2), 1.0), x

            pooled_areas, rows = read(areas, area_mask)
            pooled_slots, _ = read(entities[..., :9, :], entity_mask[..., :9])
            pooled_events, _ = read(entities[..., 9:, :], entity_mask[..., 9:])
            h = jnp.concatenate([pooled_areas, pooled_slots, pooled_events, flat], axis=-1)
            h = nn.relu(nn.Dense(128)(h))
            h = nn.relu(nn.Dense(128)(h))
            slot = nn.Dense(1)(nn.relu(nn.Dense(64)(h)[..., None, :] + rows))[..., 0]
            heads = {n: nn.Dense(size, name=f"head_{n}")(h) for n, size in HEAD_SIZES.items()}
            return slot, nn.Dense(1, name="value")(h)[..., 0], heads

    return DesignLevel1Net()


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
        forward = jax.jit(net.apply)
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
        cast = jax.jit(
            jax.vmap(
                lambda p, y: rays.cast(grid, p, y, L0_RAYS, slots=slots, reach=reach, heights=heights), in_axes=(0, 0)
            )
        )
        self.inputs: Any = lambda: cast(position, yaw)
        self.network: Any = lambda: forward(self.params, x)


class _Level1:
    def __init__(self, sim_map: Any, team_size: int) -> None:
        import jax  # noqa: PLC0415
        import jax.numpy as jnp  # noqa: PLC0415

        from mapgen.sim.level1areanet import AreaNet  # noqa: PLC0415
        from mapgen.sim.level1env import Level1Config, Level1Env  # noqa: PLC0415
        from mapgen.sim.level1learned import flat_input  # noqa: PLC0415

        config = Level1Config(
            learners=team_size,
            opponents_count=team_size,
            rounds=1,
            area_rows=L1_AREA_ROWS,
            heads=True,
            urgency=True,
        )
        self.env = Level1Env(sim_map, config, 0, explosive_tables=_tables(sim_map, config.stage))
        self.net = AreaNet(action_heads=True, urgency=True)
        obs = self.env.observation()
        self.params = self.net.init(jax.random.key(0), obs.area_features, obs.area_mask, flat_input(obs))
        self.parameters = _param_count(self.params)
        self.forward = jax.jit(self.net.apply)
        self.arrays = (obs.area_features, obs.area_mask, flat_input(obs))
        self.flat_input = flat_input
        design = _design_level1_net()
        rows = obs.area_features.shape[:2]
        entities = jnp.zeros((*rows, L1_ENTITY_ROWS, L1_ENTITY_FEATURES), jnp.float32)
        entity_mask = jnp.ones((*rows, L1_ENTITY_ROWS), jnp.bool_)
        self.design_arrays = (obs.area_features, obs.area_mask, entities, entity_mask, flat_input(obs))
        self.design_params = design.init(jax.random.key(0), *self.design_arrays)
        self.design_parameters = _param_count(self.design_params)
        self.design_forward = jax.jit(design.apply)
        self.team_size = team_size

    def inputs(self) -> Any:
        obs = self.env.observation()
        return self.flat_input(obs), obs.area_features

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
        from mapgen.sim.level2policy import ROUTES, SLOTS, Masks, Net, features  # noqa: PLC0415

        config = Level2Config(attackers=team_size, defenders=team_size, rounds=1)
        self.env = Level2Env(sim_map, config, 0, explosive_tables=_tables(sim_map, config.stage))
        self.features = features
        self.limit = float(self.env.config.time_limit or 600.0)
        obs = self.env.observation("attack")
        tokens, context = features(obs, self.limit)
        self.alive = jnp.asarray(obs.alive)
        self.masks = Masks(jnp.ones((1, SLOTS + 1), jnp.bool_), jnp.ones((1, ROUTES + 1), jnp.bool_))
        net = Net(width=width, heads=heads)
        self.params = net.init(jax.random.key(0), tokens, context, self.alive, self.masks)
        self.parameters = _param_count(self.params)
        self.forward = jax.jit(net.apply)
        self.arrays = (tokens, context)

    def inputs(self) -> Any:
        return self.features(self.env.observation("attack"), self.limit)

    def network(self) -> Any:
        return self.forward(self.params, *self.arrays, self.alive, self.masks)


def _level_report(parts: dict[str, list[float]], parameters: int) -> dict[str, Any]:
    return {
        "parameters": parameters,
        "network": _stats(parts["network"]),
        "inputs": _stats(parts["inputs"]),
        "total": _stats(_sum(parts["network"], parts["inputs"])),
    }


def _delay_ticks(ms: float) -> int:
    """The ticks after which a worker thread's orders apply: the whole ticks its call spans, plus the tick the game
    thread takes to pick them up."""
    return math.ceil(ms / TICK_MS) + 1


def _background_cost(l0: _Level0, work: list[Any], repetitions: int, warmup: int) -> tuple[list[float], list[float]]:
    """Level 0 timed on this thread while a second thread runs `work` in a loop; and the second thread's cycle
    times (all the calls once)."""
    stop = threading.Event()
    cycles: list[float] = []

    def worker() -> None:
        while not stop.is_set():
            start = time.perf_counter()
            for call in work:
                _block(call())
            cycles.append((time.perf_counter() - start) * 1000.0)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        samples = _time_each({"l0": lambda: (l0.inputs(), l0.network())}, repetitions, warmup)["l0"]
    finally:
        stop.set()
        thread.join()
    return samples, cycles or [0.0]


def run_learned(sim_map: Any, team_size: int, repetitions: int, warmup: int) -> dict[str, Any]:
    """Time the learned networks and their input building, and the worst tick of each schedule."""
    l0 = _Level0(team_size)
    l1 = _Level1(sim_map, team_size)
    l2 = _Level2(sim_map, team_size, 64, 4)
    l2_design = _Level2(sim_map, team_size, L2_DESIGN_WIDTH, L2_DESIGN_HEADS)
    staggers = [k for k in STAGGER_BOTS if k < team_size] or [team_size]
    calls: dict[str, Any] = {
        "l0_inputs": l0.inputs,
        "l0_network": l0.network,
        "l1_inputs": l1.inputs,
        "l1_network": l1.network,
        "l1_design_network": l1.design_network,
        "l2_inputs": l2.inputs,
        "l2_network": l2.network,
        "l2_design_network": l2_design.network,
    }
    for k in staggers:
        calls[f"l1_design_network_{k}"] = lambda k=k: l1.design_network(k)
    t = _time_each(calls, repetitions, warmup)
    levels = {
        "L0": _level_report({"network": t["l0_network"], "inputs": t["l0_inputs"]}, l0.parameters),
        "L1": _level_report({"network": t["l1_network"], "inputs": t["l1_inputs"]}, l1.parameters),
        "L1_design": _level_report({"network": t["l1_design_network"], "inputs": t["l1_inputs"]}, l1.design_parameters),
        "L2": _level_report({"network": t["l2_network"], "inputs": t["l2_inputs"]}, l2.parameters),
        "L2_design": _level_report({"network": t["l2_design_network"], "inputs": t["l2_inputs"]}, l2_design.parameters),
    }
    l0_tick = _sum(t["l0_network"], t["l0_inputs"])
    l1_full = _sum(t["l1_design_network"], t["l1_inputs"])
    l2_cost = _sum(t["l2_design_network"], t["l2_inputs"])
    schedules: dict[str, Any] = {"all_in_one_tick": {"worst_tick": _stats(_sum(l0_tick, l1_full, l2_cost))}}
    for k in staggers:
        # The input building of the bots of one slice is taken as its share of the whole team's.
        share = [v * k / team_size for v in t["l1_inputs"]]
        slice_cost = _sum(t[f"l1_design_network_{k}"], share)
        schedules[f"l1_staggered_{k}_bots"] = {
            "bots_per_tick": k,
            "ticks_per_cycle": math.ceil(team_size / k),
            "worst_tick": _stats(_sum(l0_tick, slice_cost, l2_cost)),
        }
    background = [l1.inputs, l1.design_network, l2_design.inputs, l2_design.network]
    game, cycles = _background_cost(l0, background, repetitions, warmup)
    schedules["levels_1_and_2_on_a_second_thread"] = {
        "game_thread_tick": _stats(game),
        "worker_cycle": _stats(cycles),
        "order_delay_ticks": _delay_ticks(_stats(cycles)["p99_ms"]),
        "order_delay_ms": _delay_ticks(_stats(cycles)["p99_ms"]) * TICK_MS,
    }
    return {
        "level0": {"hidden": L0_HIDDEN, "rays": L0_RAYS},
        "level1": {"area_rows": L1_AREA_ROWS, "entity_rows": L1_ENTITY_ROWS},
        "schedule_sizes": {"L1": "L1_design", "L2": "L2_design"},
        "level2_design": {"width": L2_DESIGN_WIDTH, "heads": L2_DESIGN_HEADS},
        "levels": levels,
        "schedules": schedules,
    }


def best_worst_tick_p99(learned: dict[str, Any]) -> float:
    """The worst-tick p99 of the best schedule that keeps the game thread free of the slow levels."""
    s = learned["schedules"]
    options = [v["worst_tick"]["p99_ms"] for k, v in s.items() if k.startswith("l1_staggered")]
    options.append(s["levels_1_and_2_on_a_second_thread"]["game_thread_tick"]["p99_ms"])
    return float(min(options))
