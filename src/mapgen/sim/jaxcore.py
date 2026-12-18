"""A JAX port of the simulator's core step, for the speed spike.

It plays a `mapgen.sim.workload.Scenario`: movement on the nav graph, the ray
visibility lookup, the engagement model and the checkpoint rules (captures, caches,
stages, waves and the end of a round), the same rules as `mapgen.sim.core`,
`mapgen.sim.engagement` and `mapgen.sim.checkpoint`. Routes and geometry are built
on the host with the NumPy simulator's own code; the tick loop is one jitted
`lax.while_loop`, `vmap`ped over rounds, so nothing leaves the device while
rounds play.

Differences from the NumPy simulator, all on purpose:

* floats are 32 bit (what a GPU is good at), not 64 bit;
* each round's random stream is `fold_in(PRNGKey(seed), round)`, then `fold_in(.., tick)`. A round
  depends only on the seed and its index, never on the batch size, but the numbers differ from
  NumPy's, so the two backends agree in distribution, not byte for byte;
* the attackers follow a table of next edges instead of a stored route (the same quickest paths);
* no refinement of sight by rays, and no counterattacks (`Scenario` refuses them).

The same seed gives the same bytes on the same backend and device.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import jaxcache
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.areageometry import _Geometry
from mapgen.sim.constants import TICK
from mapgen.sim.core import Batch
from mapgen.sim.map import crouch_only
from mapgen.sim.movement import GAIT_SPEEDS
from mapgen.sim.sanity import (
    DEFAULT_SANITY,
    RoundFlags,
    SanitySettings,
    compared_stages,
    neighbour_lists,
    sanity_init,
    sanity_tables,
    sanity_tick,
    zone_costs,
)
from mapgen.sim.workload import RoundResults, Scenario, WorkloadError, guidance

jaxcache.configure()


class _State(NamedTuple):
    edge: Any  # A, the edge being walked or -1
    progress: Any  # A, seconds on that edge
    goal: Any  # A, the area index an idle agent stands in
    route_stage: Any  # A, the stage whose objective the agent's walk heads for
    alive: Any
    area: Any  # A, the area the agent counts as inside
    position: Any  # A x 3
    visible_for: Any  # A x A
    over: Any
    ended: Any  # tick the round ended, -1 while it runs
    stage: Any
    capture: Any  # progress of the active stage's capture, 0 to 1
    outcome: Any
    stage_done: Any  # S, tick a stage was taken or -1
    deadline: Any  # tick the round clock of the active objective runs out
    waves: Any  # 3: attacker waves, defender waves, defender waves of the stage
    sanity: Any  # the sanity rule's state (`mapgen.sim.sanity`)


_EPS_DONE = 1 - 1e-6


class JaxSimulator:
    """Jitted rounds of one scenario. Build once; each new batch size compiles once."""

    def __init__(self, scenario: Scenario, sanity: SanitySettings = DEFAULT_SANITY) -> None:
        self.scenario = scenario
        sim = scenario.sim_map
        agents = [AgentSpec(t, ((s,),)) for t, s in zip(scenario.teams, scenario.spawns, strict=True)]
        host = Batch(
            sim, agents, seed=0, rounds=1, time_limit=scenario.time_limit, refine_sight=lambda m, p, a, c: c,
            ends_on_arrival=False,
        )  # fmt: skip
        g: _Geometry = host.geometry
        guide = guidance(sim, g)
        f = jnp.float32
        count = len(agents)
        self.count = count
        self.stages = len(sim.stages)
        speeds = np.array([GAIT_SPEEDS["run"]] * count)
        self.speeds = jnp.asarray(speeds, f)
        self.team_attacks = jnp.asarray(scenario.attackers)
        self.enemies = jnp.asarray(np.array(scenario.teams)[:, None] != np.array(scenario.teams)[None, :])
        self.spawn = jnp.asarray([g.index[s] for s in scenario.spawns], jnp.int32)
        packed = sim.ray_visibility
        if packed is None:
            raise WorkloadError("the map has no ray visibility matrix")
        n = len(sim.areas)
        self.vis = jnp.asarray(np.unpackbits(packed, axis=1)[:, :n].astype(bool))
        self.centers, self.rects, self.heights = (jnp.asarray(x, f) for x in (g.centers, g.rects, g.heights))
        self.seconds, self.distance = jnp.asarray(g.seconds, f), jnp.asarray(g.distance, f)
        self.legs, self.points = jnp.asarray(g.legs, f), jnp.asarray(g.points, f)
        self.crossing = jnp.asarray(g.crossing)
        self.target = jnp.asarray(g.target, jnp.int32)
        self.source = jnp.asarray(g.source, jnp.int32)
        self.next_edge = jnp.asarray(guide.next_edge, jnp.int32)
        zone = np.zeros((self.stages, n), dtype=bool)
        for i, stage in enumerate(sim.stages):
            for area in stage.objective_areas:
                zone[i, g.index[area]] = True
        self.zone = jnp.asarray(zone)
        self.is_cache = jnp.asarray([bool(s.objective and s.objective.kind == "cache") for s in sim.stages])
        self.has_objective = jnp.asarray([s.objective is not None for s in sim.stages])
        # Respawn areas, padded: S x 2 (attackers, defenders) x P, and how many are real.
        places: list[list[list[int]]] = []
        for st in sim.stages:
            att = [g.index[a] for a in (st.attacker_spawn.nav_areas if st.attacker_spawn else ())]
            dfn = [g.index[a] for a in (st.defender_spawn.nav_areas if st.defender_spawn else ())]
            places.append([att, dfn])
        table = np.zeros((self.stages, 2, max(1, *(len(side) for stage in places for side in stage))), dtype=np.int32)
        sizes = np.zeros((self.stages, 2), dtype=np.int32)
        for i, stage_places in enumerate(places):
            for j, side_places in enumerate(stage_places):
                table[i, j, : len(side_places)] = side_places
                sizes[i, j] = len(side_places)
        self.places, self.place_count = jnp.asarray(table), jnp.asarray(sizes)
        # Engagement tables.
        p = scenario.params
        weapons = scenario.weapons
        self.rate = jnp.asarray([p.lookup("base_rate", w) for w in weapons], f)
        self.half = jnp.asarray([p.lookup("half_distance", w) for w in weapons], f)
        self.shooter = jnp.full(count, p.lookup("shooter_stance", "stand"), f)
        # A player in a crouch-only area is crouched there, so it is a crouched target: per area, then by agent area.
        self.target_by_area = jnp.asarray(
            np.where(crouch_only(sim), p.lookup("target_stance", "crouch"), p.lookup("target_stance", "stand")), f
        )
        # The batch's cap, and the round clock, which resets to a full `round_time` at each capture.
        self.ticks, self.clock = (
            math.ceil(scenario.time_limit / TICK - 0.5),
            math.ceil(scenario.settings.round_time / TICK - 0.5 - 1e-9),
        )
        self.sanity_tables = sanity_tables(
            attackers=scenario.attackers,
            zone=zone,
            neighbours=neighbour_lists(g.source, g.target, n),
            has_objective=np.array([st.objective is not None for st in sim.stages]),
            rects=np.asarray(g.rects),
            settings=sanity,
            cost=zone_costs(zone, g.source, g.target, g.distance),
            stall_stages=compared_stages(sim.map_name, len(sim.stages)),
        )
        self._run = jax.jit(self._play, static_argnames=("rounds",))

    # -- one round ------------------------------------------------------

    def _duration(self, edge: Any) -> Any:
        e = jnp.maximum(edge, 0)
        return jnp.maximum(self.seconds[e], self.distance[e] / self.speeds)

    def _height_at(self, area: Any, xy: Any) -> Any:
        rect = self.rects[area]
        width, depth = rect[..., 2] - rect[..., 0], rect[..., 3] - rect[..., 1]
        u = jnp.where(width > 0, (xy[..., 0] - rect[..., 0]) / jnp.where(width > 0, width, 1.0), 0.0)
        v = jnp.where(depth > 0, (xy[..., 1] - rect[..., 1]) / jnp.where(depth > 0, depth, 1.0), 0.0)
        u, v = jnp.clip(u, 0.0, 1.0), jnp.clip(v, 0.0, 1.0)
        h = self.heights[area]
        return h[..., 0] * (1 - u) * (1 - v) + h[..., 1] * u * (1 - v) + h[..., 2] * u * v + h[..., 3] * (1 - u) * v

    def _place(self, s: _State) -> _State:
        """Positions and areas from each agent's edge and progress."""
        moving = s.edge >= 0
        edge = jnp.maximum(s.edge, 0)
        duration = self._duration(s.edge)
        fraction = jnp.clip(jnp.where(duration > 0, s.progress / jnp.where(duration > 0, duration, 1.0), 0.0), 0, 1)
        legs, points = self.legs[edge], self.points[edge]
        travelled = fraction * legs.sum(axis=-1)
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
        passed = self.crossing[edge] & (travelled > legs[..., 0] + legs[..., 1] / 2)
        edge_area = jnp.where(passed, self.target[edge], self.source[edge])
        area = jnp.where(moving, edge_area, s.goal)
        xy = jnp.where(moving[..., None], on_edge[..., :2], self.centers[s.goal][..., :2])
        rect = self.rects[area]
        xy = jnp.clip(xy, rect[..., :2], rect[..., 2:])
        position = jnp.concatenate([xy, self._height_at(area, xy)[..., None]], axis=-1)
        return s._replace(area=area, position=position)

    def _move(self, s: _State) -> _State:
        active = ~s.over & s.alive & (s.edge >= 0)
        progress = jnp.where(active, s.progress + TICK, s.progress)

        def pending(c: tuple[Any, Any, Any, Any, Any]) -> Any:
            edge, prog, act = c[0], c[1], c[4]
            return jnp.any(act & (prog >= self._duration(edge)))

        def advance(c: tuple[Any, Any, Any, Any, Any]) -> tuple[Any, Any, Any, Any, Any]:
            edge, prog, goal, _, act = c
            duration = self._duration(edge)
            over = act & (prog >= duration)
            prog = jnp.where(over, prog - duration, prog)
            reached = self.target[jnp.maximum(edge, 0)]
            follow = jnp.where(self.team_attacks, self.next_edge[s.route_stage, reached], -1)
            arrived = over & (follow < 0)
            edge = jnp.where(over, follow, edge)
            goal = jnp.where(arrived, reached, goal)
            prog = jnp.where(arrived, 0.0, prog)
            return edge, prog, goal, c[3], act & ~arrived

        edge, progress, goal, _, _ = jax.lax.while_loop(
            pending, advance, (s.edge, progress, s.goal, s.route_stage, active)
        )
        return self._place(s._replace(edge=edge, progress=progress, goal=goal))

    def _engage(self, s: _State, key: Any) -> _State:
        p = self.scenario.params
        candidates = self.vis[s.area[:, None], s.area[None, :]] & self.enemies
        candidates &= s.alive[:, None] & s.alive[None, :] & ~s.over
        visible_for = jnp.where(candidates, s.visible_for + TICK, 0.0)
        ready = candidates & (visible_for >= p.reaction_time - TICK / 2)
        delta = s.position[:, None, :] - s.position[None, :, :]
        distance = jnp.sqrt((delta**2).sum(axis=2))
        nearest = jnp.argmin(jnp.where(ready, distance, jnp.inf), axis=1)
        has = ready.any(axis=1)
        d = jnp.take_along_axis(distance, nearest[:, None], axis=1)[:, 0]
        rate = self.rate * self.shooter * self.target_by_area[s.area][nearest] / (1 + (d / self.half) ** 2)
        chance = jnp.where(has, 1 - jnp.exp(-rate * TICK), 0.0)
        shot = has & (jax.random.uniform(key, (self.count,)) < chance) & ~s.over
        hits = jnp.zeros(self.count, bool).at[nearest].max(shot)
        return s._replace(visible_for=visible_for, alive=s.alive & ~hits)

    def _rules(self, s: _State, tick: Any) -> _State:
        cfg = self.scenario.settings
        live = ~s.over
        in_zone = self.zone[s.stage][s.area] & s.alive
        attackers = (in_zone & self.team_attacks).sum()
        defenders = (in_zone & ~self.team_attacks).sum()
        n = jnp.minimum(attackers, cfg.speedup_max)
        capture_time = cfg.capture_time / (1 + cfg.speedup_rate * jnp.maximum(n - 1, 0))
        cache_step = jnp.where(attackers > 0, TICK / cfg.cache_destroy_time, -s.capture)
        zone_step = jnp.where(attackers == 0, -s.capture, jnp.where(defenders == 0, TICK / capture_time, 0.0))
        taking = live & self.has_objective[s.stage]
        capture = jnp.where(taking, s.capture + jnp.where(self.is_cache[s.stage], cache_step, zone_step), s.capture)
        taken = taking & (capture >= _EPS_DONE)
        last = s.stage == self.stages - 1
        stage_done = jnp.where(taken, s.stage_done.at[s.stage].set(tick), s.stage_done)
        win = taken & last
        advance = taken & ~last
        waves = jnp.where(
            advance, s.waves.at[0].add(cfg.wave_capture_increment).at[2].set(cfg.wave_count_defenders_per_obj), s.waves
        )
        stage = jnp.where(advance, s.stage + 1, s.stage)
        capture = jnp.where(taken, 0.0, capture)
        deadline = jnp.where(advance, tick + self.clock, s.deadline)
        timeout = live & ~win & (tick >= deadline)
        s = s._replace(
            stage=stage,
            capture=capture,
            stage_done=stage_done,
            waves=waves,
            outcome=jnp.where(win, 1, s.outcome),
            over=s.over | win | timeout,
            ended=jnp.where(win | timeout, tick, s.ended),
            deadline=deadline,
        )
        return self._waves(s)

    def _waves(self, s: _State) -> _State:
        cfg = self.scenario.settings
        dead = ~s.alive
        finale = s.stage == self.stages - 1
        revive = jnp.zeros(self.count, bool)
        area = s.goal
        waves = s.waves
        for side, members in ((0, self.team_attacks), (1, ~self.team_attacks)):
            ratio = (dead & members).sum() / members.sum()
            if side == 0:
                threshold = jnp.where(finale, cfg.wave_dpr_attackers_finale, cfg.wave_dpr_attackers)
                budget = waves[0] > 0
            else:
                threshold = jnp.where(finale, cfg.wave_dpr_defenders_finale, cfg.wave_dpr_defenders)
                budget = (waves[1] > 0) & (waves[2] > 0)
            size = self.place_count[s.stage, side]
            called = ~s.over & budget & (ratio > 0) & (ratio >= threshold - 1e-9) & (size > 0)
            who = dead & members & called
            rank = jnp.cumsum(dead & members) - 1
            chosen = self.places[s.stage, side, rank % jnp.maximum(size, 1)]
            revive |= who
            area = jnp.where(who, chosen, area)
            if side == 0:
                waves = jnp.where(called, waves.at[0].add(-1), waves)
            else:
                waves = jnp.where(called, waves.at[1].add(-1).at[2].add(-1), waves)
        s = s._replace(
            alive=s.alive | revive,
            edge=jnp.where(revive, -1, s.edge),
            progress=jnp.where(revive, 0.0, s.progress),
            goal=area,
            waves=waves,
        )
        return self._place(s)

    def _walk_orders(self, s: _State) -> _State:
        """Idle attackers set off for the active stage's objective."""
        first = self.next_edge[s.stage, s.area]
        go = ~s.over & s.alive & (s.edge < 0) & self.team_attacks & (first >= 0)
        return s._replace(
            edge=jnp.where(go, first, s.edge),
            progress=jnp.where(go, 0.0, s.progress),
            route_stage=jnp.where(go, s.stage, s.route_stage),
        )

    def _step(self, s: _State, tick: Any, round_key: Any) -> _State:
        s = self._move(s)
        s = self._engage(s, jax.random.fold_in(round_key, tick))
        s = self._rules(s, tick)
        s = self._walk_orders(s)
        seen = (s.visible_for > 0).any(axis=1)
        sanity = sanity_tick(
            self.sanity_tables,
            s.sanity,
            tick=tick,
            live=~s.over,
            alive=s.alive,
            position=s.position,
            area=s.area,
            seeing=seen,
            holding=~self.team_attacks,  # the scenario's defenders stand where they spawn
            stage=s.stage,
            progress=s.capture,
            stages_done=(s.stage_done >= 0).sum(),
        )
        s = s._replace(sanity=sanity)
        timeout = ~s.over & (tick >= self.ticks)
        return s._replace(over=s.over | timeout, ended=jnp.where(timeout, tick, s.ended))

    def _init(self) -> _State:
        count, f = self.count, jnp.float32
        waves = jnp.asarray(
            [
                self.scenario.settings.wave_count_attackers,
                self.scenario.settings.wave_count_defenders,
                self.scenario.settings.wave_count_defenders_per_obj,
            ],
            jnp.int32,
        )
        s = _State(
            edge=jnp.full(count, -1, jnp.int32),
            progress=jnp.zeros(count, f),
            goal=self.spawn,
            route_stage=jnp.zeros(count, jnp.int32),
            alive=jnp.ones(count, bool),
            area=self.spawn,
            position=jnp.zeros((count, 3), f),
            visible_for=jnp.zeros((count, count), f),
            over=jnp.asarray(False),
            ended=jnp.asarray(-1, jnp.int32),
            stage=jnp.asarray(0, jnp.int32),
            capture=jnp.asarray(0.0, f),
            outcome=jnp.asarray(0, jnp.int32),
            stage_done=jnp.full(self.stages, -1, jnp.int32),
            deadline=jnp.asarray(self.clock, jnp.int32),
            waves=waves,
            sanity={k: jnp.asarray(v) for k, v in sanity_init(count).items()},
        )
        return self._place(s)

    def _play(self, seed: Any, first_round: Any, rounds: int) -> tuple[Any, Any, Any, Any]:
        base = jax.random.PRNGKey(seed)
        keys = jax.vmap(lambda i: jax.random.fold_in(base, i))(first_round + jnp.arange(rounds))
        init = jax.vmap(lambda _: self._init())(jnp.arange(rounds))
        step = jax.vmap(self._step, in_axes=(0, None, 0))

        def body(carry: tuple[Any, Any]) -> tuple[Any, Any]:
            tick, s = carry
            tick = tick + 1
            return tick, step(s, tick, keys)

        def keep_going(carry: tuple[Any, Any]) -> Any:
            return ~jnp.all(carry[1].over)

        _, final = jax.lax.while_loop(keep_going, body, (jnp.asarray(0, jnp.int32), init))
        return final.outcome, final.ended, final.stage_done, final.sanity

    def play(self, *, seed: int, rounds: int, first_round: int = 0) -> RoundResults:
        """Play `rounds` rounds from round `first_round` of `seed`; blocks until the results are ready."""
        outcome, ended, done, sanity = self._run(seed, first_round, rounds=rounds)
        ended_at = np.where(np.asarray(ended) < 0, np.nan, np.asarray(ended, dtype=np.float64) * TICK)
        stage_done = np.where(np.asarray(done) < 0, np.nan, np.asarray(done, dtype=np.float64) * TICK)
        return RoundResults(np.asarray(outcome, dtype=np.int64), ended_at, stage_done, RoundFlags.of(sanity))


def play_jax(scenario: Scenario, *, seed: int, rounds: int, first_round: int = 0) -> RoundResults:
    return JaxSimulator(scenario).play(seed=seed, rounds=rounds, first_round=first_round)


__all__ = ["JaxSimulator", "play_jax"]
