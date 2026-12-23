"""What level 1's players feel and know of fires, by hand in NumPy: what `level1senses` is compared with."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim import deafness, firesight, level1senses, level1sight
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import FIRE, FIRE_KINDS, ticks
from mapgen.sim.fireperception import BEARING_NOISE, DISTANCE_NOISE, hearing_range
from mapgen.sim.healthbit import health_bit
from mapgen.sim.jaxbatch import peek
from mapgen.sim.launcher_flight import area_grid, area_under
from mapgen.sim.level1env import FIRE_SLOTS, HIT_QUARTER, MARK_SECONDS, Level1Env
from mapgen.sim.level1senses import FIRE_LOOK_STREAM
from mapgen.sim.limits import SHARE_DELAY
from tests.sim.items_by_hand import grenade_tables, in_view


class SensesByHand:
    """The readings of the players of `env`, with a memory of its own; what is not here comes from `env`."""

    def __init__(self, env: Level1Env) -> None:
        self.env = env
        self._flame_memory: dict[int, tuple[Any, Any]] = {}
        self._area_tables: tuple[Any, Any, Any] | None = None
        self._mark_tick = np.array(env.remembers["hit.tick"])
        self._mark_direction = np.array(env.remembers["hit.direction"])

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def _clear_of_smoke_and_flash(self, where: Any, stream: int) -> Any:
        env = self.env
        return np.asarray(
            level1sight.clear_of_smoke_and_flash(
                env._onlookers(),
                np.asarray(where, np.float32),
                None,
                int(env.batch.tick),
                stream=stream,
                past_smoke=True,
                looks=env._look_rules,
            )
        )

    def _fire_reading(
        self, team: int, players: np.ndarray[Any, Any], alive: np.ndarray[Any, Any], position: np.ndarray[Any, Any]
    ) -> dict[str, Any]:
        """The burning fires `players` see (`_sees_points`) or are told of by a teammate who
        has seen them for `SHARE_DELAY`, and the fires they hear (within the hearing range of the burning), the
        `FIRE_SLOTS` nearest of each. The age is the time since this player first saw or was told of the fire:
        never the time since it started, which would give the time it has left. What is heard gets a bearing and
        distance error that grows toward the edge of the hearing range, drawn once for each fire and listener."""
        hook, state = self._explosives, self.batch.state
        rounds, count = alive.shape
        if hook is None or not hook.fire_values:
            none = jnp.zeros((rounds, count, FIRE_SLOTS), jnp.float32)
            return {
                "flame_seen_position": jnp.zeros((rounds, count, FIRE_SLOTS, 3), jnp.float32),
                "flame_seen_ago": none,
                "flame_seen_known": none.astype(jnp.bool_),
                "flame_heard_bearing": none,
                "flame_heard_distance": none,
                "flame_heard_known": none.astype(jnp.bool_),
                "own_flames": jnp.zeros((rounds, count), jnp.float32),
            }
        values, tick = hook.fire_values, int(self.batch.tick)
        start, fire_area = (peek(state, k).reshape(rounds, -1) for k in ("fire_start", "fire_area"))
        centre = peek(state, "fire_center").reshape(rounds, -1, 3)
        # The fire kinds (`FIRE_KINDS`) have their own lifetime and sound level: pick each fire's by its kind.
        kind = peek(state, "fire_kind").reshape(rounds, -1)
        lifetime = np.asarray([ticks(values[k].lifetime) for k in FIRE_KINDS])[kind - FIRE]
        burning = (start >= 0) & (tick - start < lifetime)  # R x F
        looking = alive[:, :, None] & burning[:, None, :] & self._sees_fires(players, centre, fire_area, start, kind)
        first, told = self._fire_memory(team, looking, start, burning, tick)
        gap = (centre[:, None, :, :] - position[:, :, None, :]).astype(np.float32)  # R x L x F x 3
        distance = np.linalg.norm(gap, axis=-1)
        reaches = np.asarray([float(hearing_range(values[k].sound_db)) for k in FIRE_KINDS])
        reach_each = reaches[kind - FIRE]  # R x F
        hearing = deafness.hearing(np, state, tick)
        reach = reach_each[:, None, :] * hearing[:, players, None]
        live = burning[:, None, :] & alive[:, :, None]
        seen, heard = live & told, live & (distance <= reach) & (reach > 0.0)
        order_seen = np.argsort(np.where(seen, distance, np.inf), axis=-1, kind="stable")[..., :FIRE_SLOTS]
        order_heard = np.argsort(np.where(heard, distance, np.inf), axis=-1, kind="stable")[..., :FIRE_SLOTS]

        def pick(values_: np.ndarray[Any, Any], order: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
            index = order if values_.ndim == 3 else order[..., None]
            return np.take_along_axis(values_, np.broadcast_to(index, (*order.shape, *values_.shape[3:])), axis=2)

        seen_known, heard_known = pick(seen, order_seen), pick(heard, order_heard)
        age = np.maximum(tick - first, 0) * TICK * np.ones_like(distance)
        share = np.minimum(distance / np.maximum(reach, 1.0), 1.0)
        bearing_sigma = BEARING_NOISE[0] + (BEARING_NOISE[1] - BEARING_NOISE[0]) * share
        distance_sigma = DISTANCE_NOISE[0] + (DISTANCE_NOISE[1] - DISTANCE_NOISE[0]) * share
        off = self._habit("place_error")[players][None, :, None]
        bearing_sigma, distance_sigma = bearing_sigma * off, distance_sigma * off
        draws = self._fire_noise(team, start, (rounds, count, start.shape[1]))
        bearing = np.degrees(np.arctan2(gap[..., 1], gap[..., 0])) + bearing_sigma * draws[..., 0]
        heard_distance = np.maximum(distance * (1.0 + distance_sigma * draws[..., 1]), 0.0)

        def zero(values_: np.ndarray[Any, Any], known: np.ndarray[Any, Any]) -> Any:
            shape = known.shape + (1,) * (values_.ndim - known.ndim)
            return np.asarray(np.where(known.reshape(shape), values_, 0.0).astype(np.float32))

        return {
            "flame_seen_position": zero(pick(gap, order_seen), seen_known),
            "flame_seen_ago": zero(pick(age, order_seen), seen_known),
            "flame_seen_known": np.asarray(seen_known),
            "flame_heard_bearing": zero((pick(bearing, order_heard) + 180.0) % 360.0 - 180.0, heard_known),
            "flame_heard_distance": zero(pick(heard_distance, order_heard), heard_known),
            "flame_heard_known": np.asarray(heard_known),
            # The learner feels the flames on itself: how many burn now (`mapgen.sim.fire`).
            "own_flames": np.asarray((peek(state, "flame_until")[:, players] > tick).sum(axis=-1).astype(np.float32)),
        }

    def _sees_fires(self, players: np.ndarray[Any, Any], centre: Any, fire_area: Any, start: Any, kind: Any) -> Any:
        """R x P x F: which of `players` see each fire: the exact line from the eye to any of its flame points
        (`firesight.FLAME_POINTS`, spread over the radius it has now, at the heights `FLAME_ENDS`) is clear, and that
        point is in the view. Without the sight grid the areas decide: a point is judged by the area under it, or by
        the fire's own where there is none."""
        hook, _ = self._grenade_hook()
        tick = int(self.batch.tick)
        table = [
            np.asarray(getattr(hook, name))
            for name in ("_fire_ticks", "_fire_spread", "_fire_start_radius", "_fire_radius")
        ]
        burning, radius = firesight.fire_extent(np, tick, start, kind, *table)  # R x F
        rounds, fires = start.shape
        offsets = firesight.flame_offsets()
        points = np.broadcast_to(centre[:, :, None, :], (rounds, fires, len(offsets), 3)).copy()
        points[..., :2] += radius[:, :, None, None] * offsets[None, None]
        # Smoke and flash judge the fire as a whole, by its centre.
        passes = self._clear_of_smoke_and_flash(np.asarray(centre), FIRE_LOOK_STREAM)[:, players]
        rises = np.asarray(firesight.FLAME_ENDS)
        ends = np.repeat(points[:, :, :, None, :], len(rises), axis=3)
        ends[..., 2] += rises
        ends = ends.reshape(rounds, -1, 3)  # R x F * E x 3, E ends to a fire
        inside = in_view(self.env, ends)[:, players].reshape(rounds, len(players), fires, -1)
        passes = passes[..., None] & inside
        wanted = np.zeros((rounds, len(self.batch.team), ends.shape[1]), bool)
        wanted[:, players] = (passes & burning[:, None, :, None]).reshape(rounds, len(players), -1)
        wanted &= peek(self.batch.state, "alive")[:, :, None]
        clear = self.batch.eyes_to_floor(ends, wanted, above=0.0)
        if clear is not None:
            return clear[:, players].reshape(inside.shape).any(-1)
        rects, heights, grid = self._area_lookup()
        under, covered, _ = area_under(np, points.reshape(-1, 3).astype(np.float64), rects, heights, grid)
        areas = np.where(
            covered.reshape(points.shape[:3]), under.reshape(points.shape[:3]), np.asarray(fire_area)[:, :, None]
        )
        areas[:, :, 0] = fire_area  # the centre is always judged by the fire's own area
        sight = grenade_tables(hook)["sight"]
        mine = peek(self.batch.state, "area_index")[:, players]  # R x P
        theirs = areas.reshape(rounds, 1, fires, len(offsets))
        in_sight = sight[mine[:, :, None, None], theirs] | (mine[:, :, None, None] == theirs)
        return (in_sight & passes[..., :: len(rises)]).any(-1)

    def _area_lookup(self) -> tuple[Any, Any, Any]:
        """The area rectangles, floor heights and cell grid that find the nav area under a point (`area_under`)."""
        if self._area_tables is None:
            g = self.batch.geometry
            self._area_tables = (
                np.asarray(g.rects, np.float64),
                np.asarray(g.heights, np.float64),
                area_grid(g.rects),
            )
        return self._area_tables

    def _fire_memory(self, team: int, looking: Any, start: Any, burning: Any, tick: int) -> tuple[Any, Any]:
        """R x P x F ticks and bools: when each player first saw or was told of each fire, and whether it knows it
        now. A fire in the same place of a ring after an older one is a new fire (its start tick differs), so the
        memory of the old one is dropped. A teammate who has seen a fire for `SHARE_DELAY` tells the others."""
        memory = self._flame_memory.get(team)
        if memory is None or memory[1].shape != looking.shape:
            memory = (np.zeros(looking.shape, np.int64), np.full(looking.shape, -1, np.int64))
        first, tag = memory
        mine = start[:, None, :]
        valid = (tag == mine) & (mine >= 0)
        first = np.where(looking & ~valid, tick, first)
        tag = np.where(valid | looking, mine, -1)
        self._flame_memory[team] = (first, tag)
        own = tag == start[:, None, :]
        callers = np.flatnonzero(np.asarray(self.batch.team) == team)
        delay = np.rint(SHARE_DELAY * self._habit("callout_delay")[callers] / TICK).astype(np.int64)[
            None, None, :, None
        ]
        count = own.shape[1]
        others = ~np.eye(count, dtype=bool)[None, :, :, None]
        told_at = np.where(others & own[:, None, :, :], first[:, None, :, :] + delay, np.iinfo(np.int64).max)
        told_first = told_at.min(axis=2)  # R x P x F: the earliest a teammate passes it on
        told = (told_first <= tick) & burning[:, None, :]
        known_first = np.where(own, np.minimum(first, told_first), told_first)
        return known_first, (own | told) & burning[:, None, :]

    def _fire_noise(self, team: int, start: Any, shape: tuple[int, int, int]) -> np.ndarray[Any, Any]:
        """R x P x F x 2: the draws are an input of the comparison, so they are those of the device."""
        return np.asarray(level1senses.fire_noise(self.env.remembers["fire.key"], team, jnp.asarray(start), shape[1]))

    def _note_marks(self) -> None:
        """Fix the direction of each new hit mark: the quarter of the view it came from, as the player saw it at the
        hit, turned into the map frame. A mark does not follow the player's later turns and steps."""
        state = self.batch.state
        hit_tick = peek(state, "blast_hit_tick")
        new = (hit_tick >= 0) & (hit_tick != self._mark_tick)
        if new.any():
            gap = np.where(new[..., None], peek(state, "blast_from") - peek(state, "positions"), 0.0)
            view = np.degrees(np.asarray(peek(self.batch.hook_state[0], "perceived.view_yaw"), np.float64))
            off = (np.degrees(np.arctan2(gap[..., 1], gap[..., 0])) - view + 180.0) % 360.0 - 180.0
            side = np.where(np.abs(off) <= HIT_QUARTER, 0.0, np.copysign(90.0, off))
            side = np.where(np.abs(off) >= 180.0 - HIT_QUARTER, 180.0, side)
            bearing = np.radians(view + side)
            self._mark_direction = np.where(
                new[..., None], np.stack([np.cos(bearing), np.sin(bearing)], axis=-1), self._mark_direction
            )
        self._mark_tick = hit_tick.copy()

    def _hit_reading(self, players: np.ndarray[Any, Any], alive: np.ndarray[Any, Any]) -> dict[str, Any]:
        """The direction the last hit on each of `players` came from, and how long ago, while its mark is on the
        screen."""
        self._note_marks()
        hit_tick = self._mark_tick[:, players]
        ago = (int(self.batch.tick) - hit_tick) * TICK
        shown = alive & (hit_tick >= 0) & (ago <= MARK_SECONDS + 1e-6)
        direction = np.where(shown[..., None], self._mark_direction[:, players], 0.0).astype(np.float32)
        return {
            "hit_direction": np.asarray(direction),
            "hit_ago": np.asarray(np.where(shown, ago, 0.0).astype(np.float32)),
        }

    def _health_reading(self, players: np.ndarray[Any, Any], alive: np.ndarray[Any, Any]) -> dict[str, Any]:
        """The health bit of `players` (`mapgen.sim.healthbit`), and the seconds since the last hit while its flash
        lasts (else 0)."""
        state = self.batch.state
        belief = health_bit(np, peek(state, "health"))
        if self.config.health_noise is None:
            age = np.zeros(belief[:, players].shape, np.float32)
        else:
            own = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
            since = peek(own, "health_age")[:, players].astype(np.float32)
            # The flash is the only sign of a hit: once it fades the reading is 0.
            age = np.where(since <= self.config.health_noise.flash + 1e-6, since, 0.0).astype(np.float32)
        health = np.where(alive, np.clip(belief[:, players], 0.0, 100.0), 0.0).astype(np.float32)
        return {"health": np.asarray(health), "health_age": np.asarray(age)}

    def _own_deaf(self, players: np.ndarray[Any, Any]) -> dict[str, Any]:
        """R x L: how deaf each of `players` is now, 0 to 1."""
        hears = deafness.hearing(np, self.batch.state, int(self.batch.tick))
        return {"own_deaf": np.asarray(1.0 - hears[:, players])}
