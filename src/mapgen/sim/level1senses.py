"""What level 1's players feel and what they know of fires, as functions on the device: their health, the marks of the
hits on them, their deafness, and the fires they see, are told of and hear.

`body` and `fires` are compiled for all rounds at once and go with what they remember: entries `hit.*` and
`fire.TEAM.*` of the memory (`mapgen.sim.level1memory`), rounds first.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import deafness, drowning, firesight, floorsight, level1sight
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import FIRE
from mapgen.sim.fireperception import BEARING_NOISE, DISTANCE_NOISE, FIELD_OF_VIEW
from mapgen.sim.healthbit import health_bit
from mapgen.sim.launcher_flight import area_under
from mapgen.sim.settings import HABITS

FIRE_LOOK_STREAM: Final = 0x10_000D  # the draws of who makes a fire out
NOBODY_TOLD: Final = np.iinfo(np.int32).max
CORE_KEYS: Final = (
    *("alive", "health", "positions", "area_index", "breaking_taken", "under_water", "flame_until"),
    *("blast_hit_tick", "blast_from", "fire_start", "fire_area", "fire_center", "fire_kind", "fire_row"),
    *deafness.KEYS,
)


class Rules(NamedTuple):
    """What is compiled in: the same for every round and team."""

    looks: level1sight.Looks
    flash: float | None  # the seconds the health bit flashes after a hit; None: no flash is read
    mark_seconds: float
    quarter: float  # degrees: half the width of the quarter of the view that a hit mark names
    ranges: tuple[float, ...]  # units at which each fire kind is heard
    share_ticks: float  # after how many ticks a teammate passes a fire on
    slots: int


class Tables(NamedTuple):
    """What the map gives, the same for every round."""

    extent: tuple[Any, ...]  # `firesight.fire_extent`: lifetime, spread, first radius and radius by row
    grid: Any  # the sight field; None without walls
    boards: Any
    sight: Any  # areas x areas
    under: tuple[Any, ...]  # `area_under`: rectangles, heights and grid of the areas


def setup(rounds: int, agents: int, *, teams: Mapping[int, int], fires: int, seed: int) -> dict[str, Any]:
    """The entries before the first tick. `teams` gives the size of each team, `fires` the places of the fires of a
    round (0: none is played)."""
    state: dict[str, Any] = {
        "hit.tick": jnp.full((rounds, agents), -1, jnp.int32),
        "hit.direction": jnp.zeros((rounds, agents, 2), jnp.float32),
    }
    if fires:
        key = jax.random.PRNGKey(seed)
        state["fire.key"] = jax.vmap(lambda r: jax.random.fold_in(key, r))(jnp.arange(rounds))
        for team, size in teams.items():
            state[f"fire.{team}.first"] = jnp.zeros((rounds, size, fires), jnp.int32)
            state[f"fire.{team}.tag"] = jnp.full((rounds, size, fires), -1, jnp.int32)
    return state


def _marks(rules: Rules, memory: Any, core: Any, yaw: Any) -> dict[str, Any]:
    hit = core["blast_hit_tick"]
    new = (hit >= 0) & (hit != memory["hit.tick"])
    gap = core["blast_from"] - core["positions"]
    view = jnp.degrees(yaw)
    off = (jnp.degrees(jnp.arctan2(gap[..., 1], gap[..., 0])) - view + 180.0) % 360.0 - 180.0
    side = jnp.where(jnp.abs(off) <= rules.quarter, 0.0, jnp.copysign(90.0, off))
    side = jnp.where(jnp.abs(off) >= 180.0 - rules.quarter, 180.0, side)
    bearing = jnp.radians(view + side)
    direction = jnp.stack([jnp.cos(bearing), jnp.sin(bearing)], axis=-1)
    return {
        "hit.tick": hit.astype(jnp.int32),
        "hit.direction": jnp.where(new[..., None], direction, memory["hit.direction"]).astype(jnp.float32),
    }


@functools.partial(jax.jit, static_argnames=("rules",))
def note_marks(rules: Rules, memory: Any, core: Any, yaw: Any) -> dict[str, Any]:
    """`memory` with the direction of each new hit mark: the quarter of the view the hit came from, as the player saw it
    at the hit, turned into the map frame. A mark does not follow the player's later turns and steps. `yaw` is R x A,
    radians."""
    return {**memory, **_marks(rules, memory, core, yaw)}


@functools.partial(jax.jit, static_argnames=("rules",))
def body(
    rules: Rules, players: Any, memory: Any, core: Any, *, yaw: Any, hit_age: Any, tick: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """What each of `players` (L) feels, R x L rows, and the memory after it (`note_marks`): the health bit
    (`mapgen.sim.healthbit`) and the seconds since the last hit while its flash lasts, else 0 (`hit_age`, R x A: the
    seconds since it; None without a flash); the direction the last hit came from and how long ago, while its mark is on
    the screen; and how deaf the player is, 0 to 1."""
    memory = {**memory, **_marks(rules, memory, core, yaw)}
    alive = core["alive"][:, players]
    belief = jnp.clip(health_bit(jnp, core["health"])[:, players], 0.0, 100.0)
    since = jnp.zeros(belief.shape, jnp.float32) if hit_age is None else hit_age[:, players].astype(jnp.float32)
    if rules.flash is not None:
        # The flash is the only sign of a hit: once it fades the reading is 0.
        since = jnp.where(since <= rules.flash + 1e-6, since, 0.0)
    hit = memory["hit.tick"][:, players]
    ago = tick - hit
    shown = alive & (hit >= 0) & (ago <= int((rules.mark_seconds + 1e-6) / TICK))
    felt = {
        "health": jnp.where(alive, belief, 0.0).astype(jnp.float32),
        "health_age": since,
        "hit_direction": jnp.where(shown[..., None], memory["hit.direction"][:, players], 0.0),
        "hit_ago": jnp.where(shown, ago * TICK, 0.0).astype(jnp.float32),
    }
    hears = deafness.hearing(jnp, core, tick)
    if hears is not None:
        felt["own_deaf"] = 1.0 - hears[:, players]
    return felt, memory


def in_view(where: Any, positions: Any, yaw: Any) -> Any:
    """`grenadeperception.in_view` on the device, with `yaw` in radians."""
    delta = where[:, None, :, :2] - positions[:, :, None, :2]
    bearing = jnp.degrees(jnp.arctan2(delta[..., 1], delta[..., 0]))
    off = jnp.abs((bearing - jnp.degrees(yaw)[:, :, None] + 180.0) % 360.0 - 180.0)
    return (off <= FIELD_OF_VIEW / 2) | (delta == 0.0).all(axis=-1)


class _Fires(NamedTuple):
    """The fires of every round, R x F."""

    start: Any
    area: Any
    kind: Any
    row: Any  # the row of each fire's values (`jaxexplosives`): its item's, else its kind's
    centre: Any  # x 3


def _sees(
    rules: Rules, tables: Tables, fires: _Fires, players: Any, *, core: Any, who: level1sight.Onlookers, tick: Any
) -> Any:
    """R x P x F: which of `players` see each fire: the exact line from the eye to any of its flame points
    (`firesight.FLAME_POINTS`, spread over the radius it has now, at the heights `FLAME_ENDS`) is clear, and that
    point is in the view. Without the sight grid the areas decide: a point is judged by the area under it, or by
    the fire's own where there is none."""
    burning, radius = firesight.fire_extent(jnp, tick, fires.start, fires.row, *tables.extent)
    rounds, count = fires.start.shape
    offsets = jnp.asarray(firesight.flame_offsets(), jnp.float32)
    flat = fires.centre[:, :, None, :2] + radius[:, :, None, None] * offsets
    points = jnp.concatenate(
        [flat, jnp.broadcast_to(fires.centre[:, :, None, 2:], (*flat.shape[:3], 1))], axis=-1
    )  # R x F x offsets x 3
    rises = jnp.asarray(firesight.FLAME_ENDS, jnp.float32)
    lift = jnp.stack([jnp.zeros_like(rises), jnp.zeros_like(rises), rises], axis=-1)
    ends = (points[:, :, :, None] + lift).reshape(rounds, -1, 3)  # E ends to a fire
    # Smoke and flash judge the fire as a whole, by its centre.
    passes = level1sight.clear_of_smoke_and_flash(
        who, fires.centre, None, tick, stream=FIRE_LOOK_STREAM, past_smoke=True, looks=rules.looks
    )[:, players]
    shape = (rounds, players.shape[0], count, points.shape[2] * rises.shape[0])
    inside = jnp.ones(shape, bool)
    if who.view_yaw is not None:
        inside = in_view(ends, core["positions"][:, players], who.view_yaw[:, players]).reshape(shape)
    passes = passes[..., None] & inside
    alive = core["alive"][:, players]
    if tables.grid is not None:
        wanted = passes & burning[:, None, :, None] & alive[:, :, None, None]
        clear = floorsight.wanted_lines(
            tables.grid,
            tables.boards,
            eyes=who.eyes[:, players],
            ends=ends,
            wanted=wanted.reshape(*shape[:2], -1),
            taken=core.get("breaking_taken"),
        )
        return clear.reshape(shape).any(-1)
    under, covered, _ = area_under(jnp, points.reshape(-1, 3), *tables.under)
    areas = jnp.where(covered, under, jnp.broadcast_to(fires.area[..., None], points.shape[:3]).reshape(-1))
    # The centre is always judged by the fire's own area.
    areas = areas.reshape(points.shape[:3]).at[:, :, 0].set(fires.area)
    mine = core["area_index"][:, players][:, :, None, None]
    sees = tables.sight[mine, areas[:, None]] | (mine == areas[:, None])
    return (sees & passes[..., :: rises.shape[0]]).any(-1)


def _known(
    rules: Rules, memory: Any, name: str, *, looking: Any, start: Any, burning: Any, delay: Any, tick: Any
) -> tuple[Any, Any, dict[str, Any]]:
    """R x P x F ticks and bools: when each player first saw or was told of each fire, and whether it knows it now. A
    fire in the place of an older one is a new fire (its start tick differs), so the memory of the old one is dropped. A
    teammate tells the others of a fire it has seen for its `delay` (P, ticks)."""
    first, tag = memory[f"{name}.first"], memory[f"{name}.tag"]
    mine = start[:, None, :]
    valid = (tag == mine) & (mine >= 0)
    first = jnp.where(looking & ~valid, tick, first).astype(jnp.int32)
    tag = jnp.where(valid | looking, mine, -1).astype(jnp.int32)
    own = tag == mine
    others = ~jnp.eye(delay.shape[0], dtype=bool)[None, :, :, None]
    told_at = jnp.where(others & own[:, None], first[:, None] + delay[:, None], NOBODY_TOLD)
    told_first = told_at.min(axis=2)  # R x P x F: the earliest a teammate passes it on
    told = told_first <= tick
    known_first = jnp.where(own, jnp.minimum(first, told_first), told_first)
    return known_first, (own | told) & burning[:, None, :], {f"{name}.first": first, f"{name}.tag": tag}


def fire_noise(key: Any, team: int, start: Any, listeners: int) -> Any:
    """R x P x F x 2 standard normal draws for the noise of a heard fire, by the round's `key`, the team, the start tick
    of the fire and its place: the draws of a fire and a listener never change while it burns."""

    def one(k: Any, begun: Any, place: Any) -> Any:
        k = jax.random.fold_in(jax.random.fold_in(jax.random.fold_in(k, team), begun), place)
        return jax.random.normal(k, (listeners, 2), jnp.float32)

    of_round = jax.vmap(one, in_axes=(None, 0, 0), out_axes=1)
    return jax.vmap(of_round, in_axes=(0, 0, None))(key, start.astype(jnp.uint32), jnp.arange(start.shape[1]))


@functools.partial(jax.jit, static_argnames=("rules", "team"))
def fires(
    rules: Rules,
    team: int,
    tables: Tables,
    seats: tuple[Any, Any],
    *,
    memory: Any,
    core: Any,
    who: level1sight.Onlookers,
    tick: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The burning fires that the players of `team` see or are told of by a teammate, and those they hear (within the
    hearing range of the burning), the nearest `slots` of each, and the memory after it. The age is the time since this
    player first saw or was told of the fire: never the time since it started, which would give the time it has left.
    What is heard gets a bearing and distance error that grows toward the edge of the hearing range, drawn once for each
    fire and listener. `seats` are the players (P) and the habits of all agents."""
    players, habits = seats
    rounds = core["alive"].shape[0]
    held = firesight.value_rows(jnp, core["fire_row"], core["fire_kind"])
    row = _Fires(
        *(a.reshape(rounds, -1) for a in (core["fire_start"], core["fire_area"], core["fire_kind"], held)),
        core["fire_center"].reshape(rounds, -1, 3),
    )
    alive, position = core["alive"][:, players], core["positions"][:, players]
    burning = (row.start >= 0) & (tick - row.start < tables.extent[0][row.row])
    live = burning[:, None, :] & alive[:, :, None]
    looking = live & _sees(rules, tables, row, players, core=core, who=who, tick=tick)
    late = jnp.rint(rules.share_ticks * habits[players, HABITS.index("callout_delay")]).astype(jnp.int32)
    first, told, kept = _known(
        rules, memory, f"fire.{team}", looking=looking, start=row.start, burning=burning, delay=late, tick=tick
    )
    gap = row.centre[:, None] - position[:, :, None]  # R x P x F x 3
    distance = jnp.linalg.norm(gap, axis=-1)
    hearing = deafness.hearing(jnp, core, tick)[:, players, None]
    reach = jnp.asarray(rules.ranges, jnp.float32)[row.kind - FIRE][:, None, :] * hearing
    seen, heard = live & told, live & (distance <= reach) & (reach > 0.0)
    order_seen = jnp.argsort(jnp.where(seen, distance, jnp.inf), axis=-1, stable=True)[..., : rules.slots]
    order_heard = jnp.argsort(jnp.where(heard, distance, jnp.inf), axis=-1, stable=True)[..., : rules.slots]
    share = jnp.minimum(distance / jnp.maximum(reach, 1.0), 1.0)
    off = habits[players, HABITS.index("place_error")][None, :, None]
    noise = fire_noise(memory["fire.key"], team, row.start, players.shape[0])
    bearing_off = (BEARING_NOISE[0] + (BEARING_NOISE[1] - BEARING_NOISE[0]) * share) * off * noise[..., 0]
    distance_off = (DISTANCE_NOISE[0] + (DISTANCE_NOISE[1] - DISTANCE_NOISE[0]) * share) * off * noise[..., 1]
    bearing = jnp.degrees(jnp.arctan2(gap[..., 1], gap[..., 0])) + bearing_off

    def pick(values: Any, order: Any, known: Any) -> Any:
        """The `values` of the fires of `order`, 0 where there is none."""
        more = (1,) * (values.ndim - 3)
        found = jnp.take_along_axis(values, order.reshape(order.shape + more), axis=2)
        return jnp.where(known.reshape(known.shape + more), found, 0.0).astype(jnp.float32)

    seen_known = jnp.take_along_axis(seen, order_seen, axis=2)
    heard_known = jnp.take_along_axis(heard, order_heard, axis=2)
    age = jnp.maximum(tick - first, 0) * TICK
    reading = {
        "flame_seen_position": pick(gap, order_seen, seen_known),
        "flame_seen_ago": pick(age, order_seen, seen_known),
        "flame_seen_known": seen_known,
        "flame_heard_bearing": pick((bearing + 180.0) % 360.0 - 180.0, order_heard, heard_known),
        "flame_heard_distance": pick(jnp.maximum(distance * (1.0 + distance_off), 0.0), order_heard, heard_known),
        "flame_heard_known": heard_known,
        # The player feels the flames on itself: how many burn now (`mapgen.sim.fire`).
        "own_flames": (core["flame_until"][:, players] > tick).sum(axis=-1).astype(jnp.float32),
    }
    return reading, {**memory, **kept}


def no_fires(rounds: int, count: int, slots: int) -> dict[str, Any]:
    """The reading of `fires` in a stage without fire."""
    none = jnp.zeros((rounds, count, slots), jnp.float32)
    return {
        "flame_seen_position": jnp.zeros((rounds, count, slots, 3), jnp.float32),
        "flame_seen_ago": none,
        "flame_seen_known": none.astype(jnp.bool_),
        "flame_heard_bearing": none,
        "flame_heard_distance": none,
        "flame_heard_known": none.astype(jnp.bool_),
        "own_flames": jnp.zeros((rounds, count), jnp.float32),
    }


@jax.jit
def air_used(under: Any, players: Any) -> Any:
    """R x L: `drowning.air_used` of `players`, from every agent's seconds under water."""
    return drowning.air_used(jnp, under[:, players]).astype(jnp.float32)


__all__ = [
    "CORE_KEYS",
    "Rules",
    "Tables",
    "air_used",
    "body",
    "fire_noise",
    "fires",
    "in_view",
    "no_fires",
    "note_marks",
    "setup",
]
