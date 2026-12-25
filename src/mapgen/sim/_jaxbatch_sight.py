"""Sight, obscurants, shots, turns, stepping and loop-compilation helpers for `JaxBatch`."""

from __future__ import annotations

import functools
import itertools
import time
from collections.abc import (
    Callable,
    Hashable,
    Iterable,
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
import networkx as nx
import numpy as np

from mapgen.sim import (
    breakage,
    bullet_pierce,
    deafness,
    fireperception,
    foliage,
    stepperception,
    weaponlights,
)
from mapgen.sim import (
    glare as glare_module,
)
from mapgen.sim._jaxbatch_runtime import (
    _CHEST,
    _EYE_KEYS,
    FLOOR_LINES,
    LONGEST_SHOT,
    TIME_DIGITS,
    WALL_ANGLE,
    WALL_LINES,
    DeviceState,
    JaxHook,
    MemoryHook,
    State,
    _apart,
    _bound,
    _BoundStatic,
    _cache_lock,
    _clear_eyes,
    _core_probe,
    _device_inputs,
    _every_eye,
    _facade_attr,
    _flash_peak,
    _jit_floor_lines,
    _jit_loop,
    _kept,
    _per_viewer,
    _Place,
    _row_of,
    _row_size,
    _shapes,
    _split_row,
    _time,
    _trace_key,
    _traces,
    as_held,
    device_tree,
    eyes_of,
    keep_loop,
    peek,
    show_together,
    to_host,
)
from mapgen.sim._jaxbatch_together import _logged_compile
from mapgen.sim.constants import (
    FULL_HEALTH,
    SCHEMA_NAME,
    SCHEMA_VERSION,
    TICK,
)
from mapgen.sim.explosive_use import (
    TURN_FIGHT,
    TURN_HIT,
    TURN_LOST,
    TURN_RANGE,
    TURN_SHOT,
    VIEW_MEMORY,
)
from mapgen.sim.fireperception import open_point
from mapgen.sim.firesight import (
    fire_extent,
    value_rows,
)
from mapgen.sim.map import Movement
from mapgen.sim.settings import (
    Darkness,
    Glare,
)
from mapgen.sim.sight import (
    ATTACK_CONE,
    IDLE_CONE,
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
from mapgen.sim.sightfield import RISE

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch


def _jb_eyes(self: JaxBatch) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Each agent's eye at the batch's tick, R x A x 3, at the height of its stance."""
    return np.asarray(self.eyes_held())


def _jb_eyes_held(self: JaxBatch) -> Any:
    """`eyes`, left on the device."""
    return _every_eye({k: as_held(self.state, k) for k in _EYE_KEYS if k in self.state})


def _jb__eyes(self: JaxBatch, s: State) -> Any:
    """A x 3: each agent's eye (`eyes_of`)."""
    return eyes_of(s)


@staticmethod
def _jb__looks(s: State) -> Any:
    """A x 2: the yaw and pitch (degrees) that each agent's view cone is around: its view and the aim punch of its
    gun, which moves the eyes of a bot of the game and the picture of a player."""
    return s["view"].at[:, 1].add(s.get("aim_punch", 0.0) + s.get("screen_punch", 0.0))


def _jb__lines_of_sight(self: JaxBatch, s: State, tick: Any) -> tuple[Any, Any, Any]:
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


def _jb_ahead(self: JaxBatch, s: State) -> Any:
    """A x A: whether the row's view cone holds the column. A bot without a view looks to all sides."""
    if "view" not in s:
        return jnp.ones((s["alive"].shape[0],) * 2, jnp.bool_)
    return in_cone(self._looks(s), s["view_cone"], self._eyes(s))


def _jb__obscurants(self: JaxBatch, s: State, tick: Any) -> Obscurants:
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


def _jb__viewers(self: JaxBatch, s: State) -> Viewers:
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


def _jb__dark_share(self: JaxBatch, s: State, glare: Glare | None, dark: Darkness) -> Any:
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


def _jb__lit(self: JaxBatch, glare: Glare) -> Any:
    """A: who has a lit flashlight. A number past the last agent (an exam may seat fewer) has none."""
    lit = np.zeros(len(self.agents), bool)
    lit[[a for a in glare.lit if a < len(self.agents)]] = True
    return jnp.asarray(lit)


def _jb__dazzled(self: JaxBatch, s: State, glare: Glare) -> Any:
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


def _jb_shot_lines(self: JaxBatch, s: State) -> Any:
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


def _jb_reads_walls(self: JaxBatch) -> bool:
    """Whether a wall between two agents can take a part of a round: the map has a field with materials."""
    return self._wall_materials is not None and self._wall_grid is not None


def _jb_shot_walls(self: JaxBatch, s: State, lines: Any, off: Any) -> Any:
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


def _jb__panes_read(self: JaxBatch, s: State, power: Any, off: Any) -> Any:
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


def _jb__solids_read(self: JaxBatch, s: State, power: Any, off: Any, asked: Any, *, shut: bool) -> Any:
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


def _jb_shot_end(self: JaxBatch, s: State, target: Any, line: Any) -> Any:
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


def _jb_pair_sight(self: JaxBatch, s: State, tick: Any) -> Any:
    """A x A: the pairs of living agents, of any team, where the row sees the column this tick."""
    return self._lines_of_sight(s, tick)[2]


def _jb_teammate_sight(self: JaxBatch, s: State, tick: Any) -> Any:
    """A x A: the teammates each agent sees, by the test that gives the enemies it sees; never itself."""
    mates = ~self._enemies & ~jnp.eye(self._enemies.shape[0], dtype=jnp.bool_)
    return self._lines_of_sight(s, tick)[2] & mates


def _jb_point_sight(self: JaxBatch, s: State, points: Any, areas: Any, tick: Any) -> Any:
    """A x S: the agents that see each of `points` (S x 3, in the areas `areas`) this tick, by the walls, the eye
    line, the smoke and the plants that decide which players they see."""
    return self.through_smoke(s, points, self.no_wall(s, points, areas), tick)


def _jb_through_smoke(self: JaxBatch, s: State, points: Any, clear: Any, tick: Any) -> Any:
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


def _jb__nothing_broken(self: JaxBatch, rounds: int) -> State:
    """The state of the map's breakables at the start of a round: the damage that each has taken
    (`breakage.broken`), rounds x D. Empty when nothing on the map breaks."""
    if self._breaking is None:
        return {}
    return {"breaking_taken": np.zeros((rounds, self._breaking.health.shape[1]), dtype=np.float32)}


def _jb_breaking(self: JaxBatch) -> breakage.Breakables | None:
    """What breaks on the map (`mapgen.sim.breakage`), None when nothing does."""
    return self._breaking


def _jb_falling(self: JaxBatch, stages: Sequence[Any]) -> Any:
    """`breakage.fallen_at` of the map for a round of these `stages`; None when nothing on the map breaks."""
    if self._breaking is None:
        return None
    return jnp.asarray(breakage.fallen_at(np.asarray(self._breaking.falls[0]), self._places_of_map, stages))


def _jb_broken(self: JaxBatch, s: State) -> Any:
    """D: how far each breakable of the map is out of the way in the round (`breakage.opening`), for the moves of
    the bots; None when nothing on it breaks."""
    return None if self._breaking is None else breakage.opening(self._breaking, 0, s["breaking_taken"])


def _jb__shots_break(self: JaxBatch, s: State, targets: Any, reach: Any) -> State:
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


def _jb__past_boards(self: JaxBatch, s: State, eyes: Any, points: Any, grid: Any) -> Any:
    """A x S: the line from each of `eyes` to each of `points` is open in the field `grid` because a board on it
    broke (`breakage.past_boards`)."""
    if self._breaking is None or grid is None:
        return jnp.zeros((), jnp.bool_)
    table, taken = self._breaking, s["breaking_taken"]

    def past(eye: Any, point: Any) -> Any:
        return breakage.past_boards(table, 0, taken, eye, point, grid)

    return jax.vmap(lambda eye: jax.vmap(lambda point: past(eye, point))(points))(eyes)


def _jb_muffled(self: JaxBatch, s: State, points: Any, areas: Any) -> Any:
    """A x S: a wall or a pane is between the eyes of each agent and each of `points`, which makes a sound from
    there quieter. A fence or a grate does not."""
    return ~self.no_wall(s, points, areas, glass=True)


def _jb_no_wall(self: JaxBatch, s: State, points: Any, areas: Any, *, glass: bool = False) -> Any:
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
            lambda viewer: jax.vmap(lambda area, point: grid_seen(sight, bounds, viewer, area, point))(areas, points)
        )(viewers)
        clear = clear | (viewers[:, None] == areas[None, :])  # nothing of an area hides one part from another
    return clear


def _jb_eyes_to_floor(
    self: JaxBatch, points: Any, wanted: Any = None, *, above: float = RISE
) -> np.ndarray[Any, Any] | None:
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


def _jb__sight(self: JaxBatch, s: State, tick: Any) -> tuple[State, Any]:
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


def _jb__turns(self: JaxBatch, s: State, line: Any, sight: Any, tick: Any) -> State:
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


def _jb__sense(self: JaxBatch, s: State, tick: Any, passes: int | None = None) -> tuple[State, Any, Any]:
    """Mark the new lives, move (see `_move` for `passes` and the flag it returns), then look."""
    moved, left = self._move(self._mark_new_lives(s), tick, passes)
    s, sight = self._sight(moved, tick)
    return s, sight, left


@staticmethod
def _jb__mark_new_lives(s: State) -> State:
    """The state with ``respawned``: who respawned since the last tick began. This is the only place that decides
    it, so every hook of the tick renews the same agents."""
    return {**s, "respawned": s["respawns"] != s["lives"], "lives": s["respawns"]}


def _jb__hook_fn(self: JaxBatch, i: int) -> Callable[..., tuple[State, State]]:
    hook = self.hooks[i]
    assert isinstance(hook, JaxHook)

    def run(core: State, own: State, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        # One split a tick gives every hook its key; XLA computes it once for all of them.
        tick_key = jax.random.split(jax.random.fold_in(key, tick), self._playing)[i]
        return hook.tick(self, core, own, sight=sight, key=tick_key, tick=tick)

    return run


def _jb__joined_fn(self: JaxBatch, i: int) -> Callable[..., tuple[State, list[State]]]:
    """Hook `i` and the one after it, in one step."""
    first, second = self._hook_fn(i), self._hook_fn(i + 1)

    def run(core: State, owns: list[State], sight: Any, key: Any, tick: Any) -> tuple[State, list[State]]:
        core, one = first(core, owns[0], sight, key, tick)
        core, two = second(core, owns[1], sight, key, tick)
        return core, [one, two]

    return run


def _jb__before(self: JaxBatch, core: State, owns: list[State], tick: Any) -> tuple[State, list[State]]:
    """The core and hook states with what the memories do ahead of a tick of one round. The last hook comes first:
    a higher level goes after the lower one in the list, and its orders are for this tick."""
    for hook in reversed(self.hooks[self._playing :]):
        core, owns = cast(MemoryHook, hook).before(self, core, owns, tick=tick)
    return core, owns


def _jb__after(self: JaxBatch, core: State, owns: list[State], seen: State, tick: Any) -> list[State]:
    """The hook states with what the memories keep of a tick of one round."""
    for hook in self.hooks[self._playing :]:
        owns = cast(MemoryHook, hook).after(self, core, owns, seen=seen, tick=tick)
    return owns


def _jb__finish(self: JaxBatch, s: State, tick: Any) -> State:
    arrived = jnp.all(s["arrived_tick"] >= 0) & self.ends_on_arrival
    done = ~s["round_over"] & (arrived | (tick >= self._limit))
    return {
        **s,
        "ended_tick": jnp.where(done, tick, s["ended_tick"]),
        "round_over": s["round_over"] | done,
        "health": jnp.where(s["alive"], s["health"], 0.0),
        **_clear_eyes(s, ~s["alive"]),
    }


def _jb_place_round(self: JaxBatch, s: State, mask: Any, area_index: Any, points: Any = None) -> State:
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


def _jb_step(self: JaxBatch) -> None:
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


def _jb_read_each_tick(
    self: JaxBatch,
    core: Iterable[str],
    hooks: Mapping[int, Iterable[str]],
    *,
    mates: bool = False,
    most: int | None = None,
) -> None:
    """Name the entries of the core state and of the hooks' states (by index) that the host reads after every
    `step`: they come over in one transfer, for `peek`. A name that a state does not have is left out. With
    `mates`, `frames` gives the teammate sight after each tick too (`mates_seen`). `most` is the most ticks that
    one call of `frames` will ask for: it transfers room for so many."""
    self._mates, self._most = mates, self.FRAMES if most is None else most
    self._read = (
        tuple(n for n in core if n in self.state),
        {i: tuple(n for n in names if n in self.hook_state[i]) for i, names in hooks.items()},
    )
    self.forget_loops()


def _jb__asked(self: JaxBatch) -> tuple[Any, ...]:
    """What the host asked for with `read_each_tick`: it is a part of the program of `frames`."""
    return self._read, self._most, self._mates


def _jb_frames(self: JaxBatch, count: int) -> Iterator[int]:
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
    seen = _facade_attr("to_host", to_host)(rows)
    seen.flags.writeable = False
    yield from self._show_frames(seen, self._layout(state, own), state, own, range(first + 1, int(tick) + 1))


def _jb_forget_loops(self: JaxBatch) -> None:
    """Drop the loops at hand: a hook now reads something else as a part of the program."""
    self._jit_frames = self._jit_play = None


def _jb_play(self: JaxBatch, count: int) -> None:
    """Play up to `count` ticks, ending once every round is over, in one call of one compiled loop that keeps no
    row for the host: the ticks of `frames`, of which the states after the last one are left."""
    self.tick = int(self.prepare_play(count)())


def _jb_prepare_play(self: JaxBatch, count: int) -> Callable[[], Any]:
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


def _jb__chooser(self: JaxBatch) -> Any:
    """The memory that has sides choose kits ahead of ticks (`mapgen.sim.level2memory`), or None."""
    return next((h for h in self.hooks[self._playing :] if getattr(h, "choosing", False)), None)


def _jb_with_kits(self: JaxBatch, chooser: Any, core: State, owns: list[State], tick: Any) -> tuple[State, list[State]]:
    """The states of all rounds after the sides chose kits ahead of `tick`. One call of a policy sees every round,
    so the choice is ahead of the rounds of the tick."""
    asks, some, owns = chooser.kit_due(self, core, owns, tick)
    chosen: tuple[State, list[State]] = jax.lax.cond(
        some, lambda x: chooser.kit_choose(self, *x, asks, tick), lambda x: x, (core, owns)
    )
    return chosen


def _jb__play_fn(self: JaxBatch) -> Callable[..., Any]:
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


def _jb__show_frames(  # noqa: PLR0917 - mirrors original JaxBatch._show_frames signature
    self: JaxBatch,
    seen: np.ndarray[Any, Any],
    layout: Sequence[_Place],
    state: State,
    own: Sequence[State],
    ticks: range,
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


def _jb__layout(self: JaxBatch, state: State, own: Sequence[State]) -> list[_Place]:
    """What a row of `frames` holds, in its order: the place it is from (-1: the core state, -2: who sees whom, else
    the index of the hook), its name, type and shape. The wide types come first, so that every entry is aligned."""
    core, hooks = self._read
    entries = [(-1, n, state[n]) for n in core] + [(i, n, own[i][n]) for i, names in hooks.items() for n in names]
    rounds, agents = state["alive"].shape
    found: list[_Place] = [(i, n, np.dtype(v.dtype), tuple(v.shape)) for i, n, v in entries]
    seen = ("sight", "mates") if self._mates else ("sight",)
    found += [(-2, name, np.dtype(bool), (rounds, agents, agents)) for name in seen]
    return sorted(found, key=lambda entry: -entry[2].itemsize)


def _jb__frames_fn(self: JaxBatch) -> Callable[..., Any]:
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


def _jb__frame_fn(self: JaxBatch, mates: bool | None = None) -> Callable[..., Any]:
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


def _jb__show(self: JaxBatch) -> None:
    core, hooks = self._read
    states = [(self.state, core), *((self.hook_state[i], names) for i, names in hooks.items())]
    show_together([(s, n) for s, names in states if isinstance(s, DeviceState) for n in names])


def _jb_run(
    self: JaxBatch,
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


def _jb__loop(
    self: JaxBatch,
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


def _jb__kept_loop(
    self: JaxBatch,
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


def _jb__plain_loop(self: JaxBatch) -> Any:
    """The compiled loop `run` plays this batch with when nothing is recorded."""
    chunked = self._chunked(jax.default_backend())
    return self._kept_loop(self._loop_key(None, chunked, self._loop_args()), (), _core_probe, chunked)[0]


def _jb__loop_key(self: JaxBatch, recorded: Hashable, chunked: bool, args: Any) -> Hashable | None:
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


def _jb__loop_args(self: JaxBatch) -> tuple[list[dict[str, Any]], Any, tuple[Any, State, list[State]]]:
    inputs = [_device_inputs(owner) for owner in self._owners()]
    carry = (jnp.asarray(self.tick, jnp.int32), device_tree(self.state), [device_tree(o) for o in self.hook_state])
    return inputs, jnp.asarray(self.keys), carry


def _jb_loop_text(self: JaxBatch) -> tuple[str, str]:
    """The whole-batch loop of `run` (no recording) as lowered StableHLO text and as compiled HLO text,
    for checks that it keeps its work on the device."""
    lowered = self._compile_loop(_core_probe, self._chunked(jax.default_backend())).lower(*self._loop_args())
    return lowered.as_text(), lowered.compile().as_text()


def _jb_lowered_loop_text(self: JaxBatch, platform: str) -> str:
    """The whole-batch loop of `run` (no recording) as StableHLO text lowered for `platform` ("cuda",
    "cpu"), which needs no such device here: the GPU's own lowering of a loop can differ from the CPU's."""
    traced = self._compile_loop(_core_probe, self._chunked(platform)).trace(*self._loop_args())
    text: str = traced.lower(lowering_platforms=(platform,)).as_text()
    return text


def _jb__compile_loop(self: JaxBatch, probe: Callable[[State, list[State]], Any], chunked: bool) -> Any:
    """The jitted whole-batch loop over (device inputs, round keys, carry) and, to record, the indices of the
    rounds to record; traced on this batch's objects.

    It returns the final tick, core state, hook states, the record buffer when it got rounds
    to record (else None), and the loop's passes and the chunks it played again on the exact path.

    A GPU copies a loop's condition to the host at every pass, so one pass plays a chunk of
    `CHUNK_TICKS` ticks. The chunk is a loop of a fixed count, which the GPU runs without that copy,
    freezing state once every round is over. Tracing a single exact path avoids double-tracing
    and speculative redo inside `lax.while_loop`. Without `chunked`, a pass plays one tick.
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

    def loop(inputs: list[dict[str, Any]], keys: Any, carry: tuple[Any, State, list[State]], rows: Any = None) -> Any:
        recording = rows is not None
        with _cache_lock:
            _traces["loop"] += 1
        every = jax.vmap(functools.partial(one, passes=None), in_axes=(0, 0, 0, None))

        def tick_once(c: tuple[Any, ...], masked: bool = True) -> tuple[Any, ...]:
            """One tick, or nothing once every round is over. Without `masked` the caller knows a round is still
            being played, and the state is not copied."""
            tick, s, own, buf = c
            done = over(s) if masked else jnp.asarray(False)
            s2, own2, _left = every(s, own, keys, tick + 1)
            if masked:
                s2, own2 = jax.tree_util.tree_map(lambda new, old: jnp.where(done, old, new), (s2, own2), (s, own))
            if recording:
                at = jnp.where(done, size, tick + 1 - carry[0])
                buf = put(buf, read(s2, own2, rows), at)
            return (jnp.where(done, tick, tick + 1), s2, own2, buf)

        def body(c: tuple[Any, ...]) -> tuple[Any, ...]:
            state, passes, redone = c[:4], c[4], c[5]
            if not chunked:
                return (*tick_once(state, masked=False), passes + 1, redone)
            state = jax.lax.fori_loop(0, self.CHUNK_TICKS, lambda _, cur: tick_once(cur, masked=True), state)
            return (*state, passes + 1, redone)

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


def _jb_place(self: JaxBatch, mask: np.ndarray[Any, Any], area_ids: np.ndarray[Any, Any]) -> None:
    """Stand the agents of `mask` (R x A) still, alive, in the nav areas `area_ids` (R x A)."""
    index = self.geometry.index
    goal = np.array(
        [index[int(a)] if m else 0 for a, m in zip(area_ids.ravel(), mask.ravel(), strict=True)], dtype=np.int32
    ).reshape(mask.shape)
    place = jax.vmap(self.place_round)
    self.state = DeviceState(place(device_tree(self.state), jnp.asarray(mask), jnp.asarray(goal)))


def _jb_widen_routes(self: JaxBatch, width: int) -> None:
    """Make room for routes of up to `width` edges."""
    s = self.state
    extra = width - s["route_edges"].shape[2]
    if extra > 0:
        s["route_edges"] = np.pad(s["route_edges"], ((0, 0), (0, 0), (0, extra)))
        s["route_seconds"] = np.pad(s["route_seconds"], ((0, 0), (0, 0), (0, extra)))


def _jb_set_route(self: JaxBatch, r: int, a: int, target: int, movement: Movement = "human") -> bool:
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


def _jb_document(self: JaxBatch) -> dict[str, object]:
    """The batch's results as plain JSON values, in a fixed order (the `sim_rounds` schema)."""
    s = self.state
    rounds = []
    for r, row in enumerate(self.paths):
        agents = []
        for a, spec in enumerate(self.agents):
            arrived = int(s["arrived_tick"][r, a])
            arrived_at = None if arrived < 0 else round(arrived * TICK - float(s["arrived_rest"][r, a]), TIME_DIGITS)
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
