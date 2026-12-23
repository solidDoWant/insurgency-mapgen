"""Level 1's live grenades and voices by hand in NumPy, as the host played them: the reference of
`test_level1hearing`. `HearingByHand` keeps its own logs beside an env and reads the same states."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import deafness
from mapgen.sim.breakage import BREAK_DB, Breakables, break_range
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import C4, GONE_OFF, PENDING
from mapgen.sim.explosive_use import KINDS as EXPLOSIVE_KINDS
from mapgen.sim.fireperception import BEARING_NOISE, DISTANCE_NOISE, hearing_range
from mapgen.sim.grenadeperception import DUD_DB, IMPACT_DB, LANDING_DB, LAUNCHER_DB, SLOTS, in_view, recent
from mapgen.sim.jaxbatch import peek
from mapgen.sim.jaxexplosives import NO_CHARGE
from mapgen.sim.launcher_flight import area_under
from mapgen.sim.level1env import Level1Env
from mapgen.sim.level1hearing import CHARGE_LOOK_STREAM, GRENADE_LOOK_STREAM, LAUNCHER_LOOK_STREAM
from mapgen.sim.simdevice import to_device
from mapgen.sim.voiceperception import DEATH_DB, GATE_SECONDS, GRENADE, RELOAD, TRIGGERS, VOICE_DB, death_range
from tests.sim.items_by_hand import clear_of_smoke_and_flash, grenade_tables

# The tick of an empty row of heard sounds: older than any tick a row can be read at. Not the least integer, so that
# its negative still fits.
_NEVER: Final = np.iinfo(np.int64).min // 2


class SeenRows(NamedTuple):
    """The seen grenades of P players, nearest first (R x P x SLOTS; `position` has a trailing 3)."""

    known: Any
    position: Any
    landed_ago: Any
    kind: Any


class HeardRows(NamedTuple):
    """The sounds P players heard, newest first (R x P x SLOTS)."""

    known: Any
    ago: Any
    bearing: Any
    distance: Any


def visible(
    where: Any, live: Any, positions: Any, alive: Any, *, yaw: Any, area_sees: Any
) -> np.ndarray[Any, np.dtype[np.bool_]]:
    """R x A x C: agent `a` sees live grenade `c`. `where` is R x C x 3, `positions` R x A x 3, `yaw` R x A (degrees,
    the view), `area_sees` R x A x C (the observer's area is in sight of the grenade's area, or the same)."""
    return np.asarray(live[:, None, :] & alive[:, :, None] & area_sees & in_view(where, positions, yaw))


def _first(order_key: Any, mask: Any) -> tuple[Any, Any]:
    """The first `SLOTS` columns of `mask` (R x P x C) by ascending `order_key`, stable: their indexes and whether
    each is a real, set column (R x P x SLOTS). With fewer than `SLOTS` columns the rest are padding."""
    keyed = np.where(mask, order_key, np.inf)
    picked = np.argsort(keyed, axis=-1, kind="stable")[..., :SLOTS]
    pad = SLOTS - picked.shape[-1]
    if pad > 0:
        picked = np.concatenate([picked, np.zeros((*picked.shape[:-1], pad), picked.dtype)], axis=-1)
    real = np.arange(SLOTS) < mask.shape[-1]
    return picked, np.take_along_axis(mask, picked, axis=-1) & real


def seen_rows(seen: Any, where: Any, positions: Any, landed_ago: Any, kind: Any) -> SeenRows:
    """The nearest `SLOTS` grenades of each player of `seen` (R x P x C). `positions` is R x P x 3, `landed_ago`
    and `kind` are R x C."""
    gap = where[:, None, :, :] - positions[:, :, None, :]
    distance = np.linalg.norm(gap, axis=-1)
    idx, known = _first(distance, seen)
    position = np.take_along_axis(gap, idx[..., None], axis=2)
    ago = np.take_along_axis(np.broadcast_to(landed_ago[:, None, :], seen.shape), idx, axis=-1)
    kinds = np.take_along_axis(np.broadcast_to(kind[:, None, :], seen.shape), idx, axis=-1)
    return SeenRows(
        known=known,
        position=np.where(known[..., None], position, 0.0).astype(np.float32),
        landed_ago=np.where(known, ago, 0.0).astype(np.float32),
        kind=np.where(known, kinds, -1).astype(np.int32),
    )


class Sounds(NamedTuple):
    """The sounds of one tick as S columns: whether column `s` made one in this tick (R x S), where (R x S x 3), the
    agent that made it and so does not hear it (R x S, -1 for nobody), and its sound level, dB (R x S). `reach` (R x S,
    units) is the range of a sound that does not get it from the level (`hearing_range`)."""

    made: Any
    where: Any
    maker: Any
    level_db: Any
    reach: Any = None


def _reach(sounds: Sounds) -> np.ndarray[Any, Any]:
    if sounds.reach is not None:
        return np.asarray(sounds.reach, np.float64)
    return np.asarray(hearing_range(np.asarray(sounds.level_db, np.float32)), np.float64)


def joined(blocks: Sequence[Sounds]) -> Sounds:
    """The columns of all `blocks`, in order."""
    blocks = [block._replace(reach=_reach(block)) for block in blocks]
    return Sounds(*(np.concatenate(field, axis=1) for field in zip(*blocks, strict=True)))


class SoundLog:
    """The last `SLOTS` sounds each agent of R rounds heard, newest first, as they were in the tick they were made."""

    def __init__(self, rounds: int, agents: int, key: Any, *, place_error: Any = 1.0, memory: Any = 1.0) -> None:
        """`place_error` and `memory` are the habits of each agent (`mapgen.sim.habits`): factors on errors and on the
        seconds a sound stays."""
        self._key = key
        self._place_error = np.broadcast_to(np.asarray(place_error, np.float64), (agents,))
        self._memory = np.broadcast_to(np.asarray(memory, np.float64), (agents,))
        self._tick = np.full((rounds, agents, SLOTS), _NEVER, np.int64)
        self._bearing = np.zeros((rounds, agents, SLOTS), np.float64)
        self._distance = np.zeros((rounds, agents, SLOTS), np.float64)

    def hear(
        self, sounds: Sounds, *, tick: int, positions: Any, alive: Any, hearing: Any = None
    ) -> np.ndarray[Any, np.dtype[np.bool_]]:
        """Give the agents alive (R x A) and in range at `tick`, from their `positions` (R x A x 3), the sounds made
        in it. `hearing` (R x A, or None for 1) is the share of a sound's range at which each agent hears it
        (`mapgen.sim.deafness`). Returns who heard which (R x A x S). A second call for the same tick replaces the
        first."""
        made = np.asarray(sounds.made)
        rounds, agents = alive.shape
        self._tick = np.where(self._tick == tick, _NEVER, self._tick)
        if not made.any():
            return np.zeros((rounds, agents, made.shape[1]), bool)
        gap = sounds.where[:, None, :, :] - positions[:, :, None, :]
        distance = np.linalg.norm(gap, axis=-1)
        reach = _reach(sounds)[:, None, :]
        if hearing is not None:
            reach = reach * np.asarray(hearing, np.float64)[:, :, None]
        own = sounds.maker[:, None, :] == np.arange(agents)[None, :, None]
        heard = made[:, None, :] & alive[:, :, None] & (distance <= reach) & (reach > 0.0) & ~own
        far = np.clip(distance / np.maximum(reach, 1.0), 0.0, 1.0)
        z = landing_noise(self._key, tick, rounds, agents)[:, :, None, :] * self._place_error[None, :, None, None]
        bearing_sd = BEARING_NOISE[0] + (BEARING_NOISE[1] - BEARING_NOISE[0]) * far
        distance_sd = DISTANCE_NOISE[0] + (DISTANCE_NOISE[1] - DISTANCE_NOISE[0]) * far
        bearing = np.degrees(np.arctan2(gap[..., 1], gap[..., 0])) + bearing_sd * z[..., 0]
        bearing = (bearing + 180.0) % 360.0 - 180.0
        noisy = np.maximum(distance * (1.0 + distance_sd * z[..., 1]), 0.0)
        ticks = np.concatenate([np.where(heard, tick, _NEVER), self._tick], axis=-1)
        newest = np.argsort(-ticks, axis=-1, kind="stable")[..., :SLOTS]
        self._tick = np.take_along_axis(ticks, newest, axis=-1)
        self._bearing = np.take_along_axis(np.concatenate([bearing, self._bearing], axis=-1), newest, axis=-1)
        self._distance = np.take_along_axis(np.concatenate([noisy, self._distance], axis=-1), newest, axis=-1)
        return np.asarray(heard)

    def rows(self, players: Any, *, tick: int, alive: Any) -> HeardRows:
        """What the living agents of `players` (agent ids) heard in the last `RECENT_SECONDS`, at `tick`."""
        made = self._tick[:, players]
        known = recent(made, tick, self._memory[players][None, :, None]) & alive[:, players, None]
        ago = np.where(known, tick - made, 0) * TICK
        return HeardRows(
            known=known,
            ago=ago.astype(np.float32),
            bearing=np.where(known, self._bearing[:, players], 0.0).astype(np.float32),
            distance=np.where(known, self._distance[:, players], 0.0).astype(np.float32),
        )


def _one_landing(key: Any, r: Any, player: Any, tick: Any) -> Any:
    k = key
    for part in (r, player, tick):
        k = jax.random.fold_in(k, part)
    return jax.random.normal(k, (2,))


_landing_normals = jax.jit(jax.vmap(_one_landing, in_axes=(None, 0, 0, None)))


def landing_noise(key: Any, tick: int, rounds: int, agents: int) -> np.ndarray[Any, Any]:
    """R x A x 2 standard normals, one pair for each agent and tick: a function of the round, the agent and the tick
    the sound was made, never of the command slot (which would tell the thrower), so a later landing, from the same
    thrower or not, gets its own error. Two sounds made in the same tick share their error."""
    r, a = np.meshgrid(np.arange(rounds), np.arange(agents), indexing="ij")
    out = _landing_normals(
        key,
        jnp.asarray(r.ravel(), jnp.uint32),
        jnp.asarray(a.ravel(), jnp.uint32),
        jnp.asarray(tick & 0xFFFFFFFF, jnp.uint32),
    )
    return np.asarray(out).reshape(rounds, agents, 2)


class RoundEvents(NamedTuple):
    """The three things a launcher round gives a bot to perceive, each a block of C columns like the grenades of
    `mapgen.sim.level1env.Level1Env._grenade_world`: the round in flight, its firing sound and its impact."""

    flight_where: Any
    flight_live: Any
    fired_where: Any
    fired: Any
    fired_tick: Any
    impact_where: Any
    impact: Any
    impact_live: Any
    impact_db: Any
    impact_tick: Any


def round_events(
    *,
    is_round: Any,
    state: Any,
    fired_tick: Any,
    impact_tick: Any,
    origin: Any,
    stop: Any,
    armed: Any,
    tick: int,
    pending: int,
    gone_off: int,
    impact_seen_seconds: float,
    dud_seen_seconds: float,
) -> RoundEvents:
    """The state of every launcher command (R x C; `origin` and `stop` R x C x 3) at `tick`.

    A round is in flight from its firing tick until it stops, at a point on the line from the muzzle to where it
    stops (the batch keeps only these two points). Its aim point is never kept, so nothing
    here can show it. The firing is heard from the firing tick, at the muzzle, and the impact from the stop tick,
    at the stop point; a dud (`armed` false) is heard at `DUD_DB` and its round is seen lying there for
    `dud_seen_seconds`; an armed impact is seen for `impact_seen_seconds` (both from the launcher table, by
    round type)."""
    started = is_round & ((state == pending) | (state == gone_off)) & (fired_tick <= tick)
    flying = started & (state == pending)
    span = np.maximum(impact_tick - fired_tick, 1)
    along = np.clip((tick - fired_tick) / span, 0.0, 1.0)[..., None]
    where = origin + along * (stop - origin)
    landed = started & (impact_tick <= tick)
    since = tick - impact_tick
    recent = np.where(armed, since < round(impact_seen_seconds / TICK), since < round(dud_seen_seconds / TICK))
    return RoundEvents(
        flight_where=where,
        flight_live=flying,
        fired_where=origin,
        fired=started,
        fired_tick=fired_tick,
        impact_where=stop,
        impact=landed,
        impact_live=landed & recent,
        impact_db=np.where(armed, IMPACT_DB, DUD_DB).astype(np.float32),
        impact_tick=impact_tick,
    )


def death_sounds(died: Any, where: Any) -> Sounds:
    """The sounds of the agents that `died` in this tick (R x A), at the places `where` (R x A x 3)."""
    died = np.asarray(died, bool)
    return Sounds(
        made=died,
        where=np.asarray(where, np.float64),
        maker=np.broadcast_to(np.arange(died.shape[1]), died.shape),
        level_db=np.full(died.shape, DEATH_DB, np.float32),
        reach=np.full(died.shape, death_range()),
    )


class VoiceLog:
    """The last shout of every agent of R rounds, and the gate of each trigger."""

    def __init__(self, rounds: int, agents: int) -> None:
        self.spoke_tick = np.full((rounds, agents), -1, np.int64)
        self.where = np.zeros((rounds, agents, 3), np.float64)
        self._last = np.full((rounds, agents, len(TRIGGERS)), -1, np.int64)
        self._reloading = np.zeros((rounds, agents), bool)

    def speak(self, trigger: int, wants: Any, *, tick: int, positions: Any, alive: Any) -> np.ndarray[Any, Any]:
        """Let the living agents in `wants` (R x A) shout `trigger` at `tick`, where the gate is open. Returns the
        agents that did."""
        last = self._last[..., trigger]
        gate = round(GATE_SECONDS[trigger] / TICK)
        spoke = np.asarray(wants) & np.asarray(alive) & ((last < 0) | (tick - last >= gate))
        self._last[..., trigger] = np.where(spoke, tick, last)
        self.spoke_tick = np.where(spoke, tick, self.spoke_tick)
        self.where = np.where(spoke[..., None], np.asarray(positions, np.float64), self.where)
        return spoke

    def reload_state(self, reloading: Any, *, tick: int, positions: Any, alive: Any) -> np.ndarray[Any, Any]:
        """Shout the reloads that began since the last call (`reloading` is R x A, true while one is under way)."""
        now = np.asarray(reloading, bool)
        began = now & ~self._reloading
        self._reloading = now.copy()
        return self.speak(RELOAD, began, tick=tick, positions=positions, alive=alive)

    def sounds(self, tick: int) -> Sounds:
        """The shouts made at `tick`: one column per agent, the speaker's place at the time, and the agent as the one
        who made it (so the speaker never hears itself)."""
        rounds, agents = self.spoke_tick.shape
        return Sounds(
            made=self.spoke_tick == tick,
            where=self.where,
            maker=np.broadcast_to(np.arange(agents), (rounds, agents)),
            level_db=np.full((rounds, agents), VOICE_DB, np.float32),
        )


class HearingByHand:
    """The host's hearing of `env`: `hear` plays a tick, `grenade_reading` is what went into the observation."""

    def __init__(self, env: Level1Env) -> None:
        self.env = env
        self.batch, self.config = env.batch, env.config
        rounds, agents = peek(env.batch.state, "alive").shape
        commands = env._grenade_hook()[1]["command_kind"].shape[1]
        self._sounds = SoundLog(
            rounds,
            agents,
            jax.random.fold_in(jax.random.PRNGKey(env.seed), 5),
            place_error=env._habit("place_error"),
            memory=env._habit("fire_memory"),
        )
        self._landing_heard = np.zeros((rounds, agents, commands), bool)
        self._voice = VoiceLog(rounds, agents) if env.config.voice_lines else None
        self._broken: np.ndarray[Any, Any] | None = None
        self._before: tuple[Any, Any] | None = None  # places and death counts of the last record
        self.breaking: Any = env.batch.breaking

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def hear(self) -> Any:
        """One tick, as `Level1Env._record` played it. Returns which agent sees a grenade or a charge (R x A)."""
        tick = int(self.batch.tick)
        world = self._grenade_world()
        sees = np.asarray(self._seen_in(world, GRENADE_LOOK_STREAM)).any(axis=-1)
        charges = self._charge_world()
        if charges is not None:
            sees = sees | np.asarray(self._seen_in(charges, CHARGE_LOOK_STREAM)).any(axis=-1)
        if self._voice is not None:
            self._speak(tick, world)
        self._hear(tick, world)
        self._before = (np.array(peek(self.batch.state, "positions")), self.env.death_counts.copy())
        return sees

    def grenade_reading(self, players: Any) -> dict[str, Any]:
        return self._grenade_reading(players)

    def _grenade_world(self) -> dict[str, Any]:
        """The thrown grenades of every round (C commands), as numpy arrays: where each lies, whether it is live
        (landed, not yet gone off), whether it has landed at all, when, whether it leaves the hand in this tick, its
        kind and its thrower. A grenade in the hand (a cooked one) is neither: nobody sees or hears it."""
        _, own = self._grenade_hook()
        tick = int(self.batch.tick)
        kind, state = peek(own, "command_kind"), peek(own, "command_state")
        agent = peek(own, "command_agent")
        # A grenade lands where and when its flight ends (the landing table).
        landed_tick = peek(own, "land_release") + np.round(peek(own, "land_air") / TICK).astype(np.int64)
        local = peek(own, "local") if "local" in own else np.zeros(kind.shape, bool)
        # A grenade armed in a live hand is in the hand. One whose holder died while it was armed lies where the
        # holder fell, from the tick the hook dropped it; a holder killed by the blast itself never dropped it.
        drop_tick = peek(own, "drop_tick") if "drop_tick" in own else np.full(kind.shape, -1)
        dropped = local & (drop_tick >= 0)
        landed_tick = np.where(dropped, drop_tick, landed_tick)
        thrown = (kind != EXPLOSIVE_KINDS.index("launcher")) & (~local | dropped)
        landed = thrown & ((state == PENDING) | (state == GONE_OFF)) & (landed_tick <= tick)
        target, where = peek(own, "command_target"), peek(own, "land_point")
        if "drop_at" in own:
            target = np.where(dropped, peek(own, "drop_area"), target)
            where = np.where(dropped[..., None], peek(own, "drop_at"), where)
        return {
            "where": where,
            "target": target,
            "landed": landed,
            "live": landed & (state == PENDING),
            "landed_tick": landed_tick,
            "released": thrown
            & ~local
            & ((state == PENDING) | (state == GONE_OFF))
            & (peek(own, "land_release") == tick),
            "kind": kind,
            "thrower": agent,
        }

    def _round_events(self) -> RoundEvents | None:
        """The launcher round of every command: in flight, fired and stopped (None when launchers are off)."""
        hook, own = self._grenade_hook()
        if not hook.features.launcher:
            return None
        assert hook.round is not None
        return round_events(
            is_round=peek(own, "command_kind") == EXPLOSIVE_KINDS.index("launcher"),
            state=peek(own, "command_state"),
            fired_tick=peek(own, "command_tick"),
            impact_tick=peek(own, "blast_tick"),
            origin=np.asarray(peek(own, "launch_origin"), np.float64),
            stop=np.asarray(peek(own, "launch_point"), np.float64),
            armed=peek(own, "launch_armed"),
            tick=int(self.batch.tick),
            pending=PENDING,
            gone_off=GONE_OFF,
            impact_seen_seconds=hook.round.impact_seen_seconds,
            dud_seen_seconds=hook.round.dud_seen_seconds,
        )

    def _round_world(self) -> dict[str, Any] | None:
        """What can be seen of the launcher rounds of every round, in the keys `_grenade_reading` takes from
        `_grenade_world` (None when launchers are off): two blocks of C columns, the round in flight and its impact
        (`grenadeperception.round_events`)."""
        ev = self._round_events()
        if ev is None:
            return None
        hook, own = self._grenade_hook()
        kind = peek(own, "command_kind")
        stop_area = peek(own, "command_target")
        # A round in flight is in the area under its place now; past the nav mesh (or at a wall) it is in its stop area.
        flight = hook._flight
        rects, heights = np.asarray(flight[0]), np.asarray(flight[1])
        grid = (np.asarray(flight[4][0]), np.asarray(flight[4][1]), np.asarray(flight[4][2]))
        flight_area = np.empty(kind.shape, stop_area.dtype)
        for r in range(kind.shape[0]):
            under, covered, _ = area_under(np, ev.flight_where[r], rects, heights, grid)
            flight_area[r] = np.where(covered, under, stop_area[r])
        return {
            "where": np.concatenate([ev.flight_where, ev.impact_where], axis=1),
            "target": np.concatenate([flight_area, stop_area], axis=1),
            "live": np.concatenate([ev.flight_live, ev.impact_live], axis=1),
            "landed_tick": np.concatenate([ev.fired_tick, ev.impact_tick], axis=1),
            "kind": np.concatenate([kind, kind], axis=1),
        }

    def _charge_world(self) -> dict[str, Any] | None:
        """The lying charges (C4, IED) of every round, one column per player, in the keys `_grenade_reading` takes
        from `_grenade_world` (None when they are off). A player who sees one cannot tell since when it lies, so its
        landing tick is always now."""
        hook, own = self._grenade_hook()
        if not hook.features.c4:
            return None
        lies = peek(own, "charge_state") != NO_CHARGE
        return {
            "where": peek(own, "charge_at"),
            "target": peek(own, "charge_area"),
            "live": lies,
            "landed_tick": np.full(lies.shape, int(self.batch.tick)),
            "kind": np.full(lies.shape, C4, np.int32),
        }

    def _seen_in(self, world: dict[str, Any], stream: int) -> Any:
        """R x A x C: which agent sees which live object of `world` now: by the exact line from its eye when the batch
        has the sight grid, else by the areas. `stream` gives its look draws."""
        hook, _ = self._grenade_hook()
        state = self.batch.state
        area = peek(state, "area_index")
        sight = grenade_tables(hook)["sight"]
        area_sees = sight[area[:, :, None], world["target"][:, None, :]] | (
            area[:, :, None] == world["target"][:, None, :]
        )
        live = np.asarray(world["live"])[:, None, :] & peek(state, "alive")[:, :, None]
        clear = self.batch.eyes_to_floor(world["where"], live)
        area_sees = area_sees if clear is None else clear
        yaw = np.degrees(np.asarray(peek(self.batch.hook_state[0], "perceived.view_yaw"), np.float64))
        seen = visible(
            world["where"],
            world["live"],
            peek(state, "positions"),
            peek(state, "alive"),
            yaw=yaw,
            area_sees=area_sees,
        )
        # A round in flight and its impact make their own light.
        area = None if stream == LAUNCHER_LOOK_STREAM else world["target"]
        return seen & clear_of_smoke_and_flash(self.env, world["where"], stream, area)

    def _grenade_reading(self, players: np.ndarray[Any, Any]) -> dict[str, Any]:
        """The `Observation.grenade_*` fields of `players`: grenades in sight now, and the sounds the log has."""
        assert self._sounds is not None
        world = self._grenade_world()
        seen = self._seen_in(world, GRENADE_LOOK_STREAM)
        # A launcher round adds its columns, in flight and where it stopped, and so does a lying charge.
        for more, stream in ((self._round_world(), LAUNCHER_LOOK_STREAM), (self._charge_world(), CHARGE_LOOK_STREAM)):
            if more is not None:
                world = {k: np.concatenate([world[k], more[k]], axis=1) for k in more}
                seen = np.concatenate([seen, self._seen_in(more, stream)], axis=-1)
        tick = int(self.batch.tick)
        state = self.batch.state
        positions = peek(state, "positions")[:, players]
        ago = np.maximum(tick - world["landed_tick"], 0) * TICK
        rows = seen_rows(seen[:, players], world["where"], positions, ago, world["kind"])
        heard = self._sounds.rows(players, tick=tick, alive=peek(state, "alive"))
        return {
            "grenade_known": to_device(rows.known),
            "grenade_position": to_device(rows.position),
            "grenade_landed_ago": to_device(rows.landed_ago),
            "grenade_kind": to_device(rows.kind),
            "grenade_heard_ago": to_device(heard.ago),
            "grenade_heard_bearing": to_device(heard.bearing),
            "grenade_heard_distance": to_device(heard.distance),
            "grenade_heard_known": to_device(heard.known),
        }

    def _hear(self, tick: int, world: dict[str, Any]) -> None:
        """Log who hears the sounds made in this tick: the landings of `world` (`_grenade_world`), the firings and
        impacts of launcher rounds, the shouts, the deaths and the windows that broke."""
        assert self._sounds is not None
        assert self._landing_heard is not None
        landing = world["landed"] & (world["landed_tick"] == tick)
        level = np.full(landing.shape, LANDING_DB, np.float32)
        blocks = [Sounds(landing, world["where"], world["thrower"], level)]
        rounds = self._round_events()
        if rounds is not None:
            launcher = LAUNCHER_DB[self._grenade_hook()[0].launcher_entity]
            fired = rounds.fired & (rounds.fired_tick == tick)
            impact = rounds.impact & (rounds.impact_tick == tick)
            nobody = np.full(landing.shape, -1)
            blocks += [
                Sounds(fired, rounds.fired_where, world["thrower"], np.full_like(level, launcher)),
                Sounds(impact, rounds.impact_where, nobody, rounds.impact_db),
            ]
        if self._voice is not None:
            blocks.append(self._voice.sounds(tick))
            if self._before is not None:
                last_positions, last_deaths = self._before
                # A bot that is already back at its spawn died where it was before.
                back = peek(self.batch.state, "alive")[..., None]
                fell = np.where(back, last_positions, peek(self.batch.state, "positions"))
                blocks.append(death_sounds(self.death_counts > last_deaths, fell))
        if self.breaking is not None:
            blocks.append(self._breaking_sounds(self.breaking))
        state = self.batch.state
        heard = self._sounds.hear(
            joined(blocks),
            tick=tick,
            positions=peek(state, "positions"),
            alive=peek(state, "alive"),
            hearing=deafness.hearing(np, {k: peek(state, k) for k in deafness.KEYS if k in state}, tick),
        )
        self._landing_heard = np.where(landing[:, None, :], heard[..., : landing.shape[1]], self._landing_heard)

    def _breaking_sounds(self, table: Breakables) -> Sounds:
        """The windows that broke since the last call (`breakage.BREAK_DB`). Nobody is their maker: who breaks one hears
        it too. They are heard as far as footsteps are (`breakage.break_range`)."""
        now = peek(self.batch.state, "breaking_taken") >= np.asarray(table.health[0])
        before = self._broken if self._broken is not None else np.zeros_like(now)
        self._broken = now
        shape = now.shape
        return Sounds(
            made=now & ~before & np.asarray(table.window[0] & table.glass[0]),
            where=np.broadcast_to(np.asarray(table.centre[0]), (*shape, 3)),
            maker=np.full(shape, -1),
            level_db=np.full(shape, BREAK_DB, np.float32),
            reach=np.full(shape, break_range()),
        )

    def _speak(self, tick: int, world: dict[str, Any]) -> None:
        """Let the agents whose reload began, or whose grenade left the hand (`world` is `_grenade_world`), in this
        tick shout it."""
        assert self._voice is not None
        state = self.batch.state
        positions, alive = peek(state, "positions"), peek(state, "alive")
        self._voice.reload_state(peek(state, "reloading"), tick=tick, positions=positions, alive=alive)
        thrown = np.zeros(alive.shape, bool)
        rows, columns = np.nonzero(world["released"])
        thrown[rows, world["thrower"][rows, columns]] = True
        self._voice.speak(GRENADE, thrown, tick=tick, positions=positions, alive=alive)
