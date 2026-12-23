"""Level 1's memory and what a player recalls of it, by hand in NumPy: what `level1memory` and `level1recall` are
compared with. `MemoryByHand` stands beside an env and takes in the same ticks."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np

from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import glare as glare_module
from mapgen.sim import weaponlights
from mapgen.sim.concealment import cover_volumes, depth_through
from mapgen.sim.constants import TICK
from mapgen.sim.enemyevents import EnemyEvents
from mapgen.sim.jaxbatch import peek
from mapgen.sim.level0loadout import ARMOUR_CLASSES
from mapgen.sim.level1env import (
    LEARNER_TEAM,
    NEVER,
    OPPONENT_TEAM,
    Level1Env,
    _call_draws,
    _peek_or,
    _slow_errors,
)
from mapgen.sim.level1glances import EnemyGlances
from mapgen.sim.level1mates import Callout, MatePlaces
from mapgen.sim.settings import Concealment, Darkness, Glare
from mapgen.sim.skillknobs import MARK_AGAIN, MARK_RANGE, MARK_WAIT
from mapgen.sim.teamchannels import CHANNELS


class _Snapshot(NamedTuple):
    """The world at one tick, kept for the team channels: who is alive, where, and who sees an enemy."""

    tick: int
    alive: Any
    positions: Any
    sees: Any
    sees_grenade: Any = None  # R x P: the agent sees a live grenade
    deaths: Any = None  # R x P: how often each player has died by this tick
    respawns: Any = None  # R x P: how often each player has come back to life by this tick
    # 2 x R x P: the draws of the sighting under way, for whether it is called out and how late.
    call: Any = None


class MemoryByHand:
    """What the players of `env` remember, from the world the env stands in when this is built."""

    def __init__(self, env: Level1Env) -> None:
        self.env, config, seed = env, env.config, env.seed
        self._history: list[_Snapshot] = []
        # D x R x P, a ring over the ticks a callout can still take: slot `t % D` holds `t` for a player whose sighting
        # reaches its team at tick `t`. Any other value in a slot is an old one.
        skills = config.team_skills
        slowest = float(np.max(self._habit("callout_delay")))
        longest = round(slowest * (skills.callout_delay + skills.callout_jitter) / TICK)
        shape = peek(self.batch.state, "alive").shape
        self._callouts = np.full((longest + 1, *shape), -1, np.int64)
        # The same ring, for what a callout tells: the tick of the look it tells of (D x R x P). For each of the last D
        # ticks, it also holds which agents each agent saw (D x R x P x P) and where all agents stood.
        self._called_look = np.full_like(self._callouts, NEVER)
        self._looks = np.zeros((*self._callouts.shape, shape[1]), np.bool_)
        self._places = np.zeros((*self._callouts.shape, 3), np.float32)
        # D x R x P x 3: how far the places of each callout are off.
        self._called_error = np.zeros((*self._callouts.shape, 3), np.float32)
        # R x P x P and R x P x P x 3: the newest look at each agent that each agent's callouts have told its team.
        self._told_tick = np.full((*shape, shape[1]), NEVER, np.int32)
        self._told_position = np.zeros((*shape, shape[1], 3), np.float32)
        # The marks of the order menu, the same for each player that got one of each agent. When each player marks an
        # enemy of its sighting (-1: not), and when each player last marked and each enemy last was marked (R x P).
        self._marked_tick = np.full((*shape, shape[1]), NEVER, np.int32)
        self._marked_position = np.zeros((*shape, shape[1], 3), np.float32)
        self._mark_due = np.full(shape, -1, np.int64)
        self._last_mark = np.full(shape, -(10**6), np.int64)
        self._last_marked = np.full(shape, -(10**6), np.int64)
        self._mates = MatePlaces(
            config.rounds,
            self.batch.team,
            self.seed,
            skills,
            config.position_noise,
            place_error=self._habit("place_error"),
            map_period=self._habit("map_period"),
            map_look=self._habit("map_look"),
        )
        self._last_call = -1
        self._events = {
            team: EnemyEvents(
                config.rounds,
                np.flatnonzero(self.batch.team == team),
                np.flatnonzero(self.batch.team == (OPPONENT_TEAM if team == LEARNER_TEAM else LEARNER_TEAM)),
                self.seed,
                stream=team,
                notice=self._habit("notice")[self.batch.team == team],
            )
            for team in (LEARNER_TEAM, OPPONENT_TEAM)
        }
        self._glances = EnemyGlances(
            config.rounds,
            len(env.batch.team),
            self._gun_weapons,
            seed,
            armour=np.minimum(config.armour_misread * self._habit("misread"), 1.0).astype(np.float32)[None, :, None],
            weapon=np.minimum(config.weapon_misread * self._habit("misread"), 1.0).astype(np.float32)[None, :, None],
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def record(self, sees_mate: np.ndarray[Any, Any] | None = None, grenade: Any = None) -> None:
        """Keep what the world looked like now, so a team channel can report it later. Old snapshots are dropped
        once no channel can ask for them. `sees_mate` (R x P x P) is the teammate sight of this tick; None (before the
        first step) sees nobody."""
        state, tick = self.batch.state, int(self.batch.tick)
        memory = self.batch.hook_state[self.batch.hooks.index(self._memory)]
        team = np.asarray(self.batch.team)
        sees = self._sighted(peek(memory, "last_tick"), team, tick)
        enemy_now = (peek(memory, "last_tick") == tick) & (team[:, None] != team[None, :])[None]
        self._glances.watch(tick, enemy_now, peek(state, "positions"), self._guns_in_hand())
        # A sighting keeps the draws of the tick it began on for as long as it lasts.
        call = _call_draws(self.seed, tick, sees.shape)
        goes_on = np.zeros(sees.shape, bool)
        if self._history:
            last = self._history[-1]
            goes_on = last.sees & last.alive
            call = np.where(goes_on, last.call, call)
        slot = tick % len(self._callouts)
        self._looks[slot] = peek(memory, "last_tick") == tick
        self._places[slot] = peek(state, "positions")
        self._call_out(tick, sees & peek(state, "alive"), call)
        if self.config.team_skills.mark_chance > 0.0:
            self._mark_enemies(tick, enemy_now, call, goes_on)
        self._watch_mates(tick, sees, sees_mate)
        self._hear_callouts(tick)
        self._history.append(
            _Snapshot(
                tick,
                peek(state, "alive").copy(),
                peek(state, "positions").copy(),
                sees,
                grenade,
                self.death_counts.copy(),
                peek(state, "respawns").copy(),
                call,
            )
        )
        reach = max(
            CHANNELS.position_period + CHANNELS.position_delay,
            CHANNELS.sighting_delay * float(np.max(self._habit("callout_delay"))),
            CHANNELS.kill_feed_delay,
        )
        keep = tick - round((reach + 1.0) / TICK)
        self._history = [h for h in self._history if h.tick >= keep or h is self._history[-1]]

    def _sighted(self, last_seen: np.ndarray[Any, Any], team: np.ndarray[Any, Any], tick: int) -> np.ndarray[Any, Any]:
        """R x P: whether each player sees an enemy now, from the tick each player last saw each other player."""
        seen = last_seen == tick  # R x P x P: player i sees player j now
        return np.asarray((seen & (team[:, None] != team[None, :])[None]).any(axis=-1))

    def _snapshot_at(self, tick: int) -> _Snapshot | None:
        """The newest snapshot taken at or before `tick`; None before the first."""
        older = [h for h in self._history if h.tick <= tick]
        return older[-1] if older else None

    def _watch_mates(self, tick: int, sees_enemy: np.ndarray[Any, Any], sees_mate: np.ndarray[Any, Any] | None) -> None:
        """Take what this tick shows and tells each player of its teammates' places."""
        state = self.batch.state
        positions, alive = peek(state, "positions"), peek(state, "alive")
        now = _Snapshot(tick, alive, positions, sees_enemy, respawns=peek(state, "respawns"))
        self._mates.update(
            tick,
            alive=alive,
            positions=positions,
            velocity=self._velocity(now),
            sees_mate=sees_mate,
            sees_enemy=sees_enemy,
            callout=self._arriving_callout(tick),
        )

    def _velocity(self, now: _Snapshot) -> np.ndarray[Any, Any]:
        """R x P x 3: each player's motion from the snapshot before `now` to `now`, units per second; 0 with none
        before, and for a player that died or came back between the two: it did not run that distance."""
        before = next((h for h in reversed(self._history) if h.tick < now.tick), None)
        if before is None:
            return np.zeros(now.positions.shape, np.float32)
        same_life = now.alive & before.alive & (now.respawns == before.respawns)
        moved = (now.positions - before.positions) / ((now.tick - before.tick) * TICK)
        return np.asarray(moved * same_life[..., None], np.float32)

    def _arriving_callout(self, tick: int) -> Callout | None:
        """The places the players called out `CHANNELS.position_delay` ago, once, when they reach the team."""
        call = int(np.floor((tick * TICK - CHANNELS.position_delay) / CHANNELS.position_period + 1e-9))
        sample = self._snapshot_at(round(call * CHANNELS.position_period / TICK)) if call > self._last_call else None
        if sample is None:
            return None
        self._last_call = call
        count = sample.alive.shape[1]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 3, call]))
        noise = self.config.team_skills.mark_noise * rng.standard_normal((sample.alive.shape[0], count, count, 3))
        noise = noise * self._habit("place_error")[:, None]
        return Callout(sample.tick, sample.alive, sample.positions[:, None, :, :] + noise, self._velocity(sample))

    def _call_out(self, tick: int, sees: np.ndarray[Any, Any], call: np.ndarray[Any, Any]) -> None:
        """Note when each sighting of this tick (R x P) reaches the team. A sighting, from when an enemy comes into
        sight until none is in sight, is told with the chance `callout_chance`, and each of its moments arrives
        `callout_delay` plus or minus `callout_jitter` later. `call` (6 x R x P) holds the sighting's
        draws (`_call_draws`). All places that one sighting tells are off by the same error."""
        skills = self.config.team_skills
        rounds, players = np.nonzero(
            sees & (call[0] < np.minimum(skills.callout_chance * self._habit("callouts"), 1.0))
        )
        delays = skills.callout_delay + skills.callout_jitter * (2.0 * call[1, rounds, players] - 1.0)
        delays = delays * self._habit("callout_delay")[players]
        due = tick + np.rint(delays / TICK).astype(np.int64)
        self._callouts[due % len(self._callouts), rounds, players] = due
        self._called_look[due % len(self._callouts), rounds, players] = tick
        self._called_error[due % len(self._callouts), rounds, players] = (
            skills.mark_noise * self._habit("place_error")[players]
        )[:, None] * call[2:5, rounds, players].T

    def _mark_enemies(self, tick: int, sees: np.ndarray[Any, Any], call: Any, goes_on: np.ndarray[Any, Any]) -> None:
        """The marks of the order menu at this tick. Once in a sighting, with the chance `mark_chance`, a player marks
        the nearest enemy it sees (`sees`, R x P x P), as long after the sighting began as a callout takes. The living
        teammates within `MARK_RANGE` get the exact place at once. A sighting that ended before gives no mark."""
        skills, state = self.config.team_skills, self.batch.state
        alive, places = peek(state, "alive"), peek(state, "positions")
        looks = sees.any(axis=-1) & alive
        delay = (skills.callout_delay + skills.callout_jitter * (2.0 * call[1] - 1.0)) * self._habit("callout_delay")
        delay = np.rint(delay / TICK)
        begins = looks & ~goes_on & (call[5] < np.minimum(skills.mark_chance * self._habit("callouts"), 1.0))
        self._mark_due = np.where(begins, tick + delay.astype(np.int64), np.where(looks, self._mark_due, -1))
        rounds, players = np.nonzero(self._mark_due == tick)
        self._mark_due[rounds, players] = -1
        team = np.asarray(self.batch.team)
        for r, p in zip(rounds, players, strict=True):
            away = np.linalg.norm(places[r] - places[r, p], axis=-1)
            enemy = int(np.argmin(np.where(sees[r, p], away, np.inf)))
            waits = tick - self._last_mark[r, p] < round(MARK_WAIT / TICK)
            if waits or tick - self._last_marked[r, enemy] < round(MARK_AGAIN / TICK):
                continue
            self._last_mark[r, p] = self._last_marked[r, enemy] = tick
            told = alive[r] & (team == team[p]) & (away <= MARK_RANGE)
            told[p] = False
            self._marked_tick[r, told, enemy] = tick
            self._marked_position[r, told, enemy] = places[r, enemy]

    def _hear_callouts(self, tick: int) -> None:
        """Give each team what the callouts that arrive at `tick` tell: who the caller saw at its look, and about
        where."""
        rounds, players = np.nonzero(self._callouts[tick % len(self._callouts)] == tick)
        look = self._called_look[tick % len(self._callouts), rounds, players]
        slot = look % len(self._callouts)
        newer = self._looks[slot, rounds, players] & (look[:, None] > self._told_tick[rounds, players])
        self._told_tick[rounds, players] = np.where(newer, look[:, None], self._told_tick[rounds, players])
        places = self._places[slot, rounds] + self._called_error[tick % len(self._callouts), rounds, players][:, None]
        self._told_position[rounds, players] = np.where(newer[..., None], places, self._told_position[rounds, players])

    def _called_sightings(self, players: np.ndarray[Any, Any], now: int) -> np.ndarray[Any, Any]:
        """R x L: whether a sighting that each teammate called out reaches the others now."""
        return np.asarray(self._callouts[now % len(self._callouts)][:, players] == now)

    def _grenades_called(self) -> np.ndarray[Any, Any]:
        """R x A: the "grenade!" of each agent that reaches its team now, each as late as its caller is."""
        called = np.zeros(peek(self.batch.state, "alive").shape, bool)
        delays = np.rint(CHANNELS.sighting_delay * self._habit("callout_delay") / TICK).astype(np.int64)
        for delay in np.unique(delays):
            told = self._snapshot_at(int(self.batch.tick) - int(delay)) or self._history[0]
            assert told.sees_grenade is not None
            called |= told.sees_grenade & told.alive & (delays == delay)
        return called

    def remembered(self, players: np.ndarray[Any, Any], opponents: np.ndarray[Any, Any]) -> dict[str, Any]:
        """The enemy slots of each of `players`, newest sighting first (ties by agent number).

        A sighting is the player's own, or the newest one that a teammate's callout told (`_hear_callouts`) or marked
        (`_mark_enemies`).
        `enemy_in_sight` is true for an enemy the player itself sees now."""
        memory = self.batch.hook_state[self.batch.hooks.index(self._memory)]
        enemies = np.flatnonzero(opponents)
        tick = peek(memory, "last_tick")[:, players][:, :, enemies]  # R x P x E: the mates' own sightings
        where = peek(memory, "last_position")[:, players][:, :, enemies]
        now = int(self.batch.tick)
        count = len(players)
        told = self._told_tick[:, players][:, :, enemies]
        told_where = self._told_position[:, players][:, :, enemies]
        own = np.eye(count, dtype=bool)[None, :, :, None]
        # R x P (hearer) x P (teller) x E: the hearer's own sighting, or one that a teammate called out.
        heard = np.where(own, tick[:, None, :, :], told[:, None, :, :])
        teller = np.argmax(heard, axis=2)  # the first teller on a tie
        last = np.take_along_axis(heard, teller[:, :, None, :], axis=2)[:, :, 0]
        heard_where = np.where(own[..., None], where[:, None], told_where[:, None])
        where = np.take_along_axis(heard_where, teller[:, :, None, :, None], axis=2)[:, :, 0]
        in_sight = (tick == now) & (last == tick)
        by_callout = teller != np.arange(count)[None, :, None]
        marked = self._marked_tick[:, players][:, :, enemies]
        by_mark = marked > last
        last = np.where(by_mark, marked, last)
        where = np.where(by_mark[..., None], self._marked_position[:, players][:, :, enemies], where)
        by_callout &= ~by_mark
        order = np.argsort(-last, axis=-1, kind="stable")
        told_error = np.take_along_axis(self._habit("place_error")[np.asarray(players)][teller], order, axis=-1)
        where = np.take_along_axis(where, order[..., None], axis=2)
        last, in_sight, by_callout = (np.take_along_axis(x, order, axis=-1) for x in (last, in_sight, by_callout))
        known = last != NEVER
        position = peek(self.batch.state, "positions")[:, players]
        relative = np.where(known[..., None], where - position[:, :, None, :], 0.0)
        ago = np.where(known, (now - last) * TICK, 0.0)
        noise = self.config.position_noise
        if noise is not None:
            # The error is tight in sight and grows with the range and with the seconds since the sighting. It changes
            # slowly, so more looks do not average it away.
            team = int(np.asarray(self.batch.team)[players[0]])
            sd = noise.near + noise.per_range * np.linalg.norm(relative, axis=-1) + noise.per_second_unseen * ago
            sd = sd * self._habit("place_error")[players][None, :, None]
            cover = noise.concealment
            if cover is not None:
                # Cover between the eye and the remembered place adds error. What it hides altogether is not in the
                # memory: the batch's sight decides that (`mapgen.sim.sight`), as it does for darkness and glare.
                sd = sd + cover.per_depth * self._remembered_cover(players, where, cover, now)
            dark = self.batch.low_light
            if dark is not None:
                # A remembered place in a dark area is as hard to place as a seen one.
                share = self._dark_share(
                    players, where, np.asarray(enemies)[order], in_sight, glare=noise.glare, dark=dark
                )
                strength = peek(self.batch.state, "low_light_strength")[:, None, None]
                sd = sd + strength * dark.per_dark * share * self._habit("poor_light")[players][None, :, None]
            error = sd[..., None] * np.take_along_axis(
                _slow_errors(self.seed, now, team, relative.shape), order[..., None], axis=2
            )
            relative = np.where(known[..., None], relative + error, 0.0)
        uncertainty = {}
        if noise is not None:
            # The error of a called place is already in it (`_hear_callouts`); the bot knows how large it can be.
            size = np.hypot(sd, np.where(by_callout, self.config.team_skills.mark_noise * told_error, 0.0))
            uncertainty = {"enemy_uncertainty": np.asarray(np.where(known, size, 0.0).astype(np.float32))}
        return {
            **uncertainty,
            "order": order,
            "enemies": enemies,
            "players": players,
            "own_seen": np.take_along_axis(tick != NEVER, order, axis=-1),
            "enemy_position": np.asarray(relative.astype(np.float32)),
            "enemy_seen_ago": np.asarray(ago.astype(np.float32)),
            "enemy_known": np.asarray(known),
            "enemy_in_sight": np.asarray(in_sight & known),
        }

    def _dark_share(
        self, players: Any, where: Any, agent: Any, in_sight: Any, *, glare: Glare | None, dark: Darkness
    ) -> Any:
        """R x P x E: the share (0..1) of missing light at each enemy slot's place, whose agent is `agent`; a lit
        flashlight on that agent adds its light. For an agent in sight, the beams that fall on it add theirs, and none
        is missing when its lamp faces the player (`mapgen.sim.weaponlights`). Night vision takes it all away."""
        light = np.array([a.light for a in self.batch.sim_map.areas], np.float32)
        level = light[np.asarray(self.batch.areas_under(jnp.asarray(where, jnp.float32)))]
        if glare is not None and glare.lit:
            bearer = np.isin(agent, glare.lit)
            level = glare_module.lit_light(glare, level, bearer, dark.full_light)
        state = self.batch.state
        shows = np.zeros(agent.shape, bool)
        if "beam_light" in state:
            rounds = np.arange(agent.shape[0])[:, None, None]
            viewers = np.asarray(players)[None, :, None]
            beams = peek(state, "beam_light")[rounds, viewers, agent]
            level = level + np.where(in_sight, dark.full_light * beams, 0.0)
            shows = in_sight & peek(state, "light_shows")[rounds, viewers, agent]
        goggles = peek(state, "night_vision_order") & peek(state, "night_vision_gear")
        return weaponlights.dark_share(level, dark.full_light, shows, goggles[:, players], np)

    def _enemy_gun(self, remembered: Mapping[str, Any]) -> dict[str, Any]:
        """R x L x E x `level1guns.ENEMY_FIELDS`: the gun read off each enemy slot when the player last saw it,
        known only for an enemy the player itself saw (a teammate's callout gives a place, not a gun); nothing
        without `kit_stats`."""
        if self._gun_stats is None or not self.config.kit_stats:
            return {}
        order, seen = np.asarray(remembered["order"]), np.asarray(remembered["own_seen"])
        enemies = np.asarray(remembered["enemies"])[order]
        stats = self._glances.guns(self._gun_stats, remembered["players"], enemies)
        known = np.concatenate([stats, np.ones((*seen.shape, 1))], axis=-1)
        return {"enemy_gun": np.asarray(np.where(seen[..., None], known, 0.0).astype(np.float32))}

    def _enemy_armour(self, remembered: Mapping[str, Any]) -> dict[str, Any]:
        """R x L x E x `ARMOUR_CLASSES`: the one-hot class read off each enemy slot, set only for an enemy the player
        itself saw; nothing without `armour_classes`."""
        worn = self.worn_armour()
        if worn is None or not self.config.armour_classes:
            return {}
        order, seen = np.asarray(remembered["order"]), np.asarray(remembered["own_seen"])
        enemies = np.asarray(remembered["enemies"])[order]
        classes = self._glances.armour(worn, remembered["players"], enemies)
        hot = np.eye(len(ARMOUR_CLASSES), dtype=np.float32)[classes] * seen[..., None]
        return {"enemy_armour": np.asarray(hot)}

    def _remembered_cover(self, players: Any, where: Any, cover: Concealment, now: int) -> Any:
        """R x P x E: the depth of cover from each player's eye to the place of each of its enemy slots."""
        state = self.batch.state
        eye = np.array([0.0, 0.0, EYE_HEIGHT])
        positions = peek(state, "positions")[:, players] + eye
        smoke, until = _peek_or(state, "smoke_center"), _peek_or(state, "smoke_until")
        depth = np.zeros(where.shape[:3])
        for r in range(where.shape[0]):
            volumes = cover_volumes(
                np,
                cover.foliage,
                smoke_center=None if smoke is None else np.asarray(smoke)[r],
                smoke_until=None if until is None else np.asarray(until)[r],
                smoke_radius=self.batch.smoke_radius,
                smoke_life=self.batch.smoke_life_ticks,
                smoke_density=cover.smoke_density,
                dust=None if "dust" not in state else peek(state, "dust")[r],
                tick=now,
            )
            count, slots = where.shape[1:3]
            grid = depth_through(np, positions[r], (where[r] + eye).reshape(-1, 3), **volumes)
            owner = np.arange(count)
            depth[r] = grid.reshape(count, count, slots)[owner, owner]
        return depth

    def _sight(self, team: int) -> Any:
        """R x P x E: which of `team`'s players sees which enemy at the batch's tick."""
        memory = self.batch.hook_state[self.batch.hooks.index(self._memory)]
        events = self._events[team]
        seen = peek(memory, "last_tick")[:, events.observers][:, :, events.targets]
        return seen == int(self.batch.tick)

    def before_tick(self) -> tuple[Any, Any, Any, Any]:
        """The state a tick's events are read against: who lived, their health, who saw whom and the respawns."""
        state = self.batch.state
        sight = {team: self._sight(team) for team in self._events}
        return (
            peek(state, "alive").copy(),
            peek(state, "health").copy(),
            sight,
            peek(state, "respawns").copy(),
        )

    def notice(self, before: tuple[Any, Any, Any, Any]) -> Any:
        """Feed one tick's shots, reloads, hits and deaths to the event trackers (`mapgen.sim.enemyevents`).

        Returns R x P: who died in the tick, also when a respawn in the same tick put them back on their feet."""
        alive_before, health_before, sight_before, respawns_before = before
        state = self.batch.state
        alive, health = peek(state, "alive"), peek(state, "health")
        shots = np.zeros(alive.shape, np.int32)
        reached = None
        reloading = np.zeros(alive.shape, bool)
        if self.config.combat:
            gun = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
            shots, reloading = peek(gun, "gun_shots"), peek(gun, "gun_kind") != 0
            reached = peek(state, "reached")
        hurt = alive_before & (health < health_before)
        died = alive_before & (~alive | (peek(state, "respawns") > respawns_before))
        positions = peek(state, "positions")
        tick = int(self.batch.tick)
        cover = self.config.position_noise.concealment if self.config.position_noise else None
        for team, events in self._events.items():
            sight = sight_before[team] | self._sight(team)
            # Cover decides only the chance of noticing a hit, a reload or a shot, so it is measured only when one
            # may happen.
            chance_needed = bool((hurt | died | reloading | (shots > 0)).any() and sight.any())
            covered = self._covered(events, cover, tick) > 0.0 if cover is not None and chance_needed else None
            events.update(
                tick,
                shots=shots,
                reloading=reloading,
                hurt=hurt | died,
                died=died,
                sight=sight,
                positions=positions,
                covered=covered,
                reached=reached,
            )
        return died

    def _covered(self, events: EnemyEvents, cover: Concealment, tick: int) -> Any:
        """R x P x E: the depth of cover between each observer's eye and each of its enemies."""
        state = self.batch.state
        eye = np.array([0.0, 0.0, EYE_HEIGHT])
        positions = peek(state, "positions")
        smoke, until = _peek_or(state, "smoke_center"), _peek_or(state, "smoke_until")
        depth = np.zeros((positions.shape[0], len(events.observers), len(events.targets)))
        for r in range(positions.shape[0]):
            volumes = cover_volumes(
                np,
                cover.foliage,
                smoke_center=None if smoke is None else np.asarray(smoke)[r],
                smoke_until=None if until is None else np.asarray(until)[r],
                smoke_radius=self.batch.smoke_radius,
                smoke_life=self.batch.smoke_life_ticks,
                smoke_density=cover.smoke_density,
                dust=None if "dust" not in state else peek(state, "dust")[r],
                tick=tick,
            )
            depth[r] = depth_through(
                np, positions[r][events.observers] + eye, positions[r][events.targets] + eye, **volumes
            )
        return depth

    def recalled(self, team: int, players: Any, enemies: Any) -> dict[str, Any]:
        """The fields of `level1recall.recall` for `team`, whose `players` have these `enemies`."""
        found = self.remembered(players, np.isin(np.arange(len(self.batch.team)), enemies))
        now, count = int(self.batch.tick), len(players)
        rounds = np.arange(self.config.rounds)
        rows, ally = np.ix_(rounds, players, players), ~np.eye(count, dtype=bool)[None]
        mates, order = self._mates, found["order"]
        known = mates.tick[rows] >= 0
        place = mates.place[rows]
        position = peek(self.batch.state, "positions")[:, players]
        ago, noted, shots = self._events[team].reading(now)
        feed = self._snapshot_at(now - round(CHANNELS.kill_feed_delay / TICK)) or self._history[0]
        out = {k: v for k, v in found.items() if k not in {"players", "enemies"}} | {
            "ally_place_known": known,
            "ally_position": np.where(known[..., None], place - position[:, :, None], 0.0),
            "ally_place_ago": np.where(known, (now - mates.tick[rows]) * TICK, 0.0),
            "ally_place_error": mates.error[rows],
            "ally_sees_enemy": self._called_sightings(players, now)[:, None] & ally,
            "ally_in_sight": mates.in_sight[rows],
            "ally_velocity": mates.velocity[rows],
            "enemy_event_ago": np.take_along_axis(ago, order[..., None], axis=2),
            "enemy_event_known": np.take_along_axis(noted, order[..., None], axis=2),
            "enemy_shot_count": np.take_along_axis(shots, order, axis=2),
            "fed_alive": feed.alive[:, enemies].sum(axis=-1),
            **self._enemy_gun(found),
            **self._enemy_armour(found),
        }
        if self.config.live_grenades:
            out["ally_saw_grenade"] = self._grenades_called()[:, players][:, None] & ally
        return out
