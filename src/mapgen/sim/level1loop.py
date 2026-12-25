"""A whole play of level 1 as one compiled loop: observation, network, orders, ticks, memory, credit and rewards.

`play_whole` plays an environment to its end in one call. `lax.scan` goes over the decisions. One decision is what
`Level1Env.observation`, a policy, `Level1Env.step` and the trainer do on the host. A play whose rounds are all over
stands still for the decisions that are left. The rows of the learning side stay on the device.

A compiled policy has ``compiled(bots) -> (decide, inputs, state)`` for a team of `bots`. ``decide(inputs, state, obs,
call)`` gives the action, its new state and the row it keeps of the decision; `decide` is hashable and part of the
program, `inputs` and `state` are arrays, `call` counts the decisions from 0.

After the last decision a play can work out more in the same call (`Finish`): the trainer its rewards and examples."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import (
    level1blast,
    level1device,
    level1draws,
    level1hearing,
    level1hints,
    level1items,
    level1memory,
    level1observe,
    level1own,
    level1recall,
    level1reports,
    level1senses,
    level1sight,
    level1watch,
    level2held,
)
from mapgen.sim import level1env as env_
from mapgen.sim.constants import TICK
from mapgen.sim.jaxbatch import _EYE_KEYS, DeviceState, _every_eye, as_held, device_tree
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Env, StepInfo


class Clock(NamedTuple):
    """What the host works out in 64 bits from the number of the tick, for every tick of the play."""

    time: Any
    time_left: Any  # ticks x R
    round_left: Any
    call: Any  # the newest round of callouts that has reached the team
    call_tick: Any
    step: Any  # the seconds of a decision: XLA divides by a constant otherwise than by an input, as the host does


class Side(NamedTuple):
    """The arrays of one commanded team."""

    maps: level1observe.Maps
    held: Any  # its orders (`HeldRows`), given before the play; None without the contract switch
    told: Any  # the tick from which its teammates know them; None: a level above gives orders during the play
    players: Any


class Tables(NamedTuple):
    """The arrays of a play that no tick changes."""

    sides: dict[int, Side]
    watchers: dict[int, Any]  # of both teams, also of one that nobody commands
    idle: dict[int, Any]  # the orders of the teams that nobody commands, which no tick changes
    clock: Clock
    keys: Any  # the keys of the draws, one for each round
    record_seats: Any
    team: Any
    items: Any
    ids: Any
    hearing: Any
    miss_dark: Any
    blast: Any  # `level1blast.Tables` of a play that follows the blasts
    above: Any = None  # what `Above.rule` reads
    report: Any = None  # the learning side of a play that takes it as an input (`play_whole`)


class Carry(NamedTuple):
    """What goes from tick to tick."""

    tick: Any
    core: dict[str, Any]
    owns: list[dict[str, Any]]
    memory: dict[str, Any]
    deaths: Any  # R x A
    before: Any  # R x A: the respawns at the last record
    policies: dict[int, Any]
    decisions: Any
    blast: Any  # `level1blast.Watch`, else None


class Keep(NamedTuple):
    """The entries of the state that a play keeps after each decision (`Played.frames`): each is where it is ("core",
    "memory" or the place of a hook) and its name. With `sight` also who sees whom (`JaxBatch.pair_sight`), with
    `blasts` what the blasts of each decision did to and by one team (`level1blast.Did`), and with `taken` the health
    that each agent lost in it."""

    entries: tuple[tuple[str | int, str], ...] = ()
    sight: bool = False
    blasts: bool = False
    taken: bool = False


class Played(NamedTuple):
    """What a play leaves on the device. `rows` (what the policy kept), `info` and `frames` (`Keep`) have the decisions
    on the first axis, and `played` says which of them were played. `start` is the frame before the first decision and
    `end` the one after the last. `tick` is the last tick and `deaths` (R x A) counts the deaths of every agent."""

    tick: Any
    deaths: Any
    rows: Any
    info: StepInfo
    frames: dict[str, Any]
    start: dict[str, Any]
    end: dict[str, Any]
    played: Any
    blasts: Any = None
    taken: Any = None  # R x A


class Finish(NamedTuple):
    """What a play works out after its last decision: `rule(inputs, played)`. `rule` is hashable and part of the
    program, `inputs` are arrays."""

    rule: Callable[[Any, Played], Any]
    inputs: Any


class Above(NamedTuple):
    """A level that leads the bots from above. `rule(inputs, core, owns, memory, tick)` works ahead of every decision,
    after `tick`: it gives the states with the orders that have come into force (`mapgen.sim.level2held`). `rule` is
    hashable and part of the program, `inputs` are arrays."""

    rule: Callable[..., tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]]
    inputs: Any


def _all_of(_inputs: Any, played: Played) -> Played:
    return played


def _some(state: Mapping[str, Any], names: Any) -> dict[str, Any]:
    return {k: state[k] for k in dict.fromkeys(names) if k in state}


class _Loop:
    """The parts of a decision. It reads Python values of `env`; every array comes in as an argument or is an input of
    the batch's programs (`JaxBatch._kept_fn`)."""

    def __init__(
        self, env: Level1Env, fixed: dict[int, level1observe.Fixed], decides: dict[int, Any], blasts: bool
    ) -> None:
        self.env, self.fixed, self.decides = env, fixed, decides
        self.blast = level1blast.rules_of(env) if blasts else None
        hooks = env.batch.hooks
        self.sight = hooks.index(env._memory)
        self.gun = hooks.index(env._engagement) if env.config.combat else None
        self.boom = next((i for i, h in enumerate(hooks) if isinstance(h, env_.JaxExplosives)), None)
        self.resupply = None if env._resupply is None else hooks.index(env._resupply)
        self.cache = None if env._cache_health is None else hooks.index(env._cache_health)
        self.rules = hooks.index(env.rules) if env._hints else None

    # -- reading --
    def _who(self, t: Tables, c: Carry) -> level1sight.Onlookers:
        return level1sight.Onlookers(
            _some(c.core, level1sight.STATE_KEYS),
            _every_eye(_some(c.core, _EYE_KEYS)),
            c.owns[0].get("perceived.view_yaw"),
            t.miss_dark,
        )

    def _guns(self, c: Carry) -> Any:
        if self.gun is None:
            return None
        gun = c.owns[self.gun]
        tables: Any = self.env._engagement._guns
        return (gun["gun_kind"], gun["gun_reload"], gun["gun_kit"], jnp.asarray(tables.by_round))

    def _given(self, t: Tables, c: Carry, team: int) -> dict[str, Any]:
        """The readings that `level1observe.live_of` takes from other rules (`Live.given`)."""
        env, fixed, tick = self.env, self.fixed[team], c.tick
        given: dict[str, Any] = {}
        if fixed.contract:
            given.update(level1reports.reading(c.memory, team=team, tick=tick))
        if fixed.team_counts and env._shows_hints:
            if team == LEARNER_TEAM and env._hints:
                given.update(level1hints.reading(c.memory, tick=tick, feed_deaths=self._feed_deaths(c)))
            else:
                given.update(level1hints.silent((fixed.rounds, len(fixed.players))))
        plugged: Any = env._level0_hook
        if fixed.level0_state:
            now, players, guns = t.clock.time[tick], t.sides[team].players, self._guns(c)
            if plugged is None:
                level0 = level1own.read(
                    c.memory,
                    team=team,
                    now=now,
                    position=c.core["positions"],
                    players=players,
                    core=_some(c.core, ("round_over",)),
                    guns=guns,
                )
            else:
                learners, rows = plugged.learners_held(c.owns[0], team)
                core = {n: c.core[n] for n in ("round_over", "crouched", "prone", "respawns", "lives")}
                level0 = level1own.read_level0(
                    learners, rows=jnp.asarray(rows), players=players, core=core, guns=guns, now=now
                )
            given.update({n: getattr(level0, n) for n in env_.LEVEL0_OWN_FIELDS})
            given.update(round_in_play=level0.round_in_play, in_weapon_lower_zone=level0.in_weapon_lower_zone)
        if fixed.hook0 and fixed.stance:
            tree, rows = plugged.learners_held(c.owns[0], team)
            given["bipod_stance"] = tree["motor"].bipod_stance[:, rows]
        return given

    def _feed_deaths(self, c: Carry) -> Any:
        enemies = jnp.asarray(np.asarray(self.env.batch.team) != LEARNER_TEAM)
        return level1recall.fed_deaths(c.memory, c.tick - env_.FEED_TICKS, enemies)

    def observe(self, t: Tables, c: Carry, team: int) -> tuple[Any, dict[str, Any], Any]:
        """The observation of `team`, the memory after it and who is in its enemy slots."""
        fixed, side, tick = self.fixed[team], t.sides[team], c.tick
        shape = (len(fixed.players), len(fixed.opponents), 3)
        held, told, call = side.held, side.held, t.clock.call[tick]
        if side.told is None:
            held, told = level2held.held_in(c.memory, team), level2held.told_in(c.memory, team)
        elif told is not None:
            known = tick >= side.told
            told = told._replace(kind=jnp.where(known, told.kind, env_.NEVER))
            call = jnp.where(known, call, -1)
        live = level1observe.Live(
            core=c.core,
            bots=c.owns[0],
            gun={} if self.gun is None else self._gun_of(c.owns[self.gun]),
            boom={} if self.boom is None else _some(c.owns[self.boom], level1hearing.OWN_KEYS),
            sight=_some(c.owns[self.sight], ("last_tick", "last_position")),
            resupply_next=c.owns[self.resupply]["next_tick"] if self.resupply is not None and fixed.contract else None,
            cache_left=None if self.cache is None else c.owns[self.cache]["left"],
            memory=c.memory,
            held=held,
            told=told,
            waypoints=call >= 0,
            errors=level1draws.slow_errors(t.keys, tick, team=team, shape=shape, look_ticks=env_.LOOK_TICKS),
            tick=tick,
            call_tick=t.clock.call_tick[tick],
            time=t.clock.time[tick],
            time_left=t.clock.time_left[tick],
            round_left=jnp.full(fixed.rounds, t.clock.round_left[tick]),
            given=self._given(t, c, team),
        )
        obs, memory, slots = level1observe.assembled(fixed, side.maps, live)
        # A decision is not fused with what made its observation: else a scaled place that is scaled back would round
        # otherwise than in a decision that is given the observation.
        return jax.lax.optimization_barrier(obs), memory, slots

    def _gun_of(self, gun: Mapping[str, Any]) -> dict[str, Any]:
        """Without the flash of a hit the observation takes no age of it (`level1observe.live_of`)."""
        flash = self.env.config.health_noise is not None
        return {k: v for k, v in gun.items() if flash or k != "health_age"}

    # -- the orders --
    def act(self, t: Tables, c: Carry, team: int, action: Any, seen: tuple[Any, Any]) -> tuple[Carry, Any]:
        """`Level1Env.set_action`: the state after it and the heads' orders as they are held. `seen` are the enemy
        slots (`observe`) and whether each is known."""
        fixed, side = self.fixed[team], t.sides[team]
        players, core, own, memory = side.players, dict(c.core), dict(c.owns[0]), c.memory
        pickup, orders = None, action.orders
        if orders is not None:
            pickup = orders.pickup_slot, orders.has_pickup, orders.pickup_point
            for name, asked in (
                ("siderail_order", orders.siderail),
                ("night_vision_order", orders.night_vision),
                ("suicide_order", orders.suicide),
            ):
                if asked is not None:
                    core[name] = core[name].at[:, players].set(orders.active & asked)
            orders = _resolved(orders, jnp.asarray(fixed.opponents), *seen)
            action = action._replace(orders=orders)
        if action.urgency is not None:
            action = action._replace(urgency=jnp.clip(action.urgency, 0.0, 1.0))
        for k, (path, value) in enumerate(jax.tree_util.tree_flatten_with_path(action)[0]):
            name = f"state.{team}.{k}"
            if value.shape != own[name].shape:
                field = ".".join(str(getattr(part, "name", part)) for part in path)
                raise env_.Level1EnvError(f"action.{field} must have shape {own[name].shape}, not {value.shape}")
            own[name] = value.astype(own[name].dtype)
        if fixed.contract:
            memory = level1items.decide(memory, team=team)
        if pickup is not None and pickup[0] is not None:
            slot, has, point = pickup
            memory = level1items.hold(memory, team=team, slot=slot, has_pickup=has, point=point, tick=c.tick)
            self._write_pickups(own, memory, team)
        return c._replace(core=core, owns=[own, *c.owns[1:]], memory=memory), orders

    def _write_pickups(self, own: dict[str, Any], memory: Mapping[str, Any], team: int) -> None:
        rows = self.env._pickup_rows()
        if team not in rows or env_.PICKUP_HAS not in own:
            return
        for name, held in ((env_.PICKUP_HAS, "has"), (env_.PICKUP_POINT, "point"), (env_.PICKUP_KIND, "kind")):
            own[name] = own[name].at[:, rows[team]].set(memory[f"pickup.{team}.{held}"])

    # -- a tick --
    def _counts(self, c: Carry) -> tuple[Any, Any]:
        if self.gun is None:
            none = jnp.zeros(c.deaths.shape, jnp.int32)
            return none, none
        return c.owns[self.gun]["kills"], c.owns[self.gun]["team_kills"]

    def _items(self, c: Carry) -> dict[str, Any]:
        assert self.gun is not None
        own = c.owns[self.gun]
        return {k.removeprefix(env_.ITEM): v for k, v in own.items() if k.startswith(env_.ITEM)}

    def tick_once(self, one: Callable[..., Any], keys: Any, t: Tables, c: Carry, died: Any) -> tuple[Carry, Any]:
        """`Level1Env.tick_start`, the tick and `Level1Env.tick_end`; `died` gathers who died in the step."""
        old, tick = c, c.tick + 1
        core, owns, _ = jax.vmap(one, in_axes=(0, 0, 0, None, None))(c.core, c.owns, keys, tick, tick)
        c = c._replace(tick=tick, core=core, owns=owns)
        hurt, gone = level1device.deaths_and_hurt(
            old.core["alive"],
            health_before=old.core["health"],
            respawns_before=old.core["respawns"],
            alive=core["alive"],
            health=core["health"],
            respawns=core["respawns"],
        )
        memory = self._notice(t, old, c, hurt, gone)
        kills, mates = self._counts(old)
        now_kills, now_mates = self._counts(c)
        victims, thrower = jnp.zeros((gone.shape[0], 0, gone.shape[1]), bool), jnp.zeros((gone.shape[0], 0), jnp.int32)
        if self.boom is not None:
            victims, thrower = owns[self.boom]["command_victims"], owns[self.boom]["command_agent"]
        memory = level1device.step_credit(
            memory,
            kills=kills,
            mates=mates,
            now_kills=now_kills,
            now_mates=now_mates,
            victims=victims,
            thrower=thrower,
            died=gone if self.gun is not None else jnp.zeros_like(gone),
            gun_killer=0 if self.gun is None else owns[self.gun]["killer"],
            team=t.team,
        )
        if self.env._feeds_items:
            before = self._items(old)
            shots = owns[self.gun].get("gun_shots", jnp.zeros(gone.shape, jnp.int32))  # type: ignore[index]
            names = (*level1sight.STATE_KEYS, "alive", "positions", "area_index", "reloading", "breaking_taken")
            memory = level1items.feed(
                t.items,
                memory,
                rules=self.env._item_rules,
                items=self._items(c),
                before={k: before[k] for k in ("kind", "pos")},
                core=_some(core, (*names, "pair_sight")),
                who=self._who(t, c),
                shots=shots,
                tick=tick,
            )
        c = c._replace(memory=memory)
        if self.blast is not None and self.boom is not None:
            c = c._replace(blast=level1blast.after_tick(self.blast, t.blast, c.blast, owns[self.boom]))
        return c, died | gone

    def _watch_blasts(self, t: Tables, c: Carry) -> Carry:
        """What the blasts' diagnosis takes from a decision, after its orders."""
        if self.blast is None:
            return c
        assert self.boom is not None
        watch = level1blast.decide(
            self.blast,
            t.blast,
            c.blast,
            memory=c.memory,
            core=_some(c.core, level1hearing.CORE_KEYS),
            own=_some(c.owns[self.boom], level1hearing.OWN_KEYS),
            who=self._who(t, c),
            tick=c.tick,
        )
        return c._replace(blast=watch)

    def _notice(self, t: Tables, old: Carry, c: Carry, hurt: Any, died: Any) -> dict[str, Any]:
        """`Level1Env._notice`."""
        shape = died.shape
        shots, reloading = jnp.zeros(shape, jnp.int32), jnp.zeros(shape, bool)
        reached = jnp.ones((*shape, shape[1]), bool)
        if self.gun is not None:
            gun = c.owns[self.gun]
            shots, reloading, reached = gun["gun_shots"], gun["gun_kind"] != 0, c.core["reached"]
        teams = tuple(self.env._watchers)
        sizes = {team: (len(w.observers), len(w.targets)) for team, w in t.watchers.items()}
        return level1recall.take_in(
            self.env._recall_rules,
            teams,
            tuple(t.watchers[team] for team in teams),
            c.memory,
            _some(c.core, level1recall.CORE_KEYS),
            tick=c.tick,
            saw=old.owns[self.sight]["last_tick"] == old.tick,
            last_tick=c.owns[self.sight]["last_tick"],
            draws=tuple(level1draws.tracker_draws(t.keys, c.tick, team=team, shape=sizes[team]) for team in teams),
            happened={
                "shots": shots,
                "reloading": reloading,
                "hurt": hurt | died,
                "died": died,
                "reached": reached,
            },
        )

    # -- after the ticks --
    def end(  # noqa: PLR0917 - what a step leaves
        self, t: Tables, start: Carry, c: Carry, died: Any, orders: dict[int, Any], report: int | None
    ) -> tuple[Carry, StepInfo]:
        """`Level1Env.end_step`: the state after the record, and the `StepInfo` of the team `report`."""
        env, config = self.env, self.env.config
        core, owns, memory, tick = c.core, list(c.owns), c.memory, c.tick
        boom = {} if self.boom is None else _some(owns[self.boom], level1watch.OWN_KEYS)
        for team in self.fixed:
            players = t.sides[team].players
            memory = level1watch.watch(
                memory,
                team=team,
                tick=tick,
                own=boom,
                ids=t.ids,
                players=players,
                areas=t.ids[core["area_index"][:, players]],
                agents=died.shape[1],
            )
        pickups = env._pickup_rows() if config.contract else {}
        if pickups:
            status, own = env._motor_hook.pickup_status(owns[0]), dict(owns[0])
            for team, rows in pickups.items():
                if team in env._tracks:
                    memory = level1own.report(memory, team=team, status=status[:, rows])
                if team in self.fixed and config.heads:
                    memory = level1items.report(memory, team=team, status=status[:, rows], tick=tick)
                    self._write_pickups(own, memory, team)
            owns[0] = own
        if config.level0_state:
            moved = level1own.moved_since(
                core["positions"], start.core["positions"], core["respawns"], before=start.before
            )
            for team in env._tracks:
                memory = level1own.advance(
                    memory,
                    team=team,
                    orders=level1own.last_orders(orders[team]) if team in orders else t.idle[team],
                    moved=moved,
                    players=t.watchers[team].observers,
                    died=died,
                    now=t.clock.time[tick],
                    dt=t.clock.step,
                )
        mates = jax.vmap(env.batch.teammate_sight, in_axes=(0, None))(core, tick)
        c = c._replace(owns=owns, memory=memory, deaths=c.deaths + died)
        c = c._replace(memory=self._record(t, c, mates), before=core["respawns"], decisions=c.decisions + 1)
        return c, self._info(t, start, c, died, mates, report)

    def _record(self, t: Tables, c: Carry, mates: Any) -> dict[str, Any]:
        """`Level1Env._record`."""
        env, config, core, tick = self.env, self.env.config, c.core, c.tick
        rounds, agents = c.deaths.shape
        yaw = c.owns[0].get("perceived.view_yaw", jnp.zeros((rounds, agents), jnp.float32))
        memory = level1senses.note_marks(env._sense_rules, c.memory, _some(core, level1senses.CORE_KEYS), yaw)
        grenade = jnp.zeros((rounds, agents), bool)
        if config.live_grenades:
            assert self.boom is not None
            memory, grenade = level1hearing.listen(
                env._hearing_rules,
                t.hearing,
                memory,
                core=_some(core, level1hearing.CORE_KEYS),
                own=_some(c.owns[self.boom], level1hearing.OWN_KEYS),
                who=self._who(t, c),
                deaths=c.deaths,
                tick=tick,
                items=self._items(c) if env._feeds_items else None,
            )
        if config.contract:
            names = ("respawns", "resupplied", "explosive_count", "kit_row", "night_vision_gear")
            gun = {} if env.kits is None else _some(c.owns[self.gun], ("gun_list_kit", "gun_kit"))  # type: ignore[index]  # ty: ignore[invalid-argument-type]
            for team, rules in env._report_rules.items():
                memory = level1reports.send(memory, team=team, rules=rules, tick=tick, core=_some(core, names), gun=gun)
        held = c.owns[self.gun]["gun_kit"] if self.gun is not None else jnp.asarray(env._guns_in_hand())
        call = t.clock.call[tick]
        memory = level1recall.record(
            config.team_skills,
            config.position_noise,
            t.record_seats,
            (config.armour_misread, config.weapon_misread),
            memory=memory,
            world=level1memory.World(
                alive=core["alive"],
                positions=core["positions"],
                respawns=core["respawns"],
                deaths=c.deaths,
                sees=None,
                sees_mate=mates,
                held=held,
                sees_grenade=grenade,
                habits=None,
            ),
            last_tick=c.owns[self.sight]["last_tick"],
            draws=level1draws.record_draws(t.keys, tick, call, agents=agents),
            at=(tick, call, t.clock.call_tick[tick]),
        )
        if self.rules is None:
            return memory
        rules: Any = env.rules
        own = c.owns[self.rules]
        alive, pool, countdown, running = level1hints.lives(
            core["alive"], rules._attacks, own["pool"], own["countdown"], rules._lives_limits[1]
        )
        return level1hints.take(
            memory,
            tick=tick,
            receives=core["alive"][:, t.sides[LEARNER_TEAM].players],
            alive=alive,
            pool=pool,
            countdown=countdown,
            running=running,
            feed_deaths=self._feed_deaths(c._replace(memory=memory)),
        )

    def _sides(self, t: Tables, report: int | None) -> tuple[Any, Any]:
        """The agents of the learning side and those of the other one."""
        first = np.asarray(self.env.batch.team) == (LEARNER_TEAM if report is None else report)
        players, foes = np.flatnonzero(first), np.flatnonzero(~first)
        if report is not None:
            return players, foes
        mine = t.report == LEARNER_TEAM
        return jnp.where(mine, players, foes), jnp.where(mine, foes, players)

    def _info(  # noqa: PLR0917 - what a step leaves
        self, t: Tables, start: Carry, c: Carry, died: Any, mates: Any, report: int | None
    ) -> StepInfo:
        players, foes = self._sides(t, report)
        health, core = start.core["health"][:, players], c.core
        drop = jnp.maximum(health - core["health"][:, players], 0.0)
        living, gone = core["alive"], died[:, players]
        mates = mates & living[:, :, None] & living[:, None, :]
        seen = c.owns[self.sight]["last_tick"] == c.tick
        full = env_.FULL_HEALTH
        return StepInfo(
            positions=core["positions"][:, players].astype(jnp.float32),
            sees_mate=mates[:, players][:, :, players],
            sees_enemy=seen[:, players][:, :, foes],
            dealt=(c.memory["step.kills"][:, players] * full).astype(jnp.float32),
            taken=jnp.where(gone, health, drop).astype(jnp.float32),
            to_teammates=(c.memory["step.team_kills"][:, players] * full).astype(jnp.float32),
            died=gone,
            alive=start.core["alive"][:, players],
            kills=died[:, foes].sum(axis=1).astype(jnp.int32),
            deaths=gone.sum(axis=1).astype(jnp.int32),
            done=core["round_over"],
        )

    # -- the play --
    def _frame(self, keep: Keep, c: Carry) -> dict[str, Any]:
        held = {"core": c.core, "memory": c.memory}
        frame = {name: (held[where] if isinstance(where, str) else c.owns[where])[name] for where, name in keep.entries}
        if keep.sight:
            frame["pair_sight"] = jax.vmap(self.env.batch.pair_sight, in_axes=(0, None))(c.core, c.tick)
        return frame

    def program(
        self, report: int | None, decisions: int, keep: Keep, rule: Callable[..., Any] | None, above: Any = None
    ) -> Callable[..., Any]:
        """The loop over (tables, round keys, the inputs of the policies and of `rule`, `Carry`): the last `Carry` and
        what `rule` makes of the play. Without a `rule` nothing is kept of the decisions, and the inputs of `rule` are
        how many are played at most."""
        one = self.env.batch._frame_fn(mates=False)
        ticks = self.env.ticks_per_step

        def decide(t: Tables, keys: Any, inputs: dict[int, Any], c: Carry) -> tuple[Carry, tuple[Any, ...]]:
            zero = level1device.step_setup(*c.deaths.shape)
            if above is not None:
                core, owns, memory = above(t.above, c.core, c.owns, c.memory, c.tick)
                c = c._replace(core=core, owns=owns, memory=memory)
            start = c
            seen, actions, orders, states, rows = {}, {}, {}, {}, {}
            for team in self._order(report):
                obs, memory, slots = self.observe(t, c, team)
                c = c._replace(memory=memory)
                seen[team] = slots, obs.enemy_known
                actions[team], states[team], rows[team] = self.decides[team](
                    inputs[team], c.policies[team], obs, c.decisions
                )
            row = _of_side(rows, report, t.report)
            for team in sorted(self.fixed, key=lambda team: team != LEARNER_TEAM):
                c, orders[team] = self.act(t, c, team, actions[team], seen[team])
            c = self._watch_blasts(t, c._replace(policies=states, memory={**c.memory, **zero}))

            def going(x: tuple[Any, ...]) -> Any:
                return (x[0] < ticks) & ~jnp.all(x[1].core["round_over"])

            def play(x: tuple[Any, ...]) -> tuple[Any, ...]:
                return x[0] + 1, *self.tick_once(one, keys, t, x[1], x[2])

            _, c, died = jax.lax.while_loop(going, play, (jnp.int32(0), c, jnp.zeros(c.deaths.shape, bool)))
            c, info = self.end(t, start, c, died, orders, report)
            taken = _taken(start, c, died) if keep.taken else None
            return c, (row, info, self._frame(keep, c), None if c.blast is None else c.blast.did, taken)

        def bare(t: Tables, keys: Any, inputs: dict[int, Any], most: Any, first: Carry) -> Any:
            def going(x: tuple[Any, Carry]) -> Any:
                return (x[0] < most) & ~jnp.all(x[1].core["round_over"])

            def turn(x: tuple[Any, Carry]) -> tuple[Any, Carry]:
                return x[0] + 1, decide(t, keys, inputs, x[1])[0]

            return jax.lax.while_loop(going, turn, (jnp.int32(0), first))[1], None

        if rule is None:
            return bare

        def loop(t: Tables, keys: Any, inputs: dict[int, Any], given: Any, first: Carry) -> Any:
            shapes = jax.eval_shape(decide, t, keys, inputs, first)[1]

            def turn(c: Carry, _: Any) -> tuple[Carry, Any]:
                over = jnp.all(c.core["round_over"])
                still = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), shapes)
                c, out = jax.lax.cond(over, lambda c: (c, still), lambda c: decide(t, keys, inputs, c), c)
                return c, (*out, ~over)

            c, (rows, info, frames, blasts, taken, played) = jax.lax.scan(turn, first, None, length=decisions)
            start, end = self._frame(keep, first), self._frame(keep, c)
            return c, rule(given, Played(c.tick, c.deaths, rows, info, frames, start, end, played, blasts, taken))

        return loop

    def _order(self, report: int | None) -> list[int]:
        """The learning side sees first. Where it is an input the learners' team does: what one side sees changes
        nothing that the other one sees."""
        first = LEARNER_TEAM if report is None else report
        return sorted(self.fixed, key=lambda team: team != first)


def _of_side(values: Mapping[int, Any], report: int | None, given: Any) -> Any:
    """The entry of the learning side: that of `report`, or with None that of the team in `given`, an input."""
    if report is not None:
        return values.get(report, {})
    ours, theirs = values[LEARNER_TEAM], values[OPPONENT_TEAM]
    return jax.tree.map(lambda a, b: jnp.where(given == LEARNER_TEAM, a, b), ours, theirs)


def _taken(start: Carry, c: Carry, died: Any) -> Any:
    """R x A: the health that each agent lost in a decision, as `StepInfo.taken` has it for one team."""
    health = start.core["health"]
    drop = jnp.maximum(health - c.core["health"], 0.0)
    return jnp.where(died, health, drop).astype(jnp.float32)


def _resolved(orders: Any, opponents: Any, slots: Any, known: Any) -> Any:
    """`Level1Env._resolve_slots`, without what the core and the memory keep."""
    shape = orders.fire.shape
    off = jnp.zeros(shape, bool)
    fill = {n: off for n in ("bipod", "prone", *env_._CHARGE_ASKS) if getattr(orders, n) is None}
    if orders.fire_mode is None:
        fill["fire_mode"] = jnp.full(shape, env_.FIRE_WEAPON, jnp.int32)
    if orders.sights is None:
        fill["sights"] = jnp.full(shape, env_.SIGHTS_BY_RULE, jnp.int32)
    agents, slot = opponents[slots], jnp.asarray(orders.aim_slot)
    at = jnp.clip(slot, 0, agents.shape[-1] - 1)[..., None]
    picked = jnp.take_along_axis(agents, at, axis=-1)[..., 0]
    sure = jnp.take_along_axis(known, at, axis=-1)[..., 0]
    return orders._replace(
        pickup_slot=None,
        has_pickup=None,
        pickup_point=None,
        siderail=None,
        night_vision=None,
        suicide=None,
        aim_agent=jnp.where((slot >= 0) & sure, picked, -1).astype(jnp.int32),
        **fill,
    )


def _clock(env: Level1Env, last: int) -> Clock:
    # As `JaxBatch.time` and `Level1Env.observation` work them out.
    time = np.arange(last + 1) * TICK
    calls = [level1memory.arriving_call(int(tick)) for tick in range(last + 1)]
    left = np.maximum(np.asarray(env.clock)[None] - time.reshape(-1, *[1] * np.ndim(env.clock)), 0.0)
    left = np.asarray(left, np.float32).reshape(last + 1, -1) * np.ones(env.config.rounds, np.float32)
    return Clock(
        jnp.asarray(time, jnp.float32),
        jnp.asarray(left),
        jnp.asarray(np.maximum(env.config.episode_seconds - time, 0.0), jnp.float32),
        jnp.asarray(calls, jnp.int32),
        jnp.asarray([level1memory.call_tick(call) for call in calls], jnp.int32),
        jnp.asarray(env.ticks_per_step * TICK, jnp.float32),
    )


def play_whole(
    env: Level1Env,
    policies: Mapping[int, Any],
    report: int = LEARNER_TEAM,
    *,
    keep: Keep | None = None,
    finish: Finish | None = None,
    blasts: int = LEARNER_TEAM,
    either: bool = False,
) -> Any:
    """Play `env` to its end in one call. `policies` holds the compiled policy of each team; the orders of the play
    are given before it (`Level1Env.set_order`). `report` is the learning side, and `blasts` the team whose blasts are
    followed (`Keep.blasts`). With `either` the learning side is an input, so both seatings of a game share a program;
    the two teams need equal numbers of bots and policies that keep the same rows. Gives what `finish` makes of the
    play, without one the `Played`. The state at the end is in `env`, without the number of the tick (`Played.tick`)."""
    if env._outer is not None:
        raise env_.Level1EnvError("the level above plays its rounds itself")
    keep, finish = keep or Keep(), finish or Finish(_all_of, None)
    return _prepared(env, policies, report, keep, finish, blasts=blasts, either=either)()[1]


def prepare_led(env: Level1Env, policies: Mapping[int, Any], above: Above, count: int) -> Callable[[], Any]:
    """The rounds of a level above, which gives the orders during the play: up to `count` ticks of them in one call,
    ready to run. The call leaves the states and gives the last tick, on the device."""
    if env.ticks_per_step != 1:
        raise env_.Level1EnvError("a level above gives its orders at every tick")
    run_ = _prepared(env, policies, LEARNER_TEAM, Keep(), None, above, count)
    return lambda: run_()[0]


def _prepared(  # noqa: PLR0917 - what a play is made of
    env: Level1Env,
    policies: Mapping[int, Any],
    report: int,
    keep: Keep,
    finish: Finish | None,
    above: Above | None = None,
    count: int | None = None,
    *,
    blasts: int = LEARNER_TEAM,
    either: bool = False,
) -> Callable[[], tuple[Any, Any]]:
    """A play, ready to run: the last tick, and what `finish` makes of the play."""
    batch, config = env.batch, env.config
    parts = {team: policy.compiled(len(env._team_players(team))) for team, policy in policies.items()}
    fixed = {team: level1observe.fixed_of(env, team) for team in policies}
    last = batch.limit_ticks + 1
    share = 0
    sides = {}
    for team in policies:
        if config.contract and above is None:
            given = env._order_log.get(team)
            due = math.inf if not given else given[-1][0] + env_.SHARE_DELAY
            share = next((k for k in range(last + 1) if due <= k * TICK + 1e-6), last + 1)
        sides[team] = Side(
            level1observe.maps_of(env, fixed[team]),
            env._held_now(team) if config.contract and above is None else None,
            jnp.asarray(share, jnp.int32) if above is None else None,
            jnp.asarray(fixed[team].players),
        )
    tables = Tables(
        sides,
        env._watchers,
        {
            team: jax.tree.map(jnp.asarray, level1own.last_orders(env._orders[team]))
            for team in env._tracks
            if team not in policies
        },
        _clock(env, last),
        level1draws.round_keys(env.seed, config.rounds),
        env._record_seats,
        jnp.asarray(batch.team),
        env._item_map() if env._feeds_items else None,
        jnp.asarray(np.asarray(batch.geometry.ids), jnp.int32),
        env._hearing_tables() if config.live_grenades else None,
        None if env._miss_dark is None else jnp.asarray(env._miss_dark),
        level1blast.tables_of(env, blasts) if keep.blasts else None,
        None if above is None else above.inputs,
        jnp.asarray(report, jnp.int32) if either else None,
    )
    first = Carry(
        jnp.asarray(batch.tick, jnp.int32),
        device_tree(batch.state),
        [device_tree(own) for own in batch.hook_state],
        dict(env.remembers),
        jnp.asarray(env.death_counts),
        jnp.asarray(as_held(batch.state, "respawns") if env._before is None else env._before),
        {team: state for team, (_, _, state) in parts.items()},
        jnp.asarray(0, jnp.int32),
        level1blast.started(*env.death_counts.shape, env._grenade_hook()[1]["command_kind"].shape[1])
        if keep.blasts
        else None,
    )
    most = batch.limit_ticks + 1 - batch.tick
    decisions = math.ceil((most if count is None else min(count, most)) / env.ticks_per_step)
    # The number of the decisions is no part of a program that keeps nothing of them.
    bound = decisions if finish is not None else None
    rule, leads = None if finish is None else finish.rule, None if above is None else above.rule
    decides = {team: decide for team, (decide, _, _) in parts.items()}
    side = None if either else report
    key = ("level1", tuple(fixed.items()), tuple(decides.items()), side, bound, keep, rule, leads)
    loop = batch._kept_fn(
        key, lambda: _Loop(env, fixed, decides, keep.blasts).program(side, decisions, keep, rule, leads)
    )
    inputs = {team: jax.tree.map(jnp.asarray, given) for team, (_, given, _) in parts.items()}
    given = jnp.asarray(decisions, jnp.int32) if finish is None else finish.inputs
    args = jax.tree.map(jnp.asarray, (tables, jnp.asarray(batch.keys), inputs, given, first))

    def play() -> tuple[Any, Any]:
        carry, result = run(loop, args)
        batch.state = DeviceState(carry.core)
        batch.hook_state = [DeviceState(own) for own in carry.owns]
        env.remembers, env.death_counts, env._before = carry.memory, carry.deaths, carry.before
        return carry.tick, result

    return play


def run(loop: Callable[..., Any], args: tuple[Any, ...]) -> Any:
    """The call that plays: from here until its caller reads the result, nothing goes between host and device."""
    return loop(*args)


__all__ = ["Above", "Finish", "Keep", "Played", "play_whole", "prepare_led"]
