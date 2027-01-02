"""The level-2 model of `mapgen.sim.core` for the puppets of one team: its input, its orders and when it decides.

The input comes from core's own function and the orders from core's own decoder, so neither is written twice. This
module turns what the plugin reports into the arrays that they read. It has one recurrent state for the team.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from mapgen.build.core_policy import SLOTS, CoreCommander, _blinded, _in_view
from mapgen.build.puppet_protocol import TeamMember
from mapgen.sim.core.adapters import COMMANDER_TEAMMATE_STRIDE, extract_commander_obs
from mapgen.sim.core.hierarchy import (
    COMMANDER_ACTION_DIM,
    COMMANDER_GROUP_ORDER_DIM,
    COMMANDER_KEEP_DIM,
    COMMANDER_TARGET_OFFSET_SCALE,
    GOAL_HOLD,
    GOAL_LEAVE,
    GOAL_MOVE,
    GOAL_TAKE,
    MAX_COMMANDER_GROUPS,
    BotOrder,
    decode_commander_action,
    empty_bot_order,
    project_l2_order_obs,
)
from mapgen.sim.core.hierarchy_l2 import _apply_order_hold_gate
from mapgen.sim.core.state import TEAM_INSURGENT, TEAM_SECURITY, BucketCaps, SimStaticTables, init_empty_state

if TYPE_CHECKING:
    from mapgen.sim.core.map_bridge import MapSpec
    from mapgen.sim.policy import Observation

# The slots for the enemies that the team sees, after those of the teammates.
ENEMY_SLOTS: Final = SLOTS
KINDS: Final = {GOAL_MOVE: "move", GOAL_TAKE: "take", GOAL_HOLD: "hold", GOAL_LEAVE: "leave"}
# Core reads its clock as `1 - tick / max_ticks`. The share of the clock is passed to it in steps of one in this many.
_CLOCK_STEPS: Final = 1_000_000
# Seconds by which the game's clock must rise to count as set anew.
_CLOCK_RISE: Final = 1.0


class _Slots(NamedTuple):
    """The state that core's team input reads: the slots of the teammates, then those of the seen enemies."""

    position: jax.Array  # total x 3, in the places of the map's tables
    used: jax.Array
    alive: jax.Array
    health: jax.Array
    controlled: jax.Array
    sight: jax.Array  # total x total
    stage: jax.Array
    capture: jax.Array
    counter: jax.Array
    tick: jax.Array


@partial(jax.jit, static_argnames=("team", "agents", "attacking_team"))
def _team_input(slots: _Slots, tables: SimStaticTables, *, team: int, agents: int, attacking_team: int) -> jax.Array:
    """Core's team input from a state of one row."""
    position, used, alive, health, controlled, sight, stage, capture, counter, tick = slots
    total = position.shape[0]
    empty = init_empty_state(jax.random.key(0), 1, BucketCaps(agents=total, rays=0))
    enemy = TEAM_INSURGENT if team == TEAM_SECURITY else TEAM_SECURITY
    far = jnp.arange(tables.area_centers.shape[0]) >= tables.num_areas
    gaps = ((position[:, None] - tables.area_centers) ** 2).sum(-1)
    area = jnp.argmin(jnp.where(far, jnp.inf, gaps), axis=-1)
    a = empty.agents
    state = empty._replace(
        tick=tick[None].astype(empty.tick.dtype),
        agents=a._replace(
            pos=position[None],
            health=health[None].astype(a.health.dtype),
            alive=alive[None],
            active_mask=used[None],
            team=jnp.where(jnp.arange(total) < agents, team, enemy)[None].astype(a.team.dtype),
            area_idx=area[None].astype(a.area_idx.dtype),
        ),
        perception=empty.perception._replace(sight_matrix=sight[None]),
        objectives=empty.objectives._replace(
            stage=stage[None].astype(empty.objectives.stage.dtype),
            capture_progress=capture[None].astype(empty.objectives.capture_progress.dtype),
            counterattack=counter[None].astype(empty.objectives.counterattack.dtype),
        ),
    )
    obs = extract_commander_obs(
        jnp.zeros((1, total, 1)),
        state,
        controlled_agent=0,
        controlled_mask=controlled[None],
        team_commander=True,
        max_ticks=_CLOCK_STEPS,
        attacking_team=attacking_team,
        tables=tables,
    )[0]
    # Core counts the seen enemies as a share of all its slots. In the training those were the `agents` slots.
    share = total / agents
    mates = obs[: total * COMMANDER_TEAMMATE_STRIDE].reshape(total, COMMANDER_TEAMMATE_STRIDE)[:agents]
    rest = obs[total * COMMANDER_TEAMMATE_STRIDE :]
    return jnp.concatenate([mates.at[:, -1].multiply(share).ravel(), rest.at[0].multiply(share)])


@partial(jax.jit, static_argnames="total")
def _decode(action: jax.Array, stage: jax.Array, tables: SimStaticTables, prev: BotOrder, *, total: int) -> BotOrder:
    """Core's decoder, which reads of a state only the number of slots and the stage."""
    state = SimpleNamespace(
        agents=SimpleNamespace(alive=jnp.zeros((1, total), jnp.bool_)),
        objectives=SimpleNamespace(stage=stage[None]),
    )
    return decode_commander_action(action, state, tables, prev_orders=prev)  # ty: ignore[invalid-argument-type]


def _groups(action: npt.NDArray[np.float32], stage: int, tables: SimStaticTables, total: int) -> npt.NDArray[np.int64]:
    """The group of each slot. Core's decoder does not say it, so it decodes the same assignment with a target that
    names the group."""
    marks = np.linspace(-0.75, 0.75, MAX_COMMANDER_GROUPS, dtype=np.float32)
    probe = np.array(action, np.float32)
    probe[:, COMMANDER_KEEP_DIM + 1 : COMMANDER_KEEP_DIM + MAX_COMMANDER_GROUPS * COMMANDER_GROUP_ORDER_DIM : 5] = marks
    none = empty_bot_order(1, total)
    decoded = _decode(jnp.asarray(probe), jnp.asarray(stage), tables, none, total=total)
    base = np.asarray(
        _decode(jnp.zeros((1, COMMANDER_ACTION_DIM)), jnp.asarray(stage), tables, none, total=total).target_xy
    )
    offset = (np.asarray(decoded.target_xy) - base)[0, :, 0] / COMMANDER_TARGET_OFFSET_SCALE
    return np.abs(offset[:, None] - marks[None]).argmin(-1)


class CommanderTeam:
    """The level 2 of one team in the rounds of one server."""

    def __init__(self, commander: CoreCommander, spec: MapSpec, team: int, dt: float) -> None:
        self._commander = commander
        self._spec = spec
        self._team = team
        self._dt = dt
        self._total = commander.agents + ENEMY_SLOTS
        self._act = jax.jit(commander.policy.act_fn)
        self.restart()

    def restart(self) -> None:
        """A new round: no memory, no orders, nobody has a slot."""
        commander = self._commander
        self.slots: dict[int, int] = {}  # by user id
        self._puppets: dict[int, TeamMember] = {}
        self._hidden = np.zeros((1, int(commander.policy.params.enc_b1.shape[0])), np.float32)
        self._fresh = True
        self.orders = empty_bot_order(1, self._total)
        self._groups = np.zeros(self._total, np.int64)
        self._decision: int | None = None  # the number of the last decision, its tick over the stride
        self._stage, self._capture, self._counter = 0, 0.0, False
        self.record: dict[str, object] | None = None  # of the last step, None when the model did not decide
        self._time_share: float | None = None  # of the game's clock that is left, None while no clock was reported
        self._time_full, self._time_left = 0.0, 0.0  # seconds: the length of the running clock and what was last read
        self._time_of: tuple[int, bool] | None = None  # the stage and counterattack that the clock belongs to

    def members(self, observations: Sequence[Observation], members: Sequence[TeamMember] | None) -> list[TeamMember]:
        """The team. Without the plugin's list: the puppets that report, and those that did before, as dead."""
        if members is not None:
            return list(members)
        living = {o.player: TeamMember(o.player, True, o.health > 0, o.health, o.position) for o in observations}
        dead = {i: replace(m, alive=False, health=0) for i, m in self._puppets.items() if i not in living}
        self._puppets = {**dead, **living}
        return list(self._puppets.values())

    def _gate_tick(self, decision: int) -> int:
        """The tick that core's hold gate judges the decision `decision` by. Core decides at every stride. After a gap
        without requests this is the last missed decision at which core would have taken new orders."""
        stride, hold = self._commander.stride, self._commander.hold
        if self._decision is None or hold <= 0:
            return decision * stride
        period = math.lcm(stride, hold)
        opening = decision * stride // period * period
        return opening if opening > self._decision * stride else decision * stride

    def _assign(self, team: Sequence[TeamMember]) -> None:
        """Give each new player the lowest slot that no listed player holds, the puppets first: core's training has
        the team in the first slots."""
        listed = {m.id for m in team}
        for m in sorted(team, key=lambda m: (not m.puppet, m.id)):
            if m.id in self.slots:
                continue
            taken = {slot for i, slot in self.slots.items() if i in listed}
            slot = next((s for s in range(self._commander.agents) if s not in taken), None)
            if slot is None:
                continue
            self.slots = {i: s for i, s in self.slots.items() if s != slot}
            self.slots[m.id] = slot

    def _read_clock(self, left: float) -> None:
        """Take the seconds that the game's clock has left. The game reports no length, so the length of a clock is the
        most that it showed since it was set anew: at another stage, at the start or end of a counterattack, or when it
        rose. Before the clock first runs it reads 0, and all of the time is left."""
        if left <= 0:
            self._time_share = 1.0 if self._time_full <= 0 else 0.0
            return
        clock = (self._stage, self._counter)
        if clock != self._time_of or left > self._time_left + _CLOCK_RISE:
            self._time_full = left
        self._time_full = max(self._time_full, left)
        self._time_of, self._time_left = clock, left
        self._time_share = left / self._time_full

    def input(self, observations: Sequence[Observation], team: Sequence[TeamMember], time: float) -> jax.Array:
        """The model's input at the time `time` of its round clock. What a human sees is not reported, so it is left
        out: a human's count of seen enemies is 0."""
        self._assign(team)
        agents, total, spec = self._commander.agents, self._total, self._spec
        origin = np.asarray((*spec.origin_xy, 0.0), np.float32)
        position = np.zeros((total, 3), np.float32)
        used, alive, controlled = (np.zeros(total, np.bool_) for _ in range(3))
        health = np.zeros(total, np.float32)
        sight = np.zeros((total, total), np.bool_)
        for m in team:
            slot = self.slots.get(m.id)
            if slot is None:
                continue
            used[slot], alive[slot], controlled[slot] = True, m.alive, m.puppet
            health[slot] = m.health if m.alive else 0
            position[slot] = np.asarray(m.position, np.float32) - origin
        enemies: dict[int, int] = {}  # id to slot
        for o in observations:
            slot = self.slots.get(o.player)
            if slot is None or o.health <= 0 or _blinded(o):
                continue
            for c in _in_view(o, o.enemies, ENEMY_SLOTS):
                if c.id not in enemies:
                    if len(enemies) == ENEMY_SLOTS:
                        continue
                    enemies[c.id] = agents + len(enemies)
                    at = enemies[c.id]
                    used[at], alive[at] = True, True
                    position[at] = np.asarray(c.position, np.float32) - origin
                sight[slot, enemies[c.id]] = True
        # Between two objectives the report has none: the last one stands.
        objective = next((o.objective for o in observations if o.objective is not None), None)
        if objective is not None:
            self._stage, self._capture = objective.index, objective.captured_fraction
            self._counter = bool(objective.counterattack)
            left = objective.counterattack_left if self._counter else objective.round_left
            if left is not None:
                self._read_clock(left)
        share = self._time_share
        if share is None:  # No clock is reported: the time of the round against that of the training.
            max_ticks = self._commander.max_ticks
            max_ticks = spec.rules.round_time_ticks if max_ticks is None else max_ticks
            share = max(0.0, 1.0 - round(time / self._dt) / max_ticks)
        slots = _Slots(
            position=jnp.asarray(position),
            used=jnp.asarray(used),
            alive=jnp.asarray(alive),
            health=jnp.asarray(health),
            controlled=jnp.asarray(controlled),
            sight=jnp.asarray(sight),
            stage=jnp.asarray(self._stage),
            capture=jnp.asarray(self._capture, jnp.float32),
            counter=jnp.asarray(self._counter),
            tick=jnp.asarray(round((1.0 - share) * _CLOCK_STEPS)),
        )
        return _team_input(
            slots,
            spec.tables,
            team=self._team,
            agents=agents,
            attacking_team=int(spec.rules.attacking_team),
        )

    def step(
        self,
        observations: Sequence[Observation],
        members: Sequence[TeamMember] | None,
        time: float,
    ) -> None:
        """Decide if the model is due at `time` of its round clock. As in core, it decides every `stride` ticks, and
        core's hold gate says when new orders replace the held ones."""
        self.record = None
        team = self.members(observations, members)
        commander = self._commander
        decision = round(time / self._dt) // commander.stride
        if decision == self._decision:
            self._assign(team)
            return
        obs = self.input(observations, team, time)
        action, hidden, _ = self._act(obs[None], jnp.asarray(self._hidden), prev_done=jnp.asarray([self._fresh]))
        self._hidden, self._fresh = np.asarray(hidden), False
        first = self._decision is None
        action = np.asarray(action, np.float32)[:, :COMMANDER_ACTION_DIM]
        prev = self.orders
        tick = jnp.asarray([self._gate_tick(decision)])
        self._decision = decision
        decoded = _decode(jnp.asarray(action), jnp.asarray(self._stage), self._spec.tables, prev, total=self._total)
        self.orders = _apply_order_hold_gate(decoded, prev, tick, commander.hold)
        # The gate does not say whether it opened, and new orders can equal the old ones: ask it with marked ones.
        zero, one = (prev._replace(urgency=jnp.full_like(prev.urgency, v)) for v in (0.0, 1.0))
        opened = bool(_apply_order_hold_gate(one, zero, tick, commander.hold).urgency[0, 0])
        # Core keeps the old orders when the model's first output says so.
        new = first or (opened and float(action[0, 0]) > 0.0)
        if new:
            self._groups = _groups(action, self._stage, self._spec.tables, self._total)
        self.record = self._record(team, observations[0].time, new=new)

    def _record(self, team: Sequence[TeamMember], time: float, *, new: bool) -> dict[str, object]:
        """The orders that the puppets follow from now, for the recording. Targets are in world units."""
        o = self.orders
        kind, urgency = np.asarray(o.goal_kind)[0], np.asarray(o.urgency)[0]
        target = np.asarray(o.target_xy)[0] + np.asarray(self._spec.origin_xy, np.float32)
        utility = np.asarray(o.utility_intent)[0]
        rows = []
        for m in team:
            slot = self.slots.get(m.id)
            if slot is None or not m.puppet:
                continue
            rows.append(
                {
                    "alive": m.alive,
                    "group": int(self._groups[slot]),
                    "kind": KINDS[int(kind[slot])],
                    "player": m.id,
                    "slot": slot,
                    "target": [round(float(v), 1) for v in target[slot]],
                    "urgency": round(float(urgency[slot]), 3),
                    "utility": bool(utility[slot]),
                }
            )
        return {"new": new, "orders": rows, "time": time}

    def order_inputs(self, observations: Sequence[Observation], players: Sequence[int | None]) -> np.ndarray:
        """The ten order inputs of the level-1 model, one row per puppet, from core's own projection. `players` names
        the player of each row, None for a row without one."""
        slots = [None if p is None else self.slots.get(p) for p in players]
        at = jnp.asarray([0 if s is None else s for s in slots])
        o = self.orders
        given = bool(o.has_order[0])
        orders = BotOrder(
            goal_kind=o.goal_kind[:, at],
            target_xy=o.target_xy[:, at],
            urgency=o.urgency[:, at],
            utility_intent=o.utility_intent[:, at],
            has_order=jnp.asarray([[given and s is not None for s in slots]]),
        )
        origin = self._spec.origin_xy
        body = SimpleNamespace(
            pos=jnp.asarray(
                [[[x.position[0] - origin[0], x.position[1] - origin[1], x.position[2]] for x in observations]],
                jnp.float32,
            ),
            yaw=jnp.asarray([[x.view[0] for x in observations]], jnp.float32),
        )
        return np.asarray(project_l2_order_obs(orders, body, tables=self._spec.tables))[0]


__all__ = ["ENEMY_SLOTS", "KINDS", "CommanderTeam"]
