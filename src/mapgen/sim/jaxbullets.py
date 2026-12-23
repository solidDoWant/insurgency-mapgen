"""The bullet-damage switch of the JAX engagement model (`mapgen.sim.jaxbatch.JaxEngagement`).

With the switch on, each round a shooter's gun fires this tick (``shots`` of `mapgen.sim.jaxguns`) is one
hit test on its target (`mapgen.sim.bullet_hits`), with the shape the target has from the shooter's side
(`mapgen.sim.bullet_hits.seen_view`): the round goes to the shooter's aim point, the middle of
the hit group it aims at (``aim_group``, an index into `mapgen.sim.bullet_damage.HIT_GROUPS`, chest at
first; a policy may write it) on the target's stance, plus a normal aim error of standard deviation
`mapgen.sim.jaxmotor.aim_spread_at` of the distance and the gun's spread, in yaw and in pitch. A round
takes the read health of its weapon, hit group and distance; a target at 0 health is dead. The calibrated
kill rate is not used for the target. The errors come from their own random stream, so the other draws of
a tick keep their bytes.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import bullet_damage, bullet_hits, bullet_pierce, jaxsuppression, level0recoil, settings, viewpunch
from mapgen.sim.constants import TICK
from mapgen.sim.guns import tick_count
from mapgen.sim.jaxguns import BODY_RADIUS
from mapgen.sim.jaxmotor import aim_error, aim_noise, aim_pitch_at, aim_spread_at
from mapgen.sim.limits import AIM_ERROR_DEG
from mapgen.sim.round_order import last_health_taken, last_of, last_round_that_hits, rounds_that_count

# The random stream of the hit errors (`jax.random.fold_in` of the tick's key).
STREAM: Final = 3
# The random stream of the misses of a blinded shooter.
BLIND_STREAM: Final = 4
# The random stream of the gun's spread.
SPREAD_STREAM: Final = 5
ORDER_STREAM: Final = 6
# How many deaths of shooters in one tick `mapgen.sim.round_order` is sure to get in order. More are rare, and then a
# dead shooter's round may still count.
ORDER_PASSES: Final = 4
DEFAULT_AIM: Final = "chest"
# The most bodies one round is tested against: the target and the bodies nearest to its line.
MAX_BODIES: Final = 4


# What is worked out from the rows of a catalogue that all batches of a process share (`mapgen.sim.kit_device.build`),
# by the id of the tuple it is worked out from. Each entry holds that tuple, so its id names nothing else.
_SHARED: Final[dict[int, tuple[object, dict[str, Any]]]] = {}


def share(rows: object) -> None:
    """Keep what `once` works out from `rows`, which never change and are the same object in many batches."""
    _SHARED.setdefault(id(rows), (rows, {}))


def once(rows: object, name: str, make: Callable[[], Any]) -> Any:
    """`make()`; for `rows` that are shared, worked out once and then the same object for every batch."""
    held = _SHARED.get(id(rows))
    if held is None:
        return make()
    found = held[1]
    if name not in found:
        found[name] = make()
    return found[name]


@dataclass(frozen=True)
class BulletRows:
    """What the rounds of each gun of a catalogue do, one row for each gun."""

    damage: bullet_hits.DamageTable
    pierce: bullet_pierce.PierceTable
    suppression: tuple[float, ...]


class Hits(NamedTuple):
    """What the rounds of one tick did: the health each agent loses (A), how many of each shooter's rounds hit an
    enemy (A), the suppression each agent gains (A, None with the switch off), the health each shooter's rounds take
    from each agent (A x A), the pitch the hits set each agent's view punch to (A, the strongest of the tick, NaN for
    none, `mapgen.sim.viewpunch`), the hit group of the last bullet that hit each agent (A, -1 for none), and with the
    times of the rounds how many left each gun before its shooter died (A) and who took the last health of each agent
    (A, -1 for one that lives; both None without the times). Without the times the last bullet is that of the last
    shooter in the last round."""

    lost: Any
    landed: Any
    gained: Any
    dealt: Any
    punch: Any
    group: Any
    fired: Any = None
    killer: Any = None


class BulletHits:
    """Device tables for one batch: the hit-group map of `theater` and the damage of each agent's weapon.

    `weapons` names each agent's weapon (``weapon_m4a1``); `cycles` is each agent's gun cycle (seconds),
    which bounds the rounds of one tick. `aim_spread` is the aim error knob (degrees), one per agent.
    `spare_weapons` and `spare_cycles` name more guns the agents can hold (a second gun): their damage rows come
    after the agents' own, and `tick` takes the row each shooter's gun in hand has (``weapon_rows``). `rows` gives
    the values of a whole gun catalogue instead (drawn kits); then every `tick` needs ``weapon_rows``."""

    def __init__(
        self,
        weapons: Sequence[str],
        cycles: Sequence[float],
        *,
        theater: str = "tug",
        aim_spread: Sequence[float] | None = None,
        suppression: bool = False,
        spare_weapons: Sequence[str] = (),
        spare_cycles: Sequence[float] = (),
        pellet_slots: Sequence[int] | None = None,
        rows: BulletRows | None = None,
    ) -> None:
        if len(spare_weapons) != len(spare_cycles):
            raise ValueError("each spare weapon needs its cycle")
        slots = [1] * len(weapons) if pellet_slots is None else [int(n) for n in pellet_slots]
        if len(slots) != len(weapons) or min(slots, default=1) < 1:
            raise ValueError("each agent needs at least one pellet slot")
        # One entry for each pellet slot of each agent: a rifle has one, a shotgun as many as it fires, so the hit
        # test runs once per pellet that can be fired and not once per agent for the most pellets of any gun.
        self.pair_shooter = np.repeat(np.arange(len(slots)), slots)
        self.pellet_slots = tuple(slots)
        self.pair_pellet = np.concatenate([np.arange(n) for n in slots]) if slots else np.zeros(0, np.int64)
        self.first_pair = np.cumsum([0, *slots[:-1]]).astype(np.int64)
        names = [*weapons, *spare_weapons]
        self.weapons = tuple(names)  # the weapon of each damage row; the guns of `rows` have no name here
        hit_map = bullet_hits.committed_map(theater)
        table = bullet_hits.damage_table(names, theater) if rows is None else rows.damage
        f = jnp.float32
        self.cells = jnp.asarray(hit_map.cells)
        self.left, self.bottom, self.step = hit_map.left, hit_map.bottom, hit_map.step
        # The rows of a catalogue that batches share are on the device once (`once`).
        self.distances, self.damages, self.factors, self.max_ranges = (
            once(rows, name, lambda name=name: jnp.asarray(getattr(table, name), jnp.float32))
            for name in ("distances", "damages", "factors", "max_ranges")
        )
        # The aim point of each hit group in each stance of each view (V * S x G x 2: across and up), NaN where a
        # stance has none of it: a shooter then aims at the chest.
        points = np.full((len(hit_map.cells), len(bullet_damage.HIT_GROUPS), 2), np.nan)
        for view in bullet_hits.VIEWS:
            for stance in bullet_hits.STANCES:
                shape = hit_map.shape_index(stance, view)
                for g, group in enumerate(bullet_damage.HIT_GROUPS):
                    if (hit_map.cells[shape] == g).any():
                        points[shape, g] = hit_map.aim_point(stance, group, view)
        points = np.where(np.isnan(points), points[:, [bullet_damage.HIT_GROUPS.index(DEFAULT_AIM)]], points)
        # `bullet_hits.CENTRE_LINE`, the same for every view.
        front = points[: len(bullet_hits.STANCES), [bullet_damage.HIT_GROUPS.index("stomach")]] * (0.0, 1.0)
        points = np.concatenate([points, np.tile(front, (len(bullet_hits.VIEWS), 1, 1))], axis=1)
        self.across, self.middles = jnp.asarray(points[..., 0], f), jnp.asarray(points[..., 1], f)
        # The suppression switch: the eye of each stance is the middle of its head group, as the hit map has it.
        self.suppression: jaxsuppression.Suppression | None = None
        if suppression:
            rise = None if rows is None else once(rows, "rise", lambda: jnp.asarray(rows.suppression, jnp.float32))
            self.suppression = jaxsuppression.Suppression(names, theater, rise)
            self.eyes = jnp.asarray([hit_map.middle(stance, "head") for stance in bullet_hits.STANCES], f)
        # A round goes on through the bodies it hits (`mapgen.sim.bullet_pierce`).
        pierce = bullet_pierce.pierce_table(names, theater) if rows is None else rows.pierce
        self.pierce = once(
            rows,
            "pierce",
            lambda: {k: jnp.asarray(getattr(pierce, k), f) for k in ("power_x", "power_y", "scale_x", "scale_y")},
        )
        spreads = [AIM_ERROR_DEG] * len(weapons) if aim_spread is None else list(aim_spread)
        self.aim_spread = jnp.asarray(spreads, f)
        # A gun fires at most every cycle that starts inside a tick.
        self.rounds = math.floor(TICK / min([*cycles, *spare_cycles])) + 1

    def put_rows(self, at: Any, rows: BulletRows, cycles: Sequence[float]) -> None:
        """Changes the rows `at` of a gun catalogue to `rows`, or all of them with None. `cycles`
        are the cycles of these guns: a gun that fires
        more rounds in a tick than the hit test has places for is refused."""
        if math.floor(TICK / min(cycles)) + 1 > self.rounds:
            raise ValueError(f"a gun with a cycle of {min(cycles)} s fires more than {self.rounds} rounds in a tick")

        def put(old: Any, values: Any) -> Any:
            if at is None:
                return jnp.asarray(values, old.dtype)
            table = np.array(old)
            table[at] = values
            return jnp.asarray(table)

        for name, values in (
            ("distances", rows.damage.distances),
            ("damages", rows.damage.damages),
            ("factors", rows.damage.factors),
            ("max_ranges", rows.damage.max_ranges),
        ):
            setattr(self, name, put(getattr(self, name), values))
        self.pierce = {k: put(v, getattr(rows.pierce, k)) for k, v in self.pierce.items()}
        if self.suppression is not None:
            self.suppression.increment = put(self.suppression.increment, rows.suppression)

    def inner_owners(self) -> tuple[object, ...]:
        """The objects whose device arrays are inputs of the compiled loop: the tables of the guns, and those of the
        suppression."""
        return (self,) if self.suppression is None else (self, self.suppression)

    def trace_key(self) -> tuple[Any, ...]:
        """What the hit test reads as Python values: the rounds a gun can fire in one tick, the pellet slots of each
        agent, the grid of the hit map and the player's resistance to suppression."""
        resistance = None if self.suppression is None else self.suppression.resistance
        return (self.rounds, self.pellet_slots, self.left, self.bottom, self.step, resistance)

    def initial_aim(self, rounds: int, count: int) -> np.ndarray[Any, np.dtype[np.int32]]:
        return np.full((rounds, count), bullet_damage.HIT_GROUPS.index(DEFAULT_AIM), np.int32)

    def tick(  # noqa: PLR0915 - the parts of one tick
        self,
        *,
        key: Any,
        shots: Any,
        target: Any,
        distance: Any,
        stance: Any,
        aim_group: Any,
        spread_tan: Any,
        blind: Any = None,
        blocked: Any = None,
        view_error: Any = None,
        armour: Any = None,
        positions: Any = None,
        bodies: Any = None,
        weapon_rows: Any = None,
        pellets: Any = None,
        spread_pitch: Any = 1.0,
        friendly: Any = None,
        mates: Any = None,
        walls: Any = None,
        facing: Any = None,
        kicks: Any = None,
        health: Any = None,
        first_at: Any = None,
        cycle: Any = None,
        cuts: Any = None,
    ) -> Hits:
        """The `Hits` of this tick's rounds. `armour` (A x G, or None for none) is the damage
        factor each agent's armour has for each hit group: a round takes the factor of the group it hits, as level 0's
        `mapgen.sim.jaxmotor.landing_damage` does. `blocked` (A, bool) marks the shooters
        whose rounds a wall stops: they add no suppression. With `positions`, a round suppresses every enemy of `bodies`
        whose head it passes, not only its target.

        `positions` (A x 3) and `bodies` (A x A, bool: row i marks the living agents a round of shooter i can reach,
        teammates too) are optional. `friendly` (A x A, or None for 1) is the factor on the damage of shooter i's
        rounds to agent j, before the armour, and `mates` (A x A, bool, or None for nobody) marks its teammates.
        Without `positions`, a round hits only its target. With them, a round goes along its line through
        every body of `bodies` that the line hits, nearest first, with the power left after each
        (`mapgen.sim.bullet_pierce`). Each body takes its own hit group's damage times the factor of the round at
        that body. A round counts as landed when it hits a player who is no teammate and whom it can hurt.

        `walls` (A x A, or None for no wall) is the power that the walls between shooter i and agent j take from a
        round, inf when they stop it. The round keeps the power it lost for the bodies behind. A teammate behind a wall
        stops the round and loses nothing (`mapgen.sim.wall_penetration`). A round suppresses nobody behind a wall.

        `facing` (A, radians; it needs `positions`) is the yaw of each agent's body, which picks the shape each shooter
        sees of it. Without it, every round reads the front map on its own axes.

        `health` (A) is what each agent has before the tick, `first_at` (A, seconds) when the first round of each
        shooter leaves and `cycle` (A, seconds) the time between its rounds. With them the rounds play in the order of
        their server ticks, and a shooter that an earlier round killed fires no more
        (`mapgen.sim.round_order`, the rule of level 0). Without them every round leaves.

        `cuts` (A x A, or None for no knife) is the health that the swing of each shooter's knife takes from each agent.
        A swing has its place in the order of the rounds (`first_at`), and it is no round that was fired.

        `weapon_rows` (A, or None for each agent's own row) is the damage row of the gun each shooter holds.

        `spread_tan` (A) is the tangent of the gun's spread and `spread_pitch` (A) its pitch share. Each
        bullet leaves by a uniform disc of that spread
        (`mapgen.sim.level0recoil.spread_disc`, the draw a level 0 learner's bullets use). `pellets` (A, or None for
        one) is how many bullets a round of each shooter's gun fires, each with its own spread draw; the round takes
        the sum of their damage, as level 0 does (`mapgen.sim.jaxmotor.pellet_sum`), and counts as landed when any
        pellet does. A shooter fires at most the `pellet_slots` it was built with.

        `shots` (A) is the rounds each shooter fired at `target` (A, agent index) `distance` (A) away;
        `stance` (A) is each agent's stance index in `bullet_hits.STANCES`. `blind` (A) is each shooter's flash
        strength, or None: a round of a blinded shooter misses with that chance, from a stream of its own.
        `view_error` (A x 2, radians, NaN for none) is how far the view of a shooter its own motor turns
        (`mapgen.sim.level0hook.Level0Hook`) is off its aim point in yaw and pitch: such a round goes along the view,
        which already carries the shooter's aim error, so no aim error is drawn for it; the gun's spread still is.

        `kicks` (A x K x 2, radians, or None for none) is how far the kicks of the rounds before it in this tick have
        turned each round of a shooter (`mapgen.sim.level0recoil.kick_between`).

        A shooter's suppression level does not move its rounds. Suppression widens the engine's view sway,
        but the engine's shots do not follow it: the measured shot spread of a standing `weapon_m4a1` with
        sights up stays about 0.09 degrees at levels 0, 50 and 100 while the sway radius goes from 0.4 to
        1.2 degrees (golden values `aim_range_suppressed.*`)."""
        count = shots.shape[0]
        shooter = jnp.arange(count) if weapon_rows is None else weapon_rows
        sigma = jnp.radians(aim_spread_at(self.aim_spread, distance))
        sigma_pitch = jnp.radians(aim_pitch_at(self.aim_spread, distance))
        spread = jnp.degrees(jnp.arctan(spread_tan))
        pellets = jnp.ones(count, jnp.int32) if pellets is None else jnp.asarray(pellets).astype(jnp.int32)
        offset = jnp.zeros((count, 2), jnp.float32)
        if view_error is not None:
            from_view = ~jnp.isnan(view_error[:, 0])
            sigma = jnp.where(from_view, 0.0, sigma)
            sigma_pitch = jnp.where(from_view, 0.0, sigma_pitch)
            offset = jnp.where(from_view[:, None], view_error, 0.0)
        draws = jax.random.normal(jax.random.fold_in(key, STREAM), (self.rounds, 4, count))
        if settings.HUMAN_AIM:
            # The aim error (the first two draws of each round) has the measured heavy tail.
            heavy = aim_noise(jax.random.fold_in(jax.random.fold_in(key, STREAM), 1), (self.rounds, 2, count))
            draws = draws.at[:, :2].set(heavy)
        ps = jnp.asarray(self.pair_shooter)
        disc = self._spread_disc(key, spread[ps], jnp.broadcast_to(jnp.asarray(spread_pitch), (count,))[ps])
        aim, aim_turn = self._aim_point(
            stance=stance, aim_group=aim_group, distance=distance, positions=positions, target=target, facing=facing
        )
        gained = None if self.suppression is None else jnp.zeros(count, jnp.float32)
        taken_by, hit_by, pitch_by, group_by, errors, unblinded = [], [], [], [], [], []
        if blind is not None:
            misses = jax.random.uniform(jax.random.fold_in(key, BLIND_STREAM), (self.rounds, count)) < blind[None, :]
        line_up = None
        enemies = None
        if bodies is not None:
            enemies = bodies & (True if mates is None else ~mates) & (True if walls is None else walls == 0.0)
        if positions is not None:
            # The line geometry does not change between the rounds of a tick, only the errors do.
            line_up = self._line_up(
                target=target,
                distance=distance,
                stance=stance,
                aim_group=aim_group,
                positions=positions,
                bodies=bodies,
                friendly=friendly,
                mates=mates,
                walls=walls,
                facing=facing,
            )
            line_up = tuple(None if part is None else part[ps] for part in line_up)
        for k in range(self.rounds):
            kick = jnp.zeros((count, 2)) if kicks is None else kicks[:, min(k, kicks.shape[1] - 1)]
            aim_yaw = aim_error(draws[k, 0], sigma, radians=True) + offset[:, 0] + aim_turn + kick[:, 0]
            aim_pitch = aim_error(draws[k, 1], sigma_pitch, radians=True) + offset[:, 1] + kick[:, 1]
            round_fired = shots > k
            if blind is not None:
                round_fired = round_fired & ~misses[k]
            taken, hit, struck, group = self._bullets_of_round(
                fired=round_fired[ps] & (jnp.asarray(self.pair_pellet) < pellets[ps]),
                yaw_error=aim_yaw[ps] + disc[k, :, 0],
                pitch_error=aim_pitch[ps] + disc[k, :, 1],
                shooter=shooter[ps],
                stance=stance,
                target=target[ps],
                distance=distance[ps],
                aim=aim[ps],
                armour=armour,
                line_up=line_up,
                agents=count,
            )
            taken_by.append(taken)
            hit_by.append(jnp.zeros(count, jnp.bool_).at[ps].max(hit))
            pitch_by.append(struck)
            group_by.append(group)
            errors.append((aim_yaw, aim_pitch))
            unblinded.append(round_fired)
        takes, hits, pitches = jnp.stack(taken_by), jnp.stack(hit_by), jnp.stack(pitch_by)
        # A swing is in no group: it slows nobody.
        groups = jnp.stack(group_by).reshape(-1, count)
        ordered = shots
        if cuts is not None:
            takes = takes.at[0].add(cuts)
            hits = hits.at[0].max(((cuts > 0.0) & (True if mates is None else ~mates)).any(axis=1))
            ordered = jnp.where((cuts > 0.0).any(axis=1), 1, shots)
        leaves, killer, last = self._in_order(
            key, ordered, takes, groups >= 0, health=health, first_at=first_at, cycle=cycle
        )
        dealt = jnp.where(leaves[:, :, None], takes, 0.0).sum(axis=0)
        most = jnp.where(leaves[:, :, None], pitches, -1.0).max(axis=(0, 1))
        punch = jnp.where(most >= 0.0, most, jnp.nan)
        last_group = jnp.where(last >= 0, groups[last, jnp.arange(count)], -1)
        landed = (hits & leaves).sum(axis=0).astype(jnp.int32)
        if gained is not None:
            # The suppression of a round is that of its first pellet.
            first = jnp.asarray(self.first_pair)
            for k, (aim_yaw, aim_pitch) in enumerate(errors):
                round_fired = unblinded[k] & leaves[k]
                gained = gained + self._passed_by(
                    shooter=shooter,
                    target=target,
                    distance=distance,
                    stance=stance,
                    aim_group=aim_group,
                    positions=positions,
                    yaw_error=aim_yaw + disc[k, first, 0],
                    pitch_error=aim_pitch + disc[k, first, 1],
                    fired=round_fired if blocked is None else round_fired & (~blocked | (positions is not None)),
                    enemies=enemies,
                )
            gained = jnp.minimum(gained, jaxsuppression.MAX_LEVEL)
        # A shooter with a knife has no `shots`.
        fired = None if killer is None else jnp.minimum(leaves.sum(axis=0), shots).astype(jnp.int32)
        return Hits(dealt.sum(axis=0), landed, gained, dealt, punch, last_group, fired, killer)

    def _in_order(
        self, key: Any, shots: Any, takes: Any, strikes: Any, *, health: Any, first_at: Any, cycle: Any
    ) -> tuple[Any, Any, Any]:
        """Which rounds leave their gun (rounds x A), who took the last health of each agent (A, -1: nobody; None
        without `health`), and the last round that hits each agent (A, an index into the rounds x A rounds, -1: none).
        `takes` (rounds x A x A) is what each round takes from each agent if it leaves, and `strikes` (all rounds x A)
        whom it hits."""
        count = shots.shape[0]
        number = jnp.arange(self.rounds)[:, None]
        fired = shots[None, :] > number
        if health is None:
            order = jnp.arange(self.rounds * count)
            return fired, None, last_of(order, fired.reshape(-1)[:, None] & strikes)
        rounds = {
            "tick": tick_count(first_at[None, :] + number * cycle[None, :]).astype(jnp.int32).reshape(-1),
            "takes": takes.reshape(-1, count),
            "health": health,
            "key": jax.random.fold_in(key, ORDER_STREAM),
        }
        shooter = jnp.tile(jnp.arange(count), self.rounds)
        leaves = rounds_that_count(fired=fired.reshape(-1), shooter=shooter, passes=min(ORDER_PASSES, count), **rounds)
        last = last_health_taken(leaves=leaves, **rounds)
        struck_last = last_round_that_hits(leaves=leaves, hits=strikes, tick=rounds["tick"], key=rounds["key"])
        return leaves.reshape(self.rounds, count), jnp.where(last >= 0, shooter[last], -1), struck_last

    def _aim_point(
        self, *, stance: Any, aim_group: Any, distance: Any, positions: Any, target: Any, facing: Any
    ) -> tuple[Any, Any]:
        """The height of each shooter's aim point on its target, and the angle (radians) that its rounds leave the line
        to the target's origin by to reach it."""
        stance = stance[target]
        if facing is None:
            return self.middles[stance, aim_group], jnp.zeros(stance.shape, jnp.float32)
        assert positions is not None
        view, sign = bullet_hits.seen_view(self._seen_from(positions, positions[target], facing[target]), jnp)
        shape = stance + len(bullet_hits.STANCES) * view
        return self.middles[shape, aim_group], jnp.arctan2(sign * self.across[shape, aim_group], distance)

    @staticmethod
    def _seen_from(shooters: Any, targets: Any, facing: Any) -> Any:
        """Where each of `shooters` (... x 3) is about the body of its target at `targets` that faces `facing`
        (radians): `mapgen.sim.bullet_hits.seen_view`'s ``seen_from``."""
        line = shooters - targets
        return jnp.arctan2(line[..., 1], line[..., 0]) - facing

    def _spread_disc(self, key: Any, spread: Any, pitch: Any) -> Any:
        """The yaw and pitch (radians) each pellet slot of each round turns by inside the gun's spread disc
        (rounds x slots x 2), from a stream of its own. `spread` (slots) is the disc's radius in degrees, `pitch`
        (slots) its pitch share."""
        size = jnp.broadcast_to(spread, (self.rounds, spread.shape[0]))
        return jnp.radians(level0recoil.spread_disc(jax.random.fold_in(key, SPREAD_STREAM), size, pitch))

    def _bullets_of_round(
        self,
        *,
        fired: Any,
        yaw_error: Any,
        pitch_error: Any,
        shooter: Any,
        stance: Any,
        target: Any,
        distance: Any,
        aim: Any,
        armour: Any,
        line_up: Any,
        agents: int,
    ) -> tuple[Any, Any, Any, Any]:
        """The health one bullet of every pellet slot takes from each of `agents` (by shooter: agents x agents),
        whether each bullet (one per slot) hit a player who is no teammate (bool), the pitch the bullets set each
        agent's view punch to (by shooter: agents x agents, -1: none), and the hit group of the last bullet of each
        shooter that hit each agent (agents x agents, -1: none).
        With `line_up` (None without body positions) the bullet goes through bodies."""
        if line_up is None:
            group, health = bullet_hits.jax_round_damage(
                self.cells,
                max_ranges=self.max_ranges,
                left=self.left,
                bottom=self.bottom,
                step=self.step,
                distances=self.distances,
                damages=self.damages,
                factors=self.factors,
                shooter=shooter,
                stance=stance[target],
                distance=distance,
                aim_height=aim,
                yaw_error=yaw_error,
                pitch_error=pitch_error,
                armour=None if armour is None else armour[target],
            )
            taken = jnp.zeros((agents, agents), jnp.float32)
            taken = taken.at[jnp.asarray(self.pair_shooter), target].add(jnp.where(fired, health, 0.0))
            hit = fired & (group != bullet_hits.MISS)
            by = jnp.asarray(self.pair_shooter)
            punch = _punch_of(agents, by, target, group, jnp.where(fired, health, 0.0))
            last = _last_group(agents, by, target, jnp.where(fired, group, bullet_hits.MISS))
        else:
            taken, hit, punch, last = self._through_bodies(
                line_up,
                fired=fired,
                stance=stance,
                yaw_error=yaw_error,
                pitch_error=pitch_error,
                armour=armour,
                weapon_rows=shooter,
                agents=agents,
            )
        return taken, hit, punch, last

    def _passed_by(
        self,
        *,
        shooter: Any,
        target: Any,
        distance: Any,
        stance: Any,
        aim_group: Any,
        positions: Any,
        yaw_error: Any,
        pitch_error: Any,
        fired: Any,
        enemies: Any,
    ) -> Any:
        """The suppression each agent gains (A) from one round of every shooter in `fired` that passes its head.
        `enemies` (A x A) marks the enemies each round can get to. A round flies as in the hit test (`_line_up`).
        Without `positions` only the target of a round gains any."""
        assert self.suppression is not None
        rows = jnp.arange(target.shape[0])
        if positions is None:
            enemies = rows[None, :] == target[:, None]
            side = jnp.broadcast_to(yaw_error[:, None], enemies.shape)
            rise = pitch_error[:, None]
            flat = distance[:, None]
        else:
            yaw, pitch, flat, _ = _bearings(positions)
            side = yaw_error[:, None] + yaw[rows, target][:, None] - yaw
            rise = pitch_error[:, None] + pitch[rows, target][:, None] - pitch
        up = self.middles[stance, aim_group[:, None]] + flat * jnp.tan(rise)
        vertical = jaxsuppression.head_offset(up, self.eyes[stance])
        # A round passes only the players in front of its shooter.
        reaches = fired[:, None] & enemies & (jnp.cos(side) > 0.0)
        return self.suppression.round_rise(shooter[:, None], flat * jnp.sin(side), vertical, reaches).sum(axis=0)

    def _line_up(
        self,
        *,
        target: Any,
        distance: Any,
        stance: Any,
        aim_group: Any,
        positions: Any,
        bodies: Any,
        friendly: Any,
        mates: Any,
        walls: Any,
        facing: Any,
    ) -> tuple[Any, ...]:
        """What every round of a tick shares when it goes through bodies: the bodies each shooter's round tests (the
        target first, then the ones nearest to its line) and, for each, the distance, the aim height, the turn from the
        line to the target, whether the round can reach it, the friendly factor, whether it is a teammate, the
        power the walls before it take, and where the shooter is about its body (None without `facing`).

        The round's line is the one that reaches the aim point of `target`. For each other agent, the line is turned
        by the angles between the two bearings from the shooter, and the same hit test reads that agent's silhouette
        at its own distance, at the height of the group the shooter aims at."""
        assert bodies is not None
        count = target.shape[0]
        shooter = jnp.arange(count)
        # The round flies level with the aim point of its target, so the bearings are those of the origins: a
        # body at another height is on the line when the origins' slope differs, not by its aim height.
        yaw, pitch, flat, away = _bearings(positions)
        around = jnp.arange(count)
        turn_yaw = jnp.arctan2(
            jnp.sin(yaw[shooter, target][:, None] - yaw), jnp.cos(yaw[shooter, target][:, None] - yaw)
        )
        turn_pitch = pitch[shooter, target][:, None] - pitch
        reach = jnp.where(around[None, :] == target[:, None], distance[:, None], away)
        # Only the target and the bodies nearest to its line can be on the line: a round that has to pay for every body
        # it passes (`mapgen.sim.bullet_pierce`) has no power for more than a few, so the hit test runs on `K` per
        # shooter, not on every agent.
        off_line = jnp.where(
            bodies & (around[None, :] != shooter[:, None]), jnp.abs(turn_yaw) - jnp.arctan2(BODY_RADIUS, flat), jnp.inf
        )
        off_line = jnp.where(around[None, :] == target[:, None], -jnp.inf, off_line)
        keep = min(MAX_BODIES, count)
        _, pick = jax.lax.top_k(-off_line, keep)  # A x K agent indices
        pair = jnp.take_along_axis
        seen, shape = None, stance[pick]
        if facing is not None:
            seen = self._seen_from(positions[:, None, :], positions[pick], facing[pick])
            shape = shape + len(bullet_hits.STANCES) * bullet_hits.seen_view(seen, jnp)[0]
        return (
            pick,
            pair(reach, pick, axis=1),
            self.middles[shape, aim_group[:, None]],  # the aim height of each shooter on each body
            pair(turn_yaw, pick, axis=1),
            pair(turn_pitch, pick, axis=1),
            pair(bodies, pick, axis=1),
            jnp.ones(pick.shape, jnp.float32) if friendly is None else pair(friendly, pick, axis=1),
            jnp.zeros(pick.shape, jnp.bool_) if mates is None else pair(mates, pick, axis=1),
            jnp.zeros(pick.shape, jnp.float32) if walls is None else pair(walls, pick, axis=1),
            seen,
        )

    def _through_bodies(
        self,
        line_up: tuple[Any, ...],
        *,
        fired: Any,
        stance: Any,
        yaw_error: Any,
        pitch_error: Any,
        armour: Any,
        weapon_rows: Any,
        agents: int,
    ) -> tuple[Any, Any, Any, Any]:
        """The health one bullet of every pellet slot takes from each agent, by shooter (A x A), when it goes through
        bodies, whether it hit a player who is no teammate (one per slot), and the pitch it sets each agent's view
        punch to, by shooter (A x A, -1: none), and the hit group of the last one of each shooter that hurts each agent
        (A x A, -1: none). `weapon_rows` (A) is the damage row of each shooter's gun."""
        pick, reach, lift, turn_yaw, turn_pitch, reachable, friendly, mate, walls, seen = line_up
        count, keep = pick.shape
        shooter = jnp.repeat(weapon_rows, keep)
        group = bullet_hits.jax_hit_group(
            self.cells,
            max_ranges=self.max_ranges,
            left=self.left,
            bottom=self.bottom,
            step=self.step,
            shooter=shooter,
            stance=stance[pick].reshape(-1),
            distance=reach.reshape(-1),
            aim_height=lift.reshape(-1),
            yaw_error=(yaw_error[:, None] + turn_yaw).reshape(-1),
            pitch_error=(pitch_error[:, None] + turn_pitch).reshape(-1),
            seen_from=None if seen is None else seen.reshape(-1),
        )
        group = group.reshape(count, keep)
        struck = (group != bullet_hits.MISS) & reachable & fired[:, None]
        spared = mate & (walls > 0.0)
        from_side = False if seen is None else bullet_hits.seen_view(seen, jnp)[0] == 1
        factor = bullet_pierce.chain_factors(
            **{name: curve[weapon_rows] for name, curve in self.pierce.items()},
            distance=reach,
            hit=struck,
            use=jnp.where(spared, jnp.inf, 0.0),
            walls=walls,
            share=bullet_pierce.body_share(group, from_side),
        )
        taken = bullet_hits.jax_health_taken(
            group.reshape(-1),
            distances=self.distances,
            damages=self.damages,
            factors=self.factors,
            shooter=shooter,
            distance=reach.reshape(-1),
            damage_factor=(factor * jnp.where(spared, 0.0, friendly)).reshape(-1),
            armour=None if armour is None else armour[pick.reshape(-1)],
        ).reshape(count, keep)
        taken = jnp.where(struck & (factor > 0.0), taken, 0.0)
        by = jnp.asarray(self.pair_shooter)[:, None]
        dealt = jnp.zeros((agents, agents), jnp.float32).at[by, pick].add(taken)
        punch = _punch_of(agents, by, pick, group, taken)
        # What takes health also slows, whether or not the armour stops the damage.
        hurts = struck & (factor * jnp.where(spared, 0.0, friendly) > 0.0)
        last = _last_group(agents, by, pick, jnp.where(hurts, group, bullet_hits.MISS))
        return dealt, (struck & (factor * friendly > 0.0) & ~mate).any(axis=1), punch, last


def _last_group(agents: int, shooter: Any, body: Any, group: Any) -> Any:
    """The hit group of the last bullet of each shooter that hit each of `agents` (agents x agents, -1: none):
    `shooter`, `body` and `group` (`bullet_hits.MISS`: no hit) have one entry per bullet and body, in the order of the
    bullets."""
    kinds = len(bullet_damage.HIT_GROUPS)
    group = jnp.asarray(group).astype(jnp.int32)
    order = jnp.arange(group.size, dtype=jnp.int32).reshape(group.shape) * kinds + group
    last = jnp.full((agents, agents), -1, jnp.int32)
    last = last.at[shooter, body].max(jnp.where(group != bullet_hits.MISS, order, -1))
    return jnp.where(last >= 0, last % kinds, -1)


def _punch_of(agents: int, shooter: Any, victim: Any, group: Any, damage: Any) -> Any:
    """The pitch the bullets of each shooter set the view punch of each of `agents` to (agents x agents, -1: none): the
    strongest of those that hit it (`shooter`, `victim`, `group` and `damage`, one entry per bullet and body)."""
    pitch = jnp.nan_to_num(viewpunch.hit_pitch(group, damage), nan=-1.0)
    return jnp.full((agents, agents), -1.0, jnp.float32).at[shooter, victim].max(pitch)


def _bearings(positions: Any) -> tuple[Any, Any, Any, Any]:
    """A x A each: the yaw and the pitch (radians) from where agent i stands to where agent j stands, and the distance
    between them on the ground and in space."""
    line = positions[None, :, :] - positions[:, None, :]
    flat = jnp.hypot(line[..., 0], line[..., 1])
    yaw, pitch = jnp.arctan2(line[..., 1], line[..., 0]), jnp.arctan2(line[..., 2], flat)
    return yaw, pitch, flat, jnp.hypot(flat, line[..., 2])


__all__ = ["DEFAULT_AIM", "STREAM", "BulletHits", "BulletRows", "Hits"]
