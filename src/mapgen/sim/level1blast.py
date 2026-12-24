"""Blast diagnostics of the level-1 exam: how much blast damage a team's bots take from grenades they had been told
of in time, against grenades they had not, and how much blast damage a team's throws do to its own teammates. They
are numbers to watch, not rules or rewards.

**The rule for "perceived".** A policy decides once per decision step (10 Hz) from the observation it gets at the
start of the step. A bot perceives a grenade at a decision when that observation holds it: the bot sees the grenade
live in its view, it heard the landing in the last `RECENT_SECONDS` (times its habit `fire_memory`), or a living
teammate has called "grenade!" (the call after `CHANNELS.sighting_delay`; it says nothing of which grenade, so it
counts for every live grenade). The tally records the decision step at which each bot first perceived each grenade. A
blast's damage counts as *perceived* only when that was at an earlier decision step than the one the blast went off
in; a grenade first perceived at the start of its own blast's step, or never, counts as *unperceived*, because the
policy had no row to act on. The sight and hearing rules are those of the observation rows
(`mapgen.sim.level1hearing`); whether the policy used the row does not matter.

The damage is what the blast took off each victim (`command_damage` of the explosives hook; a death takes the health
left). Units are health points. Friendly damage is the damage to teammates of the thrower other than the thrower. A
throw is a thrown grenade that goes off as a blast (`jaxexplosives.blasting`): smoke and flash are not, as they do no
damage. A fire grenade is one by the hit it does as it goes off. The friendly damage of a grenade counts only when the
grenade is a counted throw: one that goes off in the hand, before it landed, is no throw, and its damage to teammates
is left out. Launcher rounds, dud hits included, are no throws and add no friendly damage.

Two things the tally does on purpose: damage a bot does to itself counts as unperceived (a bot cannot have been told
of its own grenade in time), and the tally uses the full seen and heard masks, not only the 4 + 4 slots the
observation keeps, so a grenade a bot perceives without a slot to show it counts as perceived.

The rule runs inside the compiled play (`mapgen.sim.level1loop`): `decide` at the start of each decision step, after the
orders, and `after_tick` after each tick. `BlastTally` adds up what each decision gave, after the play.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import jax.numpy as jnp
import numpy as np

from mapgen.sim import level1hearing, level1recall
from mapgen.sim.explosive_use import C4
from mapgen.sim.jaxexplosives import CHARGES, NO_CHARGE, blasting

if TYPE_CHECKING:
    from mapgen.sim.level1env import Level1Env

NOT_MEASURED: Final = "live_grenades"
_NEVER: Final = np.iinfo(np.int32).max
_NO_SLOT: Final = np.iinfo(np.int32).min


class Rules(NamedTuple):
    """What is compiled in."""

    hearing: level1hearing.Rules
    charge_slot: int | None  # the command that plays the charges; None without charges


class Tables(NamedTuple):
    """The arrays that no tick changes."""

    side: Any  # the team whose bots and whose throws are counted
    team: Any  # A
    habits: Any  # A x `HABITS`
    radius: Any  # of the blast of each kind
    hearing: level1hearing.Tables


class Did(NamedTuple):
    """What the blasts of one decision did in each round (R)."""

    perceived: Any
    unperceived: Any
    friendly: Any
    throws: Any


class Watch(NamedTuple):
    """What goes from tick to tick. C are the commands of the explosives."""

    first: Any  # R x A x C: the decision step (its first tick) at which each bot first perceived each grenade
    landed_tick: Any  # R x C
    # R x C: the grenade of the slot is a counted throw of this team (so its friendly damage counts too).
    counted: Any
    charge_first: Any  # R x A x 2A: the decision step at which each bot first saw each charge (`CHARGES` a player)
    step_tick: Any
    did: Did  # since the start of the decision


def rules_of(env: Level1Env) -> Rules:
    hook = env._grenade_hook()[0]
    return Rules(env._hearing_rules, hook.charge_slot if hook.features.c4 else None)


def tables_of(env: Level1Env, team: int) -> Tables:
    """The tables to count for the bots and the throws of `team`."""
    return Tables(
        jnp.asarray(team, jnp.int32),
        jnp.asarray(env.batch.team),
        jnp.asarray(env._habits, jnp.float32),
        jnp.asarray(env._grenade_hook()[0]._radius),
        env._hearing_tables(),
    )


def _nothing(rounds: int) -> Did:
    none = jnp.zeros(rounds, jnp.float32)
    return Did(none, none, none, jnp.zeros(rounds, jnp.int32))


def started(rounds: int, agents: int, commands: int) -> Watch:
    return Watch(
        jnp.full((rounds, agents, commands), _NEVER, jnp.int32),
        jnp.full((rounds, commands), _NO_SLOT, jnp.int32),
        jnp.zeros((rounds, commands), bool),
        jnp.full((rounds, agents, CHARGES * agents), _NEVER, jnp.int32),
        jnp.int32(0),
        _nothing(rounds),
    )


def _callout_heard(t: Tables, memory: Mapping[str, Any], alive: Any, tick: Any) -> Any:
    """R x A: a living teammate called "grenade!", and the call has reached the agent, who is alive. The call says
    nothing of which grenade."""
    called = level1recall.grenades_called(memory, t.habits, tick)
    mates = (t.team[:, None] == t.team[None, :]) & ~jnp.eye(t.team.shape[0], dtype=bool)
    return (called[:, None, :] & mates[None]).any(axis=-1) & alive


def _landings_heard(t: Tables, memory: Mapping[str, Any], world: Mapping[str, Any], alive: Any, tick: Any) -> Any:
    """R x A x C: which living agent has a heard row of the landing of each grenade, also when newer sounds took its
    slot in the observation."""
    kept = world["landed_tick"][:, None, :] >= tick - t.hearing.memory_ticks[None, :, None]
    return memory["heard.landing"] & world["landed"][:, None, :] & kept & alive[:, :, None]


def decide(rules: Rules, t: Tables, watch: Watch, *, memory: Any, core: Any, own: Any, who: Any, tick: Any) -> Watch:
    """The observation of a decision step: note who perceives which live grenade, and count new throws."""
    alive = core["alive"]
    world = level1hearing.grenade_world(own, tick)
    look = level1hearing.GRENADE_LOOK_STREAM
    seen = level1hearing.seen_in(rules.hearing, t.hearing, world, core=core, who=who, stream=look, tick=tick)
    called = _callout_heard(t, memory, alive, tick)[:, :, None]
    told = (seen | _landings_heard(t, memory, world, alive, tick) | called) & world["live"][:, None, :]
    # A slot that holds a newer grenade starts again; a throw is counted once, when its slot first shows it.
    fresh = world["landed"] & (world["landed_tick"] != watch.landed_tick)
    first = jnp.where(fresh[:, None, :], _NEVER, watch.first)
    first = jnp.where(told & (first == _NEVER), tick, first)
    mine = t.team[world["thrower"]] == t.side
    counted = fresh & (blasting(jnp, world["kind"], t.radius) | (world["kind"] == C4)) & mine
    charge_first = watch.charge_first
    if rules.charge_slot is not None:
        # A charge is counted when it lands, in its thrower's slot, not when it goes off.
        counted = counted.at[:, rules.charge_slot].set(False)
        charges, look = level1hearing.charge_world(own, tick), level1hearing.CHARGE_LOOK_STREAM
        seen = level1hearing.seen_in(rules.hearing, t.hearing, charges, core=core, who=who, stream=look, tick=tick)
        lies = (own["charge_state"] != NO_CHARGE)[:, None, :]
        charge_first = jnp.where(lies, charge_first, _NEVER)
        charge_first = jnp.where((seen | called) & lies & (charge_first == _NEVER), tick, charge_first)
    return Watch(
        first.astype(jnp.int32),
        jnp.where(world["landed"], world["landed_tick"], watch.landed_tick).astype(jnp.int32),
        # A grenade not landed (one going off in the hand) is no counted throw, nor is the old one of a reused slot.
        world["landed"] & jnp.where(fresh, counted, watch.counted),
        charge_first.astype(jnp.int32),
        jnp.asarray(tick, jnp.int32),
        _nothing(alive.shape[0])._replace(throws=counted.sum(axis=1).astype(jnp.int32)),
    )


def after_tick(rules: Rules, t: Tables, watch: Watch, own: Mapping[str, Any]) -> Watch:
    """Add the damage the blasts of this tick did."""
    damage, thrower = own["command_damage"], own["command_agent"]  # R x C x A and R x C
    # Told at an earlier decision step than this one.
    perceived, counted = jnp.swapaxes(watch.first < watch.step_tick, 1, 2), watch.counted
    if (slot := rules.charge_slot) is not None:
        # The slot of the charges plays the charge of its agent.
        owner = thrower[:, slot]
        # Of an owner with two charges, the one that was seen first counts.
        of_owner = watch.charge_first.reshape(*watch.charge_first.shape[:2], CHARGES, -1).min(axis=2)
        first = jnp.take_along_axis(of_owner, owner[:, None, None], axis=2)[..., 0]
        perceived = perceived.at[:, slot].set(first < watch.step_tick)
        counted = counted.at[:, slot].set(t.team[owner] == t.side)
    others = thrower[:, :, None] != jnp.arange(t.team.shape[0])
    # A bot is never told of its own grenade in time: what it does to itself is unperceived.
    perceived = perceived & others
    ours = t.team == t.side
    friendly = (t.team[thrower][:, :, None] == t.team) & others & counted[:, :, None]

    def of(which: Any) -> Any:
        return jnp.where(which, damage, 0.0).sum(axis=(1, 2)).astype(jnp.float32)

    did = watch.did
    return watch._replace(
        did=did._replace(
            perceived=did.perceived + of(perceived & ours),
            unperceived=did.unperceived + of(~perceived & ours),
            friendly=did.friendly + of(friendly),
        )
    )


class BlastTally:
    """Sums the blast damage of one team's bots and the friendly damage of its throws over many envs."""

    def __init__(self) -> None:
        self.perceived = 0.0
        self.unperceived = 0.0
        self.friendly = 0.0
        self.throws = 0

    def add(self, did: Did) -> None:
        """Adds a play: `did` with the decisions and the rounds on its first axes, on the host."""
        for name in ("perceived", "unperceived", "friendly"):
            setattr(self, name, getattr(self, name) + float(np.asarray(getattr(did, name), np.float64).sum()))
        self.throws += int(np.asarray(did.throws).sum())

    def report(self) -> dict[str, float | int | None]:
        """The numbers of the exam: damage from perceived and from unperceived grenades, the share of the first
        (None with no damage), the friendly damage and the throws, and the friendly damage per throw (None with no
        throw)."""
        total = self.perceived + self.unperceived
        return {
            "damage_from_perceived_grenades": round(self.perceived, 3),
            "damage_from_unperceived_grenades": round(self.unperceived, 3),
            "perceived_share": round(self.perceived / total, 6) if total > 0 else None,
            "friendly_damage": round(self.friendly, 3),
            "throws": self.throws,
            "friendly_damage_per_throw": round(self.friendly / self.throws, 3) if self.throws else None,
        }
