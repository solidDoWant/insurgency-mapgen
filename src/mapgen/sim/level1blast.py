"""Blast diagnostics of the level-1 exam: how much blast damage a team's bots take from grenades they had been told
of in time, against grenades they had not, and how much blast damage a team's throws do to its own teammates. They
are numbers to watch, not rules or rewards.

**The rule for "perceived".** A policy decides once per decision step (10 Hz) from the observation it gets at the
start of the step. A bot perceives a grenade at a decision when that observation holds it: the bot sees the grenade
live in its view, it heard the landing in the last `RECENT_SECONDS`, or a living teammate has called "grenade!" (the
call after `CHANNELS.sighting_delay`; it says nothing of which grenade, so it counts for every live grenade). The
tally records the decision step at which each bot first perceived each grenade. A blast's damage counts as
*perceived* only when that was at an earlier decision step than the one the blast went off in; a grenade first
perceived at the start of its own blast's step, or never, counts as *unperceived*, because the policy had no row to
act on. The sight and hearing rules are those of the observation rows (`mapgen.sim.grenadeperception`); whether the
policy used the row does not matter.

The damage is what the blast took off each victim (`command_damage` of the explosives hook; a death takes the health
left). Units are health points. Friendly damage is the damage to teammates of the thrower other than the thrower. A
throw is a thrown grenade that goes off as a blast (`jaxexplosives.blasting`): smoke and flash are not, as they do no
damage. A fire grenade is not one either: what it does is burn damage. The friendly damage of a grenade counts only when
the grenade is a counted throw: one that goes off in the hand, before it landed, is no throw, and its damage to
teammates is left out. Launcher rounds, dud hits included, are no throws and add no friendly damage.

Two things the tally does on purpose: damage a bot does to itself counts as unperceived (a bot cannot have been told
of its own grenade in time), and the tally uses the full seen and heard masks of the env, not only the 4 + 4 slots the
observation keeps, so a grenade a bot perceives without a slot to show it counts as perceived.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np

from mapgen.sim.explosive_use import C4, FIRE, INCENDIARY
from mapgen.sim.jaxexplosives import NO_CHARGE, blasting

if TYPE_CHECKING:
    from mapgen.sim.level1env import Level1Env

NOT_MEASURED: Final = "live_grenades"
_NEVER: Final = np.iinfo(np.int64).max
_NO_SLOT: Final = np.iinfo(np.int64).min


class BlastTally:
    """Sums the blast damage of one team's bots and the friendly damage of its throws over many envs."""

    def __init__(self) -> None:
        self.perceived = 0.0
        self.unperceived = 0.0
        self.friendly = 0.0
        self.throws = 0

    def watch(self, env: Level1Env, team: int) -> BlastWatch:
        """The watcher that adds the rounds of `env` into this tally, for the bots of `team`."""
        return BlastWatch(self, env, team)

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


class BlastWatch:
    """Follows one env and adds what it sees to a `BlastTally`: `decide` at the start of each decision step,
    `after_tick` after each tick of the step."""

    def __init__(self, tally: BlastTally, env: Level1Env, team: int) -> None:
        self.tally, self.env, self.team = tally, env, team
        rounds, agents = np.asarray(env.batch.state["alive"]).shape
        commands = np.asarray(env._grenade_hook()[1]["command_kind"]).shape[1]
        # The decision step (its first tick) at which each bot first perceived each grenade of the slot.
        self._first = np.full((rounds, agents, commands), _NEVER, np.int64)
        self._landed_tick = np.full((rounds, commands), _NO_SLOT, np.int64)
        # Whether the grenade of the slot is a counted throw of this team (so its friendly damage counts too).
        self._counted = np.zeros((rounds, commands), bool)
        # The decision step at which each bot first saw the charge of each player, while it lies.
        self._charge_first = np.full((rounds, agents, agents), _NEVER, np.int64)
        self._step_tick = 0

    def decide(self) -> None:
        """The observation of a decision step: note who perceives which live grenade, and count new throws."""
        env = self.env
        world, seen = env._grenade_sight()
        tick = int(env.batch.tick)
        live = world["live"][:, None, :]
        told = (seen | env.landings_heard(world) | env.grenade_callout_heard()[:, :, None]) & live
        # A slot that holds a newer grenade starts again; a throw is counted once, when its slot first shows it.
        fresh = world["landed"] & (world["landed_tick"] != self._landed_tick)
        self._first = np.where(fresh[:, None, :], _NEVER, self._first)
        self._landed_tick = np.where(world["landed"], world["landed_tick"], self._landed_tick)
        self._first = np.where(told & (self._first == _NEVER), tick, self._first)
        radius = np.asarray(env._grenade_hook()[0]._radius)
        mine = np.asarray(env.batch.team)[world["thrower"]] == self.team
        blasts = blasting(np, world["kind"], radius) & ~np.isin(world["kind"], (FIRE, INCENDIARY))
        counted = fresh & (blasts | (world["kind"] == C4)) & mine
        if env._grenade_hook()[0].features.c4:
            # A charge is counted when it lands, in its thrower's slot, not when it goes off.
            counted[:, env._grenade_hook()[0].charge_slot] = False
        self.tally.throws += int(counted.sum())
        # A grenade not landed (one going off in the hand) is no counted throw, nor is the old one of a reused slot.
        self._counted = np.where(world["landed"], np.where(fresh, counted, self._counted), False)
        charges = env.charges_seen()
        if charges is not None:
            lies = np.asarray(env._grenade_hook()[1]["charge_state"]) != NO_CHARGE
            told = (charges | env.grenade_callout_heard()[:, :, None]) & lies[:, None, :]
            self._charge_first = np.where(lies[:, None, :], self._charge_first, _NEVER)
            self._charge_first = np.where(told & (self._charge_first == _NEVER), tick, self._charge_first)
        self._step_tick = tick

    def after_tick(self) -> None:
        """Add the damage the blasts of this tick did."""
        env = self.env
        own = env._grenade_hook()[1]
        damage = np.asarray(own["command_damage"])  # R x C x P
        if not damage.any():
            return
        team = np.asarray(env.batch.team)
        thrower = np.asarray(own["command_agent"])  # R x C
        taken = np.where((team == self.team)[None, None, :], damage, 0.0)
        # Told at an earlier decision step than this one.
        perceived = np.swapaxes(self._first < self._step_tick, 1, 2)  # R x C x P
        counted = self._counted
        hook = env._grenade_hook()[0]
        if hook.features.c4:
            # The slot of the charges plays the charge of its agent.
            slot = hook.charge_slot
            owner = thrower[:, slot]
            first = np.take_along_axis(self._charge_first, owner[:, None, None], axis=2)[..., 0]
            perceived[:, slot] = first < self._step_tick
            counted = counted.copy()
            counted[:, slot] = team[owner] == self.team
        # A bot is never told of its own grenade in time: what it does to itself is unperceived.
        perceived &= thrower[:, :, None] != np.arange(team.size)[None, None, :]
        self.tally.perceived += float(taken[perceived].sum())
        self.tally.unperceived += float(taken[~perceived].sum())
        same = team[thrower][:, :, None] == team[None, None, :]
        others = thrower[:, :, None] != np.arange(team.size)[None, None, :]
        by_mine = counted[:, :, None]
        self.tally.friendly += float(np.where(same & others & by_mine, damage, 0.0).sum())
