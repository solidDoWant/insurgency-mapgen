"""Level 0 of the policy hierarchy, motor control: one bot's intents in, its command out.

Level 1 (`mapgen.sim.skills`) sends intents; this level turns them into the command of the shared policy
interface (`mapgen.sim.policy`). For now it passes the intent through; a throw becomes an `ExplosiveCommand`.
Only this level differs between the simulator and the engine, where the puppet plugin carries the intents
out tick by tick.
"""

from dataclasses import dataclass

import numpy as np

from mapgen.sim.explosive_use import ExplosiveCommand
from mapgen.sim.intent import Intent
from mapgen.sim.policy import STANCES, AimAgent, Bools, Command, Ints, PathToArea, TeamCommands

_CROUCH = STANCES.index("crouch")


def command(intent: Intent) -> Command:
    """The command that carries out an intent."""
    return Command(
        move="stop" if intent.move_to is None else PathToArea(intent.move_to),
        stance="crouch" if intent.crouch else "stand",
        aim=None if intent.aim_at is None else AimAgent(intent.aim_at),
        fire=intent.fire,
    )


def explosive_command(intent: Intent, round: int, tick: int, agent: int) -> ExplosiveCommand | None:
    """The explosive command that carries out an intent's throw at `tick` of `round`, or None without one.

    The explosives hook refuses what the bot cannot do (none held, no throw reaches the area).
    """
    if intent.throw_kind is None or intent.throw_area is None:
        return None
    return ExplosiveCommand(round, tick, agent, intent.throw_kind, intent.throw_area)


@dataclass(frozen=True)
class TeamIntents:
    """The intents of a team in every round of a batch, R x P each; -1 stands for None."""

    move_to: Ints
    crouch: Bools
    aim_at: Ints
    fire: Bools


def commands(intents: TeamIntents) -> TeamCommands:
    """The batch form of `command`."""
    return TeamCommands(
        move_area=intents.move_to,
        stance=np.where(intents.crouch, _CROUCH, 0),
        aim_agent=intents.aim_at,
        fire=intents.fire,
    )


__all__ = ["Intent", "TeamIntents", "command", "commands", "explosive_command"]
