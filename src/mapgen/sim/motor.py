"""Level 0 of the policy hierarchy, motor control: one bot's intents in, its command out.

Level 1 (`mapgen.sim.skills`) sends intents; this level turns them into the command of the shared policy
interface (`mapgen.sim.policy`). For now it passes the intent through unchanged. Only this level differs
between the simulator and the engine, where the puppet plugin carries the intents out tick by tick.
"""

from dataclasses import dataclass

import numpy as np

from mapgen.sim.policy import STANCES, AimAgent, Bools, Command, Ints, PathToArea, TeamCommands

_CROUCH = STANCES.index("crouch")


@dataclass(frozen=True)
class Intent:
    """What one bot means to do next."""

    move_to: int | None = None  # the nav area to walk to; None stops
    crouch: bool = False
    aim_at: int | None = None  # an agent id
    fire: bool = False


def command(intent: Intent) -> Command:
    """The command that carries out an intent."""
    return Command(
        move="stop" if intent.move_to is None else PathToArea(intent.move_to),
        stance="crouch" if intent.crouch else "stand",
        aim=None if intent.aim_at is None else AimAgent(intent.aim_at),
        fire=intent.fire,
    )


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


__all__ = ["Intent", "TeamIntents", "command", "commands"]
