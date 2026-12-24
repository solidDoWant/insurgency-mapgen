"""A player that kills itself with the console command `kill`.

The command reaches `CINSPlayer::CommitSuicide`, which sets a flag and calls `CBasePlayer::CommitSuicide`. That one asks
for two things only: the player is alive, and `WAIT_SECONDS` have passed since its last such command. The freeze time,
the round's state and `CINSRules::CanPlayerSuicide` (it always says yes, and this path does not call it) stop nobody.
The player dies by itself (`CINSPlayer::Event_Killed` with the player as attacker and inflictor): one death more, no
kill, the gear falls as at any other death, and the round is asked whether it is lost
(`CINSRules::PlayerKilled`). Static read of the server library.

An agent presses the command by ``suicide_order`` in the batch's state. The press is used up in the next tick. The
game's own bots die the same way by one rule only: idle for 60 s where no living enemy can potentially see their area
(`CINSBotMainAction::Update`, 0x743aa0). The stock policy presses for them, and the checkpoint rules bring them back at
once (`mapgen.sim.jaxstock`, ``IDLE_KILL``).
"""

from __future__ import annotations

from typing import Any, Final

WAIT_SECONDS: Final = 5.0


def step(xp: Any, asks: Any, alive: Any, not_before: Any, tick: Any, *, wait: int) -> tuple[Any, Any]:
    """Who dies by its own hand in this tick, and the first tick of each agent's next command (`wait` ticks later)."""
    dies = asks & alive & (tick >= not_before)
    return dies, xp.where(dies, tick + wait, not_before)


__all__ = ["WAIT_SECONDS", "step"]
