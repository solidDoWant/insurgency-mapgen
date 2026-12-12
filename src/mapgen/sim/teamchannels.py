"""The team channels of a level-1 observation: what a player learns from teammates and the scoreboard.

A bot never reads a teammate's raw state. Each channel has its own refresh, delay and noise, all in `CHANNELS`.
Every value is interim until the in-game check replaces it, so this table is the one place to edit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from mapgen.sim.limits import SHARE_DELAY


@dataclass(frozen=True)
class TeamChannels:
    """Seconds and units of each channel."""

    position_period: float  # a teammate's place is called out once in this many seconds
    position_delay: float  # and reaches the others this long after
    position_sigma: float  # standard deviation (units) of the error on each coordinate of a called-out place
    sighting_delay: float  # a teammate's sighting reaches the others this long after
    count_delay: float  # the enemies-alive count lags the truth by this long


CHANNELS: Final = TeamChannels(
    position_period=2.0,
    position_delay=SHARE_DELAY,
    position_sigma=128.0,
    sighting_delay=SHARE_DELAY,
    count_delay=SHARE_DELAY,
)
