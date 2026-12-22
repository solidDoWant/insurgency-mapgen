"""The team channels of a level-1 observation: what a player learns from teammates.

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
    sighting_delay: float  # a teammate's "grenade!" reaches the others this long after it saw one
    kill_feed_delay: float  # a kill reaches the kill feed, and so the enemy alive count, this long after
    kill_feed_show: float  # a kill stays on the kill feed this long
    # What a player notices of an enemy (`mapgen.sim.enemyevents`): a hit it landed or a reload it saw is noticed
    # with `notice_near_chance` up to `notice_near_metres`, falling linearly to `notice_far_chance` at
    # `notice_far_metres` and held beyond, times `notice_cover_factor` behind partial cover.
    notice_near_metres: float
    notice_far_metres: float
    notice_near_chance: float
    notice_far_chance: float
    notice_cover_factor: float
    # A seen enemy shot is noticed on its own curve over the same distances, higher than the hit curve.
    notice_shot_near_chance: float
    notice_shot_far_chance: float


CHANNELS: Final = TeamChannels(
    position_period=2.0,
    position_delay=SHARE_DELAY,
    position_sigma=128.0,
    sighting_delay=SHARE_DELAY,
    kill_feed_delay=0.0,
    kill_feed_show=6.0,
    notice_near_metres=10.0,
    notice_far_metres=60.0,
    notice_near_chance=0.9,
    notice_far_chance=0.3,
    notice_cover_factor=0.5,
    notice_shot_near_chance=0.95,
    notice_shot_far_chance=0.6,
)
