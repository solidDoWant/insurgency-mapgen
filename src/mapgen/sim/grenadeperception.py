"""What a bot perceives of live grenades, before one goes off (observations only).

A player sees a grenade lying on the ground, hears one land and hears a teammate shout "grenade!". A bot gets the
same three inputs, as fixed-size rows. Nothing here is a rule or a reward about avoiding grenades: a policy learns
what to do with them. It never gets the fuse time left, which a player cannot see: a grenade is simply there until
it goes off.

* **Seen.** A grenade is seen when its position is inside the observer's field of view and its area is in sight of
  the observer's area (`area_sees`). The row holds the position relative to the observer, the seconds since it
  landed and its kind. The simulator has no flight: a grenade lands in the tick it leaves the hand.
* **Heard.** A sound plays once. A landing is heard by every living player but the thrower who is inside the hearing
  range of `LANDING_DB` (`mapgen.sim.fireperception.hearing_range`) in the tick it lands. The row holds a noisy
  bearing and a noisy distance (the noise of heard fire) from where the player stood in that tick, and never the kind
  or the thrower. It then stays as it is for `RECENT_SECONDS`, as a row of heard gunfire does: only its age grows. A
  player who comes into range, or back to life, later gets no row.
* **Launcher rounds** (with launchers on). A round in flight is a seen row of kind `launcher` at
  its place now, which is on the line from the muzzle to where it stops; it is seen from the area under that
  place. The firing is a heard row at the muzzle, at `LAUNCHER_DB` for its weapon, from the firing tick. The
  impact is a heard row at the stop point (`IMPACT_DB`, or `DUD_DB` for a round that stops before it arms) and
  a seen row (the impact of an armed round, the round lying there for a dud) for the time its round type has in
  the launcher table. Nothing keeps the aim point, so no row can show it.
* **Lying charges** (C4 and IED, with that kind on). A charge is a seen row of kind `c4` by the same sight test, for
  both teams. Its age stays 0, because a player cannot tell how long it has been there, and the row does not say whose
  it is. Its landing is heard like that of a grenade.
* **Called.** The sight of any grenade is what a teammate calls out; the environment delivers it after the share
  delay (`mapgen.sim.teamchannels.CHANNELS`), as a flag per teammate and with no position.

What a tick of this does is in `mapgen.sim.level1hearing`, on the device.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.fireperception import (
    FIELD_OF_VIEW,
    RECENT_SECONDS,
)

# The sound level of a grenade that lands, dB. Interim: the sound scripts of the grenades are not read yet, so it
# takes the level of the physics impact and footstep sounds (`docs/design/game-mechanics.md`, sound table).
LANDING_DB: Final = 90.0
# The sound level of each launcher's firing, dB, as other players hear it (not the distant variant: the hearing
# range, `hearing_range`, already models distance). Source: the operator's read of the server's sound scripts
# (TUG 3.9 with the server's overrides).
# Keyed by the round's entity, as the launcher table keys it. The M79 has no script entry of its own: the M203
# level stands in for it.
LAUNCHER_DB: Final[dict[str, float]] = {
    "rocket_rpg7": 140.0,
    "rocket_at4": 140.0,
    "grenade_m203_he": 90.0,
    "grenade_gp25_he": 90.0,
    "grenade_m79": 90.0,
    "grenade_rifle_enfield": 90.0,
}
# The explosion of an armed round (a rocket or a 40 mm HE round), dB. Same source.
IMPACT_DB: Final = 140.0
# A dud or the bounce of a launcher round, dB. Same source. A dud has no explosion: the round itself lies there and
# is seen for `RoundValues.dud_seen_seconds` (operator measurement of duds).
DUD_DB: Final = 80.0
# The layout of the launcher rows in the grenade rows. The network input has the same width with and without them,
# so a checkpoint records this value (`mapgen.sim.fingerprint`) and one trained without launcher rows is retrained.
ROUND_ROWS_LAYOUT: Final = 1
# The rows of each kind an observer keeps.
SLOTS: Final = 4


def in_view(where: Any, positions: Any, yaw: Any) -> np.ndarray[Any, np.dtype[np.bool_]]:
    """R x A x C: the thing at `where` (R x C x 3) is inside the field of view of each agent at `positions` (R x A x 3)
    that looks along `yaw` (R x A, degrees), or right under it."""
    delta = where[:, None, :, :2] - positions[:, :, None, :2]
    bearing = np.degrees(np.arctan2(delta[..., 1], delta[..., 0]))
    off = np.abs((bearing - yaw[:, :, None] + 180.0) % 360.0 - 180.0)
    return np.asarray((off <= FIELD_OF_VIEW / 2) | (np.linalg.norm(delta, axis=-1) == 0.0))


def recent(made: Any, tick: int, memory: Any = 1.0) -> Any:
    """Whether a sound made at tick `made` is still in the rows at `tick`; `memory` is a factor on the time it stays."""
    return made >= tick - np.rint(RECENT_SECONDS * np.asarray(memory) / TICK).astype(np.int64)
