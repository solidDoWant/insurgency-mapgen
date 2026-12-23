"""Kill credit and the killer log as the host played them: the reference of the compiled ones
(`mapgen.sim.level1device`)."""

from __future__ import annotations

from typing import Any

import numpy as np


def credit_tick(
    credit: Any, *, kills: Any, mates: Any, now_kills: Any, now_mates: Any, blasts: Any, team: np.ndarray[Any, Any]
) -> None:
    """Add one tick's kills to `credit` (enemy kills, teammate kills; each R x P): the gunfire counts now less those
    before, and the blast kills of `blasts` (R x C x P who each command killed and R x C its thrower; None without
    throws). Killing oneself is no teammate kill."""
    credit[0] += now_kills - kills
    credit[1] += now_mates - mates
    if blasts is None:
        return
    victims, thrower = blasts
    same = team[None, None, :] == team[thrower][:, :, None]
    not_self = np.arange(team.size)[None, None, :] != thrower[:, :, None]
    rows = np.broadcast_to(np.arange(thrower.shape[0])[:, None], thrower.shape)
    np.add.at(credit[0], (rows, thrower), (victims & ~same).sum(axis=2))
    np.add.at(credit[1], (rows, thrower), (victims & same & not_self).sum(axis=2))


def log_killers(killers: Any, *, died: Any, gun_killer: Any, blasts: Any, team: np.ndarray[Any, Any]) -> Any:
    """`killers` (R x P) with the killer of each player in `died`: the gunfire killer, or the thrower of the last
    command whose blast killed an opponent."""
    new = np.asarray(died)
    out = np.where(new, gun_killer, killers)
    if blasts is None:
        return out
    victims, thrower = blasts
    for r, c, p in zip(*np.nonzero(victims), strict=True):
        if new[r, p] and team[p] != team[thrower[r, c]]:
            out[r, p] = thrower[r, c]
    return out
