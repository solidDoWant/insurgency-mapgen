"""The kit reports level 1 reads: whether a teammate's `kit` report has reached the team, and how old it is.

The events and their loss draws are those of `mapgen.sim.kitreport` (level 2's commander reads the kits themselves;
level 1 only the two fields), as compiled functions of the flat state `kit.TEAM.*` in `Level1Env.remembers`, rounds
on axis 0: `setup` before the first tick, `send` once after each step, `reading` for the observation.

A report is read `SHARE_DELAY` after it was sent. The sends of the last `depth` calls wait in a ring; what leaves the
ring is older than the delay and goes into `sent_at`. The loss draws are made at setup, one row for each call of
`send` that the play can have (`lost`), because they come from the host's generator.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.kitreport import loss_draw
from mapgen.sim.limits import SHARE_DELAY
from mapgen.sim.weapon_slots import MAX_GUNS

# A report sent at tick t is read from tick t + `SHARE_TICKS` on.
SHARE_TICKS: Final = math.ceil((SHARE_DELAY - 1e-6) / TICK)
# The tick of an empty place in the ring and of a bot with no report.
NEVER: Final = -1
_STATE: Final = ("count", "respawns", "held", "gun", "goggles", "armour", "sent", "when", "sent_at", "lost")


class Rules(NamedTuple):
    """What `send` follows for one team: the same for every tick of a play."""

    players: Any  # L: the agent indices of the team
    guns: Any  # L: the engagement class of each bot's gun, without kits
    gun_classes: Any  # G: the engagement class of each gun of the catalogue; None without kits
    armour: Any  # R x L or L: the armour class each bot wears, without kits
    kit_armour: Any  # the armour class of each row of the kit table; None without kits


def setup(  # noqa: PLR0917 - the sizes and the seeds of one team
    rounds: int, team: int, players: int, *, seed: int, side: int, drop: float, calls: int, kinds: int
) -> dict[str, Any]:
    """The state of one team before the first `send`. `seed`, `side` (0 attack, 1 defend) and `drop` seed and size
    the loss draws of the first `calls` calls of `send`; a later call takes the last row. `kinds` is the number of
    explosive counts a bot carries."""
    bots = (rounds, players)
    depth = SHARE_TICKS + 1
    # Without loss there is nothing to draw.
    lost = np.zeros((rounds, max(calls, 1) if drop > 0.0 else 1, players), bool)
    if drop > 0.0:
        for call in range(lost.shape[1]):
            lost[:, call] = loss_draw(seed, side, call, bots) < drop
    state = {
        "count": np.zeros(rounds, np.int32),
        "respawns": np.zeros(bots, np.int32),
        "held": np.zeros((*bots, kinds), np.int32),
        "gun": np.zeros(bots, np.int32),
        "goggles": np.zeros(bots, bool),
        "armour": np.zeros(bots, np.int32),
        "sent": np.zeros((rounds, depth, players), bool),
        "when": np.full((rounds, depth), NEVER, np.int32),
        "sent_at": np.full(bots, NEVER, np.int32),
        "lost": lost,
    }
    return {f"kit.{team}.{name}": value for name, value in state.items()}


@jax.jit
def _send(state: Mapping[str, Any], rules: Rules, tick: Any, core: Mapping[str, Any], gun: Mapping[str, Any]) -> Any:
    players = rules.players
    rounds = state["count"].shape[0]
    respawns = core["respawns"][:, players].astype(jnp.int32)
    held = state["held"]
    if "explosive_count" in core:
        counts = core["explosive_count"][:, players].astype(jnp.int32)
        held = counts
    if rules.gun_classes is None:
        guns = jnp.broadcast_to(rules.guns, respawns.shape)
    else:
        # The first gun of the list: a switch of guns changes no kit.
        rows = gun["gun_list_kit"][..., :MAX_GUNS] if "gun_list_kit" in gun else gun["gun_kit"][..., None]
        rows = rows[:, players]
        first = jnp.take_along_axis(rows, jnp.argmax(rows >= 0, axis=-1)[..., None], axis=-1)[..., 0]
        guns = jnp.where(first < 0, -1, rules.gun_classes[jnp.maximum(first, 0)])
    if rules.kit_armour is None:
        armour = jnp.broadcast_to(rules.armour, respawns.shape)
    else:
        armour = rules.kit_armour[core["kit_row"][:, players]]
    goggles = core["night_vision_gear"][:, players]
    guns, armour = guns.astype(jnp.int32), armour.astype(jnp.int32)

    spawned = respawns > state["respawns"]
    resupplied = core["resupplied"][:, players] if "resupplied" in core else jnp.zeros_like(spawned)
    # A pickup: a count that grew, another engagement or armour class, or goggles. Spent explosives are none.
    changed = (held > state["held"]).any(axis=-1) | (guns != state["gun"]) | (armour != state["armour"])
    changed |= goggles != state["goggles"]
    count = state["count"]
    sent = (count == 0)[:, None] | spawned | resupplied | changed

    lost = state["lost"]
    row = jnp.minimum(count, lost.shape[1] - 1)
    round_ = jnp.arange(rounds)
    kept = sent & ~lost[round_, row]
    place = count % state["when"].shape[1]
    # What leaves the ring is older than the delay.
    old = jnp.where(state["sent"][round_, place], state["when"][round_, place][:, None], NEVER)
    return {
        **state,
        "count": count + 1,
        "respawns": respawns,
        "held": held,
        "gun": guns,
        "goggles": goggles,
        "armour": armour,
        "sent": state["sent"].at[round_, place].set(kept),
        "when": state["when"].at[round_, place].set(tick),
        "sent_at": jnp.maximum(state["sent_at"], old),
    }


def send(memory: Mapping[str, Any], *, team: int, rules: Rules, tick: Any, core: Any, gun: Any) -> dict[str, Any]:
    """`memory` after the reports of this step: a bot sends one at its first call, at a spawn, at a resupply and at a
    pickup that changed its kit. `core` holds `respawns`, `night_vision_gear` and, where the stage has them,
    `explosive_count`, `kit_row` and `resupplied`; `gun` the engagement's gun lists (read with kits)."""
    state = {name: memory[f"kit.{team}.{name}"] for name in _STATE}
    new = _send(state, rules, jnp.asarray(tick, jnp.int32), core, gun)
    return {**memory, **{f"kit.{team}.{name}": new[name] for name in _STATE if name != "lost"}}


@jax.jit
def _reading(sent: Any, when: Any, sent_at: Any, tick: Any) -> dict[str, Any]:
    due = (when != NEVER) & (when + SHARE_TICKS <= tick)
    latest = jnp.where(sent & due[..., None], when[..., None], NEVER).max(axis=1)
    at = jnp.maximum(sent_at, latest)
    count = at.shape[-1]
    mates = ~jnp.eye(count, dtype=bool)
    known = (at >= 0)[:, None, :] & mates
    age = ((tick - at).astype(jnp.float32) * TICK)[:, None, :]
    return {"ally_known": known.astype(jnp.float32), "ally_report_age": jnp.where(known, age, 0.0).astype(jnp.float32)}


def reading(memory: Mapping[str, Any], *, team: int, tick: Any) -> dict[str, Any]:
    """`ally_known` and `ally_report_age` (R x L x L) at `tick`: whether a teammate's report has reached the team, and
    its age in seconds. A bot's own row stays unknown."""
    names = ("sent", "when", "sent_at")
    return _reading(*(memory[f"kit.{team}.{name}"] for name in names), jnp.asarray(tick, jnp.int32))


__all__ = ["NEVER", "SHARE_TICKS", "Rules", "reading", "send", "setup"]
