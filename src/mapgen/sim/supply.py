"""Supply points that a player earns in play, as the game counts and pays them.

Static read of the server library (sha256 5d7fa541). `CPlayerInventory::RewardEarnedSupply` (0x2acae0) pays each full
`mp_supply_gain_kill_assist_threshold` of kills and assists, and each capture, when the player dies, touches its spawn
zone or a new round starts. `CPlayerInventory::AwardTokenSupply` (0x2ac890) caps all that a player ever got, the points
of the start included, at `mp_supply_token_max`. The rest of a division stays for the next payment, so the sum is that
of one payment for all of it (`points`).

The assist (`CINSRules::GetAssister` 0x235080 with `GetHeaviestDamager` 0x234f50): a victim remembers since its spawn
the total damage of each of its four latest attackers (`CINSPlayer::AddDamagerToHistory` 0x69fd40). When another player
kills it, the enemy of it with the largest total gets the assist, unless its last hit is over 25 s old. A victim that
kills itself, falls or drowns gives none.

`JaxSupply` keeps the counts in the core state. The hooks that take health tell it who did it (`hit`); without
`JaxSupply` in the batch they do nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK

if TYPE_CHECKING:
    from collections.abc import Hashable, Mapping

    from mapgen.sim.jaxbatch import JaxBatch, State
    from mapgen.sim.settings import GameSettings

HISTORY: Final = 4  # the attackers that a victim remembers
ASSIST_SECONDS: Final = 25.0  # an older last hit gives no assist
_ASSIST_TICKS: Final = round(ASSIST_SECONDS / TICK)


def rules(settings: GameSettings) -> dict[str, Any]:
    """The settings that `points` reads, as arrays."""
    return {
        "gain": jnp.int32(settings.supply_gain),
        "most": jnp.int32(settings.supply_token_max),
        "threshold": jnp.int32(settings.supply_kill_threshold),
        "for_kills": jnp.int32(settings.supply_kill_amount),
        "for_capture": jnp.int32(settings.supply_capture_amount),
    }


def points(base: Any, score: Any, captures: Any, rule: Mapping[str, Any]) -> Any:
    """The supply points of players that began with `base`, after `score` kills and assists and `captures`."""
    earned = score // rule["threshold"] * rule["for_kills"] + captures * rule["for_capture"]
    return base + jnp.clip(earned * rule["gain"], 0, jnp.maximum(rule["most"] - base, 0))


def budgets(inputs: Mapping[str, Any], core: State) -> Any:
    """The points that each bot can spend now: those of the round (`inputs["budgets"]`) and the earned ones."""
    base = inputs["budgets"]
    if "supply_score" not in core:
        return base
    now = points(base, jnp.asarray(core["supply_score"]), jnp.asarray(core["supply_captures"]), inputs["supply"])
    return now.astype(base.dtype)


def most_points(base: np.ndarray[Any, Any], settings: GameSettings) -> np.ndarray[Any, Any]:
    """Every number of points that a play from `base` can reach."""
    found = {int(b) for b in np.unique(base)}
    for low in list(found):
        if settings.supply_gain:
            found |= set(range(low, settings.supply_token_max + 1))
    return np.asarray(sorted(found), np.int32)


def owed(core: State) -> dict[str, Any]:
    """An empty bill of one hook's tick, or {} when nobody counts: the damage of each player to each other (attackers x
    victims), who killed each victim (-1: nobody), whose kill has no helper, and whose fire set each victim alight."""
    if "supply_score" not in core:
        return {}
    count = core["alive"].shape[0]
    return {
        "dealt": jnp.zeros((count, count), jnp.float32),
        "killer": jnp.full(count, -1, jnp.int32),
        "alone": jnp.zeros(count, bool),
        "lit_by": jnp.full(count, -1, jnp.int32),
    }


def note(bill: dict[str, Any], by: Any, damage: Any, killed: Any, *, alone: Any = False) -> dict[str, Any]:
    """`bill` with the `damage` that each victim took from player `by` (one, or one per victim) and who it `killed`."""
    if not bill:
        return bill
    victims = jnp.arange(killed.shape[0])
    by = jnp.broadcast_to(by, victims.shape)
    return {
        **bill,
        "dealt": bill["dealt"].at[jnp.maximum(by, 0), victims].add(jnp.where(by >= 0, damage, 0.0)),
        "killer": jnp.where(killed, by, bill["killer"]).astype(jnp.int32),
        "alone": jnp.where(killed, alone, bill["alone"]),
    }


def grenade_owner(core: State, team: Any, thrower: Any, dropped: Any) -> tuple[Any, Any]:
    """Who the game takes for the attacker of each victim of a grenade, and whether that is another than the thrower. A
    grenade that fell from the hand of a dying player (`dropped`) belongs to its killer where it hurts the mates of the
    dead (`CINSPlayer::OnTakeDamage` with `CBaseDetonator::GetAssister`), and that kill has no helper."""
    killer = core["supply_killer"][thrower]
    other = dropped & (killer >= 0) & (team == team[thrower]) & (team != team[killer])
    return jnp.where(other, killer, thrower), other


def hit(core: State, team: Any, bill: Mapping[str, Any], tick: Any) -> State:
    """The core state after the damage and the kills of `bill`."""
    if not bill:
        return core
    count = team.shape[0]
    who, foe = jnp.arange(count), team[:, None] != team[None, :]
    hurt = bill["dealt"].T > 0.0
    at = jnp.where(hurt, tick, core["supply_hit_at"])
    # The four latest attackers stay. Of two that hit in one tick the order of the bots decides.
    order = jnp.where(at >= 0, at * count + who, -1)
    kept = order >= jax.lax.top_k(order, min(HISTORY, count))[0][:, -1:]
    total = jnp.where(kept, core["supply_dealt"] + bill["dealt"].T, 0.0)
    at = jnp.where(kept, at, -1).astype(jnp.int32)
    killer = bill["killer"]
    slain = (killer >= 0) & (killer != who)
    helps = (at >= 0) & (tick - at <= _ASSIST_TICKS) & foe & (who[None, :] != killer[:, None])
    dealt = jnp.where(helps, total, 0.0)
    best = dealt.max(axis=1)
    # Of two equal totals the later attacker comes first in the victim's list.
    helper = jnp.argmax(jnp.where(helps & (dealt == best[:, None]), order, -1), axis=1)
    helped = slain & ~bill["alone"] & (best > 0.0)
    kill = slain & (team[jnp.maximum(killer, 0)] != team)
    score = core["supply_score"].at[jnp.maximum(killer, 0)].add(kill.astype(jnp.int32))
    return {
        **core,
        "supply_dealt": total,
        "supply_hit_at": at,
        "supply_killer": jnp.where(killer >= 0, killer, core["supply_killer"]).astype(jnp.int32),
        "supply_score": score.at[helper].add(helped.astype(jnp.int32)),
    }


def cache_gone(core: State, gone: Any, by: Any, dealt: Any) -> State:
    """The core state after a tick in which the active cache went off or not (`gone`), destroyed by player `by`, and
    each player did `dealt` damage to the cache of the stage. The one that destroys it and the one of the others that
    did most to it (`CBaseObject::GetAssister` 0x67c100) have a capture each (`Event_ObjectDestroyed` 0x6b0a30)."""
    if "supply_score" not in core:
        return core
    before = core["supply_cache"]
    others = jnp.where(jnp.arange(before.shape[0]) == by, 0.0, before)
    helper, helped = jnp.argmax(others), others.max() > 0.0
    captures = core["supply_captures"].at[by].add(gone.astype(jnp.int32))
    return {
        **core,
        "supply_captures": captures.at[helper].add((gone & helped).astype(jnp.int32)),
        "supply_cache": jnp.where(gone, 0.0, before) + dealt,
    }


def captured(core: State, who: Any) -> State:
    """A point changed its team: each player of the new team in it (`who`) has a capture (`Event_CapturedPoint`)."""
    if "supply_score" not in core:
        return core
    return {**core, "supply_captures": core["supply_captures"] + who.astype(jnp.int32)}


class JaxSupply:
    """Starts the counts of a round. It goes before the hooks that take health: a player that spawned in this tick has
    no attackers yet."""

    def trace_key(self) -> Hashable:
        return ()

    def setup(self, batch: JaxBatch) -> State:
        rounds, count = batch.alive.shape
        batch.state |= {
            "supply_dealt": np.zeros((rounds, count, count), np.float32),  # victims x attackers
            "supply_hit_at": np.full((rounds, count, count), -1, np.int32),
            "supply_killer": np.full((rounds, count), -1, np.int32),
            "supply_lit_by": np.full((rounds, count), -1, np.int32),
            "supply_score": np.zeros((rounds, count), np.int32),
            "supply_captures": np.zeros((rounds, count), np.int32),
            "supply_cache": np.zeros((rounds, count), np.float32),
        }
        return {}

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        del batch, sight, key, tick
        born = jnp.asarray(core.get("respawned", jnp.zeros_like(core["alive"])))
        return {
            **core,
            "supply_dealt": jnp.where(born[:, None], 0.0, core["supply_dealt"]),
            "supply_hit_at": jnp.where(born[:, None], -1, core["supply_hit_at"]).astype(jnp.int32),
            "supply_lit_by": jnp.where(born, -1, core["supply_lit_by"]).astype(jnp.int32),
        }, own


__all__ = [
    "JaxSupply",
    "budgets",
    "cache_gone",
    "captured",
    "grenade_owner",
    "hit",
    "most_points",
    "note",
    "owed",
    "points",
    "rules",
]
