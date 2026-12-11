"""The learner's gun in the level-0 environment, on the engagement model of `mapgen.sim.jaxguns`.

`GUN_MODES` says how much of the gun a stage plays:

* ``off``: no gun. Firing is a free switch and the state, the observation and the action carry nothing of it.
* ``aim``: the weapon's fire cycle; the ammunition is unlimited and there is no reload, so the gun never runs
  dry.
* ``full``: magazines, the empty and tactical reload times, the partial-magazine rules and the bot's own
  estimate of the rounds in its gun. The bot asks for a reload with the intent's ``reload``; a gun that runs dry
  starts its empty reload by itself, as in `jaxguns.gun_tick`.

A shot lands only when a round left the gun this step (``shots > 0``) and the motor's hit-box test passed. The
aim error that spreads the shots is the bot's `aim_spread` knob, which the motor applies; the gun adds none.

The gun has no recoil yet: how the game's recoil keys move the view is not settled. `view_kick` is the one place a
per-shot kick of the view would be added.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Final

import jax.numpy as jnp

from mapgen.sim.guns import GUNS, Gun
from mapgen.sim.jaxguns import GunTables, gun_state, gun_tables, gun_tick, magazines_carried
from mapgen.sim.settings import DEFAULT_AMMO_NOISE

GUN_MODES: Final = ("off", "aim", "full")
DEFAULT_WEAPON: Final = "weapon_m4a1"
# Nobody shoots the learner in this environment, so the estimate's under-fire error never applies.
_NOISE: Final = replace(DEFAULT_AMMO_NOISE, under_fire=0.0)


def learner_gun(weapon: str, override: Gun | None) -> Gun:
    """The learner's gun: `override`, else the weapon's row of `GUNS`. Raises ValueError for an unknown weapon or a
    gun with a value not measured yet."""
    gun = override if override is not None else GUNS.get(weapon)
    if gun is None:
        raise ValueError(f"unknown weapon {weapon!r}")
    missing = gun.missing()
    if missing:
        raise ValueError(f"the gun of {weapon!r} has no value for {', '.join(missing)}")
    return gun


def initial(gun: Gun, batch: int) -> tuple[GunTables, dict[str, Any]]:
    """The catalogue (one row) and every episode's gun state (a leading batch axis, then one agent)."""
    tables = gun_tables([gun])
    state = gun_state([gun], tables, batch)
    return tables, {name: jnp.asarray(value) for name, value in state.items()}


def view_kick(shots: Any) -> Any:
    """The yaw and pitch change, in degrees, that `shots` rounds add to the learner's view: none yet."""
    return jnp.zeros(2, jnp.float32) * jnp.asarray(shots, jnp.float32)


def tick(
    tables: GunTables, g: dict[str, Any], *, unlimited: Any, firing: Any, reload: Any, sees: Any, key: Any
) -> tuple[dict[str, Any], Any]:
    """One step of an episode's gun (an agent axis of 1). `firing`: the trigger is held; `reload`: the bot asks for
    a reload; `sees`: the target is in sight. `unlimited` (the ``aim`` mode) keeps the gun full and unreloading.
    Returns the new state and the rounds fired (a scalar)."""
    one = jnp.ones(1, jnp.bool_)
    new = gun_tick(
        tables,
        g,
        alive=one,
        aiming=firing[None],
        sees=sees[None],
        live=one,
        tick=jnp.int32(1),
        target=jnp.zeros(1, jnp.int32),
        key=key,
        noise=_NOISE,
        reload_request=reload[None],
        auto_reload=jnp.zeros(1, jnp.bool_),
    )
    full = tables.magazine[g["kit"]]
    kept = {
        **new,
        "clip": jnp.where(unlimited, full, new["clip"]),
        "estimate": jnp.where(unlimited, full.astype(jnp.float32), new["estimate"]),
        "kind": jnp.where(unlimited, 0, new["kind"]),
        "reload": jnp.where(unlimited, 0.0, new["reload"]),
    }
    return kept, new["shots"][0]


def observe(tables: GunTables, g: dict[str, Any]) -> tuple[Any, Any, Any]:
    """What the bot knows of its gun: its estimate of the rounds in it, whether a reload is under way and the
    magazines it carries. Never the true count."""
    return g["estimate"][0], g["kind"][0] != 0, magazines_carried(tables, g)[0]


def shot_wait(g: dict[str, Any]) -> Any:
    """Seconds until the gun can fire its next round: the fire cycle's wait, or the rest of a reload when that is
    longer. 0 when it is ready. A player sees both on the weapon."""
    reloading = g["kind"][0] != 0
    return jnp.maximum(g["wait"][0], jnp.where(reloading, g["reload"][0], 0.0))


__all__ = ["DEFAULT_WEAPON", "GUN_MODES", "initial", "learner_gun", "observe", "shot_wait", "tick", "view_kick"]
