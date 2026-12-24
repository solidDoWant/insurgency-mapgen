"""The learner's gun in the level-0 environment, on the engagement model of `mapgen.sim.jaxguns`.

`GUN_MODES` says how much of the gun a stage plays:

* ``off``: no gun. Firing is a free switch and the state, the observation and the action carry nothing of it.
* ``aim``: the weapon's fire cycle; the ammunition is unlimited and there is no reload, so the gun never runs
  dry.
* ``full``: magazines, the empty and tactical reload times, the partial-magazine rules and the bot's own
  estimate of the rounds in its gun. Nothing reloads by itself, as in the game, where the player presses reload: a
  gun that runs dry stays dry and firing it fires nothing, and no tactical reload starts on its own. A reload starts
  only from the intent's ``reload``, which level 0 takes from its order (level 1 decides when to reload); on a dry
  gun it takes the empty reload time.

A shot lands only when a round left the gun this step (``shots > 0``) and the motor's hit-box test passed. The
aim error of the bot (its `aim_spread` knob) is applied by the motor, besides the weapon's own spread.

Recoil and the weapon's spread are in `mapgen.sim.level0recoil`; the motor turns each bullet by them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim import gunaim, jaxguns
from mapgen.sim.constants import TICK
from mapgen.sim.guns import GUNS, Gun, stat_row
from mapgen.sim.jaxguns import (
    GunTables,
    gun_state,
    gun_tables,
    gun_tick,
    magazines_carried,
    mode_seen,
    racking_now,
)
from mapgen.sim.launchers import load_table
from mapgen.sim.level0order import DRAW_SECONDS
from mapgen.sim.settings import LEVEL0_AMMO_NOISE

GUN_MODES: Final = ("off", "aim", "full")
DEFAULT_WEAPON: Final = "weapon_m4a1"
# The m4a1's measured draw: what a weapon with no measured draw time takes.
DEFAULT_DRAW: Final = DRAW_SECONDS
# The fire cycle of a launcher that has no reload (single use), so the shot count stays finite.
SINGLE_USE_CYCLE: Final = 1.0
# Nobody shoots the learner in this environment, so the estimate's under-fire error never applies.
_NOISE: Final = LEVEL0_AMMO_NOISE


def launcher_values(row: str) -> dict[str, float]:
    """The numbers level 0 plays a launcher with, from its row of the launcher table: ``switch_time`` and
    ``reload_time`` (seconds), ``switch_out_time`` (seconds to put the launcher away; ``switch_time`` brings it
    out), ``spread_angle`` (degrees) and ``rounds`` (clips given at spawn and carried, at
    least one). The switch and reload times are the measured `timing` of the row (the "in" switch time; a single-use
    launcher has no reload, so its `reload_time` is 0 and never used, as it has no spare round). What a row has not
    measured, and the spread, are its interim values until a live run measures them."""
    rows = load_table()
    if row not in rows:
        raise ValueError(f"unknown launcher {row!r}; the table has {', '.join(sorted(rows))}")
    entry = rows[row]
    rounds = entry["rounds"]
    held = int(rounds["clips_at_spawn"]["value"]) + int(rounds["clips_carried"]["value"])
    # A player never holds more clips than the weapon's maximum.
    if "clips_max" in rounds:
        held = min(held, int(rounds["clips_max"]["value"]))
    timing = {name: cell for name, cell in entry["timing"].items() if "value" in cell}
    values = {name: float(cell["value"]) for name, cell in {**entry["interim"], **timing}.items()}
    # A row with no put-away time of its own puts the launcher away in the time it takes to bring it out.
    values.setdefault("switch_out_time", values["switch_time"])
    if entry["timing"].get("reload_time", {}).get("single_use"):
        values["reload_time"] = 0.0
    # A holster-only row (the played weapon's own draw comes on top) is marked in the table.
    values["adds_draw"] = float(bool(entry["timing"].get("switch_out_time", {}).get("excludes_draw")))
    # A rocket's first turn (`launcher_flight.wobble_turns`) is an even draw on each axis. The cone here is the disc
    # with the same mean square on each axis. The later turns, after more than about 500 units, are left out.
    wobble = float(entry["projectile"].get("rocketwobble", {}).get("value", 0.0))
    values["spread_angle"] = math.hypot(values["spread_angle"], 2.0 / math.sqrt(3.0) * wobble)
    arming = entry["arming"].get("distance", {}).get("value", 0.0)
    return {
        **values,
        # Units a round flies before it is armed: 0 for a rocket, which explodes on any touch.
        "arming_distance": float(arming),
        "rounds": float(max(held, 1)),
    }


def blast_damage(row: str) -> float:
    """The health a launcher round of table row `row` takes from a target it lands on: the round's detonation damage
    (the theater's ``detonatedamage``). Raises ValueError for a row the table gives no such value."""
    rows = load_table()
    if row not in rows:
        raise ValueError(f"unknown launcher {row!r}; the table has {', '.join(sorted(rows))}")
    cell = rows[row].get("blast", {}).get("detonatedamage")
    if not cell or "value" not in cell:
        raise ValueError(f"the launcher table has no detonation damage for {row!r}")
    return float(cell["value"])


def take_out_seconds(row: str, rifle: Gun) -> float:
    """Seconds from the order to take the launcher of table `row` out until it can fire, with `rifle` in the hands: the
    row's ``switch_time``. A launcher that is a weapon of its own (a holster-only row) comes out after the rifle is put
    away, which takes the rifle's holster time, as in every other switch (`mapgen.sim.jaxguns.switch_seconds`)."""
    values = launcher_values(row)
    draw = DEFAULT_DRAW if rifle.draw is None else rifle.draw
    return values["switch_time"] + values["adds_draw"] * (draw if rifle.holster is None else rifle.holster)


def put_away_after_fire_seconds(row: str, rifle: Gun) -> float:
    """Seconds to put the launcher of table `row` away after it fired: the row's ``switch_out_time_after_fire`` (plus
    the rifle's draw for a holster-only row, as `put_away_seconds`). A row without that value takes its plain put-away
    time."""
    values = launcher_values(row)
    draw = DEFAULT_DRAW if rifle.draw is None else rifle.draw
    return values.get("switch_out_time_after_fire", values["switch_out_time"]) + values["adds_draw"] * draw


def put_away_seconds(row: str, rifle: Gun) -> float:
    """Seconds to put the launcher of table `row` away while the episode plays `rifle`: the row's switch-out time,
    and for a holster-only row (the AT4, RPG-7, M79) also the rifle's own draw time, the m4a1's when its theater
    has none."""
    values = launcher_values(row)
    draw = DEFAULT_DRAW if rifle.draw is None else rifle.draw
    return values["switch_out_time"] + values["adds_draw"] * draw


def launcher_gun(row: str) -> Gun:
    """The launcher of table row `row` as a one-round gun: a shot is followed by the launcher's reload, and the
    rounds it carries are its clips (the first one in the gun)."""
    values = launcher_values(row)
    reload = values["reload_time"]
    return Gun(
        # A single-use launcher has no reload (0 s); a zero cycle would make the shot count divide by zero.
        cycle=max(reload, SINGLE_USE_CYCLE),
        magazine=1,
        spares=int(values["rounds"]) - 1,
        chamber=False,
        tactical=reload,
        empty=reload,
        spread=math.radians(values["spread_angle"]),
        # The reload time, not a fire cycle of the theater: it plays as it is.
        cycle_measured=True,
    )


def launcher_recoil(table: Any, row: str) -> Any:
    """`table` (a weapon's recoil table) for a launcher: no kick and no aim punch, and the launcher's own spread
    cone (the table's ``spread_angle``, degrees) in place of the weapon's."""
    zero = jnp.zeros_like(table.vertical)
    weapon, *upgrades = row.split("+")
    return table._replace(
        aim=None if table.aim is None else gunaim.table_of(weapon, upgrades),
        vertical=zero,
        lateral=jnp.zeros_like(table.lateral),
        aim_punch=jnp.zeros_like(table.aim_punch),
        spread=jnp.float32(launcher_values(row)["spread_angle"]),
    )


def melee_gun(weapon: str) -> Gun | None:
    """The row of the melee weapon `weapon` of the stat table; None for any other weapon."""
    try:
        gun = stat_row(weapon)
    except KeyError:
        return None
    return None if gun.melee_range is None else gun


def learner_gun(weapon: str, override: Gun | None, launcher: str | None = None) -> Gun:
    """The learner's gun: the launcher of table row `launcher`, else `override`, else the weapon's row of `GUNS`.
    Raises ValueError for an unknown weapon or launcher or a gun with a value not measured yet."""
    if launcher is not None:
        return launcher_gun(launcher)
    gun = override if override is not None else GUNS.get(weapon) or melee_gun(weapon)
    if gun is None:
        raise ValueError(f"unknown weapon {weapon!r}")
    missing = gun.missing()
    if missing:
        raise ValueError(f"the gun of {weapon!r} has no value for {', '.join(missing)}")
    return gun


# The most rounds a gun fires in one 0.1 s step. The shortest fire cycle of the theater is 4 server ticks, and 3 when a
# weapon draw shortens it.
ROUNDS_PER_STEP: Final = 3


def _checked(gun: Gun) -> Gun:
    cycle = gun.played_cycle
    if cycle is not None and cycle * ROUNDS_PER_STEP < TICK - 1e-6:
        raise ValueError(f"a gun with a fire cycle of {cycle} s fires more than {ROUNDS_PER_STEP} rounds in a step")
    return gun


def _ready_state(guns: Sequence[Gun], tables: GunTables, batch: int) -> dict[str, Any]:
    """`gun_state` with every gun racked: an episode with a set gun starts after the rack. A drawn gun starts unracked
    (`mapgen.sim.level0weapons.gun_start`)."""
    state = {name: jnp.asarray(value) for name, value in gun_state(guns, tables, batch).items()}
    return {**state, "wait": jnp.zeros_like(state["wait"]), "racked": jnp.ones_like(state["racked"])}


def initial(gun: Gun, batch: int) -> tuple[GunTables, dict[str, Any]]:
    """The catalogue (one row) and every episode's gun state (a leading batch axis, then one agent)."""
    # Evaluated at once even inside a jitted reset: the catalogue is built from constants on the host.
    with jax.ensure_compile_time_eval():
        tables = gun_tables([_checked(gun)])
        return tables, _ready_state([gun], tables, batch)


def with_launcher(g: dict[str, Any], row: str, rifle: Gun) -> dict[str, Any]:
    """`g` with a launcher in hand: the bot takes the launcher out at the start, so it waits `take_out_seconds` before
    the first shot. The state holds that time, so `tick` charges it for each later switch too. Putting the launcher
    away costs `put_away_seconds` with the `rifle` the episode plays."""
    switch = take_out_seconds(row, rifle)
    batch = g["wait"].shape[0]
    return {
        **g,
        "wait": jnp.full_like(g["wait"], switch),
        "out": jnp.ones((batch, 1), jnp.bool_),
        "switch_seconds": jnp.full((batch, 1), switch, jnp.float32),
        "switch_out_seconds": jnp.full((batch, 1), put_away_seconds(row, rifle), jnp.float32),
        "switch_out_fired_seconds": jnp.full((batch, 1), put_away_after_fire_seconds(row, rifle), jnp.float32),
        "fired": jnp.zeros((batch, 1), jnp.bool_),
        # Seconds of the switch still to run: the bot sees that a switch is under way, as it sees its own gun.
        "switch_left": jnp.full((batch, 1), switch, jnp.float32),
    }


def mixed(
    rifle: Gun, rows: tuple[str, ...], share: float, key: Any, batch: int
) -> tuple[GunTables, dict[str, Any], Any, Any]:
    """The guns of a batch in which a `share` of the episodes play a launcher (one of table `rows`, drawn evenly) and
    the rest play `rifle`: each episode's own one-row gun table, its gun state (a rifle episode has the launcher keys
    too, with `armed` unset, so every state has one layout), the episode's catalogue index (0: the rifle, k: row k - 1)
    and the table rows' arming distances (index 0: the rifle's, 0)."""
    guns = [rifle, *(launcher_gun(row) for row in rows)]
    with jax.ensure_compile_time_eval():
        # Nobody takes magazines off the floor in level 0, so an episode's table has no `fits`: one entry for each
        # gun of a catalogue, and this catalogue is not the drawn guns' one.
        catalogue = gun_tables(guns)._replace(fits=None)
        start = _ready_state(guns, catalogue, 1)
        switch = jnp.asarray([0.0, *(take_out_seconds(row, rifle) for row in rows)], jnp.float32)
        switch_out = jnp.asarray([0.0, *(put_away_seconds(row, rifle) for row in rows)], jnp.float32)
        switch_out_fired = jnp.asarray([0.0, *(put_away_after_fire_seconds(row, rifle) for row in rows)], jnp.float32)
    k_use, k_row = jax.random.split(key)
    use = jax.random.uniform(k_use, (batch,)) < share
    pick = jnp.where(use, 1 + jax.random.randint(k_row, (batch,), 0, len(rows)), 0)
    tables = jax.tree.map(lambda a: jnp.asarray(a)[pick][:, None], catalogue)
    gun = {k: v[0][pick][:, None] for k, v in start.items()}
    armed = (pick > 0)[:, None]
    seconds = switch[pick][:, None]
    gun = {
        **gun,
        "kit": jnp.zeros_like(gun["kit"]),
        "wait": jnp.where(armed, seconds, gun["wait"]),
        "out": jnp.ones((batch, 1), jnp.bool_),
        "armed": armed,
        "switch_seconds": seconds,
        "switch_out_seconds": switch_out[pick][:, None],
        "switch_out_fired_seconds": switch_out_fired[pick][:, None],
        "fired": jnp.zeros((batch, 1), jnp.bool_),
        "switch_left": seconds,
    }
    arming = jnp.asarray([0.0, *(launcher_values(row)["arming_distance"] for row in rows)], jnp.float32)
    return tables, gun, pick, arming


def partial_start(tables: GunTables, g: dict[str, Any], share: float, key: Any, full: Any = None) -> dict[str, Any]:
    """`g` with the clip of a `share` of the episodes drawn uniformly from 1 to the magazine size (`full`, one per
    episode and agent, when each episode has its own table); the bot's estimate starts at the true count."""
    k_pick, k_clip = jax.random.split(key)
    batch = g["clip"].shape[0]
    full = tables.magazine[g["kit"]] if full is None else full
    picked = jax.random.uniform(k_pick, (batch,)) < share
    drawn = jax.random.randint(k_clip, g["clip"].shape, 1, full + 1)
    clip = jnp.where(picked[:, None], drawn, g["clip"])
    return {**g, "clip": clip.astype(g["clip"].dtype), "estimate": clip.astype(jnp.float32)}


def run_dry_seconds(gun: Gun) -> float:
    """Seconds a gun held on the trigger takes to empty its magazine and reload it empty (on the order to reload),
    plus a second to fire again: the shortest episode in which running dry is part of the play."""
    cycle = gun.played_cycle
    assert cycle is not None
    assert gun.magazine is not None
    empty = gun.empty if gun.empty is not None else 0.0
    return float(cycle * gun.start_rounds + empty + 1.0)


def tick(
    tables: GunTables,
    g: dict[str, Any],
    *,
    unlimited: Any,
    firing: Any,
    reload: Any,
    key: Any,
    switch: Any = None,
    burst: Any = False,
    semi: Any = False,
    next_gun: Any = None,
    count_error: Any = 1.0,
    on_ladder: Any = None,
    bipod_down: Any = None,
    bipod_changed: Any = False,
    aim_held: Any = False,
    bipod_left: Any = 0.0,
) -> tuple[dict[str, Any], Any]:
    """One step of an episode's gun (an agent axis of 1). `firing`: the trigger is held; `reload`: the bot asks for
    a reload. `unlimited` (the ``aim`` mode) keeps the gun full and unreloading.
    Otherwise (the ``full`` mode) nothing reloads by itself: a dry gun stays dry until `reload`.
    `burst`: the bot asks for burst mode (a weapon with no burst mode ignores it, a burst-only weapon needs no ask; see
    `mapgen.sim.jaxguns`). `semi`: the bot asks for one round per press (a semi-only weapon needs no ask).
    `switch` (a gun with a launcher, `with_launcher`) is a level: whether the bot wants the launcher out (None: it
    stays as it is). A change of level makes the gun wait the switch time (at least what it already waited). While
    the launcher is away nothing fires, no reload starts and a reload under way does not advance; the step that
    puts it away fires nothing either.
    `next_gun` (a bot with a list of guns, `mapgen.sim.jaxguns.gun_list`): whether the order asks for the other gun now.
    As in the engagement of levels 1 and 2, the switch comes before the rest of the step: the gun put away keeps its
    rounds, its reload stops, and the new one waits the holster and draw times.
    `on_ladder` (a scalar; None: no ladders): the bot's move type is the ladder's (`mapgen.sim.jaxguns.gun_tick`).
    `bipod_down`, `bipod_changed` (scalars; None: no bipod): the bot's bipod is down, and it changes in this step.
    `aim_held` (a scalar): the order holds the aim button (`mapgen.sim.jaxguns.gun_tick`).
    `bipod_left` (a scalar): the seconds from the end of this step until the bipod is at rest.
    `count_error` is a factor on the error of the bot's own count of its rounds (the habit `ammo_error`).
    Returns the new state and the rounds fired (a scalar)."""
    if next_gun is not None:
        to = jnp.where(jnp.asarray(next_gun), jaxguns.next_gun(g), -1)
        g = jaxguns.switch_guns(tables, g, to)
    if tables.melee is not None:
        # A knife has no ammunition: it swings once each cycle and never runs dry.
        unlimited = jnp.bool_(True)
    launcher = "out" in g
    in_hand: Any = True
    if launcher:
        # The gun the state of `gun_tick` knows; the launcher keys ride along unchanged.
        extra = {
            "out": g["out"],
            "switch_seconds": g["switch_seconds"],
            "switch_out_seconds": g["switch_out_seconds"],
            "switch_out_fired_seconds": g["switch_out_fired_seconds"],
            "fired": g["fired"],
            "switch_left": g["switch_left"],
        }
        if "armed" in g:
            extra["armed"] = g["armed"]
        g = {k: v for k, v in g.items() if k not in extra}
        was_out = extra["out"][0]
        wanted = was_out if switch is None else jnp.asarray(switch)
        # Nothing is put away while rounds of a burst are still to fire.
        wanted = jnp.where(g["queue"][0] > 0, was_out, wanted)
        if "armed" in extra:
            # In a mix of rifle and launcher episodes, only a launcher episode can put its weapon away.
            wanted = jnp.where(extra["armed"][0], wanted, was_out)
        in_hand = was_out & wanted
        firing = firing & was_out & wanted
        reload = reload & was_out & wanted
    one = jnp.ones(1, jnp.bool_)
    new = gun_tick(
        tables,
        g,
        alive=one,
        aiming=firing[None],
        live=one,
        tick=jnp.int32(1),
        target=jnp.zeros(1, jnp.int32),
        key=key,
        noise=_NOISE,
        noise_scale=count_error,
        reload_request=reload[None],
        burst=jnp.asarray(burst)[None],
        semi=jnp.asarray(semi)[None],
        mode_button=in_hand,
        on_ladder=None if on_ladder is None else jnp.asarray(on_ladder)[None],
        bipod_down=None if bipod_down is None else jnp.asarray(bipod_down)[None],
        bipod_changed=jnp.asarray(bipod_changed)[None],
        aim_held=jnp.asarray(aim_held)[None],
        bipod_left=jnp.asarray(bipod_left)[None],
    )
    full = tables.start_rounds[g["kit"]]
    kept = {
        **new,
        "clip": jnp.where(unlimited, full, new["clip"]),
        "estimate": jnp.where(unlimited, full.astype(jnp.float32), new["estimate"]),
        "kind": jnp.where(unlimited, 0, new["kind"]),
        "reload": jnp.where(unlimited, 0.0, new["reload"]),
    }
    shots = new["shots"][0]
    if launcher:
        # Away: the gun stands still, and only a switch's wait runs down.
        frozen = {k: jnp.where(was_out, kept[k], g.get(k, kept[k])) for k in kept}
        frozen["wait"] = jnp.where(was_out, kept["wait"], jnp.maximum(g["wait"] - TICK, 0.0))
        changed = wanted != was_out
        # Putting it away (it was out) takes the holster time, a longer one after a shot; bringing it out takes the
        # draw time and clears the shot.
        holster = jnp.where(extra["fired"][0], extra["switch_out_fired_seconds"][0], extra["switch_out_seconds"][0])
        switch_seconds = jnp.where(was_out, holster, extra["switch_seconds"][0])
        fired = jnp.where(changed, False, extra["fired"][0] | (shots > 0))
        kept = {
            **frozen,
            "wait": jnp.where(changed, jnp.maximum(frozen["wait"], switch_seconds), frozen["wait"]),
            "out": jnp.where(changed, ~extra["out"], extra["out"]),
            "switch_seconds": extra["switch_seconds"],
            "switch_out_seconds": extra["switch_out_seconds"],
            "switch_out_fired_seconds": extra["switch_out_fired_seconds"],
            "fired": fired[None],
            "switch_left": jnp.where(changed, switch_seconds, jnp.maximum(extra["switch_left"][0] - TICK, 0.0))[None],
            **({"armed": extra["armed"]} if "armed" in extra else {}),
        }
        shots = jnp.where(was_out, shots, 0)
    return kept, shots


def observe(tables: GunTables, g: dict[str, Any]) -> tuple[Any, Any, Any]:
    """What the bot knows of its gun: its estimate of the rounds in it, whether a reload is under way and the
    magazines it carries. Never the true count."""
    return g["estimate"][0], g["kind"][0] != 0, magazines_carried(tables, g)[0]


def racks(g: dict[str, Any]) -> Any:
    """Whether the bot still racks a gun that it has just drawn."""
    return racking_now(g)[0]


def observe_burst(tables: GunTables, g: dict[str, Any]) -> Any:
    """The share of its burst the bot has left to fire (the rounds queued over the rounds of a burst; 0 when no
    burst is under way or the weapon has none). It sees its own trigger finger go on."""
    rounds = jnp.maximum(tables.burst_rounds[g["kit"][0]], 1)
    return g["queue"][0] / rounds


def observe_mode(g: dict[str, Any]) -> Any:
    """What the bot knows of its gun's fire mode (`mapgen.sim.jaxguns.mode_seen`)."""
    return mode_seen(g["fire_mode"][0], g["changing"][0])


def observe_launcher(g: dict[str, Any]) -> tuple[Any, Any]:
    """What the bot knows of its launcher: whether it is out, and whether a switch is still under way."""
    if "armed" in g:
        # A rifle episode of a mix shows zeros, so the bot can tell which weapon it plays.
        return g["out"][0] & g["armed"][0], (g["switch_left"][0] > 0.0) & g["armed"][0]
    return g["out"][0], g["switch_left"][0] > 0.0


def shot_wait(g: dict[str, Any]) -> Any:
    """Seconds until the gun can fire its next round: the fire cycle's wait, or the rest of a reload when that is
    longer. 0 when it is ready. A player sees both on the weapon."""
    reloading = g["kind"][0] != 0
    return jnp.maximum(g["wait"][0], jnp.where(reloading, g["reload"][0], 0.0))


__all__ = [
    "DEFAULT_WEAPON",
    "GUN_MODES",
    "ROUNDS_PER_STEP",
    "initial",
    "launcher_gun",
    "launcher_recoil",
    "launcher_values",
    "learner_gun",
    "mixed",
    "observe",
    "observe_burst",
    "observe_launcher",
    "partial_start",
    "racks",
    "run_dry_seconds",
    "shot_wait",
    "tick",
    "with_launcher",
]
