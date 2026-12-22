"""Recoil and weapon spread of the learner's gun in the level-0 environment.

The rules are the ones the design reads from the game libraries (`docs/design/game-mechanics.md`: "Recoil in the game
libraries" and "Spread in the game libraries"), with the weapon's values from `mapgen.sim.kit_values`. Angles are
degrees, and pitch is positive up, as everywhere in the simulator (the game's pitch is positive down, so the signs of
the game's pitch rules are flipped here).

Each round fired draws a kick from the weapon's vertical, lateral and aim-punch ranges. The aim punch fraction `a`
of the vertical kick becomes an aim punch (`RecoilState.pitch`, carried over by the additive factor and decaying after
the delay). The rest, `1 - a`, turns the view (`kick`). Every round also adds one to the shot count `n`, which sets how
fast the aim punch decays and resets after the shot reset time.

Whose bullets follow the aim punch: only those of a shooter that the engine counts as a bot (`CBasePlayer::IsBot`).
`CINSWeapon::FindMuzzle` takes the eye angles plus the punch for a bot, and the muzzle angles of the user command, with
nothing added, for everyone else. A learner stands for a puppet, which is not a bot to the engine: its bullets leave
along its view, and only the view kick moves its next round. In the engine, the rounds of a burst that a puppet holds
are no wider than its single shots. A stock bot's bullets do follow the punch (`follows_punch`), and the pitch of its
view kick is also multiplied by the cvar `bot_recoil_multiplier`. No simulated stock bot has recoil yet, so nothing
sets `follows_punch` and the multiplier is not modelled.

Each bullet leaves in a cone around its line: a draw of `spread_offset`, as the game draws a pellet, scaled by
`spread_factor`.

What this model does not settle, with the value used (the design lists them as not known for the theaters in use):

* The `Recoil*FracByWeight` curves scale each round's kick only with `table_of(weight=...)` (the level-0 switch
  `recoil_by_weight`); without it every recoil factor is 1. With it, the factor is the base curve times the movement
  part (by speed) times the stance curve times the lean part, capped by the max curve, all at the carried weight
  (`recoil_scale`). The engine reads the lean part from the base curve, not from the lean curve. The learner has no
  iron sights, stance change or stamina, so those parts are 1; the prone curve is not read.
* A deployed bipod (`mapgen.sim.bipod`) multiplies the kick by `RecoilBipodFracByWeight` at the carried weight, with
  or without `recoil_by_weight`. Only a weapon with a built-in bipod has one: the learner buys no upgrades. The
  0.25 s at most that the bipod takes to go down is not modelled.
* The stock and TUG theaters set none of the speed, stance or spray curves or the `spray_frac_*` keys of the spread
  factor, so the engine's factor is 1 for them and `spread_factor` returns 1 (a static read of the game libraries;
  see the spread section of the mechanics design page). A theater that sets them needs the curves here.
* A lean does not turn the kick. The engine turns a leaning player's kick in the plane of the screen by the lean
  amount times the maximum lean roll (`CINSPlayer::GetMaxLeanRollOffset`), but the theater report does not read the
  player's lean keys, so the angle has no value here.
* The learner turns like a player with a mouse: the view kick has no bot factor and the view does not return.
* A step is one tick of 0.1 s. A kick lasts 0.1 s, so the whole turn of a round (1.8496 times its view kick, or
  `replaced_turn` of the weapon's fire cycle, 1.7285 for 6 ticks, when another round of the same step replaces it)
  lands in the step of the round, and the shot time inside a step is not tracked: the time since the last round is 0
  at the end of a step that fired.
"""

from __future__ import annotations

from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import kit_values, theater_reads
from mapgen.sim.guns import GUNS, TICK_RATE, tick_count

# The turn that a kick gives the view over the 0.1 s it lasts at 64 ticks a second: a full kick, and a kick that the
# next round (6 ticks later) replaces.
KICK_FULL: Final = 1.8496
KICK_TIME: Final = 0.1


def replaced_turn(cycle: float) -> float:
    """The turn, as a multiple of the view kick, of a round that the next round replaces after a fire cycle of
    `cycle` seconds. The next round comes on the first tick at or after the cycle, so the kick runs for n ticks, and
    each tick turns the view by w = s * (2 - s) with s = 10 * min(tick time, time left). From 7 ticks on the kick is
    over and the turn is `KICK_FULL`."""
    ticks = max(1, int(tick_count(cycle)))
    frame = 1.0 / TICK_RATE
    left, total = KICK_TIME, 0.0
    for _ in range(ticks):
        if left <= 0.0:
            break
        s = 10.0 * min(frame, left)
        total += s * (2.0 - s)
        left -= frame
    return total


# The turn of a replaced kick for the 6-tick cycle of `weapon_m4a1`.
KICK_REPLACED: Final = replaced_turn(6 / TICK_RATE)
# The aim punch pitch is limited to this many degrees either way.
PUNCH_LIMIT: Final = 89.0
# The most rounds one 0.1 s step applies; a gun cannot fire more in a step.
MAX_SHOTS: Final = 4
# The speed, in units a second, at and above which the movement curve applies in full.
MOVE_FULL_SPEED: Final = 180.0
# The engine's lean amount: clamp01((|lean| - LEAN_DEAD) * LEAN_GAIN), so a lean below 1% counts as upright.
LEAN_DEAD: Final = 0.01
LEAN_GAIN: Final = 1.0101


# The recoil number keys of a weapon and the engine's default for a key the theater leaves unset
# (`weaponDefinition_t::Clear`).
NUMBER_DEFAULTS: Final[dict[str, float]] = {
    "recoil/recoil_punch_additive_factor": 1.0,
    "recoil/recoil_punch_additive_max": 0.0,
    "recoil/recoil_rest_rate": 3.0,
    "recoil/recoil_additional_rest_per_shot": 0.0,
    "recoil/recoil_rest_max_shots": -1.0,
    "recoil/recoil_rest_delay": 0.0,
    "recoil/recoil_shot_reset_time": 0.2,
}


class WeightFactors(NamedTuple):
    """The `Recoil*FracByWeight` curves of a weapon, each read at the weight the player carries."""

    base: Any
    move: Any
    stand: Any
    crouch: Any
    cap: Any  # `RecoilMaxFracByWeight`: the most the scale may reach


class RecoilTable(NamedTuple):
    """One weapon's recoil and spread keys; a key the theater leaves unset has the engine's default."""

    vertical: Any  # 2: range of the vertical kick
    lateral: Any  # 2
    aim_punch: Any  # 2: range of the share of the vertical kick that becomes the aim punch
    additive_factor: Any
    additive_max: Any  # 0 for no limit
    rest_rate: Any
    rest_add: Any  # more rest rate for each shot in the count
    rest_max_shots: Any  # 0 or less for no limit
    rest_delay: Any
    reset_time: Any
    spread: Any  # half-angle of the cone, degrees (`ballistics/spread`)
    replaced: Any = KICK_REPLACED  # turn of a kick that the next round replaces, from the fire cycle
    by_weight: WeightFactors | None = None  # the recoil curves at the carried weight; None: every factor is 1
    bipod: Any = 1.0  # what a deployed bipod multiplies the kick by
    has_bipod: Any = False  # the weapon has a built-in bipod


class RecoilState(NamedTuple):
    """An episode's recoil: the aim punch pitch, the shot count and the seconds since the last round."""

    pitch: Any
    shots: Any
    since: Any


def _range(values: dict[str, Any], key: str) -> list[float]:
    entry = values.get(key)
    got = entry["value"] if entry is not None else [0.0, 0.0]
    return [float(got[0]), float(got[-1])]


def _number(values: dict[str, Any], key: str) -> float:
    entry = values.get(key)
    return float(entry["value"]) if entry is not None else NUMBER_DEFAULTS[key]


def _gun_replaced(weapon: str) -> float:
    gun = GUNS.get(weapon)
    return replaced_turn(gun.cycle) if gun is not None and gun.cycle is not None else KICK_REPLACED


def curve_at(values: dict[str, Any], curve: str, x: float) -> float:
    """A theater curve of a weapon's kit values (keys `<curve>/<x>`) at `x`: linear between two points, the end
    value past either end, and 1 when the theater sets no point."""
    prefix = f"{curve}/"
    points = sorted((float(k[len(prefix) :]), float(v["value"])) for k, v in values.items() if k.startswith(prefix))
    if not points:
        return 1.0
    return float(np.interp(x, [p[0] for p in points], [p[1] for p in points]))


def weight_factors(values: dict[str, Any], weight: float) -> WeightFactors:
    """The recoil curves of a weapon's kit values at the carried `weight`."""
    f = jnp.float32

    def at(name: str) -> Any:
        return f(curve_at(values, f"recoil/recoil{name}fracbyweight", weight))

    return WeightFactors(base=at("base"), move=at("move"), stand=at("stand"), crouch=at("crouch"), cap=at("max"))


def has_bipod(weapon: str) -> bool:
    """Whether the theater gives the weapon a built-in bipod."""
    return bool(theater_reads.load()["weapons"].get(weapon, {}).get("built_in_bipod"))


def table_of(
    weapon: str, doc: dict[str, Any] | None = None, cycle: float | None = None, weight: float | None = None
) -> RecoilTable:
    """The recoil table of a weapon of the kit values; `cycle` is its fire cycle in seconds (default: the gun
    model's, else the 6-tick cycle). With `weight`, the kick scales by the weapon's recoil curves at that carried
    weight; without it, every recoil factor is 1. Raises ValueError for a weapon it does not hold."""
    doc = dict(kit_values.load()) if doc is None else doc
    weapons: dict[str, Any] = doc["weapons"]
    if weapon not in weapons:
        raise ValueError(f"no recoil values for {weapon!r}")
    values = weapons[weapon]
    spread = values.get("ballistics/spread")
    cone = float(spread["value"][0]) if spread is not None else 0.0
    f = jnp.float32
    return RecoilTable(
        vertical=jnp.asarray(_range(values, "recoil/recoil_vertical_range"), f),
        lateral=jnp.asarray(_range(values, "recoil/recoil_lateral_range"), f),
        aim_punch=jnp.asarray(_range(values, "recoil/recoil_aim_punch"), f),
        additive_factor=f(_number(values, "recoil/recoil_punch_additive_factor")),
        additive_max=f(_number(values, "recoil/recoil_punch_additive_max")),
        rest_rate=f(_number(values, "recoil/recoil_rest_rate")),
        rest_add=f(_number(values, "recoil/recoil_additional_rest_per_shot")),
        rest_max_shots=f(_number(values, "recoil/recoil_rest_max_shots")),
        rest_delay=f(_number(values, "recoil/recoil_rest_delay")),
        reset_time=f(_number(values, "recoil/recoil_shot_reset_time")),
        spread=f(cone),
        replaced=f(replaced_turn(cycle) if cycle is not None else _gun_replaced(weapon)),
        by_weight=None if weight is None else weight_factors(values, weight),
        bipod=f(curve_at(values, "recoil/recoilbipodfracbyweight", weight or 0.0) if has_bipod(weapon) else 1.0),
        has_bipod=jnp.asarray(has_bipod(weapon)),
    )


def recoil_scale(factors: WeightFactors, crouched: Any, speed: Any, lean: Any = 0.0, bipod: Any = 1.0) -> Any:
    """What a round's vertical and lateral kick are multiplied by: the base curve, times 1 + (move - 1) times the
    speed share of `MOVE_FULL_SPEED` (at most 1), times the stance curve, times the lean part 1 + (base - 1) times
    the lean amount, times `bipod` (the deployed bipod's factor), kept between
    0 and the max curve. `speed` is the length of the 3D velocity, as the engine reads
    it; `lean` runs from -1 (full left) to 1 (full right). The engine takes the lean part's curve value from the base
    curve, not from `RecoilLeanFracByWeight`."""
    moving = jnp.clip(jnp.asarray(speed, jnp.float32) / MOVE_FULL_SPEED, 0.0, 1.0)
    leaning = jnp.clip((jnp.abs(jnp.asarray(lean, jnp.float32)) - LEAN_DEAD) * LEAN_GAIN, 0.0, 1.0)
    scale = factors.base * (1.0 + (factors.move - 1.0) * moving) * jnp.where(crouched, factors.crouch, factors.stand)
    scale = scale * (1.0 + (factors.base - 1.0) * leaning) * bipod
    return jnp.clip(scale, 0.0, factors.cap)


def initial(batch: int) -> RecoilState:
    return RecoilState(jnp.zeros(batch, jnp.float32), jnp.zeros(batch, jnp.int32), jnp.full(batch, 1e6, jnp.float32))


def spread_factor(crouched: Any, speed: Any, shots: Any) -> Any:
    """What the weapon's `ballistics/spread` is multiplied by: max(speed part, spray part). Both parts come from
    keys and curves that the theater values do not hold, and the engine's default of each is 1."""
    return jnp.ones_like(jnp.asarray(speed, jnp.float32))


def spread_disc(key: Any, size: Any) -> Any:
    """The yaw and pitch, in the unit of `size`, that bullets leave off the line they were aimed along (`size`'s shape
    plus a last axis of 2): r uniform in [-s, s] and a uniform in [0, 360), yaw r cos a and pitch r sin a. Every shooter
    that spreads its bullets, a level 0 learner or a scripted bot, draws through this one function."""
    size = jnp.asarray(size, jnp.float32)
    k_r, k_a = jax.random.split(key)
    r = jax.random.uniform(k_r, size.shape, minval=-1.0, maxval=1.0) * size
    angle = jax.random.uniform(k_a, size.shape, minval=0.0, maxval=2.0 * jnp.pi)
    return jnp.stack([r * jnp.cos(angle), r * jnp.sin(angle)], axis=-1).astype(jnp.float32)


def spread_offset(table: RecoilTable, key: Any, factor: Any) -> Any:
    """The yaw and pitch, in degrees, that a bullet leaves off the line it was aimed along (`spread_disc` of the
    weapon's spread times `factor`)."""
    return spread_disc(key, table.spread * factor)


def settled(table: RecoilTable, st: RecoilState) -> Any:
    """The aim punch has recovered to at most the weapon's base spread (`RecoilTable.spread`)."""
    return jnp.abs(st.pitch) <= table.spread


def _punched(offsets: Any, st: RecoilState, follows_punch: bool) -> Any:
    """`offsets` (yaw and pitch on the last axis), turned up by the aim punch for a shooter whose bullets follow it."""
    return offsets + jnp.stack([jnp.float32(0.0), st.pitch]) if follows_punch else offsets


def bullets_off(
    table: RecoilTable, st: RecoilState, key: Any, crouched: Any, speed: Any, *, follows_punch: bool = False
) -> Any:
    """The yaw and pitch that this step's bullets leave off the view: the spread, and the aim punch with
    `follows_punch` (a stock bot; never a learner or another bot that stands for a puppet)."""
    offset = spread_offset(table, key, spread_factor(crouched, speed, st.shots))
    return _punched(offset, st, follows_punch)


def pellets_off(  # noqa: PLR0917
    table: RecoilTable,
    st: RecoilState,
    key: Any,
    crouched: Any,
    speed: Any,
    count: int,
    *,
    follows_punch: bool = False,
) -> Any:
    """`count` x 2: the yaw and pitch that each pellet of a round leaves off the view. Each pellet has its own spread
    draw (`spread_offset` on its own key, as the game draws one per pellet); with `follows_punch` (see `bullets_off`)
    the aim punch is the same for all. The first row is `bullets_off` of `key`."""
    factor = spread_factor(crouched, speed, st.shots)
    keys = jnp.concatenate([key[None], jax.vmap(lambda k: jax.random.fold_in(key, k))(jnp.arange(1, count))])
    offsets = jax.vmap(lambda k: spread_offset(table, k, factor))(keys)
    return _punched(offsets, st, follows_punch)


def after_shots(
    table: RecoilTable,
    st: RecoilState,
    shots: Any,
    key: Any,
    dt: Any,
    *,
    crouched: Any = False,
    speed: Any = 0.0,
    lean: Any = 0.0,
    deployed: Any = None,
) -> tuple[RecoilState, Any]:
    """The recoil after a step in which the gun fired `shots` rounds, and the yaw and pitch change of the view.
    `crouched`, `speed` (units a second) and `lean` are the shooter's in that step; they count only with
    `table.by_weight`. `deployed` is whether the shooter's bipod is down (None: it has none)."""
    pitch, count = st.pitch, st.shots
    factor = None if deployed is None else jnp.where(deployed, table.bipod, 1.0)
    scale = factor
    if table.by_weight is not None:
        scale = recoil_scale(table.by_weight, crouched, speed, lean, 1.0 if factor is None else factor)
    kick = jnp.zeros(2, jnp.float32)
    shots = jnp.minimum(shots, MAX_SHOTS)
    for j in range(MAX_SHOTS):
        k_v, k_l, k_a = jax.random.split(jax.random.fold_in(key, j), 3)
        vertical = jax.random.uniform(k_v, (), minval=table.vertical[0], maxval=table.vertical[1])
        lateral = jax.random.uniform(k_l, (), minval=table.lateral[0], maxval=table.lateral[1])
        if scale is not None:
            vertical, lateral = vertical * scale, lateral * scale
        punch = jnp.clip(jax.random.uniform(k_a, (), minval=table.aim_punch[0], maxval=table.aim_punch[1]), 0.0, 1.0)
        carried = table.additive_factor * pitch
        carried = jnp.where(table.additive_max > 0.0, jnp.minimum(carried, table.additive_max), carried)
        fired = j < shots
        pitch = jnp.where(fired, jnp.clip(carried + vertical * punch, -PUNCH_LIMIT, PUNCH_LIMIT), pitch)
        turn = jnp.where(j < shots - 1, table.replaced, KICK_FULL)
        kick = kick + jnp.where(fired, turn, 0.0) * jnp.stack([-(1.0 - punch) * lateral, (1.0 - punch) * vertical])
        count = count + fired.astype(jnp.int32)
    since = jnp.where(shots > 0, 0.0, st.since + dt)
    over = jnp.where(table.rest_max_shots > 0, jnp.minimum(count, table.rest_max_shots), count)
    rate = jnp.where(count <= 1, table.rest_rate, table.rest_rate + table.rest_add * over)
    decaying = (shots == 0) & (since >= table.rest_delay)
    step = rate * dt * jnp.maximum(1.0, (since - table.rest_delay) * count)
    pitch = jnp.where(decaying, jnp.sign(pitch) * jnp.maximum(jnp.abs(pitch) - step, 0.0), pitch)
    count = jnp.where(decaying & (count > 0) & (since >= table.rest_delay + table.reset_time), 0, count)
    return RecoilState(pitch.astype(jnp.float32), count, since.astype(jnp.float32)), kick


__all__ = [
    "KICK_FULL",
    "KICK_REPLACED",
    "MAX_SHOTS",
    "MOVE_FULL_SPEED",
    "NUMBER_DEFAULTS",
    "RecoilState",
    "RecoilTable",
    "WeightFactors",
    "after_shots",
    "bullets_off",
    "curve_at",
    "has_bipod",
    "initial",
    "pellets_off",
    "recoil_scale",
    "replaced_turn",
    "settled",
    "spread_factor",
    "spread_offset",
    "table_of",
    "weight_factors",
]
