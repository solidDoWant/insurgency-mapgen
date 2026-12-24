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
are no wider than its single shots. With `RecoilTable.aim` the gun of a learner also points beside its view
(`mapgen.sim.gunaim`). A stock bot's bullets do follow the punch (`follows_punch`), and the pitch of its
view kick is also multiplied by the cvar `bot_recoil_multiplier` (`BOT_VIEW_KICK`).

Each bullet leaves in a cone around its line: a draw of `spread_offset`, as the game draws a pellet, scaled by
`spread_factor`.

What this model does not settle, with the value used (the design lists them as not known for the theaters in use):

* The `Recoil*FracByWeight` curves scale each round's kick: the base curve times the movement part (by speed) times
  the curve of the stance (standing, crouched or prone) times the lean part, capped by the max curve, all at the
  carried weight (`recoil_scale`). The engine reads the lean part from the base curve, not from the lean curve. The
  engine blends the curves of two stances during the change between them; here the new stance counts at once.
* The raised sights (`mapgen.sim.sights`) multiply the kick by the weapon's own factor, in step with how far they are
  up. They multiply with a deployed bipod.
* A deployed bipod (`mapgen.sim.bipod`) multiplies the kick by `RecoilBipodFracByWeight` at the carried weight. Only
  a weapon with a built-in bipod has one: the learner buys no upgrades. The 0.25 s at most that the bipod takes to go
  down is not modelled.
* The stock and TUG theaters set none of the speed, stance or spray curves or the `spray_frac_*` keys of the spread
  factor, so the engine's factor is 1 for them and `spread_factor` returns 1 (a static read of the game libraries;
  see the spread section of the mechanics design page). A theater that sets them needs the curves here.
* A lean does not turn the kick. The engine turns a leaning player's kick in the plane of the screen by the lean
  amount times the maximum lean roll (`CINSPlayer::GetMaxLeanRollOffset`), but the theater report does not read the
  player's lean keys, so the angle has no value here.
* The learner turns like a player with a mouse: the view kick has no bot factor and the view does not return.
* A step is 0.1 s and a kick lasts 0.1 s from its round, so a kick can run into the next step. The step of a round
  turns the view by the part of the kick that fell in it (`turn_after`), and the state keeps the rest for the next
  step, where the next round replaces what is left at that moment. In full a round turns the view by 1.8496 times its
  view kick, and by 1.7285 times when the next one leaves 6 ticks later. The bot sees the part that has played and
  corrects it; the part that plays before its next round leaves turns that round (`kick_before_shot`).
* The aim punch does not track the shot time inside a step: the time since the last round is 0 at the end of a step
  that fired.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import cache
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import gunaim, kit_values, server_settings, sights, theater_reads, weapon_timings
from mapgen.sim.guns import GUNS, TICK_RATE, spread_angles, whole_ticks
from mapgen.sim.jaxmotor import RoundTurns

# The turn that a kick gives the view over the 0.1 s it lasts at 64 ticks a second: a full kick, and a kick that the
# next round (6 ticks later) replaces.
KICK_FULL: Final = 1.8496
KICK_TIME: Final = 0.1
# The part of the pitch of its view kick that one of the game's own bots gets (`bot_recoil_multiplier`): the game's
# default and the value of the owner's server (`mapgen.sim.server_settings`).
BOT_VIEW_KICK: Final = (0.8, server_settings.load().number("bot_recoil_multiplier", 0.8))
# The part of the aim punch that moves the picture of a player: the default of the cvar `view_recoil_tracking` in the
# game's client (`C_BasePlayer::CalcPlayerView`). Their rounds do not follow it.
SCREEN_PUNCH: Final = 0.97


def _tick_turns() -> np.ndarray:
    """The turn that each server tick of a kick gives the view, as a multiple of the view kick: w = s * (2 - s) with
    s = 10 * min(tick time, time left)."""
    left = KICK_TIME - np.arange(math.ceil(KICK_TIME * TICK_RATE)) / TICK_RATE
    s = 10.0 * np.minimum(1.0 / TICK_RATE, left)
    return np.asarray(s * (2.0 - s), np.float32)


_TICK_TURNS: Final = _tick_turns()


def turn_after(seconds: Any) -> Any:
    """The turn, as a multiple of the view kick, that a kick has given the view `seconds` after its round. It is the
    engine's sum at each server tick and linear between two ticks, because a step of the simulator can end there."""
    ticks = jnp.asarray(seconds, jnp.float32)[..., None] * TICK_RATE - jnp.arange(len(_TICK_TURNS))
    return jnp.sum(jnp.clip(ticks, 0.0, 1.0) * _TICK_TURNS, axis=-1)


def last_turn(cycle: Any) -> Any:
    """The part of `turn_after` that falls in the server tick in which the next round leaves, for a trigger that is
    held. One of the game's own bots turns its view back in every tick, before the kick of that tick plays
    (`NextBotPlayer::PhysicsSimulate`: `PlayerBody::Upkeep`, then `CINSPlayer::PreThink`, then the round), so its rounds
    meet this part of the view kick alone."""
    ticks = whole_ticks(cycle)
    return turn_after(ticks) - turn_after(jnp.maximum(ticks - 1.0 / TICK_RATE, 0.0))


def replaced_turn(cycle: Any) -> Any:
    """The turn, as a multiple of the view kick, of a round that the next round replaces after a fire cycle of
    `cycle` seconds: the next round comes on the first tick at or after the cycle. From 7 ticks on the kick is over
    and the turn is `KICK_FULL`."""
    return turn_after(jnp.maximum(whole_ticks(cycle), 1.0 / TICK_RATE))


# The fire cycle of `weapon_m4a1` in seconds: 6 ticks.
DEFAULT_CYCLE: Final = 6 / TICK_RATE
# The aim punch pitch is limited to this many degrees either way.
PUNCH_LIMIT: Final = 89.0
# The most rounds one 0.1 s step applies; a gun cannot fire more in a step.
MAX_SHOTS: Final = 4
# Seconds since a round that never left.
LONG_AGO: Final = 1e6
# Added to a later round's number to make its key: above every pellet's number, whose keys come from the same one.
_LATER_ROUNDS: Final = 1000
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


# The primary of the kit whose weight a weapon of no stock class takes.
_KIT_WEAPON: Final = "weapon_m4a1"
# The theater curves over the carried weight that `table_of` reads (key prefixes of a weapon).
CURVES_BY_WEIGHT: Final = tuple(
    f"recoil/recoil{name}fracbyweight/" for name in ("base", "move", "stand", "crouch", "prone", "max", "bipod")
)


class WeightFactors(NamedTuple):
    """The `Recoil*FracByWeight` curves of a weapon, each read at the weight the player carries."""

    base: Any
    move: Any
    stand: Any
    crouch: Any
    prone: Any
    cap: Any  # `RecoilMaxFracByWeight`: the most the scale may reach
    tired: Any = 1.0  # `RecoilLowStaminaFracByWeight`: the factor of an empty stamina bar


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
    spread: Any  # how far a bullet leaves to the side at most, degrees (the second angle of `ballistics/spread`)
    cycle: Any = DEFAULT_CYCLE  # seconds from a round to the next one with the trigger held, in whole ticks
    by_weight: WeightFactors | None = None  # the recoil curves at the carried weight (`table_of` sets them); None: 1
    bipod: Any = 1.0  # what a deployed bipod multiplies the kick by
    has_bipod: Any = False  # the weapon has a bipod
    bipod_seconds: Any = (0.0, 0.0)  # how long it takes to go down and to come up, in which the gun does not fire
    spread_pitch: Any = 1.0  # how far it leaves up or down, as a share of `spread` (`mapgen.sim.guns.spread_angles`)
    sights: Any = 1.0  # what the raised sights multiply the kick by (`mapgen.sim.sights`)
    has_sights: Any = False
    sights_seconds: Any = (0.0, 0.0)  # how long they take to go up and to come down
    aim: Any = None  # where the gun points beside the view (`mapgen.sim.gunaim.GunAimTable`); None: along it


class RecoilState(NamedTuple):
    """An episode's recoil: the aim punch pitch, the shot count, the seconds since the last round, and the last
    round's view kick with the seconds it has played."""

    pitch: Any
    shots: Any
    since: Any
    kick: Any  # 2: yaw and pitch of the last round's view kick, before `turn_after`
    played: Any


def _range(values: dict[str, Any], key: str) -> list[float]:
    entry = values.get(key)
    got = entry["value"] if entry is not None else [0.0, 0.0]
    return [float(got[0]), float(got[-1])]


def _number(values: dict[str, Any], key: str) -> float:
    entry = values.get(key)
    return float(entry["value"]) if entry is not None else NUMBER_DEFAULTS[key]


def _gun_cycle(weapon: str) -> float:
    gun = GUNS.get(weapon)
    return gun.cycle if gun is not None and gun.cycle is not None else DEFAULT_CYCLE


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

    return WeightFactors(
        base=at("base"),
        move=at("move"),
        stand=at("stand"),
        crouch=at("crouch"),
        prone=at("prone"),
        cap=at("max"),
        tired=at("lowstamina"),
    )


@cache
def carried_weight(weapon: str) -> float:
    """The weight a shooter with `weapon` carries when the caller gives none: the kit of the first stock class with
    that primary, or for a weapon of no stock class, the kit of `_KIT_WEAPON`."""
    doc = kit_values.load()
    try:
        return kit_values.weapon_kit_weight(doc, weapon)
    except kit_values.KitValuesError:
        return kit_values.weapon_kit_weight(doc, _KIT_WEAPON)


def _stat_table_values(weapon: str) -> dict[str, Any]:
    """`weapon` and its values from the weapon stat table, in the shape of the kit values; empty for a weapon that the
    table does not hold."""
    from mapgen.sim import weapon_stats  # noqa: PLC0415 - it imports this module

    row = weapon_stats.load()["weapons"].get(weapon)
    return {} if row is None else {weapon: {key: {"value": value} for key, value in row["values"].items()}}


def has_bipod(weapon: str, upgrades: Sequence[str] = ()) -> bool:
    """Whether the weapon has a bipod: a built-in one, or one of the `upgrades` it carries."""
    reads = theater_reads.load()
    fitted = (reads["bipod"]["upgrades"].get(u, {}).get("allowed", ()) for u in upgrades)
    return bool(reads["weapons"].get(weapon, {}).get("built_in_bipod")) or any(weapon in allowed for allowed in fitted)


def bipod_seconds(weapon: str, upgrades: Sequence[str] = ()) -> tuple[float, float]:
    """How long the bipod of the weapon takes to go down and to come up (0 without one)."""
    change = weapon_timings.load_bipod().get(weapon) if has_bipod(weapon, upgrades) else None
    return (0.0, 0.0) if change is None else (change["down"], change["up"])


def table_of(
    weapon: str,
    doc: dict[str, Any] | None = None,
    cycle: float | None = None,
    weight: float | None = None,
    upgrades: Sequence[str] = (),
    *,
    gun_aim: bool = False,
) -> RecoilTable:
    """The recoil table of a weapon of the kit values, or without `doc` also of any other gun of the weapon stat table
    (both hold the values of the theater that the server runs); `cycle` is its fire cycle in seconds (default: the gun
    model's, else the 6-tick cycle). The kick scales by the weapon's recoil curves at the carried `weight` (default:
    `carried_weight`). Of the `upgrades` it carries, this adds only a bipod, and with `gun_aim` where the
    gun points beside the view. Raises ValueError for a
    weapon it does not hold."""
    given = doc is not None
    doc = dict(kit_values.load()) if doc is None else doc
    weapons: dict[str, Any] = doc["weapons"]
    if weapon not in weapons and not given:
        weapons = _stat_table_values(weapon)
    if weapon not in weapons:
        raise ValueError(f"no recoil values for {weapon!r}")
    values = weapons[weapon]
    weight = carried_weight(weapon) if weight is None else weight
    spread = values.get("ballistics/spread")
    cone, tall = spread_angles(None if spread is None else spread["value"])
    f = jnp.float32
    aimed = sights.of(weapon, weight)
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
        cycle=f(whole_ticks(cycle if cycle is not None else _gun_cycle(weapon))),
        by_weight=weight_factors(values, weight),
        bipod=f(curve_at(values, "recoil/recoilbipodfracbyweight", weight) if has_bipod(weapon, upgrades) else 1.0),
        has_bipod=jnp.asarray(has_bipod(weapon, upgrades)),
        bipod_seconds=jnp.asarray(bipod_seconds(weapon, upgrades), f),
        spread_pitch=f(tall),
        sights=f(aimed.kick),
        has_sights=jnp.asarray(aimed.has),
        sights_seconds=jnp.asarray((aimed.raise_seconds, aimed.lower_seconds), f),
        aim=gunaim.table_of(weapon, upgrades) if gun_aim else None,
    )


def recoil_scale(
    factors: WeightFactors,
    crouched: Any,
    speed: Any,
    lean: Any = 0.0,
    bipod: Any = 1.0,
    *,
    prone: Any = False,
    spent: Any = 0.0,
) -> Any:
    """What a round's vertical and lateral kick are multiplied by: the base curve, times 1 + (move - 1) times the
    speed share of `MOVE_FULL_SPEED` (at most 1), times the stance curve, times the lean part 1 + (base - 1) times
    the lean amount, times `bipod` (the deployed bipod's factor), times 1 + (low stamina curve - 1) times `spent`,
    the share of the stamina bar that is missing, kept between 0 and the max curve. `speed` is the length of the 3D
    velocity, as the engine reads it; `lean` runs from -1 (full left) to 1 (full right). The engine takes the lean
    part's curve value from the base curve, not from `RecoilLeanFracByWeight`. A `prone` shooter has the prone
    curve, whatever `crouched` says."""
    moving = jnp.clip(jnp.asarray(speed, jnp.float32) / MOVE_FULL_SPEED, 0.0, 1.0)
    leaning = jnp.clip((jnp.abs(jnp.asarray(lean, jnp.float32)) - LEAN_DEAD) * LEAN_GAIN, 0.0, 1.0)
    stance = jnp.where(prone, factors.prone, jnp.where(crouched, factors.crouch, factors.stand))
    scale = factors.base * (1.0 + (factors.move - 1.0) * moving) * stance
    scale = scale * (1.0 + (factors.base - 1.0) * leaning) * bipod
    scale = scale * (1.0 + (factors.tired - 1.0) * spent)
    return jnp.clip(scale, 0.0, factors.cap)


def initial(batch: int) -> RecoilState:
    f = jnp.float32
    return RecoilState(
        pitch=jnp.zeros(batch, f),
        shots=jnp.zeros(batch, jnp.int32),
        since=jnp.full(batch, LONG_AGO, f),
        kick=jnp.zeros((batch, 2), f),
        played=jnp.full(batch, LONG_AGO, f),
    )


def kick_before_shot(table: RecoilTable, st: RecoilState) -> Any:
    """The yaw and pitch that the last round's kick still turns the view before the next round leaves, for a trigger
    held since that round: the bot has not seen this part, so its next round leaves off its view by it."""
    left = replaced_turn(table.cycle) - turn_after(st.played)
    return st.kick * jnp.maximum(left, 0.0)


def spread_factor(crouched: Any, speed: Any, shots: Any) -> Any:
    """What the weapon's `ballistics/spread` is multiplied by: max(speed part, spray part). Both parts come from
    keys and curves that the theater values do not hold, and the engine's default of each is 1."""
    return jnp.ones_like(jnp.asarray(speed, jnp.float32))


def spread_disc(key: Any, size: Any, pitch: Any = 1.0) -> Any:
    """The yaw and pitch, in the unit of `size`, that bullets leave off the line they were aimed along (`size`'s shape
    plus a last axis of 2): r uniform in [-s, s] and a uniform in [0, 360), yaw r cos a and pitch r `pitch` sin a, where
    `pitch` is the weapon's share (`mapgen.sim.guns.spread_angles`). Every shooter that spreads its bullets, a level 0
    learner or a scripted bot, draws through this one function."""
    size = jnp.asarray(size, jnp.float32)
    k_r, k_a = jax.random.split(key)
    r = jax.random.uniform(k_r, size.shape, minval=-1.0, maxval=1.0) * size
    angle = jax.random.uniform(k_a, size.shape, minval=0.0, maxval=2.0 * jnp.pi)
    return jnp.stack([r * jnp.cos(angle), r * pitch * jnp.sin(angle)], axis=-1).astype(jnp.float32)


def spread_offset(table: RecoilTable, key: Any, factor: Any) -> Any:
    """The yaw and pitch, in degrees, that a bullet leaves off the line it was aimed along (`spread_disc` of the
    weapon's spread times `factor`)."""
    return spread_disc(key, table.spread * factor, table.spread_pitch)


def screen_punch(st: RecoilState) -> jax.Array:
    """How many degrees the picture of a player is above their view, from the aim punch of their own rounds."""
    return jnp.asarray(st.pitch * SCREEN_PUNCH, jnp.float32)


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


def rounds_off(  # noqa: PLR0917
    table: RecoilTable, st: RecoilState, key: Any, crouched: Any, speed: Any, rounds: int, pellets: int
) -> RoundTurns:
    """The turns off the view of the first `rounds` rounds that a gun fires in one step, each with draws of its own:
    `pellets_off` of `key` for the first round, and one bullet for each later one. No gun that fires pellets is quick
    enough for a second round in a step."""
    first = pellets_off(table, st, key, crouched, speed, pellets)
    keys = [jax.random.fold_in(key, _LATER_ROUNDS + j) for j in range(1, rounds)]
    later = [bullets_off(table, st, k, crouched, speed) for k in keys]
    return RoundTurns(
        jnp.concatenate([first, *(turn[None] for turn in later)]),
        (*[0] * pellets, *range(1, rounds)),
        (*range(pellets), *[0] * (rounds - 1)),
    )


def _kick_scale(
    table: RecoilTable,
    *,
    crouched: Any,
    prone: Any,
    speed: Any,
    lean: Any,
    deployed: Any,
    aimed: Any,
    spent: Any,
    holds: Any = None,
) -> Any:
    """What the shooter's stance, movement, stamina, bipod, sights and held breath multiply a kick by (None: nothing
    does)."""
    factor = None if deployed is None else jnp.where(deployed, table.bipod, 1.0)
    if holds is not None and table.aim is not None:
        factor = (1.0 if factor is None else factor) * jnp.where(holds, table.aim.breath_kick, 1.0)
    if aimed is not None:
        factor = (1.0 if factor is None else factor) * (1.0 + (table.sights - 1.0) * aimed)
    if table.by_weight is None:
        return factor
    bipod = 1.0 if factor is None else factor
    return recoil_scale(table.by_weight, crouched, speed, lean, bipod, prone=prone, spent=spent)


def _round_kick(table: RecoilTable, key: Any, number: int, scale: Any) -> tuple[Any, Any, Any]:
    """The view kick (yaw and pitch) of round `number` of a step whose draws come from `key`, with its vertical kick and
    the share of it that goes to the aim punch."""
    k_v, k_l, k_a = jax.random.split(jax.random.fold_in(key, number), 3)
    vertical = jax.random.uniform(k_v, (), minval=table.vertical[0], maxval=table.vertical[1])
    lateral = jax.random.uniform(k_l, (), minval=table.lateral[0], maxval=table.lateral[1])
    if scale is not None:
        vertical, lateral = vertical * scale, lateral * scale
    punch = jnp.clip(jax.random.uniform(k_a, (), minval=table.aim_punch[0], maxval=table.aim_punch[1]), 0.0, 1.0)
    return jnp.stack([-(1.0 - punch) * lateral, (1.0 - punch) * vertical]), vertical, punch


def _next_punch(table: RecoilTable, pitch: Any, vertical: Any, punch: Any) -> Any:
    """The aim punch pitch after one more round, whose vertical kick `vertical` gave it the share `punch`."""
    carried = table.additive_factor * pitch
    carried = jnp.where(table.additive_max > 0.0, jnp.minimum(carried, table.additive_max), carried)
    return jnp.clip(carried + vertical * punch, -PUNCH_LIMIT, PUNCH_LIMIT)


def bot_kick_between(
    table: RecoilTable,
    st: RecoilState,
    key: Any,
    rounds: int,
    share: Any,
    *,
    crouched: Any = False,
    prone: Any = False,
    aimed: Any = None,
) -> Any:
    """`rounds` x 2: what the rounds before it in the same step add to the yaw and pitch of each round of one of the
    game's own bots (nothing for the first): the aim punch that they built up, and of the view kick of the round just
    before it the part of one server tick (`last_turn`), times `share` in pitch, because the bot turns its view back
    in every tick. `key` is that of `after_shots`, so these are the kicks and the punch that it applies."""
    scale = _kick_scale(
        table, crouched=crouched, prone=prone, speed=0.0, lean=0.0, deployed=None, aimed=aimed, spent=0.0
    )
    left = last_turn(table.cycle) * jnp.stack([jnp.ones((), jnp.float32), jnp.asarray(share, jnp.float32)])
    pitch, out = st.pitch, [jnp.zeros(2, jnp.float32)]
    for j in range(rounds - 1):
        kick, vertical, punch = _round_kick(table, key, j, scale)
        pitch = _next_punch(table, pitch, vertical, punch)
        out.append(left * kick + jnp.stack([jnp.float32(0.0), pitch - st.pitch]))
    return jnp.stack(out).astype(jnp.float32)


def kick_between(
    table: RecoilTable,
    key: Any,
    rounds: int,
    *,
    crouched: Any = False,
    prone: Any = False,
    speed: Any = 0.0,
    lean: Any = 0.0,
    deployed: Any = None,
    aimed: Any = None,
    spent: Any = 0.0,
    holds: Any = None,
) -> Any:
    """`rounds` x 2: how far the kicks of the rounds before it in the same step have turned the view when each round
    leaves (nothing for the first). `key` is that of `after_shots`, so these are the kicks that it applies."""
    how = {"crouched": crouched, "prone": prone, "speed": speed, "lean": lean, "deployed": deployed, "aimed": aimed}
    scale = _kick_scale(table, **how, spent=spent, holds=holds)
    kicks = [_round_kick(table, key, j, scale)[0] for j in range(rounds - 1)]
    return jnp.cumsum(jnp.stack([jnp.zeros(2, jnp.float32), *kicks]), axis=0) * replaced_turn(table.cycle)


def after_shots(
    table: RecoilTable,
    st: RecoilState,
    shots: Any,
    key: Any,
    dt: Any,
    *,
    crouched: Any = False,
    prone: Any = False,
    speed: Any = 0.0,
    lean: Any = 0.0,
    deployed: Any = None,
    aimed: Any = None,
    spent: Any = 0.0,
    holds: Any = None,
    first: Any = 0.0,
) -> tuple[RecoilState, Any]:
    """The recoil after a step in which the gun fired `shots` rounds, and the yaw and pitch change of the view in it:
    the kick of an earlier round up to this step's first one, and each round's own kick up to the next round or the
    end of the step. `first` is the seconds from the start of the step to its first round; the others follow at the
    table's fire cycle.
    `crouched`, `prone`, `speed` (units a second), `lean` and `spent` (the missing share of the stamina bar) are the
    shooter's in that step; they count only with `table.by_weight`. `deployed` is whether the shooter's bipod is
    down (None: it has none) and `aimed` how far its sights are up, from 0 to 1 (None: no sights in play). `holds` is
    whether the shooter holds its breath (None: no bot can)."""
    pitch, count = st.pitch, st.shots
    how = {"crouched": crouched, "prone": prone, "speed": speed, "lean": lean, "deployed": deployed, "aimed": aimed}
    scale = _kick_scale(table, **how, spent=spent, holds=holds)
    shots = jnp.minimum(shots, MAX_SHOTS)
    fresh = shots > 0
    # What is left of the earlier round's kick plays until the first round of this step replaces it.
    until = st.played + jnp.where(fresh, first, dt)
    turned = st.kick * (turn_after(until) - turn_after(st.played))
    played = jnp.where(fresh, jnp.maximum(dt - first - (shots - 1) * table.cycle, 0.0), until)
    last = st.kick
    for j in range(MAX_SHOTS):
        kick, vertical, punch = _round_kick(table, key, j, scale)
        fired = j < shots
        pitch = jnp.where(fired, _next_punch(table, pitch, vertical, punch), pitch)
        turn = jnp.where(j < shots - 1, replaced_turn(table.cycle), turn_after(played))
        turned = turned + jnp.where(fired, turn, 0.0) * kick
        last = jnp.where(fired, kick, last)
        count = count + fired.astype(jnp.int32)
    since = jnp.where(shots > 0, 0.0, st.since + dt)
    over = jnp.where(table.rest_max_shots > 0, jnp.minimum(count, table.rest_max_shots), count)
    rate = jnp.where(count <= 1, table.rest_rate, table.rest_rate + table.rest_add * over)
    decaying = (shots == 0) & (since >= table.rest_delay)
    step = rate * dt * jnp.maximum(1.0, (since - table.rest_delay) * count)
    pitch = jnp.where(decaying, jnp.sign(pitch) * jnp.maximum(jnp.abs(pitch) - step, 0.0), pitch)
    count = jnp.where(decaying & (count > 0) & (since >= table.rest_delay + table.reset_time), 0, count)
    f = jnp.float32
    return RecoilState(pitch.astype(f), count, since.astype(f), last.astype(f), played.astype(f)), turned


__all__ = [
    "DEFAULT_CYCLE",
    "KICK_FULL",
    "MAX_SHOTS",
    "MOVE_FULL_SPEED",
    "NUMBER_DEFAULTS",
    "SCREEN_PUNCH",
    "RecoilState",
    "RecoilTable",
    "WeightFactors",
    "after_shots",
    "bipod_seconds",
    "bot_kick_between",
    "bullets_off",
    "curve_at",
    "has_bipod",
    "initial",
    "kick_before_shot",
    "kick_between",
    "last_turn",
    "pellets_off",
    "recoil_scale",
    "replaced_turn",
    "rounds_off",
    "settled",
    "spread_factor",
    "spread_offset",
    "table_of",
    "turn_after",
    "weight_factors",
]
