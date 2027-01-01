"""Level 0's input and output, the same in its own trainer and under level 1.

`Level0Input` is what one bot knows: its own state, and what it sees itself of the target its order names.
`level0_features` is the one builder of a level-0 network's input from it and the order: the level-0 trainer with
`orders` on (`mapgen.sim.trainer.features`) and the level-1 hook (`mapgen.sim.level0hook.learned_level0`) both call
it, so the network reads under level 1 exactly what it trained on. `action_intents` is the one decode of the network's
output (the move offset, the view change and the choice bits) into motor intents, which both call too. The network has
no reload output: the reload is the order's (`mapgen.sim.level0order.Order.reload`).

Every function takes leading axes: one bot's arrays or a batch.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim import episode_record, weapon_stats
from mapgen.sim._jaxmotor_kinematics import (
    LEAN_LEFT,
    LEAN_NONE,
    LEAN_RIGHT,
    NO_PRIMITIVE,
    PEEK,
    PIE_CORNER,
    IntentArrays,
    clamp_view,
    hit_box_offset,
    idle_intents,
)
from mapgen.sim.jaxguns import MODE_FEATURES
from mapgen.sim.level0order import DRAW_SECONDS, Order
from mapgen.sim.level0orderinput import ORDER_FEATURES, order_features
from mapgen.sim.limits import MAX_SPEED
from mapgen.sim.micromaps import SPACING
from mapgen.sim.settings import GAME_VALUES, SETTING_TABLE, PlayValues

# The output of a level-0 network: the move as an offset of the bot (x, y, z in `MOVE_SCALE` units), the view
# change (yaw and pitch in `VIEW_SCALE` degrees), then the choices fire, peek, pie corner, side (set: right, clear:
# left), jump, use (it takes the item of a pickup order) and breath (hold it, `mapgen.sim.gunaim.breathed`). A network
# without the jump switch (`mapgen.sim.trainer.TrainConfig.jumping`) never chooses the jump, and one without `gun_aim`
# never the breath (`with_reserved_off`).
# There is no reload choice: level 0 reloads when its order says so (level 1 decides when). A network with lean
# on also gives `LEAN_CHOICES` (slide, lean left, lean right), and one with a launcher `SWITCH_CHOICES` after those
# (launcher out: set). There is no crouch, gait or fire-mode output: the motor applies those from the order.
MOVE: Final = 3
VIEW: Final = 2
GAUSSIAN: Final = MOVE + VIEW
CHOICES: Final = 7
# The places of the jump, of the use press and of the held breath among the choices.
JUMP: Final = 4
USE: Final = 5
BREATH: Final = 6
# The logit of a choice that is never taken: its chance, its entropy and its gradient are 0.
NEVER_CHOSEN: Final = -1e9
ACTION: Final = GAUSSIAN + CHOICES
LEAN_CHOICES: Final = 3
SWITCH_CHOICES: Final = 1
# The inputs of a level 0 with a launcher: the launcher is out, and a switch to or from it is still under way.
LAUNCHER_FEATURES: Final = 2
MOVE_SCALE: Final = SPACING
VIEW_SCALE: Final = episode_record.VIEW_SCALE
# A choice column above this asks for its choice.
CHOICE_THRESHOLD: Final = 0.5
# The rounds of a full magazine of the commonest rifle, the scale of the ammunition estimate.
AMMO_SCALE: Final = 30.0
# How far a point is from the view, from the bot: the sine and cosine of the yaw error, the pitch error in quarter
# turns, both errors in units of one full view output (`VIEW_SCALE`, cut off at 1), so the output that turns the view
# onto a near point is a copy of them, and the distance from the point's hit box in hit box sizes (cut off at
# `HIT_BOX_CAP` and scaled by it), so the angle that hits is the same number at every range.
VIEW_ERROR_FEATURES: Final = 6
HIT_BOX_CAP: Final = 4.0
# The ordered target as the bot itself sees it: in sight, its offset in units of `MOVE_SCALE` and its view error.
TARGET_FEATURES: Final = 1 + 3 + VIEW_ERROR_FEATURES
# The skill knobs a level-0 network reads of its own bot, in the order of `Level0Input.skill`, each with its scale: the
# motor's four (`mapgen.sim.settings.Level0Knobs`: seconds, degrees, seconds, degrees per second) and the habits
# (`mapgen.sim.habits`) that act at level 0, which are factors.
SKILL_SCALES: Final[Mapping[str, float]] = MappingProxyType(
    {
        "reaction_time": 0.6,
        "aim_spread": 4.0,
        "tracking_lag": 0.3,
        "turn_rate": 360.0,
        "poor_light": 1.0,
        "misread": 1.0,
        "ammo_error": 1.0,
    }
)
SKILLS: Final = tuple(SKILL_SCALES)
# The server's values that a level-0 network reads, in the order of `Level0Input.server`: those that decide what one
# bot does (`settings.PlayValues`), each with the scale of its row of `settings.SETTING_TABLE`.
SERVER_VALUES: Final = (
    "crawl_grace",
    "slide_speedfrac_max",
    "slide_speedfrac_warmup",
    "slide_warmup_interval",
    "fall_speed_safe",
    "fall_speed_fatal",
    "fall_damage_threshold",
    "slow_on_hit",
)
SERVER_SCALES: Final = tuple({row.name: row.scale for row in SETTING_TABLE}[name] for name in SERVER_VALUES)
# How far the gun points beside the view, yaw and pitch, in units of `GUN_OFF_SCALE` degrees.
GUN_OFF_FEATURES: Final = 2
GUN_OFF_SCALE: Final = 10.0
# What a bot knows of its breath (`mapgen.sim.gunaim.breath_seen`): the seconds held and the seconds of cooldown left,
# both in units of `BREATH_SCALE` seconds, and whether the key was down.
BREATH_FEATURES: Final = 3
BREATH_SCALE: Final = 5.0
# The columns of `level0_features` before the ray ring: velocity (3), view (2), crouched, prone, reloading, weapon
# ready, bipod down, sights up, the fire mode (`mapgen.sim.jaxguns.mode_seen`), the ammunition estimate, the
# offset of the gun, the skill knobs, the ordered target as seen and the view error of the order's aim point.
OWN_FEATURES: Final = (
    3
    + 2
    + 6
    + MODE_FEATURES
    + 1
    + GUN_OFF_FEATURES
    + BREATH_FEATURES
    + len(SKILLS)
    + len(SERVER_VALUES)
    + TARGET_FEATURES
    + VIEW_ERROR_FEATURES
)
# The inputs of a level 0 that reads the next link of the order's route: 1 for a ladder (0 for a walk), then the link's
# foot and its top as offsets from the bot in units of `MOVE_SCALE`, then 1 when only a jump passes the link (its foot
# is then the last place on the ground, its top the first after the jump).
NEXT_LINK_FEATURES: Final = 1 + 3 + 3 + 1
# The inputs of every level 0 that takes orders about the route point after its move point: that point as an offset
# from the bot in units of `MOVE_SCALE`, then 1 when the order has such a point (`has_next`; else every number is 0).
LOOKAHEAD_FEATURES: Final = 3 + 1
# The inputs of a level 0 that reads its own weapon's stat vector (`weapon_stats.LAYOUT`).
OWN_WEAPON_FEATURES: Final = len(weapon_stats.LAYOUT)
# The inputs of a level 0 that reads the target's armour itself (`weapon_stats.ARMOUR_LAYOUT`).
ARMOUR_SEEN_FEATURES: Final = len(weapon_stats.ARMOUR_LAYOUT)
# The inputs of a level 0 that reads the armour class it wears itself, as a one-hot (`level0loadout.ARMOUR_CLASSES`).
OWN_ARMOUR_FEATURES: Final = 3
# The input of a level 0 that reads the weight it carries (`weightmotion.weight_input`).
OWN_WEIGHT_FEATURES: Final = 1


class Level0Input(NamedTuple):
    """What one bot knows for level 0: its own state, and what it sees itself of the target its order names."""

    position: Any  # 3
    view: Any  # 2: yaw and pitch, degrees
    velocity: Any  # 3: units per second
    crouched: Any
    ammo_estimate: Any  # the bot's own estimate of the rounds in its gun
    reloading: Any
    weapon_ready: Any  # the weapon is raised and can fire
    rays: Any  # the ray ring (`mapgen.sim.rays`), one row per ray: distance, floor and crouch gain
    now: Any  # seconds since the round began
    sprint_time: Any  # seconds sprinted without a break
    round_by_round: Any  # the held weapon loads one round at a time
    throw_point: Any  # 3: the point of the area the order throws at (the bot's position with no throw)
    draw_seconds: Any = DRAW_SECONDS  # the held weapon's draw time
    # With a launcher (else None): the launcher is out, and a switch to or from it is still under way.
    launcher_out: Any = None
    launcher_switching: Any = None
    # With the episode loadout (else None): the stat vector of the bot's own weapon (`weapon_stats.LAYOUT`). The bot
    # knows its own weapon, so level 1 can give it.
    own_weapon: Any = None
    # With the armour glance (else None): the armour vector (`weapon_stats.ARMOUR_LAYOUT`) of the class the bot reads
    # off the target's model, all 0 while the target is not in sight. Level 0 reads it itself, level 1 does not give it.
    armour_seen: Any = None
    # With these inputs (else None): the one-hot of the armour class the bot wears itself, and the weight it carries
    # over the heaviest (1 number). The bot knows its own kit, so level 1 can give both.
    own_armour: Any = None
    own_weight: Any = None
    # With ladders (else None): the order's next nav link, `NEXT_LINK_FEATURES` numbers from `next_link_input`.
    next_link: Any = None
    # On a map with a ladder (else None): that link is a ladder. The order rules read it, the network does not.
    ladder_ahead: Any = None
    # When the bot can jump (else None): only a jump passes that link. The order rules read it too.
    jump_ahead: Any = None
    # With pickups (else None): the `mapgen.sim.jaxdrops` kind of the item the bot's use took at the last step, -1
    # when it took none. The use search is the game's (`jaxdrops.use_pick`), so it may be an item of another kind.
    picked_kind: Any = None
    # The route point after the order's move point, `LOOKAHEAD_FEATURES` numbers from `lookahead_input`.
    lookahead: Any = None
    # The target the order names (`Order.aim_at`) as the bot itself sees it: whether it is in sight now, and where it
    # was the bot's tracking lag ago (3; read only while it is in sight). None: never in sight. Level 0's own
    # environment and the level-1 hook fill both from `see`.
    target_in_sight: Any = None
    target_seen: Any = None
    prone: Any = False  # the bot lies down, or is on its way down or up
    bipod_down: Any = None  # the bot's bipod is down (None: no bipod in play)
    sights: Any = None  # how far the bot's sights are up, from 0 to 1 (None: no sights in play)
    gun_off: Any = None  # 2: how far its gun points beside its view, degrees (None: along the view)
    breath: Any = None  # 3: `mapgen.sim.gunaim.breath_seen` (None: it cannot hold its breath)
    fire_mode: Any = None  # the fire mode of the gun in hand, `mapgen.sim.jaxguns.mode_seen` (None: no gun in play)
    skill: Any = None  # the bot's own skill knobs, in the order of `SKILLS` (`skill_input`)
    server: Any = None  # the server's values, in the order of `SERVER_VALUES` (`server_input`; None: the game's)


# The sightings a bot keeps of its target: enough to look back the longest tracking lag in steps of a tick.
SIGHTINGS: Final = 8


def see(times: Any, points: Any, seen: Any, now: Any, point: Any) -> tuple[jax.Array, jax.Array]:
    """The bot's sightings of its target (`times` and `points`, newest first, NaN times where empty) after a step that
    ends at `now` with the target at `point`: one more when it is in sight (`seen`), unchanged when it is not."""
    newer = jnp.roll(times, 1).at[0].set(now)
    places = jnp.roll(points, 1, axis=0).at[0].set(point)
    return jnp.where(seen, newer, times), jnp.where(seen, places, points)


def view_error(position: Any, view: Any, point: Any) -> jax.Array:
    """The `VIEW_ERROR_FEATURES` numbers of `point` for a bot at `position` that looks along `view` (yaw and pitch,
    degrees)."""
    offset = jnp.asarray(point, jnp.float32) - jnp.asarray(position, jnp.float32)
    view = jnp.asarray(view, jnp.float32)
    flat = jnp.hypot(offset[..., 0], offset[..., 1])
    yaw = jnp.degrees(jnp.arctan2(offset[..., 1], offset[..., 0])) - view[..., 0]
    yaw = (yaw + 180.0) % 360.0 - 180.0
    pitch = jnp.degrees(jnp.arctan2(offset[..., 2], flat)) - view[..., 1]
    boxes = hit_box_offset(yaw, pitch, jnp.maximum(jnp.hypot(flat, offset[..., 2]), 1.0))
    columns = [
        jnp.sin(jnp.radians(yaw)),
        jnp.cos(jnp.radians(yaw)),
        pitch / 90.0,
        jnp.clip(yaw / VIEW_SCALE, -1.0, 1.0),
        jnp.clip(pitch / VIEW_SCALE, -1.0, 1.0),
        jnp.minimum(boxes, HIT_BOX_CAP) / HIT_BOX_CAP,
    ]
    return jnp.stack(columns, axis=-1).astype(jnp.float32)


def skill_input(motor: Any, habits: Mapping[str, Any]) -> jax.Array:
    """The `Level0Input.skill` of bots with these motors (`mapgen.sim.jaxmotor.MotorState`) and `habits` (by name, one
    number for each bot or one for all; one that is missing is 1). Level 0's own environment and the level-1 hook both
    call it."""
    batch = jnp.shape(motor.reaction_time)
    columns = [getattr(motor, name) if hasattr(motor, name) else habits.get(name, 1.0) for name in SKILLS]
    return jnp.stack([jnp.broadcast_to(jnp.asarray(c, jnp.float32), batch) for c in columns], axis=-1)


def skill_features(skill: Any) -> jax.Array:
    """`Level0Input.skill` scaled to about 1."""
    return jnp.asarray(skill, jnp.float32) / jnp.asarray(tuple(SKILL_SCALES.values()), jnp.float32)


def server_input(values: PlayValues, batch: tuple[int, ...]) -> jax.Array:
    """The `Level0Input.server` of `batch` bots on a server with `values` (one number for all, or one for each bot).
    Level 0's own environment and the level-1 hook both call it."""
    columns = [jnp.broadcast_to(jnp.asarray(getattr(values, n), jnp.float32), batch) for n in SERVER_VALUES]
    return jnp.stack(columns, axis=-1)


def _target_columns(own: Level0Input, order: Order) -> list[jax.Array]:
    """The target the order names as the bot sees it (all 0 while it is out of sight or the order names none), and
    the view error of the order's aim point (all 0 without one)."""
    batch = jnp.shape(own.position)[:-1]
    aimed = jnp.asarray(order.has_aim_point)[..., None]
    aim = jnp.where(aimed, view_error(own.position, own.view, order.aim_point), 0.0)
    if own.target_in_sight is None:
        return [jnp.zeros((*batch, TARGET_FEATURES), jnp.float32), aim]
    seen = (jnp.asarray(own.target_in_sight) & (jnp.asarray(order.aim_at) >= 0))[..., None]
    offset = (jnp.asarray(own.target_seen, jnp.float32) - jnp.asarray(own.position, jnp.float32)) / MOVE_SCALE
    numbers = jnp.concatenate(
        [jnp.ones((*batch, 1), jnp.float32), offset, view_error(own.position, own.view, own.target_seen)], axis=-1
    )
    return [jnp.where(seen, numbers, 0.0).astype(jnp.float32), aim.astype(jnp.float32)]


def with_reserved_off(logits: Any, jumps: bool = False, breath: bool = False) -> jax.Array:
    """The choice logits (... x at least `CHOICES`), without `jumps` with the jump never chosen, and without `breath`
    with the held breath never chosen."""
    logits = jnp.asarray(logits)
    off = [place for place, on in ((JUMP, jumps), (BREATH, breath)) if not on]
    return logits.at[..., jnp.asarray(off, jnp.int32)].set(NEVER_CHOSEN) if off else logits


def lookahead_input(position: Any, point: Any, has_next: Any) -> jax.Array:
    """The `Level0Input.lookahead` of a bot at `position` whose order goes on, after its move point, to `point`: the
    offset to it in units of `MOVE_SCALE`, then `has_next`. With `has_next` clear (the order has no further point)
    every number is 0. The one builder of this input: level 0's own environment (the route point one area past the
    move point) and the level-1 hook (the centre of the order's `move_next` area) both call it."""
    has = jnp.asarray(has_next)
    offset = (jnp.asarray(point, jnp.float32) - jnp.asarray(position, jnp.float32)) / MOVE_SCALE
    numbers = jnp.concatenate([offset, jnp.ones((*has.shape, 1), jnp.float32)], axis=-1)
    return jnp.where(has[..., None], numbers, 0.0).astype(jnp.float32)


def next_link_input(  # noqa: PLR0917
    position: Any, here: Any, there: Any, ends: Any, has_next: Any, jumps: Any = False
) -> jax.Array:
    """The `Level0Input.next_link` of a bot at `position` whose order's route takes it from the area centred at `here`
    to the area centred at `there`. `ends` (2 x 3) are the foot and the top of the link when it is a ladder and NaN
    when it is a walk; a walk's foot is `here` and its top `there`. With `jumps` set only a jump passes the link,
    and `ends` are the last place on the ground before the jump and the first after it. Without a next link
    (`has_next` clear: the route ends here) every number is 0. The one builder of this input: level 0's own trainer
    (from the route it plays) and the level-1 hook (from the area the order walks to next) both call it."""
    given = ~jnp.isnan(jnp.asarray(ends)[..., 0, 0])
    jumped = given & jnp.asarray(jumps, jnp.bool_)
    ladder = given & ~jumped
    foot = jnp.where(given[..., None], ends[..., 0, :], here)
    top = jnp.where(given[..., None], ends[..., 1, :], there)
    link = jnp.concatenate(
        [
            ladder[..., None].astype(jnp.float32),
            (foot - position) / MOVE_SCALE,
            (top - position) / MOVE_SCALE,
            jumped[..., None].astype(jnp.float32),
        ],
        axis=-1,
    )
    return jnp.where(jnp.asarray(has_next)[..., None], link, 0.0).astype(jnp.float32)


def feature_width(
    rays: int,
    *,
    launcher: bool = False,
    ladders: bool = False,
    own_weapon: bool = False,
    armour_seen: bool = False,
    own_armour: bool = False,
    own_weight: bool = False,
) -> int:
    """The width of `level0_features` with a ring of `rays` rays, the launcher's inputs when `launcher`, the own
    weapon's stat vector when `own_weapon`, the armour read when `armour_seen`, the own armour class
    when `own_armour`, the own weight when `own_weight` and the next link's when `ladders`."""
    return (
        OWN_FEATURES
        + 3 * rays
        + (LAUNCHER_FEATURES if launcher else 0)
        + (OWN_WEAPON_FEATURES if own_weapon else 0)
        + (ARMOUR_SEEN_FEATURES if armour_seen else 0)
        + (OWN_ARMOUR_FEATURES if own_armour else 0)
        + (OWN_WEIGHT_FEATURES if own_weight else 0)
        + (NEXT_LINK_FEATURES if ladders else 0)
        + LOOKAHEAD_FEATURES
        + ORDER_FEATURES
    )


def _bounded_view(view: Any) -> jax.Array:
    """The view (yaw, pitch) as the game keeps it, so the network never sees an angle outside its range."""
    view = jnp.asarray(view, jnp.float32)
    yaw, pitch = clamp_view(view[..., 0], view[..., 1])
    return jnp.stack([yaw, pitch], axis=-1)


def level0_features(own: Level0Input, order: Order) -> jax.Array:
    """The input of a level-0 network that takes orders: the bot's own state and its skill knobs scaled to about
    1, the ordered target as the bot sees it and the view error of the order's aim point (`_target_columns`), the
    ray ring as three runs (every ray's distance, then every floor, then every crouch gain), the launcher's
    inputs when `own` has them, then the own weapon's stat vector when it has one, then the armour read off the
    target when it has one, then the own armour class and the own weight when it has them, then the next link
    when it has one, then the lookahead (`lookahead_input`), then the order in level 0's one order encoding
    (`mapgen.sim.level0orderinput.order_features`), last. Nothing else: no route, no target out of sight."""
    if own.lookahead is None:
        raise ValueError("level 0's input needs the lookahead (level0io.lookahead_input)")
    if own.skill is None:
        raise ValueError("level 0's input needs the bot's skill knobs (level0io.skill_input)")
    rays = jnp.asarray(own.rays, jnp.float32)
    ring = jnp.swapaxes(rays, -1, -2).reshape(*rays.shape[:-2], -1)
    crouched = jnp.asarray(own.crouched)
    prone = jnp.broadcast_to(jnp.asarray(own.prone), crouched.shape)
    down = jnp.zeros_like(crouched) if own.bipod_down is None else jnp.asarray(own.bipod_down)
    up = jnp.zeros_like(crouched) if own.sights is None else jnp.asarray(own.sights)
    held = (crouched, prone, jnp.asarray(own.reloading), jnp.asarray(own.weapon_ready), down, up)
    flags = jnp.stack([jnp.asarray(part, jnp.float32) for part in held], axis=-1)
    parts = [
        jnp.asarray(own.velocity, jnp.float32) / MAX_SPEED,
        _bounded_view(own.view) / 180.0,
        flags,
        jnp.zeros((*crouched.shape, MODE_FEATURES), jnp.float32)
        if own.fire_mode is None
        else jnp.asarray(own.fire_mode, jnp.float32),
        jnp.asarray(own.ammo_estimate, jnp.float32)[..., None] / AMMO_SCALE,
        jnp.zeros((*crouched.shape, GUN_OFF_FEATURES), jnp.float32)
        if own.gun_off is None
        else jnp.asarray(own.gun_off, jnp.float32) / GUN_OFF_SCALE,
        jnp.zeros((*crouched.shape, BREATH_FEATURES), jnp.float32)
        if own.breath is None
        else jnp.asarray(own.breath, jnp.float32) / jnp.asarray((BREATH_SCALE, BREATH_SCALE, 1.0), jnp.float32),
        skill_features(own.skill),
        (server_input(GAME_VALUES, crouched.shape) if own.server is None else jnp.asarray(own.server, jnp.float32))
        / jnp.asarray(SERVER_SCALES, jnp.float32),
        *_target_columns(own, order),
        ring,
    ]
    if own.launcher_out is not None:
        parts += [
            jnp.asarray(own.launcher_out, jnp.float32)[..., None],
            jnp.asarray(own.launcher_switching, jnp.float32)[..., None],
        ]
    if own.own_weapon is not None:
        parts.append(jnp.asarray(own.own_weapon, jnp.float32))
    if own.armour_seen is not None:
        parts.append(jnp.asarray(own.armour_seen, jnp.float32))
    if own.own_armour is not None:
        parts.append(jnp.asarray(own.own_armour, jnp.float32))
    if own.own_weight is not None:
        parts.append(jnp.asarray(own.own_weight, jnp.float32))
    if own.next_link is not None:
        parts.append(jnp.asarray(own.next_link, jnp.float32))
    parts += [
        jnp.asarray(own.lookahead, jnp.float32),
        jnp.asarray(order_features(order, own.position, own.throw_point), jnp.float32),
    ]
    return jnp.concatenate(parts, axis=-1)


def action_intents(
    position: Any,
    action: Any,
    peek_point: Callable[[], Any],
    aim_at: Callable[[int], Any] | None = None,
    walks: Any = None,
    *,
    jumps: bool = False,
) -> IntentArrays:
    """The motor intents of a batch of network outputs (`action`, batch x columns) for bots at `position`: move to the
    offset point, turn the view, fire, press use, and a peek (about the point `peek_point()` gives) or a pie corner
    (around the offset point) on the side asked. No reload: the network has no reload output, and the reload is the
    order's. The aim target is `aim_at(batch)`, or the idle one without it. `walks` says whose order gives them
    somewhere to go (`level0order.may_walk`; None: every bot's): the others stand still, whatever move the network
    gives. Both are functions so the caller's program computes them where it always did. With `jumps` the intents carry
    the jump key; without it they have none.

    An action with one more column than `ACTION` (the slide bit) also asks for a slide. Two more after it
    (`LEAN_CHOICES` in all) ask for a lean left and a lean right (both or neither: upright). One more after those
    (`SWITCH_CHOICES`) asks for the launcher out (set) or away (clear). Without those columns the slide is off and
    the lean and switch are left out. The gait, the crouch and the fire mode are not outputs: the motor applies them
    from the order (`mapgen.sim.level0order.gait_fields`)."""
    lean = None
    if action.shape[1] >= ACTION + LEAN_CHOICES:
        left = action[:, ACTION + 1] > CHOICE_THRESHOLD
        right = action[:, ACTION + 2] > CHOICE_THRESHOLD
        lean = jnp.where(left & ~right, LEAN_LEFT, jnp.where(right & ~left, LEAN_RIGHT, LEAN_NONE)).astype(jnp.int32)
    switch_at = ACTION + LEAN_CHOICES
    switch = action[:, switch_at] > CHOICE_THRESHOLD if action.shape[1] > switch_at else None
    batch = action.shape[0]
    point = position + action[:, :MOVE] * MOVE_SCALE
    peek, pie = action[:, GAUSSIAN + 1] > CHOICE_THRESHOLD, action[:, GAUSSIAN + 2] > CHOICE_THRESHOLD
    return idle_intents(batch)._replace(
        has_move_point=jnp.ones(batch, jnp.bool_) if walks is None else jnp.asarray(walks, jnp.bool_),
        move_point=point,
        **({} if aim_at is None else {"aim_at": aim_at(batch)}),
        view_change=(action[:, MOVE:GAUSSIAN] * VIEW_SCALE).astype(jnp.float32),
        fire=action[:, GAUSSIAN] > CHOICE_THRESHOLD,
        use=action[:, GAUSSIAN + USE] > CHOICE_THRESHOLD,
        jump=action[:, GAUSSIAN + JUMP] > CHOICE_THRESHOLD if jumps else None,
        breath=action[:, GAUSSIAN + BREATH] > CHOICE_THRESHOLD,
        primitive=jnp.where(pie, PIE_CORNER, jnp.where(peek, PEEK, NO_PRIMITIVE)).astype(jnp.int32),
        primitive_point=jnp.where(pie[:, None], point, peek_point()),
        primitive_side=jnp.where(action[:, GAUSSIAN + 3] > CHOICE_THRESHOLD, 1, -1).astype(jnp.int32),
        slide=action[:, ACTION] > CHOICE_THRESHOLD if action.shape[1] > ACTION else jnp.zeros(batch, jnp.bool_),
        lean=lean,
        switch=switch,
    )


__all__ = [
    "ACTION",
    "AMMO_SCALE",
    "ARMOUR_SEEN_FEATURES",
    "BREATH",
    "BREATH_FEATURES",
    "BREATH_SCALE",
    "CHOICES",
    "GAUSSIAN",
    "GUN_OFF_FEATURES",
    "GUN_OFF_SCALE",
    "JUMP",
    "LAUNCHER_FEATURES",
    "LEAN_CHOICES",
    "LOOKAHEAD_FEATURES",
    "MOVE",
    "NEVER_CHOSEN",
    "NEXT_LINK_FEATURES",
    "OWN_ARMOUR_FEATURES",
    "OWN_FEATURES",
    "OWN_WEAPON_FEATURES",
    "OWN_WEIGHT_FEATURES",
    "SIGHTINGS",
    "SKILLS",
    "SKILL_SCALES",
    "SWITCH_CHOICES",
    "TARGET_FEATURES",
    "USE",
    "VIEW",
    "VIEW_ERROR_FEATURES",
    "Level0Input",
    "action_intents",
    "feature_width",
    "level0_features",
    "lookahead_input",
    "next_link_input",
    "see",
    "view_error",
    "with_reserved_off",
]
