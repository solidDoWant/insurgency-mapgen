"""The level-1 action heads other than the move: their choices, masks and the intents they map to.

Each head is a categorical choice (`HEAD_SIZES`). A mask removes only the choices that are impossible, never the poor
ones: an empty enemy slot, an aim that has no point for a primitive, a reload of a full gun or with no magazine to load,
a throw the bot cannot make, a switch to an empty gun row or to the gun in hand, a fire mode its gun does not have and a
bipod or sights order without a bipod or sights. `head_masks` builds the masks of the heads
that depend only on the observation. Some masks depend on a head chosen before: the stance on the speed
(`stance_mask`), the primitive on the aim and the stance (`primitive_mask`), the hold on the primitive (`hold_mask`)
and fire on the speed (`fire_mask`). A sampler therefore
draws the heads in `CHOICE_ORDER` (`choose`, and `heads_terms` for the loss). A mask names a lasting cause only: a round
not in play and a weapon-lower zone for fire, a sprint for fire. A lowered weapon that clears within 0.2 s (a wall, a
slide, a sprint ending) is not masked: level 0 drops the round (`mapgen.sim.level0order`). `orders_from_choices` turns
choices into `mapgen.sim.level1env.HeadOrders`.

`scripted_choices` is what the scripted skills' last intents (`Observation.skill_intent`) are, written in these
heads: it is the target of behaviour cloning, and it adds no tactic of its own. The scripted policy itself sends
orders that are not active, so the skills keep playing.
"""

from __future__ import annotations

from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim.areafeatures import FEATURES
from mapgen.sim.explosive_use import BUNDLE, C4, FIRE, INCENDIARY
from mapgen.sim.jaxmotor import FIRE_WEAPON, NO_PRIMITIVE, ORDERED_FIRE_MODES, PEEK, PIE_CORNER
from mapgen.sim.level0order import sights_wanted
from mapgen.sim.level1env import SCRIPTED_URGENCY, SIGHTS_BY_RULE, URGENCIES, HeadOrders, Observation
from mapgen.sim.level1guns import FIELDS as GUN_FIELDS
from mapgen.sim.level1guns import ROWS as GUN_ROWS
from mapgen.sim.level1items import POSITION_SCALE
from mapgen.sim.level1items import SLOTS as ITEM_SLOTS
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED, WALK_SPEED

SLOTS: Final = 4  # the enemy slots the aim and throw heads can name
NEARBY: Final = 8  # the nearby areas a throw can name: the first rows of the area set
# frag, smoke, flash, launcher, charge, bundle, then the two fire kinds: indexes into
# `mapgen.sim.explosive_use.ALL_KINDS`. The launcher is behind the first three so that their choices keep their codes. A
# launcher choice is a shot, not a throw: it is aimed at the area of the target and flies
# (`mapgen.sim.launcher_flight`), so it needs no throw table and it is masked only when the bot holds no round or the
# target is not there.
# The charge (`c4`) comes after it for the same reason, then the bundle, and last the two fire kinds, a molotov and an
# AN-M14 (`FIRE_KINDS`). Each of these has its own reach (`Observation.charge_reach`, `bundle_reach`, `molotov_reach`,
# `incendiary_reach`).
THROW_KINDS: Final = (0, 1, 3, 2, 4, 5, FIRE, INCENDIARY)
LAUNCHER_KIND_INDEX: Final = THROW_KINDS.index(2)
CHARGE_KIND_INDEX: Final = THROW_KINDS.index(C4)
BUNDLE_KIND_INDEX: Final = THROW_KINDS.index(BUNDLE)
MOLOTOV_KIND_INDEX: Final = THROW_KINDS.index(FIRE)
INCENDIARY_KIND_INDEX: Final = THROW_KINDS.index(INCENDIARY)
THROW_TARGETS: Final = SLOTS + NEARBY + 1  # the last is the weapon cache of the stage
THROW_CACHE: Final = SLOTS + NEARBY
# None, then each of these to the left or the right. Level 1 orders no strafe-and-shoot: a learned level 0 has no output
# for it, and it sidesteps by itself, because it chooses its path at every step.
ORDERED_PRIMITIVES: Final = (PIE_CORNER, PEEK)
PRIMITIVES: Final = 1 + len(ORDERED_PRIMITIVES) * 2

# The choices of the charge head. Each of the last three needs the hands, so they are one head.
CHARGE_NONE, CHARGE_DETONATE, CHARGE_PLANT, CHARGE_TAKE_BACK = range(4)
HOLD_SECONDS: Final = (0.4, 1.0, 2.0, 4.0)  # how long a primitive holds its spot
# The order the heads are chosen in: a mask may read the heads before it, and none reads one after it.
CHOICE_ORDER: Final = (
    "speed",
    "stance",
    "aim",
    "fire",
    "primitive",
    "primitive_hold",
    "reload",
    "throw",
    "urgency",
    "pickup",
    "switch",
    "fire_mode",
    "bipod",
    "siderail",
    "night_vision",
    "charge",
    "sights",
    "suicide",
)
AIM_NONE, AIM_GOAL, AIM_MOVE, AIM_CACHE = 0, 1 + SLOTS, 2 + SLOTS, 3 + SLOTS  # the slots are choices 1 to SLOTS
HEAD_SIZES: Final = {
    "speed": 3,  # walk, run, sprint
    "stance": 3,  # stand, crouch, prone (only with a level 0 that carries it out)
    "aim": 4 + SLOTS,
    "fire": 2,
    "primitive": PRIMITIVES,
    "primitive_hold": len(HOLD_SECONDS),
    "reload": 2,
    "throw": 1 + len(THROW_KINDS) * THROW_TARGETS,
    "urgency": len(URGENCIES),
    # none, then one of the known-item slots (`mapgen.sim.level1items`); only with `Level1Config.contract`
    "pickup": 1 + ITEM_SLOTS,
    # keep the gun in hand, or take the gun of one of the rows (`Observation.gun_rows`); only with
    # `Level1Config.secondary_gun`
    "switch": 1 + GUN_ROWS,
    # one of `ORDERED_FIRE_MODES`; only with `Level1Config.contract`
    "fire_mode": len(ORDERED_FIRE_MODES),
    # fold the bipod, or put it down and keep it down; only with `Level1Config.contract`
    "bipod": 2,
    # the flashlight or laser of the gun off, or on; the night vision goggles off, or on; only with
    # `Level1Config.contract`
    "siderail": 2,
    "night_vision": 2,
    # nothing, set the own charge off, plant one, or take it back; only with `Level1Config.contract`
    "charge": 4,
    # keep the sights down, or raise them and keep them up; only with `Level1Config.contract`
    "sights": 2,
    # live, or press the console command that kills the bot itself (`mapgen.sim.suicide`); only with
    # `Level1Config.contract`
    "suicide": 2,
}
IN_HAND: Final = GUN_FIELDS.index("in_hand")
PICKUP_NONE: Final = 0  # the index of "none" in the pickup head; slot k is choice 1 + k
# Whether a pickup order can take an item. No level presses use yet, so an ordered bot walks to the item and gets
# nothing; until one does, the head may only choose "none", or a policy would learn that pickups are worth nothing.
PICKUPS_PLAYED: bool = False
RUN: Final = 1  # the index of "run" in the speed head
SPRINT: Final = 2  # the index of "sprint" in the speed head
PRONE: Final = 2  # the index of "prone" in the stance head
_REL = FEATURES.index("rel_x")
_REACH = FEATURES.index("throw_reach")
_POINT_TOLERANCE: Final = 8.0  # world units: an aim point this near an enemy slot is that slot
_UNITS: Final = 128.0  # `mapgen.sim.areafeatures.UNITS`: the scale of the relative centre


class Choices(NamedTuple):
    """One choice of each head for every learner (R x L, int)."""

    speed: Any
    stance: Any
    aim: Any
    fire: Any
    primitive: Any
    primitive_hold: Any
    reload: Any
    throw: Any
    urgency: Any
    pickup: Any = None  # with the pickup head (`Level1Config.contract`), else None
    switch: Any = None  # with the switch head (`Level1Config.secondary_gun`), else None
    fire_mode: Any = None  # with the fire-mode head (`Level1Config.contract`), else None
    bipod: Any = None  # with the bipod head (`Level1Config.contract`), else None
    siderail: Any = None  # with the light heads (`Level1Config.contract`), else None
    night_vision: Any = None  # as `siderail`
    charge: Any = None  # with the charge head (`Level1Config.contract`), else None
    sights: Any = None  # with the sights head (`Level1Config.contract`), else None
    suicide: Any = None  # with the suicide head (`Level1Config.contract`), else None


def _slots(x: Any) -> Any:
    """The last axis padded or cut to `SLOTS`."""
    pad = SLOTS - x.shape[-1]
    if pad > 0:
        return jnp.concatenate([x, jnp.zeros((*x.shape[:-1], pad), x.dtype)], axis=-1)
    return x[..., :SLOTS]


def slot_points(obs: Observation) -> Any:
    """R x L x SLOTS x 3: the relative position of each enemy slot (0 in an empty slot)."""
    pos = jnp.asarray(obs.enemy_position, jnp.float32)
    pad = SLOTS - pos.shape[-2]
    if pad > 0:
        pos = jnp.concatenate([pos, jnp.zeros((*pos.shape[:-2], pad, 3), pos.dtype)], axis=-2)
    return pos[..., :SLOTS, :]


def row_points(obs: Observation) -> Any:
    """R x L x rows x 3: the centre of each area row relative to the bot's position (the same origin as
    `slot_points`). The `rel_*` columns are relative to the centre of the bot's own area; `area_offset` converts."""
    centres = jnp.asarray(obs.area_features)[..., _REL : _REL + 3] * _UNITS
    return centres - jnp.asarray(obs.area_offset, jnp.float32)[..., None, :]


def slot_rows(obs: Observation) -> Any:
    """R x L x SLOTS: the area row nearest each enemy slot's place (row 0 where nothing is there)."""
    centres = row_points(obs)  # R x L x rows x 3
    gap = jnp.linalg.norm(centres[..., None, :, :] - slot_points(obs)[..., :, None, :], axis=-1)
    gap = jnp.where(jnp.asarray(obs.area_mask)[..., None, :], gap, jnp.inf)
    return jnp.argmin(gap, axis=-1)


def _target_rows(obs: Observation) -> Any:
    """R x L x (THROW_TARGETS - 1): the area row of each throw target but the cache (enemy slots, then the nearby
    rows)."""
    rows = jnp.asarray(obs.area_features).shape[-2]
    near = jnp.broadcast_to(jnp.arange(NEARBY), (*jnp.asarray(obs.alive).shape, NEARBY))
    return jnp.concatenate([slot_rows(obs), jnp.minimum(near, max(rows - 1, 0))], axis=-1)


def cache_stands(obs: Observation) -> Any:
    """R x L: the stage has a weapon cache that is not destroyed."""
    shape = jnp.asarray(obs.alive).shape
    stands = False if obs.cache_stands is None else jnp.asarray(obs.cache_stands, jnp.bool_)[:, None]
    return jnp.broadcast_to(stands, shape)


def _target_areas(obs: Observation) -> Any:
    """R x L x THROW_TARGETS: the nav area of each throw target."""
    rows = _target_rows(obs)
    areas = jnp.take_along_axis(jnp.asarray(obs.area_ids), rows, axis=-1)
    cache = -1 if obs.cache_area is None else jnp.asarray(obs.cache_area, areas.dtype)[:, None, None]
    return jnp.concatenate([areas, jnp.broadcast_to(cache, (*areas.shape[:-1], 1)).astype(areas.dtype)], axis=-1)


def _target_points(obs: Observation, rel: Any) -> Any:
    """R x L x THROW_TARGETS x 3: where a launcher shot at each throw target is aimed, relative to the bot: at the
    enemy, the middle of the nearby area (`rel`: the points of the area rows) or the middle of the weapon cache."""
    near = jnp.take_along_axis(rel, _target_rows(obs)[..., SLOTS:, None], axis=-2)
    shape = (*near.shape[:-2], 1, 3)
    cache = jnp.zeros(shape) if obs.cache_position is None else jnp.asarray(obs.cache_position)[..., None, :]
    return jnp.concatenate([slot_points(obs), near, jnp.broadcast_to(cache, shape)], axis=-2).astype(jnp.float32)


def _target_reached(obs: Observation) -> Any:
    """R x L x THROW_TARGETS: the throw table reaches the area of the target."""
    rows = _target_rows(obs)
    features = jnp.asarray(obs.area_features)
    reached = jnp.take_along_axis(features[..., _REACH], rows, axis=-1) > 0.5
    shape = rows.shape[:-1]
    cache = jnp.zeros(shape, jnp.bool_) if obs.cache_reach is None else jnp.asarray(obs.cache_reach, jnp.bool_)
    return jnp.concatenate([reached, cache[..., None]], axis=-1)


def _kind_reached(obs: Observation, kind_index: int) -> Any:
    """R x L x THROW_TARGETS: an explosive of `THROW_KINDS[kind_index]` gets from the bot to the area of the target."""
    if kind_index == LAUNCHER_KIND_INDEX:
        return True
    own = {
        CHARGE_KIND_INDEX: obs.charge_reach,
        BUNDLE_KIND_INDEX: obs.bundle_reach,
        MOLOTOV_KIND_INDEX: obs.molotov_reach,
        INCENDIARY_KIND_INDEX: obs.incendiary_reach,
    }
    if kind_index not in own:
        return _target_reached(obs)
    if own[kind_index] is None:
        return False
    reach = jnp.asarray(own[kind_index], jnp.bool_)  # the last column is the weapon cache
    return jnp.concatenate([jnp.take_along_axis(reach, _target_rows(obs), axis=-1), reach[..., -1:]], axis=-1)


def _target_exists(obs: Observation) -> Any:
    """R x L x THROW_TARGETS: the target is a real area, known when it is an enemy slot."""
    rows = _target_rows(obs)
    features = jnp.asarray(obs.area_features)
    real = jnp.take_along_axis(jnp.asarray(obs.area_mask), rows, axis=-1)
    known = jnp.concatenate(
        [_slots(jnp.asarray(obs.enemy_known, jnp.bool_)), jnp.ones((*rows.shape[:-1], NEARBY), jnp.bool_)], axis=-1
    )
    near_exists = jnp.concatenate(
        [
            jnp.ones((*rows.shape[:-1], SLOTS), jnp.bool_),
            jnp.broadcast_to(jnp.arange(NEARBY) < features.shape[-2], (*rows.shape[:-1], NEARBY)),
        ],
        axis=-1,
    )
    return jnp.concatenate([real & known & near_exists, cache_stands(obs)[..., None]], axis=-1)


def _fire_lasting(obs: Observation, shape: tuple[int, ...]) -> Any:
    """R x L x 2: fire is impossible for a lasting cause: the round is not in play, or the bot stands in a weapon-lower
    zone. Each reads the observation's own-state fields and is not a cause when they are absent."""
    ok = jnp.ones(shape, jnp.bool_)
    if obs.round_in_play is not None:
        ok = ok & jnp.asarray(obs.round_in_play, jnp.bool_)
    if obs.in_weapon_lower_zone is not None:
        ok = ok & ~jnp.asarray(obs.in_weapon_lower_zone, jnp.bool_)
    return jnp.stack([jnp.ones(shape, jnp.bool_), ok], axis=-1)


def fire_mask(mask: Any, speed: Any) -> Any:
    """`mask` (R x L x 2, the fire head's) with the choice to fire removed when the speed chosen is a sprint: a
    sprinting weapon is lowered (`allow_sprint_shoot` is 0)."""
    return mask & ~((jnp.asarray(speed) == SPRINT)[..., None] & (jnp.arange(2) == 1))


def stance_mask(mask: Any, speed: Any) -> Any:
    """`mask` (R x L x 3, the stance head's) with prone removed when the speed chosen is a sprint: a prone player only
    crawls."""
    return mask & ~((jnp.asarray(speed) == SPRINT)[..., None] & (jnp.arange(HEAD_SIZES["stance"]) == PRONE))


def _speed_mask(obs: Observation, shape: tuple[int, ...]) -> Any:
    """R x L x 3: walk, run and sprint are always open. The game lets a player sprint on an empty stamina bar."""
    del obs
    return jnp.ones((*shape, 3), jnp.bool_)


def hold_mask(primitive: Any) -> Any:
    """R x L x holds: a hold needs a primitive, so only the first hold is possible when the primitive is none."""
    on = jnp.asarray(primitive) > 0
    first = jnp.arange(len(HOLD_SECONDS)) == 0
    return jnp.where(on[..., None], True, first)


def pickup_mask(item_known: Any, item_not_found: Any = None) -> Any:
    """R x L x (1 + items): a pickup head's choices, "none" then each item slot, with an empty slot (`item_known`
    false, R x L x items) removed. A slot marked `not found` (`item_not_found`, R x L x items) is removed too: the
    decision that reads the mark removes the slot (`mapgen.sim.level1items.KnownItems.decide`), so it names no item
    to pick up."""
    known = jnp.asarray(item_known, jnp.bool_)
    if item_not_found is not None:
        known = known & ~(jnp.asarray(item_not_found) > 0.5)
    return jnp.concatenate([jnp.ones((*known.shape[:-1], 1), jnp.bool_), known], axis=-1)


def _pickup_head_mask(obs: Observation, shape: tuple[int, ...]) -> Any:
    """R x L x (1 + items): the pickup head's mask; only "none" with no known items in the observation, and while no
    level takes the item (`PICKUPS_PLAYED`)."""
    if obs.item_known is None or not PICKUPS_PLAYED:
        return jnp.broadcast_to(jnp.arange(HEAD_SIZES["pickup"]) == PICKUP_NONE, (*shape, HEAD_SIZES["pickup"]))
    return pickup_mask(obs.item_known, obs.item_not_found)


def switch_mask(obs: Observation, shape: tuple[int, ...]) -> Any:
    """R x L x (1 + gun rows): the switch head's choices, "keep" then each gun row, with the empty rows and the gun in
    hand removed; only "keep" with no gun rows in the observation."""
    if obs.gun_rows is None:
        return jnp.broadcast_to(jnp.arange(HEAD_SIZES["switch"]) == 0, (*shape, HEAD_SIZES["switch"]))
    in_hand = jnp.asarray(obs.gun_rows)[..., IN_HAND] > 0.5
    return jnp.concatenate([jnp.ones((*shape, 1), jnp.bool_), jnp.asarray(obs.gun_mask, jnp.bool_) & ~in_hand], axis=-1)


def _switch_place(obs: Observation, choice: Any, shape: tuple[int, ...]) -> Any:
    """R x L: the place in the gun list of the row that the switch head chose, -1 for "keep"."""
    if choice is None or obs.gun_place is None:
        return jnp.full(shape, -1, jnp.int32)
    row = jnp.asarray(choice, jnp.int32) - 1
    place = jnp.take_along_axis(jnp.asarray(obs.gun_place), jnp.maximum(row, 0)[..., None], axis=-1)[..., 0]
    return jnp.where(row >= 0, place, -1).astype(jnp.int32)


def _has_mask(has: Any) -> Any:
    """R x L x 2: "no" is always possible, "yes" only where the bot has what it needs (`has`, R x L)."""
    has = jnp.asarray(has, jnp.bool_)
    return jnp.stack([jnp.ones(has.shape, jnp.bool_), has], axis=-1)


def _charge_mask(obs: Observation, none: Any) -> Any:
    """R x L x 4: nothing, set the charge off, plant one, take the lying one back. `none` (R x L) is false."""
    lies = none if obs.own_charge is None else jnp.asarray(obs.own_charge, jnp.bool_)
    plants = none if obs.own_plant is None else jnp.asarray(obs.own_plant, jnp.bool_)
    return jnp.stack([jnp.ones_like(lies), lies, plants, lies], axis=-1)


def _gun_masks(obs: Observation, shape: tuple[int, ...]) -> dict[str, Any]:
    """The masks of the fire-mode head (R x L x modes), of the bipod, light and sights heads (R x L x 2) and of the
    charge head (R x L x 4): the modes the gun in hand has, a switch only for what the bot has, the trigger and taking
    the charge back only while its charge lies, and planting only at a surface with a charge in the kit. Without these
    fields in the observation only the first choice is possible.

    To plant and to take back win over the aim, the fire, the sights, the reload, the throw, the primitive, the pickup
    and the move of the same decision (`mapgen.sim.level0order.with_charge`). Those heads stay open, and their choice
    does not count."""
    first = jnp.broadcast_to(jnp.arange(len(ORDERED_FIRE_MODES)) == 0, (*shape, len(ORDERED_FIRE_MODES)))
    none = jnp.zeros(shape, jnp.bool_)
    lights = None if obs.own_lights is None else jnp.asarray(obs.own_lights) > 0.0  # `weaponlights.OWN_FIELDS`
    return {
        "fire_mode": first if obs.gun_modes is None else jnp.asarray(obs.gun_modes, jnp.bool_),
        # A choice that needs something the bot may not have.
        "bipod": _has_mask(none if obs.has_bipod is None else obs.has_bipod),
        "siderail": _has_mask(none if lights is None else lights[..., 0] | lights[..., 1]),
        "night_vision": _has_mask(none if lights is None else lights[..., 3]),
        "sights": _has_mask(none if obs.has_sights is None else obs.has_sights),
        "charge": _charge_mask(obs, none),
        # Always open: the game takes the command of every living player.
        "suicide": _has_mask(~none),
    }


def head_masks(obs: Observation) -> dict[str, Any]:
    """The masks (R x L x choices, true for a possible choice) of every head but the primitive's.

    Needs `obs.explosives_held` and `obs.magazine_capacity` (set with `Level1Config.heads`)."""
    if obs.explosives_held is None or obs.magazine_capacity is None:
        raise ValueError("the observation has no explosives_held or magazine_capacity: turn Level1Config.heads on")
    shape = jnp.asarray(obs.alive).shape
    true = jnp.ones

    def full(n: int) -> Any:
        return true((*shape, n), jnp.bool_)

    yes = true((*shape, 1), jnp.bool_)
    can_prone = jnp.zeros(shape, jnp.bool_) if obs.can_prone is None else jnp.asarray(obs.can_prone, jnp.bool_)
    aim = jnp.concatenate(
        [
            yes,
            _slots(jnp.asarray(obs.enemy_known, jnp.bool_)),
            true((*shape, 2), jnp.bool_),
            cache_stands(obs)[..., None],
        ],
        axis=-1,
    )
    can_load = (jnp.asarray(obs.ammo) < jnp.asarray(obs.magazine_capacity)) & (jnp.asarray(obs.magazines) > 0)
    reload = jnp.stack([jnp.ones(shape, jnp.bool_), can_load], axis=-1)
    held = jnp.stack([jnp.asarray(obs.explosives_held)[..., k] > 0 for k in THROW_KINDS], axis=-1)  # R x L x kinds
    exists = _target_exists(obs)  # R x L x targets
    # A hand throw needs the throw table to reach the target, and a charge its own; a launcher shot needs none.
    reached = jnp.stack(
        [exists & _kind_reached(obs, k) for k in range(len(THROW_KINDS))],
        axis=-2,
    )  # R x L x kinds x targets
    throw = (held[..., :, None] & reached).reshape(*shape, -1)
    return {
        "speed": _speed_mask(obs, shape),
        "stance": jnp.concatenate([full(PRONE), can_prone[..., None]], axis=-1),
        "aim": aim,
        "fire": _fire_lasting(obs, shape),
        "primitive_hold": full(HEAD_SIZES["primitive_hold"]),
        "reload": reload,
        "throw": jnp.concatenate([yes, throw], axis=-1),
        "urgency": full(HEAD_SIZES["urgency"]),
        "pickup": _pickup_head_mask(obs, shape),
        "switch": switch_mask(obs, shape),
        **_gun_masks(obs, shape),
    }


def primitive_mask(aim: Any, stance: Any = 0) -> Any:
    """R x L x PRIMITIVES: a primitive needs an aim point and a bot on its feet, so only "none" is possible when the aim
    is none or the stance is prone: a prone player cannot lean, and level 0 does not practise a crawl round a corner."""
    can = (jnp.asarray(aim) != AIM_NONE) & (jnp.asarray(stance) != PRONE)
    none = jnp.arange(PRIMITIVES) == 0
    return jnp.where(can[..., None], True, none)


# Compiled as a whole, like `orders_from_choices`: a game loop calls both at every decision step, and one operation at a
# time they take about 15 times as long.
@jax.jit
def scripted_choices(obs: Observation) -> Choices:
    """The scripted skills' last intents as a choice of each head (see the module docstring)."""
    if obs.skill_intent is None or obs.skill_aim_slot is None or obs.area_offset is None:
        raise ValueError("the observation has no skill_intent: turn Level1Config.heads on")
    intent = obs.skill_intent
    shape = jnp.asarray(obs.alive).shape
    zero = jnp.zeros(shape, jnp.int32)
    speed = jnp.asarray(intent.speed, jnp.float32)
    run = jnp.isnan(speed) | (speed >= (RUN_SPEED + WALK_SPEED) / 2)
    slot = jnp.asarray(obs.skill_aim_slot)
    # An aim point is the enemy slot standing there, else the move direction.
    gap = jnp.linalg.norm(
        (jnp.asarray(intent.aim_point) - jnp.asarray(obs.position, jnp.float32))[..., None, :] - slot_points(obs),
        axis=-1,
    )
    near = jnp.argmin(jnp.where(_slots(jnp.asarray(obs.enemy_known, jnp.bool_)), gap, jnp.inf), axis=-1)
    at_slot = (
        jnp.take_along_axis(
            jnp.where(_slots(jnp.asarray(obs.enemy_known, jnp.bool_)), gap, jnp.inf), near[..., None], axis=-1
        )[..., 0]
        < _POINT_TOLERANCE
    )
    pointed = jnp.asarray(intent.has_aim_point, jnp.bool_)
    aim = jnp.where(slot >= 0, 1 + slot, jnp.where(pointed, jnp.where(at_slot, 1 + near, AIM_MOVE), AIM_NONE))
    # A primitive that level 1 cannot order is no choice of the head, so it reads as none.
    is_kind = jnp.asarray(intent.primitive, jnp.int32)[..., None] == jnp.asarray(ORDERED_PRIMITIVES)
    on, kind_row = is_kind.any(axis=-1), jnp.argmax(is_kind, axis=-1)
    aim = jnp.where(on & (aim == AIM_NONE), AIM_MOVE, aim)
    side = jnp.asarray(intent.primitive_side, jnp.int32)
    primitive_choice = jnp.where(on, 1 + 2 * kind_row + (side > 0), 0)
    kinds = jnp.asarray(THROW_KINDS, jnp.int32)
    throw_kind = jnp.asarray(intent.throw_kind, jnp.int32)
    kind_index = jnp.argmax(kinds == throw_kind[..., None], axis=-1)
    in_kinds = (kinds == throw_kind[..., None]).any(axis=-1)
    target_areas = _target_areas(obs)
    target = jnp.argmax(target_areas == jnp.asarray(intent.throw_area, jnp.int32)[..., None], axis=-1)
    thrown = in_kinds & (target_areas == jnp.asarray(intent.throw_area, jnp.int32)[..., None]).any(axis=-1)
    return Choices(
        speed=jnp.where(run, RUN, 0).astype(jnp.int32),
        stance=jnp.asarray(intent.crouch, jnp.int32),  # the skills never lie down
        aim=aim.astype(jnp.int32),
        fire=(jnp.asarray(intent.fire, bool) & _fire_lasting(obs, shape)[..., 1]).astype(jnp.int32),
        primitive=primitive_choice.astype(jnp.int32),
        primitive_hold=zero,
        reload=jnp.asarray(intent.reload, jnp.int32),
        throw=jnp.where(thrown, 1 + kind_index * THROW_TARGETS + target, 0).astype(jnp.int32),
        urgency=zero + URGENCIES.index(SCRIPTED_URGENCY),
        pickup=zero + PICKUP_NONE,
        switch=zero,
        fire_mode=zero,
        bipod=zero,
        siderail=zero,
        night_vision=zero,
        charge=zero,
        suicide=zero,
        sights=zero if obs.has_sights is None else (sights_wanted(intent) & obs.has_sights).astype(jnp.int32),
    )


@jax.jit
def orders_from_choices(obs: Observation, choices: Choices, move_row: Any) -> HeadOrders:
    """The intents of the choices. `move_row` (R x L) is the row of the area set the move head chose: the "move
    direction" aim points at it, and the "goal point" aim at the row of the goal area."""
    position = jnp.asarray(obs.position, jnp.float32)
    rel = row_points(obs)  # R x L x rows x 3
    aim = jnp.asarray(choices.aim)
    slot = jnp.clip(aim - 1, 0, SLOTS - 1)
    slot_point = jnp.take_along_axis(slot_points(obs), slot[..., None, None], axis=-2)[..., 0, :]
    goal_row = jnp.argmax(
        (jnp.asarray(obs.area_ids) == jnp.asarray(obs.goal_area)[..., None]) & jnp.asarray(obs.area_mask), axis=-1
    )
    goal_has = ((jnp.asarray(obs.area_ids) == jnp.asarray(obs.goal_area)[..., None]) & jnp.asarray(obs.area_mask)).any(
        axis=-1
    )
    goal_point = jnp.take_along_axis(rel, goal_row[..., None, None], axis=-2)[..., 0, :]
    move_point = jnp.take_along_axis(rel, jnp.asarray(move_row)[..., None, None], axis=-2)[..., 0, :]
    in_slot = (aim >= 1) & (aim <= SLOTS)
    in_sight = jnp.take_along_axis(_slots(jnp.asarray(obs.enemy_in_sight, jnp.bool_)), slot[..., None], axis=-1)[..., 0]
    relative = jnp.where(
        in_slot[..., None], slot_point, jnp.where((aim == AIM_GOAL)[..., None], goal_point, move_point)
    )
    if obs.cache_position is not None:
        relative = jnp.where((aim == AIM_CACHE)[..., None], jnp.asarray(obs.cache_position, jnp.float32), relative)
    has_point = (aim != AIM_NONE) & ~((aim == AIM_GOAL) & ~goal_has) & ~((aim == AIM_CACHE) & ~cache_stands(obs))
    primitive = jnp.asarray(choices.primitive)
    on = primitive > 0
    kind = jnp.where(on, jnp.asarray(ORDERED_PRIMITIVES)[jnp.maximum(primitive - 1, 0) // 2], NO_PRIMITIVE)
    side = jnp.where((primitive - 1) % 2 == 0, -1, 1)
    throw = jnp.asarray(choices.throw)
    code = jnp.maximum(throw - 1, 0)
    kind_index = code // THROW_TARGETS
    target = code % THROW_TARGETS
    area = jnp.take_along_axis(_target_areas(obs), target[..., None], axis=-1)[..., 0]
    thrown = throw > 0
    # A launcher is aimed and fired like a gun, so its order aims at its own target and fires, whatever the aim, fire
    # and speed heads chose: at the enemy when the bot sees it, else at the point.
    launches = thrown & (kind_index == LAUNCHER_KIND_INDEX)
    enemy = target < SLOTS
    shot_slot = jnp.clip(target, 0, SLOTS - 1)
    shot_point = jnp.take_along_axis(_target_points(obs, rel), target[..., None, None], axis=-2)[..., 0, :]
    seen = jnp.take_along_axis(_slots(jnp.asarray(obs.enemy_in_sight, jnp.bool_)), shot_slot[..., None], axis=-1)
    slot = jnp.where(launches, shot_slot, slot)
    in_slot, in_sight = jnp.where(launches, enemy, in_slot), jnp.where(launches, seen[..., 0], in_sight)
    has_point = has_point | launches
    relative = jnp.where(launches[..., None], shot_point, relative)
    speed_choice = jnp.asarray(choices.speed)
    speed_choice = jnp.where(launches & (speed_choice == SPRINT), RUN, speed_choice)
    prone = (jnp.asarray(choices.stance) == PRONE) & (speed_choice != SPRINT)
    kinds = jnp.asarray(THROW_KINDS, jnp.int32)
    charge = jnp.zeros(aim.shape, jnp.int32) if choices.charge is None else choices.charge
    orders = HeadOrders(
        speed=jnp.where(
            speed_choice == SPRINT, SPRINT_SPEED, jnp.where(speed_choice == RUN, RUN_SPEED, WALK_SPEED)
        ).astype(jnp.float32),
        crouch=jnp.asarray(choices.stance) == 1,
        prone=prone,
        aim_slot=jnp.where(in_slot & in_sight, slot, -1).astype(jnp.int32),
        aim_agent=jnp.full(aim.shape, -1, jnp.int32),
        has_aim_point=has_point,
        aim_point=jnp.where(has_point[..., None], position + relative, 0.0).astype(jnp.float32),
        fire=launches | ((jnp.asarray(choices.fire) == 1) & (speed_choice != SPRINT)),
        primitive_hold=jnp.asarray(HOLD_SECONDS, jnp.float32)[jnp.asarray(choices.primitive_hold)],
        primitive=jnp.where(has_point & ~prone, kind, NO_PRIMITIVE).astype(jnp.int32),
        primitive_side=side.astype(jnp.int32),
        reload=jnp.asarray(choices.reload) == 1,
        throw_kind=jnp.where(thrown, kinds[kind_index], -1).astype(jnp.int32),
        throw_area=jnp.where(thrown, area, -1).astype(jnp.int32),
        active=jnp.ones(aim.shape, jnp.bool_),
        throw_only=jnp.zeros(aim.shape, jnp.bool_),
        switch_to=_switch_place(obs, choices.switch, aim.shape),
        bipod=jnp.zeros(aim.shape, jnp.bool_) if choices.bipod is None else jnp.asarray(choices.bipod) == 1,
        siderail=None if choices.siderail is None else jnp.asarray(choices.siderail) == 1,
        night_vision=None if choices.night_vision is None else jnp.asarray(choices.night_vision) == 1,
        suicide=None if choices.suicide is None else jnp.asarray(choices.suicide) == 1,
        # A bot that has no such choice follows the rule.
        sights=jnp.full(aim.shape, SIGHTS_BY_RULE, jnp.int32)
        if choices.sights is None or obs.has_sights is None
        else jnp.where(obs.has_sights, jnp.asarray(choices.sights, jnp.int32), SIGHTS_BY_RULE),
        detonate=jnp.asarray(charge) == CHARGE_DETONATE,
        plant=jnp.asarray(charge) == CHARGE_PLANT,
        take_back=jnp.asarray(charge) == CHARGE_TAKE_BACK,
        fire_mode=jnp.full(aim.shape, FIRE_WEAPON, jnp.int32)
        if choices.fire_mode is None
        else jnp.asarray(ORDERED_FIRE_MODES, jnp.int32)[jnp.asarray(choices.fire_mode)],
    )
    if obs.item_known is None:
        return orders
    return orders._replace(**_pickup_orders(obs, choices.pickup, position))


def _pickup_orders(obs: Observation, choice: Any, position: Any) -> dict[str, Any]:
    """The pickup fields of `HeadOrders` for the pickup head's `choice` (R x L; None is "none"): the slot named
    (-1 for none or an empty slot), whether there is a pickup, and the world point where the bot last saw the
    item."""
    known = jnp.asarray(obs.item_known, jnp.bool_)
    choice = jnp.full(known.shape[:-1], PICKUP_NONE, jnp.int32) if choice is None else jnp.asarray(choice, jnp.int32)
    slot = jnp.clip(choice - 1, 0, ITEM_SLOTS - 1)
    named = (choice != PICKUP_NONE) & jnp.take_along_axis(known, slot[..., None], axis=-1)[..., 0]
    relative = jnp.take_along_axis(jnp.asarray(obs.item_position, jnp.float32), slot[..., None, None], axis=-2)[
        ..., 0, :
    ]
    return {
        "pickup_slot": jnp.where(named, slot, -1).astype(jnp.int32),
        "has_pickup": named,
        "pickup_point": jnp.where(named[..., None], position + relative * POSITION_SCALE, 0.0).astype(jnp.float32),
    }


MASKED_LOGIT: Final = -1e9


def masked(logits: Any, mask: Any) -> Any:
    """`logits` with the impossible choices pushed to `MASKED_LOGIT`."""
    return jnp.where(mask, logits, MASKED_LOGIT)


def head_logits(obs: Observation, logits: dict[str, Any], chosen: dict[str, Any] | None = None) -> dict[str, Any]:
    """The logits of every head, masked. The masks that follow another head (the stance's and fire's after the
    speed, the primitive's after the aim and the stance, the hold's after the primitive) use `chosen`, the choices
    already made by head name; a head not in it is taken as its greedy choice under its own mask."""
    masks = head_masks(obs)
    out = {name: masked(logits[name], mask) for name, mask in masks.items() if name in logits}
    chosen = dict(chosen or {})
    for name in ("speed", "aim"):
        chosen.setdefault(name, jnp.argmax(out[name], axis=-1))
    if "stance" in logits:
        out["stance"] = masked(logits["stance"], stance_mask(masks["stance"], chosen["speed"]))
        chosen.setdefault("stance", jnp.argmax(out["stance"], axis=-1))
    if "fire" in logits:
        out["fire"] = masked(logits["fire"], fire_mask(masks["fire"], chosen["speed"]))
    out["primitive"] = masked(logits["primitive"], primitive_mask(chosen["aim"], chosen.get("stance", 0)))
    primitive = chosen.get("primitive", jnp.argmax(out["primitive"], axis=-1))
    if "primitive_hold" in logits:
        out["primitive_hold"] = masked(logits["primitive_hold"], hold_mask(primitive))
    return out


def choose(obs: Observation, logits: dict[str, Any], key: Any = None) -> Choices:
    """One choice of each head: the best-scoring one, or a sample when `key` is given. The heads are chosen in
    `CHOICE_ORDER`, because a later head's mask depends on an earlier one's choice."""
    import jax  # noqa: PLC0415

    def pick(scores: Any, k: int) -> Any:
        if key is None:
            return jnp.argmax(scores, axis=-1)
        return jax.random.categorical(jax.random.fold_in(key, k), scores, axis=-1)

    picked: dict[str, Any] = {}
    for name in CHOICE_ORDER:
        if name not in logits:
            continue
        scores = head_logits(obs, logits, picked)
        picked[name] = pick(scores[name], HEAD_NAMES.index(name)).astype(jnp.int32)
    shape = jnp.asarray(obs.alive).shape
    picked.setdefault("urgency", jnp.full(shape, URGENCIES.index(SCRIPTED_URGENCY), jnp.int32))
    picked.setdefault("primitive_hold", jnp.zeros(shape, jnp.int32))
    picked.setdefault("pickup", jnp.full(shape, PICKUP_NONE, jnp.int32))
    for name in ("switch", "fire_mode", "bipod", "siderail", "night_vision", "charge", "sights", "suicide"):
        picked.setdefault(name, jnp.zeros(shape, jnp.int32))
    return Choices(**picked)


HEAD_NAMES: Final = tuple(HEAD_SIZES)
_OFFSETS: Final = {n: sum(HEAD_SIZES[m] for m in HEAD_NAMES[:i]) for i, n in enumerate(HEAD_NAMES)}


def pack_choices(c: Choices) -> Any:
    """R x L x len(HEAD_NAMES): the choices side by side, in the order of `HEAD_SIZES`."""
    shape = jnp.asarray(c.aim).shape
    return jnp.stack(
        [
            jnp.zeros(shape, jnp.int32) if getattr(c, n) is None else jnp.asarray(getattr(c, n), jnp.int32)
            for n in HEAD_NAMES
        ],
        axis=-1,
    )


def pack_masks(masks: dict[str, Any]) -> Any:
    """R x L x sum(HEAD_SIZES): the masks of `head_masks` side by side, with the primitive's all true (its real mask
    follows the aim, see `heads_terms`; so do the hold's, and the stance's and fire's under a sprint)."""
    shape = masks["aim"].shape[:-1]
    full = {**masks, "primitive": jnp.ones((*shape, PRIMITIVES), jnp.bool_)}
    return jnp.concatenate([full[n] for n in HEAD_NAMES], axis=-1)


class HeadTerms(NamedTuple):
    """What a loss needs of the heads for the choices made: R x L arrays."""

    log_prob: Any  # the sum over the heads of the log probability of the choice
    entropy: Any  # the sum over the heads of the entropy under the mask
    throw_entropy: Any
    nll: dict[str, Any]  # each head's negative log probability of its choice


def heads_terms(logits: dict[str, Any], choice: Any, mask: Any) -> HeadTerms:
    """The log probability and entropy of the packed `choice` under the heads' `logits`, with the packed `mask`
    (and the masks that follow another head from the choices made)."""
    import jax  # noqa: PLC0415

    aim = choice[..., HEAD_NAMES.index("aim")]
    speed = choice[..., HEAD_NAMES.index("speed")]
    stance = choice[..., HEAD_NAMES.index("stance")]
    primitive = choice[..., HEAD_NAMES.index("primitive")]
    log_prob = jnp.zeros(aim.shape, jnp.float32)
    entropy = jnp.zeros(aim.shape, jnp.float32)
    throw_entropy = jnp.zeros(aim.shape, jnp.float32)
    nll = {}
    for name in HEAD_NAMES:
        if name not in logits:
            continue
        allowed = mask[..., _OFFSETS[name] : _OFFSETS[name] + HEAD_SIZES[name]]
        if name == "primitive":
            allowed = allowed & primitive_mask(aim, stance)
        elif name == "stance":
            allowed = stance_mask(allowed, speed)
        elif name == "primitive_hold":
            allowed = allowed & hold_mask(primitive)
        elif name == "fire":
            allowed = fire_mask(allowed, speed)
        scores = masked(logits[name], allowed)
        logp_all = jax.nn.log_softmax(scores, axis=-1)
        taken = jnp.take_along_axis(logp_all, choice[..., HEAD_NAMES.index(name), None], axis=-1)[..., 0]
        h = -jnp.where(allowed, jnp.exp(logp_all) * logp_all, 0.0).sum(-1)
        nll[name] = -taken
        log_prob = log_prob + taken
        entropy = entropy + h
        if name == "throw":
            throw_entropy = h
    return HeadTerms(log_prob, entropy, throw_entropy, nll)


def urgency_values(choice: Any) -> Any:
    """The urgency of each urgency choice."""
    return jnp.asarray(URGENCIES, jnp.float32)[choice]


__all__ = [
    "AIM_CACHE",
    "AIM_GOAL",
    "AIM_MOVE",
    "AIM_NONE",
    "CHARGE_DETONATE",
    "CHARGE_NONE",
    "CHARGE_PLANT",
    "CHARGE_TAKE_BACK",
    "CHOICE_ORDER",
    "HEAD_NAMES",
    "HEAD_SIZES",
    "HOLD_SECONDS",
    "MASKED_LOGIT",
    "NEARBY",
    "ORDERED_FIRE_MODES",
    "ORDERED_PRIMITIVES",
    "PICKUP_NONE",
    "PRIMITIVES",
    "PRONE",
    "RUN",
    "SLOTS",
    "SPRINT",
    "THROW_CACHE",
    "THROW_KINDS",
    "THROW_TARGETS",
    "Choices",
    "HeadTerms",
    "choose",
    "fire_mask",
    "head_logits",
    "head_masks",
    "heads_terms",
    "hold_mask",
    "masked",
    "orders_from_choices",
    "pack_choices",
    "pack_masks",
    "pickup_mask",
    "primitive_mask",
    "row_points",
    "scripted_choices",
    "slot_points",
    "slot_rows",
    "stance_mask",
    "switch_mask",
    "urgency_values",
]
