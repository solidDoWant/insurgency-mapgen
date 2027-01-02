"""A model trained in `mapgen.sim.core` for the puppets: load it, make its inputs, read its outputs.

The inputs come from core's own function. This module only turns what the plugin reports into core's `SimState`, one
batch row per puppet, because each puppet knows other things. Slot 0 of a row is the puppet, the other slots are the
enemies and the teammates that it knows of. `BODY_INPUTS` to `TEAMMATE_INPUTS` and `CORE_OUTPUTS` name each number of
the model and say what the plugin lacks.
`tests/sim/test_core_policy.py` compares both with core.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache, partial
from pathlib import Path
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from mapgen.build.puppet_throw import ORDNANCE, REFUSED_AFTER, HandIntent
from mapgen.sim import weapon_switch
from mapgen.sim.constants import TICK
from mapgen.sim.core import checkpoint as core_checkpoint
from mapgen.sim.core._movement_constants import CRAWL_LOWER_SECONDS, MAX_VIEW_PITCH
from mapgen.sim.core.adapters import (
    ACTION_LAYOUT_VERSION,
    COMMANDER_TEAMMATE_STRIDE,
    FLAT_ACTION_DIM,
    LEGACY_ACTION_LAYOUT_VERSION,
    LEGACY_V2_ACTION_LAYOUT_VERSION,
    LEGACY_V2_FLAT_ACTION_DIM,
    LEGACY_V2_PICKUP_ACTION_DIM,
    LEGACY_V3_ACTION_LAYOUT_VERSION,
    LEGACY_V3_FLAT_ACTION_DIM,
    LEGACY_V3_PICKUP_ACTION_DIM,
    LEGACY_V4_ACTION_LAYOUT_VERSION,
    LEGACY_V4_FLAT_ACTION_DIM,
    LEGACY_V4_PICKUP_ACTION_DIM,
    PICKUP_ACTION_DIM,
    PICKUP_ORDER_OBS_DIM,
    commander_obs_dim,
    decode_flat_action,
)
from mapgen.sim.core.ballistics import BallisticsTables
from mapgen.sim.core.checkpoint import (
    META_NAME,
    WEIGHTS_NAME,
    LoadedCorePolicy,
    compute_checkpoint_digest,
    enemy_set_spec_from_meta,
    load_core_policy,
)
from mapgen.sim.core.exams_eval import _fixed_objective_l1_directive
from mapgen.sim.core.explosives import (
    C4_DETONATE_MAX_RANGE,
    COOK_EQUIP_SECONDS,
    DEFAULT_THROW_BUSY_SECONDS,
    NUM_ORD_KINDS,
    ORD_C4,
    ORD_FRAG,
    ORD_INCENDIARY,
    ORD_NONE,
    ORD_SMOKE,
    OVERHAND_EARLIEST_RELEASE_SECONDS,
    UNDERHAND_EARLIEST_RELEASE_SECONDS,
)
from mapgen.sim.core.hierarchy import (
    COMMANDER_ACTION_DIM,
    COMMANDER_ASSIGN_SLOTS,
    HIERARCHY_VERSION,
    L1_ACTION_DIM,
    L1_DIRECTIVE_DIM,
    L2_ORDER_DIM,
    LEGACY_L1_ACTION_DIM,
    LEGACY_L1_DIRECTIVE_DIM,
    LEGACY_V2_L1_ACTION_DIM,
    project_l1_directive_obs,
    project_l1_directive_obs_v5,
)
from mapgen.sim.core.map_bridge import MapSpec, _extract_weapon_row, default_game_weapon_stats_doc
from mapgen.sim.core.map_bridge_weapons import default_game_launcher_table_doc
from mapgen.sim.core.objectives import DEFAULT_INITIAL_CACHE_HEALTH
from mapgen.sim.core.sight import DEFAULT_FLASH_FULL_TICKS, cast_ray_ring_sdf
from mapgen.sim.core.state import (
    DEFAULT_FRAG_STOCK,
    DEFAULT_RAYS,
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_PRONE,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    WEAPON_SLOT_KNIFE,
    BucketCaps,
    GearToggleState,
    SimConfig,
    SimState,
    SimStaticTables,
    init_empty_state,
)
from mapgen.sim.core.step_actions import DEFAULT_GRENADE_CARRY_LIMITS, SimAction
from mapgen.sim.core.step_obs import (
    COOKING_OBS_DIM,
    ENEMY_LIGHT_SPOT_DIM,
    ENEMY_SET_DIM,
    L1_C4_ACTIVE_OBS_DIM,
    LEGACY_OBS_LAYOUT_VERSION,
    LEGACY_V6_OBS_LAYOUT_VERSION,
    LEGACY_V7_ENEMY_OBS_DIM,
    LEGACY_V7_OBS_LAYOUT_VERSION,
    MACRO_OBS_DIM,
    OBS_LAYOUT_VERSION,
    ORDNANCE_STOCK_OBS_DIM,
    build_obs,
    build_visible_enemy_set_obs,
    l0_obs_dim,
    obs_dim,
    slice_l0_obs,
    v8_obs_to_v7_obs,
)
from mapgen.sim.core.step_waypoints import advance_waypoint_state
from mapgen.sim.core.train_runner import DEFAULT_STRIDES
from mapgen.sim.guns import stat_row
from mapgen.sim.intent import Intent
from mapgen.sim.jaxsuppression import MAX_LEVEL
from mapgen.sim.limits import MAX_CROUCH_SPEED, MAX_SPEED, RUN_SPEED
from mapgen.sim.map import MAX_RANGE
from mapgen.sim.movement import PRONE_SPEED
from mapgen.sim.policy import BodyState, CarriedGun, Contact, GunCount, Observation, Sound, Vec3
from mapgen.sim.rl_norm import ObsMinStd, obs_min_std_from_meta
from mapgen.sim.sight import IDLE_CONE

log = logging.getLogger(__name__)

# Seconds of a tick of core when the model doesn't name them.
DEFAULT_DT: Final = 0.1
# The slots of a row: `SLOTS` for the puppet and the enemies, then `MATES` for the others of its team, then one for an
# enemy that only stands in the capture zone. The team has slots of its own, so that it takes none from the enemies. The
# model's inputs don't depend on these numbers.
SLOTS: Final = 64
MATES: Final = 32
ROW: Final = SLOTS + MATES + 1
# A team of nobody, for the enemies that the puppet knows of: core would count them in the capture zone, where only the
# plugin knows who stands.
UNCOUNTED_TEAM: Final = 1
# The seconds and rounds at which core's inputs are 1.
RELOAD_SECONDS: Final = 10.0
READY_SECONDS: Final = 3.0
# The draw of a weapon that the switch table lacks, as in core.
DEFAULT_DRAW_SECONDS: Final = 0.55
OTHER_CLIP: Final = 30.0
# In the folder of a level-1 model: the level-0 model that it steers.
LOWER_DIR: Final = "lower"
# The most frags that a player of core carries: its input counts them as a share of this.
MOST_FRAGS: Final = DEFAULT_GRENADE_CARRY_LIMITS[ORD_FRAG]
# Core's health of a new cache.
FULL_CACHE: Final = DEFAULT_INITIAL_CACHE_HEALTH
# The ticks that a level-2 model holds an order, when its file does not say.
DEFAULT_ORDER_HOLD_TICKS: Final = 50
# The `reported` inputs that belong to the active objective.
OF_THE_OBJECTIVE: Final = frozenset(
    {"counterattack", "cache_health", "is_cache", "round_time_rem", "counterattack_time_rem"}
)
# The inputs that a field of `ObjectiveState` with another name fills.
OBJECTIVE_FIELDS: Final = {"round_time_rem": "round_left", "counterattack_time_rem": "counterattack_left"}
# The inputs that a field of `BodyState` with another name or scale fills: the field, and the value at which the input
# is 1. `ordnance_stock` takes the counts as they are, without the frags: core scales them itself.
BODY_FIELDS: Final = {
    "frag_stock": ("frags", MOST_FRAGS),
    "ordnance_stock": ("ordnance", None),
    "throw_busy": ("throw_left", DEFAULT_THROW_BUSY_SECONDS),
    "reload_elapsed": ("reload_time", RELOAD_SECONDS),
    "weapon_ready": ("fire_left", READY_SECONDS),
    "in_capture_zone": ("in_zone", None),
}
# The inputs that the list of guns fills.
OF_THE_GUNS: Final = ("active_slot", "has_other_slot", "other_slot_ammo")
# How far ahead of the puppet its walk point lies. The plugin stops a puppet within 16 units of the point.
WALK_AHEAD: Final = 256.0


class CoreModelError(ValueError):
    """The saved model can't play a puppet."""


class InputField(NamedTuple):
    """One input of the model. With a `gap` the plugin doesn't report it, and the model reads `stand_in` instead. A
    `reported` input is one that a request may leave out: the model then reads `stand_in` too, and `unreported` names
    it."""

    name: str
    width: int = 1
    gap: str = ""
    stand_in: float = 0.0
    reported: bool = False


class OutputField(NamedTuple):
    """One output of the model: the fields of the `Intent` that carry it (none: a puppet drops the order), and what a
    puppet does otherwise than a player of the simulator."""

    name: str
    orders: tuple[str, ...]
    gap: str = ""


# In the order of the vector. The rays stand between `BODY_INPUTS` and `TACTICAL_INPUTS`.
BODY_INPUTS: Final = (
    InputField("velocity", 3, reported=True),
    InputField("view_yaw", 2),
    InputField("view_pitch"),
    InputField("stance", reported=True),
    InputField("health"),
    InputField("alive"),
    InputField("stamina", stand_in=1.0, reported=True),
    InputField("on_ground", stand_in=1.0, reported=True),
    InputField("on_ladder", reported=True),
    InputField("stance_changing", reported=True),
    InputField("in_use"),
    InputField("lean", reported=True),
    InputField("crouch_share", reported=True),
    InputField("sights", reported=True),
    InputField("rounds"),
    InputField("spare_rounds"),
    InputField("magazine_empty"),
    InputField("active_slot", reported=True),
    InputField("has_other_slot", reported=True),
    InputField("other_slot_ammo", reported=True),
    InputField("reloading"),
    InputField("reload_elapsed", reported=True),
    InputField("weapon_ready", reported=True),
    InputField("gun_lowered", reported=True),
    InputField("crawl_blocks_reload", reported=True),
    InputField("has_light", reported=True),
    InputField("has_laser", reported=True),
    InputField("siderail_on", reported=True),
    InputField("blind", reported=True),
    InputField("deaf", reported=True),
    InputField("suppression", reported=True),
    InputField("enemies_in_sight"),
    InputField("frag_stock", stand_in=DEFAULT_FRAG_STOCK / MOST_FRAGS, reported=True),
    InputField("throw_busy", reported=True),
)
# Trailing macro/objective/team block emitted only in full (L1/L2) observations after TEAMMATE_INPUTS.
MACRO_INPUTS: Final = (
    InputField("team"),
    InputField("stage"),
    InputField("capture_progress"),
    InputField("cache_health", stand_in=1.0, reported=True),
    InputField("counterattack", reported=True),
    InputField("round_time_rem", reported=True),
    InputField("counterattack_time_rem", reported=True),
    InputField("in_capture_zone", reported=True),
    InputField("objective_contested"),
    # -1: what the map says of the stage's objective.
    InputField("is_cache", stand_in=-1.0, reported=True),
)
# A `reported` value that is no input of its own: it changes what the model hears while it is deaf.
SENSE_VALUES: Final = (InputField("deaf_share", reported=True),)
TACTICAL_INPUTS: Final = (
    InputField("enemies", ENEMY_SET_DIM, reported=True),
    InputField("objective", 4),
    InputField("way_point", 4),
    InputField("loudest_shot", 3, reported=True),
    InputField("loudest_footstep", 3, reported=True),
)
# After the tactical block.
WEAPON_INPUTS: Final = (InputField("weapon_stats", 10),)
# After the weapon block.
TEAMMATE_INPUTS: Final = (
    InputField("own_team_alive_frac", stand_in=1.0, reported=True),
    InputField("vis_allies_count"),
    # Only the stances of the teammates can be left out.
    InputField("teammates", 18, reported=True),
)
# Reserved 2-slot enemy light/laser spot block (zero-filled until ray-spot trace and plugin report land).
LIGHT_SPOT_INPUTS: Final = (
    InputField("enemy_light_spot", ENEMY_LIGHT_SPOT_DIM, gap="reserved for enemy light/laser spot detection"),
)
# Cooking state block at end of L0 obs (active flag + remaining fuse fraction).
# Filled from the brain's own orders and the plugin's `held` (`Hands`).
COOKING_INPUTS: Final = (InputField("cooking", COOKING_OBS_DIM),)
# Per-kind non-frag ordnance stock block (L1/L2 only, right after L0 obs before trailing macro block).
ORDNANCE_STOCK_INPUTS: Final = (InputField("ordnance_stock", ORDNANCE_STOCK_OBS_DIM, reported=True),)
# Own active C4 within detonation range flag (L1/L2 only, right after ordnance stock before macro block).
# Filled from the plugin's `charge_out` and from where the charge was thrown (`Hands`).
C4_ACTIVE_INPUTS: Final = (InputField("c4_active", L1_C4_ACTIVE_OBS_DIM),)

LAUNCHER_GAP: Final = "a puppet takes the launcher out first, and reloads an empty one"
# In the order of the vector.
CORE_OUTPUTS: Final = (
    OutputField("move_x", ("move_point", "speed")),
    OutputField("move_y", ("move_point", "speed")),
    OutputField("turn_yaw", ("view_change",)),
    OutputField("turn_pitch", ("view_change",)),
    OutputField("stance_stand", ("crouch",), "stands up when highest in the 3-way stance head"),
    OutputField("stance_crouch", ("crouch",)),
    OutputField("stance_prone", ("prone",)),
    OutputField("lean", ("lean",)),
    OutputField("sprint", ("speed",), "a puppet sprints only ahead and without a fire order"),
    OutputField("jump", ("jump",)),
    OutputField("slide", ("slide",)),
    OutputField("fire", ("fire",)),
    OutputField("reload", ("reload",)),
    OutputField("sights", ("sights",)),
    OutputField(
        "deploy_ordered_utility",
        ("throw_kind", "throw_view"),
        "holds/cooks or deploys L1's ordered utility; leaves the hand after draw and pull",
    ),
    OutputField("throw_underhand", (), "read at the first tick of a hold, for a grenade of a model with a level 1"),
    OutputField("weapon_slot_keep", (), "keeps the active weapon when highest in the 4-way slot head"),
    OutputField("weapon_slot_primary", (), "selects primary weapon (already held in baseline)"),
    OutputField("weapon_slot_secondary", ("weapon_place",)),
    OutputField("weapon_slot_knife", ("knife",)),
    # Only with a flashlight or laser on the gun: without one, the same key takes out a launcher.
    OutputField("siderail_on", ("siderail",)),
)


def core_inputs(rays: int, *, include_macro: bool = True) -> tuple[InputField, ...]:
    """Every input of a model with `rays` rays, in the order of the vector."""
    ring = (InputField("rays", 3 * rays),) if rays else ()
    l0_part = (
        *BODY_INPUTS,
        *ring,
        *TACTICAL_INPUTS,
        *WEAPON_INPUTS,
        *TEAMMATE_INPUTS,
        *LIGHT_SPOT_INPUTS,
        *COOKING_INPUTS,
    )
    if not include_macro:
        return l0_part
    return (*l0_part, *ORDNANCE_STOCK_INPUTS, *C4_ACTIVE_INPUTS, *MACRO_INPUTS)


def missing_inputs(rays: int) -> dict[int, InputField]:
    """The places in the vector that hold a stand-in value, with their inputs."""
    places: dict[int, InputField] = {}
    start = 0
    for field in core_inputs(rays):
        if field.gap:
            places.update(dict.fromkeys(range(start, start + field.width), field))
        start += field.width
    return places


def _gun_slots(o: Observation) -> tuple[int, CarriedGun | None, CarriedGun | None]:
    """Core's active slot, and the guns of its slots: those at the places 0 and 1 of the game.

    A gun alone has place 0, also a pistol. So in core it is in slot 0, as in the training. A second gun of one weapon
    slot has no place, and a launcher under a barrel is no gun of its own here. With one of them, a knife or a grenade
    in the hands, the active slot is 0 (layout 8 overrides it to ``KNIFE_SLOT`` when ``o.melee == "held"``)."""
    guns = {g.place: g for g in o.guns or () if not g.under_barrel and g.place >= 0}
    second = guns.get(1)
    return int(second is not None and second.held), guns.get(0), second


# Core's slot of the melee weapon. Layout 8 has a value of its own for it.
KNIFE_SLOT: Final = WEAPON_SLOT_KNIFE

# The first layouts that know the melee weapon: of the inputs and of the actions. Fixed numbers, so that a model of
# these layouts is still served the same way when a newer layout becomes the current one.
MELEE_INPUT_SINCE: Final = 8
KNIFE_ORDER_SINCE: Final = 4
STANCE_CATEGORICAL_SINCE: Final = 5
# The first layout of the inputs whose models learn the whole time of a switch. A fixed number: the older models were
# trained with a short draw from the order on, and they read what the game says, as it is.
WHOLE_SWITCH_SINCE: Final = 8


def _behind_melee(o: Observation) -> Observation:
    """With the melee weapon in the hands, core's weapon and its rounds stay those of the first gun."""
    first = next((g for g in o.guns or () if g.place == 0 and not g.under_barrel), None)
    if o.melee != "held" or first is None:
        return o
    return replace(o, gun=first.count, guns=tuple(replace(g, held=g is first) for g in o.guns or ()))


def _report(o: Observation, name: str) -> Any:  # noqa: PLR0911
    """What the plugin says of a `reported` input, or None."""
    if name in OF_THE_OBJECTIVE:
        return None if o.objective is None else getattr(o.objective, OBJECTIVE_FIELDS.get(name, name))
    if name in ("loudest_shot", "loudest_footstep"):
        return o.sounds
    if name in ("enemies", "teammates"):
        contacts = o.enemies if name == "enemies" else o.allies
        return None if any(c.stance is None for c in contacts) else contacts
    if name == "own_team_alive_frac":
        return None if o.team_alive is None or not o.team_size else min(o.team_alive / o.team_size, 1.0)
    if name in OF_THE_GUNS:
        if o.guns is None:
            return None
        active, *slots = _gun_slots(o)
        other = slots[0] if active == 1 else slots[1]
        if name == "active_slot":
            return active
        if name == "has_other_slot":
            return other is not None
        return 0.0 if other is None else (other.count.rounds + other.count.chambered) / OTHER_CLIP
    if o.body is None:
        return None
    if name == "siderail_on":
        if o.body.light_on is None and o.body.laser_on is None:
            return None
        return bool(o.body.light_on) or bool(o.body.laser_on)
    field, most = BODY_FIELDS.get(name, (name, None))
    value = getattr(o.body, field)
    if name == "ordnance_stock" and value is not None:
        return value[ORD_SMOKE - ORD_FRAG :]
    return value if value is None or most is None else min(value / most, 1.0)


def unreported(observations: Sequence[Observation]) -> set[str]:
    """The `reported` values that a request leaves out, so that the model reads their stand-in value. Between two
    objectives there is no counterattack and no cache to report."""
    return {
        field.name
        for field in (
            *BODY_INPUTS,
            *SENSE_VALUES,
            *TACTICAL_INPUTS,
            *TEAMMATE_INPUTS,
            *ORDNANCE_STOCK_INPUTS,
            *MACRO_INPUTS,
        )
        if field.reported
        for o in observations
        if _report(o, field.name) is None and (field.name not in OF_THE_OBJECTIVE or o.objective is not None)
    }


@dataclass(frozen=True)
class CoreCommander:
    """A saved level-2 model: it gives orders to the puppets of a team."""

    policy: LoadedCorePolicy
    agents: int  # the slots of teammates in its input
    stride: int  # ticks between two decisions
    hold: int  # ticks that an order is held at least
    max_ticks: int | None  # of a round in its training; None: the rules of the map
    digests: Mapping[str, str]  # core's digest of the checkpoint of each level: level2, level1, level0


@dataclass(frozen=True)
class CoreModel:
    """A saved model that fits the puppets."""

    policy: LoadedCorePolicy
    level: str
    rays: int
    dt: float  # seconds of a tick in its training
    stride: int  # ticks between two decisions
    max_ticks: int | None  # of a round in its training; None: the rules of the map
    team: int  # that it played in its training
    maps: tuple[str, ...]  # of its training; empty: the file names none
    map_digests: Mapping[str, str]  # core's digest of each of these maps; empty: the file names none
    digest: str  # of its files and of those of `lower`, so that a recording can name the model
    lower: CoreModel | None = None  # the level-0 model whose actions this one only shifts
    obs_min_std: ObsMinStd = 0.0  # lower bound on running-std during obs normalization
    commander: CoreCommander | None = None  # the level-2 model that gives this level-1 model its orders


# Options of the network that change what a forward pass gives, each with the function of core's loader that applies it.
# A core without that function would leave the option out without an error. Other entries of `meta.json` that this build
# doesn't read are notes of the training, and they don't stop a model.
NETWORK_OPTIONS: dict[str, str] = {
    "mup_base_width": "mup_base_width_from_meta",
    "scale_enemy_slot_features": "scale_enemy_slot_features_from_meta",
    "use_encoder_rmsnorm_silu": "encoder_rmsnorm_silu_from_meta",
    "use_enemy_qk_norm_gate": "enemy_qk_norm_gate_from_meta",
    "use_enemy_ste_top1": "enemy_ste_top1_from_meta",
}


def _named(meta: Mapping[str, object], name: str) -> object:
    """The value that the training run gives for `name` in the model's file, or None."""
    extra = meta.get("extra_meta")
    return extra.get(name) if isinstance(extra, Mapping) else None


def _setting(meta: Mapping[str, object], name: str) -> object:
    """The value of the training's setting `name`, or None."""
    config = meta.get("config")
    return config.get(name) if isinstance(config, Mapping) else None


def _positive(name: str, value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value <= 0:
        raise CoreModelError(f"the model's {name} is {value!r}, expected a number above 0")
    return float(value)


def _ticks(name: str, value: object) -> int | None:
    number = _positive(name, value)
    if number is not None and number != int(number):
        raise CoreModelError(f"the model's {name} is {number}, expected a whole number")
    return None if number is None else int(number)


def _check_layout(meta: Mapping[str, object]) -> None:
    """Refuse a model whose inputs have another order or scale than core's function gives now, a mismatched
    hierarchy version, or a beta model of a trainer that didn't scale its actions."""
    hier = _named(meta, "hierarchy_version")
    if hier is not None and hier != HIERARCHY_VERSION:
        raise CoreModelError(f"the model has hierarchy_version {hier!r}, this build expects {HIERARCHY_VERSION}")
    act_layout = _named(meta, "action_layout_version")
    if act_layout is not None and act_layout not in (
        ACTION_LAYOUT_VERSION,
        LEGACY_V4_ACTION_LAYOUT_VERSION,
        LEGACY_V3_ACTION_LAYOUT_VERSION,
        LEGACY_V2_ACTION_LAYOUT_VERSION,
        LEGACY_ACTION_LAYOUT_VERSION,
    ):
        raise CoreModelError(
            f"the model has action_layout_version {act_layout!r}, this build expects {ACTION_LAYOUT_VERSION}"
        )
    layout = _named(meta, "obs_layout_version")
    if layout is not None:
        if layout not in (
            OBS_LAYOUT_VERSION,
            LEGACY_V7_OBS_LAYOUT_VERSION,
            LEGACY_V6_OBS_LAYOUT_VERSION,
            LEGACY_OBS_LAYOUT_VERSION,
        ):
            raise CoreModelError(
                f"the model has layout {layout!r} of the inputs, this build makes {OBS_LAYOUT_VERSION}"
            )
        return
    if _setting(meta, "action_dist") == "beta":
        raise CoreModelError(
            "action_dist is beta and the file names no layout of the inputs. The trainer that wrote it kept the "
            "actions in 0..1, but they are read as -1..1. Train the model again"
        )
    log.warning("the model names no layout of its inputs: only their number is checked")


def _check_level(meta: Mapping[str, object]) -> None:
    """Refuse a model whose outputs are not the actions of one bot, before their number is looked at."""
    space = _named(meta, "action_space")
    if _named(meta, "commander_mode") or space == "commander_orders":
        raise CoreModelError(
            "the model commands a team (level 2), but its file names another level: its outputs are not the actions "
            "of one bot"
        )
    if space not in (None, "flat_bot", "l1_directive"):
        raise CoreModelError(f"the model's action_space is {space!r}, a puppet takes 'flat_bot' or 'l1_directive'")


def _load_lower(path: Path, level: str, rays: int, dt: float, digest: object) -> CoreModel:
    """The level-0 model that a level-1 model was trained on. The file names it with a path on the trainer's machine,
    so it lies in the folder `lower` of the model. `digest` is what the file says of it."""
    if level != "level1":
        raise CoreModelError(f"the model is of {level} and names a lower model, which only level 1 has")
    if not (path / LOWER_DIR / META_NAME).is_file():
        raise CoreModelError(
            f"the model was trained to steer a level-0 model, and alone its outputs mean nothing. Copy the level-0 "
            f"model to {path / LOWER_DIR}"
        )
    if digest is None:
        log.warning("the model names no digest of its level-0 model: the one in `lower` may be another")
    elif compute_checkpoint_digest(path / LOWER_DIR) != digest:
        raise CoreModelError(
            f"{path / LOWER_DIR} is not the level-0 model that this model was trained on. Copy the checkpoint with the "
            f"digest {digest}"
        )
    lower = load_core_model(path / LOWER_DIR)
    if lower.level != "level0" or lower.lower is not None:
        raise CoreModelError(f"the lower model is of {lower.level}, expected level0")
    if (lower.rays, lower.dt) != (rays, dt):
        raise CoreModelError(
            f"the lower model has {lower.rays} rays and ticks of {lower.dt} s, the model has {rays} and {dt} s"
        )
    return lower


_ENEMY_OBS_DELTA: Final[int] = ENEMY_SET_DIM - LEGACY_V7_ENEMY_OBS_DIM


def _model_obs_layout_version(model: CoreModel) -> int:
    """Return ``OBS_LAYOUT_VERSION`` (8) or legacy v7/v6/v5 layout version."""
    meta = model.policy.meta
    layout = _named(meta, "obs_layout_version")
    if isinstance(layout, int) and not isinstance(layout, bool):
        return layout
    caps = BucketCaps(rays=model.rays)
    obs_w = int(meta["obs_dim"])
    if obs_w in _allowed_puppet_sizes(model.level, caps, obs_layout=OBS_LAYOUT_VERSION):
        return OBS_LAYOUT_VERSION
    if obs_w in _allowed_puppet_sizes(model.level, caps, obs_layout=LEGACY_V7_OBS_LAYOUT_VERSION):
        return LEGACY_V7_OBS_LAYOUT_VERSION
    if obs_w in _allowed_puppet_sizes(model.level, caps, obs_layout=LEGACY_V6_OBS_LAYOUT_VERSION):
        return LEGACY_V6_OBS_LAYOUT_VERSION
    return LEGACY_OBS_LAYOUT_VERSION


def is_legacy_v5_model(model: CoreModel) -> bool:
    """Whether ``model`` uses the legacy v5 observation layout."""
    return _model_obs_layout_version(model) == LEGACY_OBS_LAYOUT_VERSION


def model_action_layout_version(model: CoreModel) -> int:
    """Return ``ACTION_LAYOUT_VERSION`` (5), v4 (4), v3 (3), v2 (2), or legacy v1 (1) for ``model``."""
    meta = model.policy.meta
    act_layout = _named(meta, "action_layout_version")
    if isinstance(act_layout, int) and not isinstance(act_layout, bool):
        return act_layout
    out_w = int(meta["action_dim"])
    if out_w in (LEGACY_V2_FLAT_ACTION_DIM, LEGACY_V2_PICKUP_ACTION_DIM, LEGACY_V2_L1_ACTION_DIM):
        return LEGACY_V2_ACTION_LAYOUT_VERSION
    if _model_obs_layout_version(model) == LEGACY_OBS_LAYOUT_VERSION:
        return LEGACY_ACTION_LAYOUT_VERSION
    if out_w in (LEGACY_V3_FLAT_ACTION_DIM, LEGACY_V3_PICKUP_ACTION_DIM):
        return LEGACY_V3_ACTION_LAYOUT_VERSION
    if out_w in (LEGACY_V4_FLAT_ACTION_DIM, LEGACY_V4_PICKUP_ACTION_DIM):
        return LEGACY_V4_ACTION_LAYOUT_VERSION
    # A file without the name is no newer than layout 5, whatever the current layout is.
    return STANCE_CATEGORICAL_SINCE


def takes_directive(lower: CoreModel, own_inputs: int) -> bool:
    """Whether the level-0 model reads a directive of level 1.

    Dispatches strictly on ``_model_obs_layout_version(lower)`` so colliding v5/v6/v7/v8 obs
    widths are never misclassified.
    """
    layout = _model_obs_layout_version(lower)
    l0_v8 = l0_obs_dim(BucketCaps(rays=lower.rays))
    l0_v7 = l0_v8 - _ENEMY_OBS_DELTA
    if layout == LEGACY_OBS_LAYOUT_VERSION:
        base = l0_v7 - COOKING_OBS_DIM
        dir_dim = LEGACY_L1_DIRECTIVE_DIM
    elif layout == LEGACY_V6_OBS_LAYOUT_VERSION:
        base = l0_v7 - COOKING_OBS_DIM + ORDNANCE_STOCK_OBS_DIM
        dir_dim = L1_DIRECTIVE_DIM
    elif layout == LEGACY_V7_OBS_LAYOUT_VERSION:
        base = l0_v7
        dir_dim = L1_DIRECTIVE_DIM
    else:
        base = own_inputs
        dir_dim = L1_DIRECTIVE_DIM
    more = int(lower.policy.meta["obs_dim"]) - base
    return more in (dir_dim, PICKUP_ORDER_OBS_DIM + dir_dim)


def _with_legacy_obs_adapter(
    policy: LoadedCorePolicy,
    *,
    obs_layout: int,
    has_macro: bool,
    base_l0_v8: int,
    num_rays: int,
) -> LoadedCorePolicy:
    """Convert v8 inputs to legacy v7, v6, or v5 layout before running ``policy.act_fn``."""
    base_l0_v7 = base_l0_v8 - _ENEMY_OBS_DELTA
    cook_start = base_l0_v7 - COOKING_OBS_DIM
    ord_start = base_l0_v7
    ord_end = ord_start + ORDNANCE_STOCK_OBS_DIM
    macro_start = ord_end + L1_C4_ACTIVE_OBS_DIM
    l0_v6 = cook_start + ORDNANCE_STOCK_OBS_DIM
    l0_v6_with_v8_enemies = l0_v6 + _ENEMY_OBS_DELTA

    def _to_v7_enemies(obs: jax.Array) -> jax.Array:
        return v8_obs_to_v7_obs(obs, num_rays=num_rays)

    def _adapt_v6(obs_v7: jax.Array, cur_dim: int) -> jax.Array:
        if has_macro:
            if cur_dim >= macro_start + MACRO_OBS_DIM:
                return jnp.concatenate(
                    [obs_v7[..., :cook_start], obs_v7[..., ord_start:ord_end], obs_v7[..., macro_start:]], axis=-1
                )
            return obs_v7
        if cur_dim in (l0_v6, l0_v6 + L1_DIRECTIVE_DIM):
            return obs_v7
        if cur_dim >= macro_start + MACRO_OBS_DIM:
            return jnp.concatenate(
                [obs_v7[..., :cook_start], obs_v7[..., ord_start:ord_end], obs_v7[..., macro_start + MACRO_OBS_DIM :]],
                axis=-1,
            )
        if cur_dim >= base_l0_v7:
            zeros_ord = jnp.zeros((*obs_v7.shape[:-1], ORDNANCE_STOCK_OBS_DIM), dtype=obs_v7.dtype)
            return jnp.concatenate([obs_v7[..., :cook_start], zeros_ord, obs_v7[..., base_l0_v7:]], axis=-1)
        return obs_v7

    def act(obs: jax.Array, *args: Any, **kwargs: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
        raw_dim = int(obs.shape[-1])
        is_v8_shaped = raw_dim >= base_l0_v8 or (
            obs_layout == LEGACY_V6_OBS_LAYOUT_VERSION
            and not has_macro
            and raw_dim in (l0_v6_with_v8_enemies, l0_v6_with_v8_enemies + L1_DIRECTIVE_DIM)
        )
        obs_v7 = _to_v7_enemies(obs) if is_v8_shaped else obs
        cur_dim = int(obs_v7.shape[-1])
        if obs_layout == LEGACY_V7_OBS_LAYOUT_VERSION:
            adapted = obs_v7
        elif obs_layout == LEGACY_OBS_LAYOUT_VERSION:
            if has_macro and cur_dim >= macro_start + MACRO_OBS_DIM:
                adapted = jnp.concatenate([obs_v7[..., :cook_start], obs_v7[..., macro_start:]], axis=-1)
            elif not has_macro and cur_dim >= base_l0_v7:
                adapted = jnp.concatenate([obs_v7[..., :cook_start], obs_v7[..., base_l0_v7:]], axis=-1)
            else:
                adapted = obs_v7
        elif obs_layout == LEGACY_V6_OBS_LAYOUT_VERSION:
            adapted = _adapt_v6(obs_v7, cur_dim)
        else:
            adapted = obs
        return policy.act_fn(adapted, *args, **kwargs)

    return policy._replace(act_fn=act)


def _without_pickup_orders(policy: LoadedCorePolicy, *, flat_dim: int = FLAT_ACTION_DIM) -> LoadedCorePolicy:
    """A level-0 model with pick-up orders, which then takes and gives the same numbers as one without them.

    Core puts the inputs of the order last and leaves them at zero when there is none. The last action only says "pick
    it up now". It is cut off after the model has made its actions, so the others keep their values."""

    def act(obs: jax.Array, *args: Any, **kwargs: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
        no_order = jnp.zeros((*obs.shape[:-1], PICKUP_ORDER_OBS_DIM), obs.dtype)
        actions, hidden, raw = policy.act_fn(jnp.concatenate([obs, no_order], axis=-1), *args, **kwargs)
        return actions[..., :flat_dim], hidden, raw

    return policy._replace(act_fn=act)


def _without_l1_directive(policy: LoadedCorePolicy, *, dir_dim: int = L1_DIRECTIVE_DIM) -> LoadedCorePolicy:
    """Allow a goal-conditioned level-0 model to run standalone (zeroed directive) or with a directive suffix."""
    expected_dim = int(policy.meta["obs_dim"])

    def act(obs: jax.Array, *args: Any, **kwargs: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
        if int(obs.shape[-1]) == expected_dim:
            return policy.act_fn(obs, *args, **kwargs)
        no_dir = jnp.zeros((*obs.shape[:-1], dir_dim), obs.dtype)
        return policy.act_fn(jnp.concatenate([obs, no_dir], axis=-1), *args, **kwargs)

    return policy._replace(act_fn=act)


def _without_pickup_orders_and_l1_directive(
    policy: LoadedCorePolicy,
    *,
    base_dim: int,
    dir_dim: int = L1_DIRECTIVE_DIM,
    flat_dim: int = FLAT_ACTION_DIM,
) -> LoadedCorePolicy:
    """Allow an L0 model trained with both pickup orders and L1 directives to run with or without a directive."""
    expected_dim = int(policy.meta["obs_dim"])

    def act(obs: jax.Array, *args: Any, **kwargs: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
        cur_dim = int(obs.shape[-1])
        if cur_dim == expected_dim:
            aligned = obs
        elif cur_dim == base_dim + dir_dim:
            no_order = jnp.zeros((*obs.shape[:-1], PICKUP_ORDER_OBS_DIM), obs.dtype)
            aligned = jnp.concatenate([obs[..., :base_dim], no_order, obs[..., base_dim:]], axis=-1)
        else:
            pad = jnp.zeros((*obs.shape[:-1], PICKUP_ORDER_OBS_DIM + dir_dim), obs.dtype)
            aligned = jnp.concatenate([obs, pad], axis=-1)
        actions, hidden, raw = policy.act_fn(aligned, *args, **kwargs)
        return actions[..., :flat_dim], hidden, raw

    return policy._replace(act_fn=act)


def _without_l2_order(policy: LoadedCorePolicy) -> LoadedCorePolicy:
    """A level-1 model with the inputs of a level-2 order, which then takes them or gets "no order".

    Core puts these inputs last, and all of them are zero when there is no order (`project_l2_order_obs`). They are
    filled in before the model normalises its inputs, as in core."""
    expected_dim = int(policy.meta["obs_dim"])

    def act(obs: jax.Array, *args: Any, **kwargs: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
        if int(obs.shape[-1]) == expected_dim:
            return policy.act_fn(obs, *args, **kwargs)
        no_order = jnp.zeros((*obs.shape[:-1], L2_ORDER_DIM), obs.dtype)
        return policy.act_fn(jnp.concatenate([obs, no_order], axis=-1), *args, **kwargs)

    return policy._replace(act_fn=act)


def _layout_widths(caps: BucketCaps, obs_layout: int) -> tuple[int, int, int]:
    """The level-0 inputs, all inputs and the directive's inputs in the layout `obs_layout`, without any order."""
    l0_v8 = l0_obs_dim(caps)
    full_v8 = obs_dim(caps)
    l0_v7 = l0_v8 - _ENEMY_OBS_DELTA
    l0_v5 = l0_v7 - COOKING_OBS_DIM
    if obs_layout == LEGACY_OBS_LAYOUT_VERSION:
        return l0_v5, l0_v5 + MACRO_OBS_DIM, LEGACY_L1_DIRECTIVE_DIM
    if obs_layout == LEGACY_V6_OBS_LAYOUT_VERSION:
        l0_v6 = l0_v5 + ORDNANCE_STOCK_OBS_DIM
        return l0_v6, l0_v6 + MACRO_OBS_DIM, L1_DIRECTIVE_DIM
    if obs_layout == LEGACY_V7_OBS_LAYOUT_VERSION:
        return l0_v7, full_v8 - _ENEMY_OBS_DELTA, L1_DIRECTIVE_DIM
    return l0_v8, full_v8, L1_DIRECTIVE_DIM


def _wrap_fitted_policy(
    policy: LoadedCorePolicy,
    *,
    level: str,
    caps: BucketCaps,
    inputs: int,
    outputs: int,
    obs_layout: int,
    commanded: bool,
) -> LoadedCorePolicy:
    """Wrap a validated policy with observation/action adapters for legacy or suffixed layouts."""
    base_l0, base_full, dir_dim = _layout_widths(caps, obs_layout)
    if outputs in (LEGACY_V2_FLAT_ACTION_DIM, LEGACY_V2_PICKUP_ACTION_DIM):
        flat_dim = LEGACY_V2_FLAT_ACTION_DIM
    elif outputs in (LEGACY_V3_FLAT_ACTION_DIM, LEGACY_V3_PICKUP_ACTION_DIM):
        flat_dim = LEGACY_V3_FLAT_ACTION_DIM
    elif outputs in (LEGACY_V4_FLAT_ACTION_DIM, LEGACY_V4_PICKUP_ACTION_DIM):
        flat_dim = LEGACY_V4_FLAT_ACTION_DIM
    else:
        flat_dim = FLAT_ACTION_DIM
    if level == "level0" and inputs == base_l0 + dir_dim:
        policy = _without_l1_directive(policy, dir_dim=dir_dim)
    elif level == "level0" and inputs == base_l0 + PICKUP_ORDER_OBS_DIM + dir_dim:
        log.warning("the model knows pick-up orders: it gets none, and its pick-up output is not carried out")
        policy = _without_pickup_orders_and_l1_directive(policy, base_dim=base_l0, dir_dim=dir_dim, flat_dim=flat_dim)
    elif level == "level0" and inputs == base_l0 + PICKUP_ORDER_OBS_DIM:
        log.warning("the model knows pick-up orders: it gets none, and its pick-up output is not carried out")
        policy = _without_pickup_orders(policy, flat_dim=flat_dim)
    elif level == "level1" and inputs == base_full + L2_ORDER_DIM:
        if not commanded:
            log.warning("the model takes orders of a level 2 and none is loaded: it reads no order")
        policy = _without_l2_order(policy)
    if obs_layout in (LEGACY_OBS_LAYOUT_VERSION, LEGACY_V6_OBS_LAYOUT_VERSION, LEGACY_V7_OBS_LAYOUT_VERSION):
        policy = _with_legacy_obs_adapter(
            policy,
            obs_layout=obs_layout,
            has_macro=(level != "level0"),
            base_l0_v8=l0_obs_dim(caps),
            num_rays=int(caps.rays),
        )
    return policy


def _allowed_puppet_sizes(level: str, caps: BucketCaps, *, obs_layout: int) -> dict[int, tuple[int, ...]]:
    """Return allowed ``obs_dim -> tuple[action_dim, ...]`` mapping for v8, v7, v6, or v5 layouts."""
    flat_outs = (FLAT_ACTION_DIM, LEGACY_V4_FLAT_ACTION_DIM, LEGACY_V3_FLAT_ACTION_DIM, LEGACY_V2_FLAT_ACTION_DIM)
    pickup_outs = (
        PICKUP_ACTION_DIM,
        LEGACY_V4_PICKUP_ACTION_DIM,
        LEGACY_V3_PICKUP_ACTION_DIM,
        LEGACY_V2_PICKUP_ACTION_DIM,
    )
    l1_outs = (
        FLAT_ACTION_DIM,
        LEGACY_V4_FLAT_ACTION_DIM,
        LEGACY_V3_FLAT_ACTION_DIM,
        LEGACY_V2_FLAT_ACTION_DIM,
        L1_ACTION_DIM,
        LEGACY_V2_L1_ACTION_DIM,
        LEGACY_L1_ACTION_DIM,
    )
    base_l0, base_full, dir_dim = _layout_widths(caps, obs_layout)
    if level == "level0":
        return {
            base_l0: flat_outs,
            base_l0 + dir_dim: flat_outs,
            base_l0 + PICKUP_ORDER_OBS_DIM: pickup_outs,
            base_l0 + PICKUP_ORDER_OBS_DIM + dir_dim: pickup_outs,
        }
    if level == "level1":
        return dict.fromkeys((base_full, base_full + L2_ORDER_DIM), l1_outs)
    return {base_full: flat_outs}


def _fit_to_puppet(path: Path, policy: LoadedCorePolicy, level: str, rays: int, *, commanded: bool) -> LoadedCorePolicy:
    """The model with the inputs and outputs of a puppet. Refuses numbers of them that core doesn't write."""
    caps, meta = BucketCaps(rays=rays), policy.meta
    layout = _named(meta, "obs_layout_version")
    resolved_layout = layout if isinstance(layout, int) and not isinstance(layout, bool) else OBS_LAYOUT_VERSION
    sizes = _allowed_puppet_sizes(level, caps, obs_layout=resolved_layout)
    enemy_set_k, enemy_slot_dim, _ = enemy_set_spec_from_meta(meta)
    has_attn = policy.params.enemy_attn is not None and enemy_set_k > 0 and enemy_slot_dim > 0
    enc_effective_in = int(policy.params.enc_w1.shape[0]) + (enemy_set_k * enemy_slot_dim if has_attn else 0)
    saved = {int(meta["obs_dim"]), enc_effective_in}
    if layout is None and len(saved) == 1 and not (saved <= sizes.keys()):
        for cand_layout in (LEGACY_V7_OBS_LAYOUT_VERSION, LEGACY_V6_OBS_LAYOUT_VERSION, LEGACY_OBS_LAYOUT_VERSION):
            cand_sizes = _allowed_puppet_sizes(level, caps, obs_layout=cand_layout)
            if saved <= cand_sizes.keys():
                resolved_layout = cand_layout
                sizes = cand_sizes
                break
    if len(saved) != 1 or not saved <= sizes.keys():
        expected = " or ".join(map(str, sizes))
        raise CoreModelError(f"{path}: the model has {sorted(saved)} inputs, expected {expected} for {level}")
    (inputs,) = saved
    heads = 2 if _setting(meta, "action_dist") == "beta" else 1
    saved = {int(meta["action_dim"]), int(policy.params.pi_w.shape[1]) // heads}
    allowed_out = sizes[inputs]
    if len(saved) != 1 or not saved <= set(allowed_out):
        expected_out = " or ".join(map(str, allowed_out))
        raise CoreModelError(
            f"{path}: the model has {sorted(saved)} outputs, expected {expected_out} for its {inputs} inputs"
        )
    (outputs,) = saved
    return _wrap_fitted_policy(
        policy,
        level=level,
        caps=caps,
        inputs=inputs,
        outputs=outputs,
        obs_layout=resolved_layout,
        commanded=commanded,
    )


def _rays(path: Path, meta: Mapping[str, object]) -> int:
    caps = _named(meta, "caps")
    rays = caps.get("rays") if isinstance(caps, Mapping) else _setting(meta, "num_rays")
    rays = DEFAULT_RAYS if rays is None else rays
    if isinstance(rays, bool) or not isinstance(rays, int) or rays < 0:
        raise CoreModelError(f"{path}: num_rays is {rays!r}, expected a whole number from 0")
    return rays


def _check_pair(path: Path, meta: Mapping[str, object], level: int) -> None:
    """Refuse a level-2 or level-1 checkpoint under a level 2 whose `lower` folder holds another model than the one
    that it names."""
    lower = path / LOWER_DIR
    if not (lower / META_NAME).is_file():
        raise CoreModelError(f"the level-{level} model needs the level-{level - 1} model that it steers in {lower}")
    named = _named(meta, "lower_checkpoint_digest")
    if named is None:
        raise CoreModelError(
            f"{path}: the level-{level} model names no digest of its level-{level - 1} model, so the pair in "
            f"{lower} can't be checked"
        )
    found = compute_checkpoint_digest(lower)
    if named != found:
        raise CoreModelError(
            f"{lower} is not the level-{level - 1} model that the level-{level} model was trained on: it needs the "
            f"checkpoint with the digest {named}, this one has {found}"
        )


def _order_hold(meta: Mapping[str, object]) -> int:
    """The `min_order_hold_ticks` of a level-2 model, from the place where core's exam reads it: `extra_meta`, then
    `config`. 0 takes new orders at every decision."""
    value: object = DEFAULT_ORDER_HOLD_TICKS
    for place in (meta.get("extra_meta"), meta.get("config")):
        if isinstance(place, Mapping) and "min_order_hold_ticks" in place:
            value = place["min_order_hold_ticks"]
            break
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CoreModelError(f"the model's min_order_hold_ticks is {value!r}, expected a whole number of 0 or more")
    return value


def _load_commanded(path: Path, policy: LoadedCorePolicy) -> CoreModel:
    """A level-2 model in `path`, with its level 1 in `lower` and that one's level 0 in `lower/lower`. The result is
    the level-1 model, which plays the puppets, with the level 2 as its `commander`."""
    meta = policy.meta
    _check_layout(meta)
    caps_meta = _named(meta, "caps")
    agents = caps_meta.get("agents") if isinstance(caps_meta, Mapping) else None
    agents = BucketCaps().agents if agents is None else int(agents)
    caps = BucketCaps(agents=agents, rays=_rays(path, meta))
    inputs, outputs = commander_obs_dim(caps), COMMANDER_ACTION_DIM
    heads = 2 if _setting(meta, "action_dist") == "beta" else 1
    saved_in = {int(meta["obs_dim"]), int(policy.params.enc_w1.shape[0])}
    saved_out = {int(meta["action_dim"]), int(policy.params.pi_w.shape[1]) // heads}
    if saved_in != {inputs} or saved_out != {outputs} or agents != COMMANDER_ASSIGN_SLOTS:
        raise CoreModelError(
            f"{path}: the level-2 model has {sorted(saved_in)} inputs, {sorted(saved_out)} outputs and {agents} slots "
            f"of {COMMANDER_TEAMMATE_STRIDE} inputs, expected {inputs}, {outputs} and {COMMANDER_ASSIGN_SLOTS}"
        )
    _check_pair(path, meta, 2)
    _check_pair(path / LOWER_DIR, _read_meta(path / LOWER_DIR), 1)
    digests = {
        "level2": compute_checkpoint_digest(path),
        "level1": compute_checkpoint_digest(path / LOWER_DIR),
        "level0": compute_checkpoint_digest(path / LOWER_DIR / LOWER_DIR),
    }
    named_l0 = _named(meta, "l0_checkpoint_digest")
    if named_l0 is not None and named_l0 != digests["level0"]:
        raise CoreModelError(
            f"{path / LOWER_DIR / LOWER_DIR} is not the level-0 model that the level-2 model was trained on: it needs "
            f"the checkpoint with the digest {named_l0}, this one has {digests['level0']}"
        )
    lower = load_core_model(path / LOWER_DIR, commanded=True)
    if lower.level != "level1" or lower.lower is None:
        raise CoreModelError(f"{path / LOWER_DIR}: a level 2 needs a level-1 model that steers a level-0 model")
    _, l1_inputs, _ = _layout_widths(BucketCaps(rays=lower.rays), _model_obs_layout_version(lower))
    if int(lower.policy.meta["obs_dim"]) != l1_inputs + L2_ORDER_DIM:
        raise CoreModelError(f"{path / LOWER_DIR}: the level-1 model has no inputs for the orders of a level 2")
    dt = _positive("dt", _named(meta, "dt")) or DEFAULT_DT
    team = _ticks("team", _named(meta, "team"))
    if (caps.rays, dt) != (lower.rays, lower.dt) or (team is not None and team != lower.team):
        raise CoreModelError(f"{path}: the rays, ticks or team of the level 2 are not those of its level 1")
    stride = _ticks("stride", _named(meta, "stride") or _setting(meta, "decision_stride"))
    if stride is None:
        stride = DEFAULT_STRIDES["level2"]
        log.warning("the level-2 model names no stride: %d ticks", stride)
    hold = _order_hold(meta)
    max_ticks = _ticks("max_ticks", _named(meta, "max_ticks") or _setting(meta, "max_ticks"))
    commander = CoreCommander(policy, agents, stride, hold, max_ticks, digests)
    digest = hashlib.sha256()
    for name in (META_NAME, WEIGHTS_NAME):
        digest.update((path / name).read_bytes())
    digest.update(lower.digest.encode())
    return replace(lower, commander=commander, digest=digest.hexdigest())


def _read_meta(path: Path) -> Mapping[str, object]:
    try:
        meta = json.loads((path / META_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise CoreModelError(f"{path / META_NAME}: {e}") from e
    if not isinstance(meta, Mapping):
        raise CoreModelError(f"{path / META_NAME}: not an object")
    return meta


def _check_features(path: Path, meta: Mapping[str, object]) -> None:
    """Refuse a model that needs something of the network that this build's core can't calculate. `required_features`
    in the file lists, by its name in `config`, every option without which a forward pass gives something else."""
    required = meta.get("required_features", [])
    if not isinstance(required, list) or not all(isinstance(name, str) for name in required):
        raise CoreModelError(f"{path}: required_features is {required!r}, expected a list of names")
    used = set(required)
    used.update(n for n in NETWORK_OPTIONS if any(v not in (None, False) for v in (_named(meta, n), _setting(meta, n))))
    unknown = sorted(n for n in used if not hasattr(core_checkpoint, NETWORK_OPTIONS.get(n, "")))
    if unknown:
        raise CoreModelError(
            f"{path}: this build doesn't know the network option(s) {', '.join(unknown)}. Play the model with a newer "
            "build service"
        )


def _run_once(path: Path, policy: LoadedCorePolicy) -> None:
    """Run the network on zeros: arrays of sizes that don't fit each other else fail only in a round."""
    try:
        policy.act_fn(jnp.zeros((1, int(policy.meta["obs_dim"])), jnp.float32))
    except (TypeError, ValueError) as e:
        raise CoreModelError(f"{path}: the arrays in {WEIGHTS_NAME} don't fit each other: {e}") from e


def load_core_model(path: Path, *, commanded: bool = False) -> CoreModel:
    """Load a checkpoint of core. Raises `CoreModelError` for a model that can't play a puppet, and for every other
    error of the load. `commanded`: a level 2 gives the model its orders."""
    try:
        return _load_model(path, commanded=commanded)
    except CoreModelError:
        raise
    except Exception as e:
        raise CoreModelError(f"{path}: {type(e).__name__}: {e}") from e


def _load_model(path: Path, *, commanded: bool) -> CoreModel:
    _check_features(path, _read_meta(path))
    policy = load_core_policy(path)
    loaded = policy
    meta = policy.meta
    level = str(meta.get("level"))
    if level not in DEFAULT_STRIDES:
        raise CoreModelError(f"{path}: level {level!r} is not one of {sorted(DEFAULT_STRIDES)}")
    if level == "level2":
        commander = _load_commanded(path, policy)
        _run_once(path, loaded)
        return commander
    _check_level(meta)
    rays = _rays(path, meta)
    policy = _fit_to_puppet(path, policy, level, rays, commanded=commanded)
    _check_layout(meta)
    dt = _positive("dt", _named(meta, "dt"))
    if dt is None:
        dt = DEFAULT_DT
        log.warning("the model names no dt: %s s a tick", dt)
    lower = None
    if _named(meta, "lower_checkpoint") is not None:
        lower = _load_lower(path, level, rays, dt, _named(meta, "lower_checkpoint_digest"))
    stride = _ticks("stride", _named(meta, "stride") or _setting(meta, "decision_stride"))
    if stride is None:
        stride = DEFAULT_STRIDES[level]
        log.warning("the model names no stride: %d ticks, as %s has by default", stride, level)
    for field in dict.fromkeys(missing_inputs(rays).values()):
        log.warning("input %s is always %s: %s", field.name, field.stand_in, field.gap)
    for output in CORE_OUTPUTS:
        if output.gap:
            log.warning("output %s: %s", output.name, output.gap)
    max_ticks = _ticks("max_ticks", _named(meta, "max_ticks") or _setting(meta, "max_ticks"))
    team = _ticks("team", _named(meta, "team"))
    maps = _named(meta, "maps")
    map_digests = _named(meta, "map_digests")
    digest = hashlib.sha256()
    for name in (META_NAME, WEIGHTS_NAME):
        digest.update((path / name).read_bytes())
    if lower is not None:
        digest.update(lower.digest.encode())
    _run_once(path, loaded)
    return CoreModel(
        policy,
        level,
        rays,
        dt,
        stride,
        max_ticks,
        TEAM_SECURITY if team is None else team,
        tuple(str(name) for name in maps) if isinstance(maps, list | tuple) else (),
        {str(name): str(value) for name, value in map_digests.items()} if isinstance(map_digests, Mapping) else {},
        digest.hexdigest(),
        lower,
        obs_min_std_from_meta(meta),
    )


def _view_cosine(o: Observation, contact: Contact) -> float:
    """The cosine of the angle between the view and a contact.

    Without the stances both heads are at the same height above the feet, so the feet stand for the eyes."""
    yaw, pitch = math.radians(o.view[0]), math.radians(-o.view[1])
    look = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))
    gap = [b - a for a, b in zip(o.position, contact.position, strict=True)]
    return sum(a * b for a, b in zip(look, gap, strict=True)) / max(math.hypot(*gap), 1e-6)


def _in_view(o: Observation, contacts: Sequence[Contact], most: int) -> list[Contact]:
    """The `most` nearest contacts in the simulator's view cone and sight range, nearest first. The plugin reports those
    behind too."""
    edge = math.cos(math.radians(IDLE_CONE / 2))
    seen = [c for c in contacts if math.dist(o.position, c.position) <= MAX_RANGE and _view_cosine(o, c) >= edge]
    return sorted(seen, key=lambda c: math.dist(o.position, c.position))[:most]


@cache
def weapon_ids() -> Mapping[str, int]:
    """The rows of core's weapon table by weapon. Core keeps no names: it takes the firearms of the stat table, sorted,
    and leaves out those without a row."""
    doc = default_game_weapon_stats_doc()
    weapons = doc["weapons"]
    names = [name for name in sorted(weapons) if _extract_weapon_row(weapons[name], doc["ammo"]) is not None]
    return {name: row for row, name in enumerate(names)}


@cache
def launcher_ids() -> Mapping[str, int]:
    """Launcher table rows by weapon classname (and full launcher key), matching ``build_launcher_tables``."""
    doc = default_game_launcher_table_doc()
    launchers = doc.get("launchers", {})
    out: dict[str, int] = {}
    row = 0
    for key in sorted(launchers):
        if not isinstance(launchers[key], Mapping):
            continue
        out[key] = row
        base_name = key.split("+", 1)[0]
        out.setdefault(base_name, row)
        row += 1
    return out


def _blinded(o: Observation) -> bool:
    """Whether a flash hides everybody at this step. Core draws it at each step: the longer the flash still lasts, the
    more often. The same request gives the same draw."""
    left = 0.0 if o.body is None else o.body.blind or 0.0
    return left > 0.0 and random.Random(f"{o.player}/{o.time}").random() < left / (DEFAULT_FLASH_FULL_TICKS * TICK)


def _heard_shot(sound: Sound, intervals: npt.NDArray[np.float32]) -> bool:
    """Whether core still hears the shot: in the step after it, and until the gun can fire again. `intervals` is the
    column of core's weapon table. Core has no sound for a launcher."""
    shot = sound.shot
    if shot is None or default_game_weapon_stats_doc()["weapons"].get(shot.weapon, {}).get("type") not in (
        None,
        "ballistic",
    ):
        return False
    row = weapon_ids().get(shot.weapon)
    return shot.new or (row is not None and shot.age < float(intervals[row]))


def _held_weapon(o: Observation) -> str | None:
    return next((g.weapon for g in o.guns or () if g.held), None)


@cache
def _loads_single_rounds(weapon: str) -> bool:
    try:
        return stat_row(weapon).round_by_round
    except KeyError:
        return False


def _spare_rounds(o: Observation) -> int:
    """The loose rounds that the puppet carries for its gun. The plugin counts magazines, or rounds for a gun that loads
    them one by one."""
    if o.gun is None:
        return 0
    held = _held_weapon(o)
    size = 1 if held is not None and _loads_single_rounds(held) else o.gun.magazine_size
    return o.gun.magazines * size


def _own_team(o: Observation, least: int) -> tuple[int, int]:
    """The living and the dead others of its team, as slots, at least `least` of them living. Core's input is the living
    share of the slots, so a team with too few living for that is taken several times."""
    myself = o.health > 0
    alive, size = o.team_alive, o.team_size
    if alive is None or not size:
        return least, 0
    alive = min(alive, size)
    times = max(1, math.ceil((least + myself) / alive)) if alive else 1
    size, alive = times * size, times * alive
    if size > MATES + 1:
        # More than the slots hold: the nearest share that they can give.
        size, alive = MATES + 1, round(alive / size * (MATES + 1))
    living = max(alive - myself, least)
    return living, max(size - 1 - living, 0)


class Hands:
    """The grenade that core would have in the hand of each puppet of a team, one row each: the state of core's
    `_resolve_cook_and_throw_state`, run on the brain's own orders. The plugin's `held` corrects its time, and the
    plugin's throw state ends it. Also where each puppet's charge lies, about: the plugin only says that it is out."""

    def __init__(self, rows: int, dt: float) -> None:
        self.dt = dt
        self.kind = np.zeros(rows, np.int8)
        self.ticks = np.zeros(rows, np.int16)  # core's `cooking_hold_ticks`: ticks since the button went down
        self.underhand = np.zeros(rows, np.bool_)
        self.near = np.zeros(rows, np.bool_)  # its charge is out and within reach of the detonator
        self._since = np.zeros(rows)  # the time of the order that started the hold
        self._press: list[float | None] = [None] * rows
        self._seen = np.zeros(rows, np.bool_)  # the plugin has shown the throw
        self._free = np.zeros(rows)  # until when core's hands are busy after a release
        self._charge: list[Vec3 | None] = [None] * rows
        self._laying = np.zeros(rows, np.bool_)

    def reset(self, row: int) -> None:
        """Nothing in the hand: the puppet died or the row is new."""
        self._drop(row)
        self._free[row] = 0.0

    def _drop(self, row: int) -> None:
        self.kind[row], self.ticks[row], self.underhand[row] = ORD_NONE, 0, False

    def table(self) -> npt.NDArray[np.int16]:
        """`[rows, 4]`: the kind, the ticks, underhand and the charge within reach, as `input_vectors` takes them."""
        return np.stack([self.kind, self.ticks, self.underhand, self.near], axis=1).astype(np.int16)

    def see(self, row: int, o: Observation, state: str | None, held: float | None) -> Observation:
        """Take the request of the puppet at the time `o.time`; `state` and `held` are what the plugin says of its
        throw. Returns the observation as core would count it."""
        if o.health <= 0:
            self.reset(row)
            self.near[row] = False
            return o
        self._see_charge(row, o, state)
        if self.kind[row]:
            if state is not None:
                self._seen[row] = True
            elif self._seen[row] or o.time - self._since[row] > REFUSED_AFTER:
                # The grenade is gone, or the plugin refused the order.
                self._drop(row)
        body = o.body or BodyState()
        if not self.kind[row]:
            busy = float(self._free[row]) - o.time
            if busy <= 1e-6:
                return o
            return replace(o, body=replace(body, throw_left=max(body.throw_left or 0.0, busy)))
        if held is not None:
            self._press[row] = o.time - held
        press = self._press[row]
        if press is None:
            # Until the button goes down the plugin reports nothing: the game takes `COOK_EQUIP_SECONDS` from the order.
            ticks = min(round((o.time - self._since[row]) / self.dt) - round(COOK_EQUIP_SECONDS / self.dt), 0)
        else:
            ticks = round((o.time - press) / self.dt)
        self.ticks[row] = ticks
        if state is None:
            return o
        # Core counts the grenade until it leaves the hand, and the hands are busy only from then on. The plugin takes
        # it out of the stock at once.
        kind = int(self.kind[row])
        stock = body.ordnance
        if stock is not None:
            stock = tuple(n + (i == kind - ORD_FRAG) for i, n in enumerate(stock))
        frags = body.frags if body.frags is None or kind != ORD_FRAG else body.frags + 1
        return replace(o, body=replace(body, ordnance=stock, frags=frags, throw_left=0.0))

    def _see_charge(self, row: int, o: Observation, state: str | None) -> None:
        if o.body is None or not o.body.charge_out:
            self._charge[row], self._laying[row] = None, False
        else:
            if self._charge[row] is None:
                self._laying[row] = True
            # It leaves the hand near where the puppet is at the end of the throw that lays it.
            if self._laying[row]:
                self._charge[row] = o.position
                self._laying[row] = state is not None
        spot = self._charge[row]
        self.near[row] = spot is not None and math.dist(o.position, spot) <= C4_DETONATE_MAX_RANGE

    def act(self, row: int, o: Observation, code: int, underhand: bool) -> tuple[int, bool | None, bool]:
        """Take the model's action of this tick: `code` is the ordnance that it deploys, `ORD_NONE` for none. Returns
        the ordnance to order, whether to hold it (None: a throw that knows no hold) and whether it is underhand."""
        kind = int(self.kind[row])
        if kind:
            under = bool(self.underhand[row])
            earliest = UNDERHAND_EARLIEST_RELEASE_SECONDS if under else OVERHAND_EARLIEST_RELEASE_SECONDS
            if code == ORD_NONE and self.ticks[row] + 1 >= round(earliest / self.dt):
                self._drop(row)
                # Core starts its timer in this tick: the next observation still reads the whole of it.
                self._free[row] = o.time + self.dt + DEFAULT_THROW_BUSY_SECONDS
                return kind, False, under
            return kind, code != ORD_NONE, under
        if not ORD_FRAG <= code <= ORD_INCENDIARY:
            return code, None, False
        body = o.body or BodyState()
        if (body.throw_left or 0.0) > 0 or body.on_ladder or not live_ordnance_mask([o])[0, code]:
            return ORD_NONE, None, False
        self.kind[row], self.underhand[row] = code, underhand
        self.ticks[row] = -round(COOK_EQUIP_SECONDS / self.dt)
        self._since[row], self._press[row], self._seen[row] = o.time, None, False
        return code, True, underhand


class _Known(NamedTuple):
    """What each puppet knows, one row per puppet. The slots hold the puppet, then the enemies that it sees, then those
    that make a sound. An enemy can be in both parts: core reads a sound and a sight apart. From `SLOTS` on stand the
    others of its team, those that it sees first."""

    position: npt.NDArray[np.float32]  # rows x ROW x 3, in the places of the map's tables
    used: npt.NDArray[np.bool_]  # rows x ROW
    dead: npt.NDArray[np.bool_]  # rows x ROW
    zone_marker: npt.NDArray[np.bool_]  # rows x ROW: stands only in the capture zone, to make it contested
    seen: npt.NDArray[np.bool_]  # rows x ROW
    shooting: npt.NDArray[np.bool_]  # rows x ROW
    silenced: npt.NDArray[np.bool_]  # rows x ROW
    speed: npt.NDArray[np.float32]  # rows x ROW: over the ground, for the steps of an enemy
    stance: npt.NDArray[np.int8]  # rows x ROW: of those that it sees
    enemy_yaw: npt.NDArray[np.float32]  # rows x ROW: facing yaw of visible enemies when reported
    enemy_yaw_known: npt.NDArray[np.bool_]  # rows x ROW: True when contact.yaw was reported
    enemy_slot: npt.NDArray[np.int8]  # rows x ROW: KNIFE_SLOT of an enemy with its melee weapon out, else 0
    enemy_weapon: npt.NDArray[np.int32]  # rows x ROW: weapon_id of visible enemies (-1 when unknown)
    yaw: npt.NDArray[np.float32]
    pitch: npt.NDArray[np.float32]  # up
    health: npt.NDArray[np.float32]
    weapon: npt.NDArray[np.int32]  # the row in core's weapon table; -1: none, core then gives no stats
    rounds: npt.NDArray[np.int16]
    spare_rounds: npt.NDArray[np.int16]
    reloading: npt.NDArray[np.int8]
    stage: npt.NDArray[np.int16]
    capture_progress: npt.NDArray[np.float32]
    body: dict[str, npt.NDArray[Any]]  # the `reported` inputs by name
    tick: npt.NDArray[np.int32]
    hands: npt.NDArray[np.int16]  # rows x 4: `Hands.table`


def _reports(observations: Sequence[Observation]) -> dict[str, npt.NDArray[Any]]:
    """The `reported` inputs by name, one row per puppet, with the stand-in value for what a request leaves out."""
    values = {}
    for field in (*BODY_INPUTS, *ORDNANCE_STOCK_INPUTS, *MACRO_INPUTS, *SENSE_VALUES):
        if field.reported:
            stand_in = (field.stand_in,) * field.width if field.width > 1 else field.stand_in
            rows = [_report(o, field.name) for o in observations]
            values[field.name] = np.asarray([stand_in if v is None else v for v in rows], np.float32)
    # A dead player of the simulator stands still.
    values["velocity"][[o.health <= 0 for o in observations]] = 0.0
    return values


@cache
def _switch_times() -> Mapping[str, Any]:
    return weapon_switch.load()


def _coming_draw(o: Observation, team: int) -> float:
    """The seconds of the draw that follows the running put-away (`BodyState.draw_next`)."""
    body = o.body
    assert body is not None
    table = _switch_times()
    times = table["weapons"].get(body.draw_next, {})
    seconds = times.get("draw", DEFAULT_DRAW_SECONDS)
    if o.gun is not None and o.gun.rounds == 0 and "draw_empty" in times:
        seconds = times["draw_empty"]
    elif body.draw_first:
        seconds = times.get("first_draw", seconds)
    return seconds / (table["coop_bot_draw_rate"] if team == TEAM_INSURGENT else 1.0)


def _whole_switch(values: dict[str, npt.NDArray[Any]], observations: Sequence[Observation], team: int) -> None:
    """Core tells the whole time of a switch from its start and lowers the gun until its end. The game counts the
    put-away first and the draw only once it runs, and its lowered flag says neither."""
    for row, o in enumerate(observations):
        body = o.body
        if body is None or not (body.drawing or body.draw_next):
            continue
        values["gun_lowered"][row] = 1.0
        if body.draw_next and body.fire_left is not None:
            values["weapon_ready"][row] = min((body.fire_left + _coming_draw(o, team)) / READY_SECONDS, 1.0)


def _known(  # noqa: PLR0915
    observations: Sequence[Observation],
    origin: npt.NDArray[np.float64],
    dt: float,
    last: int,
    intervals: npt.NDArray[np.float32],
    *,
    hands: npt.NDArray[np.int16] | None = None,
    melee: bool = False,
    switch_team: int | None = None,
) -> _Known:
    """`melee`: the model's inputs know the melee slot. `switch_team`: the puppets' team, for a model that is told the
    whole time of a switch (`WHOLE_SWITCH_SINCE`)."""
    rows = len(observations)
    body = _reports(observations)
    if switch_team is not None:
        _whole_switch(body, observations, switch_team)
    enemy_slot = np.zeros((rows, ROW), np.int8)
    if melee:
        body["active_slot"][[o.melee == "held" for o in observations]] = KNIFE_SLOT
        observations = [_behind_melee(o) for o in observations]
    position = np.zeros((rows, ROW, 3), np.float32)
    used, dead, zone_marker, seen, shooting, silenced = (np.zeros((rows, ROW), np.bool_) for _ in range(6))
    speed = np.zeros((rows, ROW), np.float32)
    stance = np.zeros((rows, ROW), np.int8)
    enemy_yaw = np.zeros((rows, ROW), np.float32)
    enemy_yaw_known = np.zeros((rows, ROW), np.bool_)
    enemy_weapon = np.full((rows, ROW), -1, np.int32)
    w_ids = weapon_ids()
    l_ids = launcher_ids()
    num_firearms = len(w_ids)
    for row, o in enumerate(observations):
        blinded = _blinded(o)
        contacts = [] if blinded else _in_view(o, o.enemies, SLOTS - 1)
        places = [o.position, *(c.position for c in contacts)]
        stance[row, 1 : len(places)] = [c.stance or 0 for c in contacts]
        for slot_i, c in enumerate(contacts, 1):
            if c.yaw is not None:
                enemy_yaw[row, slot_i] = float(c.yaw)
                enemy_yaw_known[row, slot_i] = True
            if melee and c.melee:
                enemy_slot[row, slot_i] = KNIFE_SLOT
            if c.weapon is not None:
                if c.weapon in w_ids:
                    enemy_weapon[row, slot_i] = w_ids[c.weapon]
                elif c.weapon in l_ids:
                    enemy_weapon[row, slot_i] = num_firearms + l_ids[c.weapon]
        seen[row, 1 : len(places)] = True
        near = sorted(o.sounds or (), key=lambda s: math.dist(o.position, s.position))
        for slot, sound in enumerate(near[: SLOTS - len(places)], len(places)):
            shooting[row, slot] = _heard_shot(sound, intervals)
            silenced[row, slot] = sound.shot is not None and sound.shot.silenced
            speed[row, slot] = sound.speed
            places.append(sound.position)
        position[row, : len(places)] = np.asarray(places) - (*origin, 0.0)
        used[row, : len(places)] = True
        allies = [] if blinded else _in_view(o, o.allies, MATES - 1)
        contested = o.objective is not None and o.objective.contested
        living, fallen = _own_team(o, len(allies) + contested)
        mates = slice(SLOTS, SLOTS + len(allies))
        if allies:
            position[row, mates] = np.asarray([c.position for c in allies]) - (*origin, 0.0)
        stance[row, mates] = [c.stance or 0 for c in allies]
        seen[row, mates] = True
        used[row, SLOTS : SLOTS + living + fallen] = True
        dead[row, SLOTS + living : SLOTS + living + fallen] = True
        if contested:
            # A living one of each team that it doesn't see stands in the zone.
            zone_marker[row, [SLOTS + len(allies), SLOTS + MATES]] = True
            used[row, SLOTS + MATES] = True
    guns = [GunCount(0, 0, 0, False) if o.gun is None else o.gun for o in observations]
    return _Known(
        hands=np.zeros((rows, 4), np.int16) if hands is None else hands,
        position=position,
        used=used,
        dead=dead,
        zone_marker=zone_marker,
        seen=seen,
        shooting=shooting,
        silenced=silenced,
        speed=speed,
        stance=stance,
        enemy_yaw=enemy_yaw,
        enemy_yaw_known=enemy_yaw_known,
        enemy_weapon=enemy_weapon,
        enemy_slot=enemy_slot,
        yaw=np.asarray([o.view[0] for o in observations], np.float32),
        # The plugin's pitch is the engine's, which grows downward.
        pitch=np.asarray([-o.view[1] for o in observations], np.float32),
        health=np.asarray([o.health for o in observations], np.float32),
        weapon=np.asarray([weapon_ids().get(_held_weapon(o) or "", -1) for o in observations], np.int32),
        rounds=np.asarray([g.rounds + g.chambered for g in guns], np.int16),
        spare_rounds=np.asarray([_spare_rounds(o) for o in observations], np.int16),
        reloading=np.asarray([g.reloading for g in guns], np.int8),
        stage=np.asarray([0 if o.objective is None else o.objective.index for o in observations], np.int16),
        capture_progress=np.asarray(
            [0.0 if o.objective is None else o.objective.captured_fraction for o in observations], np.float32
        ),
        body=body,
        # A round of the training ends at its last tick, so the model never saw a later time.
        tick=np.asarray([min(round(o.time / dt), last) for o in observations], np.int32),
    )


def _core_state(
    known: _Known,
    team: int,
    tables: SimStaticTables,
    config: SimConfig,
    cell_size: float,
    *,
    waypoint_area_idx: jax.Array | None = None,
) -> SimState:
    """The rows as core's state. What a request leaves out gets its stand-in value here."""
    rows = known.yaw.shape[0]
    empty = init_empty_state(jax.random.key(0), rows, config.caps)
    slot = jnp.arange(ROW)
    enemy = TEAM_INSURGENT if team == TEAM_SECURITY else TEAM_SECURITY
    own = (slot == 0) | ((slot >= SLOTS) & (slot < SLOTS + MATES))
    teams = jnp.where(own, team, UNCOUNTED_TEAM).at[SLOTS + MATES].set(enemy)
    position = jnp.asarray(known.position)
    zones = tables.objective_zones
    if zones is not None:
        center = jnp.nan_to_num(zones[jnp.clip(jnp.asarray(known.stage), 0, zones.shape[0] - 1), :3])
        position = jnp.where(jnp.asarray(known.zone_marker)[..., None], center[:, None], position)
    # Core takes the area with the nearest centre, not the one that holds the player.
    far = jnp.arange(tables.area_centers.shape[0]) >= tables.num_areas
    gaps = ((position[:, 0, None] - tables.area_centers) ** 2).sum(-1)
    area = jnp.argmin(jnp.where(far, jnp.inf, gaps), axis=-1)

    def mine(values: npt.NDArray[Any] | jax.Array, others: jax.Array) -> jax.Array:
        """The puppet's own value in slot 0, core's empty value in the other slots."""
        return others.at[:, 0].set(jnp.asarray(values, others.dtype))

    a, body = empty.agents, known.body
    agents = a._replace(
        pos=position,
        yaw=mine(known.yaw, jnp.asarray(known.enemy_yaw, a.yaw.dtype)),
        pitch=mine(known.pitch, a.pitch),
        health=mine(known.health, jnp.full_like(a.health, 100.0)),
        alive=mine(known.health > 0, jnp.asarray(known.used) & ~jnp.asarray(known.dead)),
        vel=mine(body["velocity"], a.vel.at[..., 0].set(jnp.asarray(known.speed))),
        stance=mine(body["stance"], jnp.asarray(known.stance, a.stance.dtype)),
        # The share of a full bar of 1.
        stamina=mine(body["stamina"], a.stamina),
        # The speed of an enemy is 0 in the air.
        on_ground=mine(body["on_ground"], jnp.ones_like(a.on_ground)),
        on_ladder=mine(body["on_ladder"], a.on_ladder),
        area_idx=mine(area, a.area_idx),
        cooking_kind=mine(known.hands[:, 0], a.cooking_kind),
        cooking_hold_ticks=mine(known.hands[:, 1], a.cooking_hold_ticks),
        cooking_underhand=mine(known.hands[:, 2], a.cooking_underhand),
        waypoint_area_idx=(
            a.waypoint_area_idx if waypoint_area_idx is None else mine(waypoint_area_idx, a.waypoint_area_idx)
        ),
        team=jnp.broadcast_to(teams, a.team.shape).astype(a.team.dtype),
        active_mask=jnp.asarray(known.used),
        frag_stock=mine(jnp.round(body["frag_stock"] * MOST_FRAGS), a.frag_stock),
        # The other kinds. The frags count from `frag_stock` alone, not also from here.
        ordnance_stock=a.ordnance_stock.at[:, 0, :ORD_SMOKE]
        .set(0)
        .at[:, 0, ORD_SMOKE:]
        .set(jnp.asarray(body["ordnance_stock"], a.ordnance_stock.dtype)),
        throw_busy_timer=mine(body["throw_busy"] * DEFAULT_THROW_BUSY_SECONDS, a.throw_busy_timer),
        motor=a.motor._replace(
            stamina_max=jnp.ones_like(a.stamina),
            lean=mine(body["lean"], a.motor.lean),
            crouch_frac=mine(body["crouch_share"], a.motor.crouch_frac),
            stance_timer=mine(body["stance_changing"], a.motor.stance_timer),
            # Only the lowered gun reads it, so it carries the plugin's flag, whatever lowers the gun.
            wall_blocked=mine(body["gun_lowered"] > 0, a.motor.wall_blocked),
            crawl_time=mine(body["crawl_blocks_reload"] * CRAWL_LOWER_SECONDS, a.motor.crawl_time),
        ),
        weapon=a.weapon._replace(
            sights_up=mine(body["sights"], a.weapon.sights_up),
            # Core only asks whether it is above 0.
            # The puppet's own is the time until its gun is ready. Core gives none during a reload.
            fire_cooldown=mine(
                body["weapon_ready"] * READY_SECONDS, jnp.asarray(known.shooting).astype(a.weapon.fire_cooldown.dtype)
            ),
            melee_cooldown=mine(body["weapon_ready"] * READY_SECONDS, a.weapon.melee_cooldown),
            suppressed_weapon=jnp.asarray(known.silenced),
            weapon_id=mine(known.weapon, jnp.asarray(known.enemy_weapon, a.weapon.weapon_id.dtype)),
            ammo_in_clip=mine(known.rounds, a.weapon.ammo_in_clip),
            ammo_reserve=mine(known.spare_rounds, a.weapon.ammo_reserve),
            reload_kind=mine(known.reloading, a.weapon.reload_kind),
            reload_elapsed=mine(body["reload_elapsed"] * RELOAD_SECONDS, a.weapon.reload_elapsed),
            slot=mine(body["active_slot"], jnp.asarray(known.enemy_slot, a.weapon.slot.dtype)),
            # Core only asks whether it is a weapon.
            other_slot_weapon_id=mine(body["has_other_slot"] - 1, a.weapon.other_slot_weapon_id),
            other_slot_clip=mine(jnp.round(body["other_slot_ammo"] * OTHER_CLIP), a.weapon.other_slot_clip),
        ),
    )
    sight = empty.perception.sight_matrix.at[:, 0].set(jnp.asarray(known.seen))
    # Core only asks whether a player is still blind or deaf. A deaf one hears by the share that it has left.
    p = empty.perception
    perception = p._replace(
        sight_matrix=sight,
        blind_ticks=mine(body["blind"] > 0, p.blind_ticks),
        deaf_ticks=mine(body["deaf"] > 0, p.deaf_ticks),
        deaf_hearing_scale=mine(body["deaf_share"], p.deaf_hearing_scale),
        suppression=mine(body["suppression"] * MAX_LEVEL, p.suppression),
    )
    stand = tables.hull_sdf_stand
    if config.caps.rays and (stand is not None or tables.hull_grid is not None):
        sdf_stand = jnp.zeros((1, 1), dtype=jnp.float32) if stand is None else stand

        def ring(place: jax.Array) -> jax.Array:
            return cast_ray_ring_sdf(
                sdf_stand,
                tables.hull_grid,
                jnp.zeros(2, jnp.float32),
                cell_size,
                place,
                jnp.float32(0.0),
                config.caps.rays,
                sdf_crouch=tables.hull_sdf_crouch,
                free_grid=tables.hull_free,
                hull_ray_packed=tables.hull_ray_packed,
            )

        perception = perception._replace(ray_ring=perception.ray_ring.at[:, 0].set(jax.vmap(ring)(position[:, 0])))
    objectives = empty.objectives._replace(
        stage=jnp.asarray(known.stage),
        cache_health=jnp.asarray(body["cache_health"] * FULL_CACHE, empty.objectives.cache_health.dtype),
        capture_progress=jnp.asarray(known.capture_progress),
        counterattack=jnp.asarray(body["counterattack"]).astype(empty.objectives.counterattack.dtype),
        # Core has one clock: that of the round, or that of a running counterattack.
        counter_ticks=jnp.round(
            jnp.where(body["counterattack"] > 0, body["counterattack_time_rem"], body["round_time_rem"]) / config.dt
        ).astype(empty.objectives.counter_ticks.dtype),
    )
    none = jnp.zeros((rows, ROW), jnp.bool_)
    siderail_active = body["siderail_on"] > 0
    has_light_mask = body["has_light"] > 0
    has_laser_mask = body["has_laser"] > 0
    gear = GearToggleState(
        light_on=mine(siderail_active & has_light_mask, none),
        laser_on=mine(siderail_active & has_laser_mask, none),
        nvg_on=none,
        has_light=mine(has_light_mask, none),
        has_laser=mine(has_laser_mask, none),
        has_nvg=none,
    )
    return empty._replace(
        tick=jnp.asarray(known.tick),
        agents=agents,
        perception=perception,
        objectives=objectives,
        gear=gear,
    )


def _as_reported(known: _Known, tables: SimStaticTables) -> SimStaticTables:
    """The tables with which core's input function says what the plugin reports.

    Core works out from the map who is in the capture zone and whether a cache stands. So each row gets zones of its
    own, which reach the puppet or not. A zone of radius 0 holds only those that stand in it to make it contested, one
    of radius -1 nobody. The plugin has asked the game whether the gun can reload in a crawl, so core's rule for that
    is off."""
    weapons = tables.weapon_tables
    if isinstance(weapons, BallisticsTables):
        tables = tables._replace(weapon_tables=weapons._replace(can_reload_crawl=None))
    zones = tables.objective_zones
    if zones is None:
        return tables
    rows = known.yaw.shape[0]
    contested = jnp.asarray(known.zone_marker)[:, SLOTS + MATES]
    radius = jnp.where(known.body["in_capture_zone"] > 0, jnp.inf, jnp.where(contested, 0.0, -1.0))
    zones = jnp.broadcast_to(zones, (rows, *zones.shape))
    cache = known.body["is_cache"][:, None]
    zones = zones.at[..., 3].set(radius[:, None]).at[..., 4].set(jnp.where(cache < 0, zones[..., 4], cache))
    return tables._replace(objective_zones=zones, objective_area_mask=None)


@jax.jit
def _advance_live_waypoints_jit(
    pos: jax.Array,
    stage: jax.Array,
    alive: jax.Array,
    *,
    prev_waypoint: jax.Array,
    prev_stage: jax.Array,
    prev_alive: jax.Array,
    prev_pos: jax.Array,
    prev_anchor_pos: jax.Array,
    prev_stuck_ticks: jax.Array,
    moving_mask: jax.Array,
    tables: SimStaticTables,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Advance per-puppet held nav waypoint and stuck-recovery state using core's ``advance_waypoint_state``."""
    rows = pos.shape[0]
    empty = init_empty_state(jax.random.key(0), rows, BucketCaps(agents=1, rays=0))
    far = jnp.arange(tables.area_centers.shape[0]) >= tables.num_areas
    gaps = ((pos[:, None, :] - tables.area_centers[None, :, :]) ** 2).sum(-1)
    area = jnp.argmin(jnp.where(far[None, :], jnp.inf, gaps), axis=-1).astype(jnp.int32)
    agents = empty.agents._replace(
        pos=pos[:, None, :].astype(jnp.float32),
        alive=alive[:, None].astype(jnp.bool_),
        active_mask=jnp.ones((rows, 1), dtype=jnp.bool_),
        area_idx=area[:, None],
        waypoint_area_idx=prev_waypoint[:, None].astype(jnp.int32),
        waypoint_anchor_pos=prev_anchor_pos[:, None, :].astype(jnp.float32),
        waypoint_stuck_ticks=prev_stuck_ticks[:, None].astype(jnp.int32),
    )
    reset_mask = ((stage != prev_stage) | (~alive) | (alive & (~prev_alive)))[:, None]
    out = advance_waypoint_state(
        agents,
        tables,
        stage.astype(jnp.int32),
        reset_mask=reset_mask,
        prev_pos=prev_pos[:, None, :].astype(jnp.float32),
        moving_mask=moving_mask[:, None].astype(jnp.bool_),
    )
    return out.waypoint_area_idx[:, 0], out.waypoint_anchor_pos[:, 0, :], out.waypoint_stuck_ticks[:, 0]


def advance_live_waypoints(
    observations: Sequence[Observation],
    prev_waypoint: npt.NDArray[np.int32],
    prev_stage: npt.NDArray[np.int32],
    prev_alive: npt.NDArray[np.bool_],
    spec: MapSpec,
    *,
    prev_pos: npt.NDArray[np.float32] | None = None,
    prev_anchor_pos: npt.NDArray[np.float32] | None = None,
    prev_stuck_ticks: npt.NDArray[np.int32] | None = None,
    moving_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.bool_],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.int32],
]:
    """Update per-puppet held nav waypoints and stuck-recovery trackers for live inference with exact core parity."""
    origin = np.asarray(spec.origin_xy, dtype=np.float64)
    pos = np.asarray(
        [[o.position[0] - origin[0], o.position[1] - origin[1], o.position[2]] for o in observations],
        dtype=np.float32,
    )
    stage = np.asarray([0 if o.objective is None else o.objective.index for o in observations], dtype=np.int32)
    alive = np.asarray([o.health > 0 for o in observations], dtype=np.bool_)
    prev_pos_arr = np.full_like(pos, np.nan) if prev_pos is None else np.asarray(prev_pos, dtype=np.float32)
    prev_anchor_arr = (
        np.full_like(pos, np.nan) if prev_anchor_pos is None else np.asarray(prev_anchor_pos, dtype=np.float32)
    )
    prev_stuck_arr = (
        np.zeros(len(observations), dtype=np.int32)
        if prev_stuck_ticks is None
        else np.asarray(prev_stuck_ticks, dtype=np.int32)
    )
    moving_arr = (
        np.ones(len(observations), dtype=np.bool_) if moving_mask is None else np.asarray(moving_mask, dtype=np.bool_)
    )
    next_wp, next_anchor, next_stuck = _advance_live_waypoints_jit(
        jnp.asarray(pos),
        jnp.asarray(stage),
        jnp.asarray(alive),
        prev_waypoint=jnp.asarray(prev_waypoint, dtype=jnp.int32),
        prev_stage=jnp.asarray(prev_stage, dtype=jnp.int32),
        prev_alive=jnp.asarray(prev_alive, dtype=jnp.bool_),
        prev_pos=jnp.asarray(prev_pos_arr, dtype=jnp.float32),
        prev_anchor_pos=jnp.asarray(prev_anchor_arr, dtype=jnp.float32),
        prev_stuck_ticks=jnp.asarray(prev_stuck_arr, dtype=jnp.int32),
        moving_mask=jnp.asarray(moving_arr, dtype=jnp.bool_),
        tables=spec.tables,
    )
    return (
        np.array(next_wp, dtype=np.int32, copy=True),
        stage,
        alive,
        pos,
        np.array(next_anchor, dtype=np.float32, copy=True),
        np.array(next_stuck, dtype=np.int32, copy=True),
    )


@partial(jax.jit, static_argnames=("team", "config", "cell_size", "v5"))
def _exam_order_jit(
    known: _Known, tables: SimStaticTables, *, team: int, config: SimConfig, cell_size: float, v5: bool
) -> jax.Array:
    state = _core_state(known, team, tables, config, cell_size)
    project = project_l1_directive_obs_v5 if v5 else project_l1_directive_obs
    return project(_fixed_objective_l1_directive(state, tables), state.agents)[:, 0]


def exam_order_inputs(observations: Sequence[Observation], team: int, spec: MapSpec, model: CoreModel) -> jax.Array:
    """The directive inputs of core's 8v8 level-0 exam, one row per observation: walk to the active objective with
    full urgency, watch towards it, no utility. Core's own order and projection, on the state the other inputs come
    from."""
    max_ticks = spec.rules.round_time_ticks if model.max_ticks is None else model.max_ticks
    return _exam_order_jit(
        _known(
            observations,
            np.asarray(spec.origin_xy, np.float64),
            model.dt,
            max_ticks,
            np.asarray(spec.tables.weapon_tables.fire_interval),
        ),
        spec.tables,
        team=team,
        config=replace(spec.config, dt=model.dt, caps=replace(spec.config.caps, agents=ROW, rays=model.rays)),
        cell_size=spec.cell_size,
        v5=is_legacy_v5_model(model),
    )


@partial(jax.jit, static_argnames=("team", "config", "cell_size", "max_ticks", "drop_macro_obs", "keep_v6_ord_stock"))
def _vectors(
    known: _Known,
    tables: SimStaticTables,
    waypoint_area_idx: jax.Array,
    *,
    team: int,
    config: SimConfig,
    cell_size: float,
    max_ticks: int,
    drop_macro_obs: bool = False,
    keep_v6_ord_stock: bool = False,
) -> jax.Array:
    state = _core_state(known, team, tables, config, cell_size, waypoint_area_idx=waypoint_area_idx)
    obs = build_obs(
        state,
        config,
        max_ticks=max_ticks,
        tables=_as_reported(known, tables),
        enemy_yaw_known=jnp.asarray(known.enemy_yaw_known),
    )[:, 0]
    # Core looks for the charge in its world, which is empty here.
    c4 = l0_obs_dim(config.caps) + ORDNANCE_STOCK_OBS_DIM
    obs = obs.at[:, c4].set(jnp.asarray(known.hands[:, 3], obs.dtype))
    if not drop_macro_obs:
        return obs
    if keep_v6_ord_stock:
        v7_obs = v8_obs_to_v7_obs(obs, num_rays=int(config.caps.rays))
        l0_v7 = l0_obs_dim(config.caps) - _ENEMY_OBS_DELTA
        cook_start = l0_v7 - COOKING_OBS_DIM
        return jnp.concatenate(
            [v7_obs[..., :cook_start], v7_obs[..., l0_v7 : l0_v7 + ORDNANCE_STOCK_OBS_DIM]],
            axis=-1,
        )
    return slice_l0_obs(obs, config.caps)


@partial(jax.jit, static_argnames=("team", "config", "cell_size", "max_slots"))
def _live_enemy_slots_jit(
    known: _Known,
    tables: SimStaticTables,
    *,
    team: int,
    config: SimConfig,
    cell_size: float,
    max_slots: int,
) -> jax.Array:
    state = _core_state(known, team, tables, config, cell_size)
    agents = state.agents
    yaw_rad = jnp.deg2rad(agents.yaw.astype(jnp.float32))
    fwd_xy = jnp.stack([jnp.cos(yaw_rad), jnp.sin(yaw_rad)], axis=-1)
    right_xy = jnp.stack([jnp.sin(yaw_rad), -jnp.cos(yaw_rad)], axis=-1)
    enemy_pair = (
        (agents.team[:, :, None] != agents.team[:, None, :]) & agents.active_mask[:, None, :] & agents.alive[:, None, :]
    )
    slots = build_visible_enemy_set_obs(
        state,
        enemy_pair=enemy_pair,
        fwd_xy=fwd_xy,
        right_xy=right_xy,
        tables=tables,
        max_slots=max_slots,
        enemy_yaw_known=jnp.asarray(known.enemy_yaw_known),
    )
    return slots[:, 0]


def live_enemy_set_slots(
    observations: Sequence[Observation],
    team: int,
    spec: MapSpec,
    model: CoreModel,
    *,
    max_slots: int = SLOTS - 1,
) -> jax.Array:
    """Build ``float32[B, max_slots, ENEMY_SLOT_DIM]`` for all visible enemy contacts (up to ``SLOTS - 1``)."""
    max_ticks = spec.rules.round_time_ticks if model.max_ticks is None else model.max_ticks
    return _live_enemy_slots_jit(
        _known(
            observations,
            np.asarray(spec.origin_xy, np.float64),
            model.dt,
            max_ticks,
            np.asarray(spec.tables.weapon_tables.fire_interval),
            melee=_model_obs_layout_version(model) >= MELEE_INPUT_SINCE,
        ),
        spec.tables,
        team=team,
        config=replace(spec.config, dt=model.dt, caps=replace(spec.config.caps, agents=ROW, rays=model.rays)),
        cell_size=spec.cell_size,
        max_slots=max_slots,
    )


def input_vectors(
    observations: Sequence[Observation],
    team: int,
    spec: MapSpec,
    model: CoreModel,
    *,
    waypoint_area_idx: npt.NDArray[np.int32] | None = None,
    hands: npt.NDArray[np.int16] | None = None,
) -> jax.Array:
    """The model's inputs, one row per observation, from core's own function. Compiles once per number of rows.
    `hands` is `Hands.table`, None for empty hands and no charge."""
    max_ticks = spec.rules.round_time_ticks if model.max_ticks is None else model.max_ticks
    wp = (
        jnp.full((len(observations),), NO_INDEX, dtype=jnp.int32)
        if waypoint_area_idx is None
        else jnp.asarray(waypoint_area_idx, dtype=jnp.int32)
    )
    return _vectors(
        _known(
            observations,
            np.asarray(spec.origin_xy, np.float64),
            model.dt,
            max_ticks,
            np.asarray(spec.tables.weapon_tables.fire_interval),
            hands=hands,
            melee=_model_obs_layout_version(model) >= MELEE_INPUT_SINCE,
            switch_team=team if _model_obs_layout_version(model) >= WHOLE_SWITCH_SINCE else None,
        ),
        spec.tables,
        wp,
        team=team,
        config=replace(spec.config, dt=model.dt, caps=replace(spec.config.caps, agents=ROW, rays=model.rays)),
        cell_size=spec.cell_size,
        max_ticks=max_ticks,
        drop_macro_obs=(model.level == "level0"),
        keep_v6_ord_stock=(
            model.level == "level0" and _model_obs_layout_version(model) == LEGACY_V6_OBS_LAYOUT_VERSION
        ),
    )


def _walk(o: Observation, move: npt.NDArray[np.float32], cap: float) -> tuple[Vec3 | None, float | None]:
    """The point and the speed of a movement order. The speed is the one straight ahead: the game itself makes a step to
    the side or back slower, by the same fractions as the simulator."""
    length = float(np.hypot(*move))
    if length < 1e-3:
        return None, None
    ahead = WALK_AHEAD / length
    point = (o.position[0] + float(move[0]) * ahead, o.position[1] + float(move[1]) * ahead, o.position[2])
    return point, cap * min(1.0, length)


@partial(jax.jit, static_argnames=("rows", "layout"))
def _decoded(
    actions: jax.Array,
    rows: int,
    layout: int,
    ordered_utility_kind: jax.Array | None = None,
    detonate_c4: jax.Array | None = None,
) -> SimAction:
    return decode_flat_action(
        actions,
        rows,
        2,
        ordered_utility_kind=ordered_utility_kind,
        detonate_c4=detonate_c4,
        action_layout_version=layout,
    )


@partial(jax.jit, static_argnames="rows")
def _decoded_legacy_v3(
    actions: jax.Array,
    rows: int,
    ordered_utility_kind: jax.Array | None = None,
    detonate_c4: jax.Array | None = None,
) -> SimAction:
    """Decode legacy v3 16-dim flat actions with exact parity (continuous switch_slot + L1-owned utility)."""
    return decode_flat_action(
        actions,
        rows,
        2,
        ordered_utility_kind=ordered_utility_kind,
        detonate_c4=detonate_c4,
        action_layout_version=LEGACY_V3_ACTION_LAYOUT_VERSION,
    )


@partial(jax.jit, static_argnames="rows")
def _decoded_legacy_v2(actions: jax.Array, rows: int) -> SimAction:
    """Decode legacy v2 25-dim flat actions with exact parity (9-way ordnance [16:25] + slot-13 C4 detonate)."""
    return decode_flat_action(actions, rows, 2, action_layout_version=LEGACY_V2_ACTION_LAYOUT_VERSION)


@partial(jax.jit, static_argnames="rows")
def _decoded_legacy_v1(actions: jax.Array, rows: int) -> SimAction:
    """Decode legacy v1 16-dim flat actions with exact parity (slot-12 throw_frag + slot-13 C4 detonate)."""
    return decode_flat_action(actions, rows, 2, action_layout_version=LEGACY_ACTION_LAYOUT_VERSION)


def live_ordnance_mask(observations: Sequence[Observation]) -> npt.NDArray[np.bool_]:
    """Which ordnance choices each puppet has: `bool[len(observations), NUM_ORD_KINDS]`.

    The rule of core's `ordnance_action_mask`: none is always allowed, a kind with a stock above 0, and a C4 only while
    no charge of the puppet's own is out. A request without `body.ordnance` tells the frags alone: then only the frag
    can be chosen, also when the frags are not told either.
    """
    mask = np.zeros((len(observations), NUM_ORD_KINDS), dtype=np.bool_)
    mask[:, ORD_NONE] = True
    for row, o in enumerate(observations):
        body = o.body or BodyState()
        if body.ordnance is None:
            mask[row, ORD_FRAG] = body.frags is None or body.frags > 0
            continue
        mask[row, ORD_FRAG:] = np.asarray(body.ordnance) > 0
        if body.charge_out:
            mask[row, ORD_C4] = False
    return mask


def live_l1_utility_mask(
    observations: Sequence[Observation], near: npt.NDArray[np.bool_] | None = None
) -> npt.NDArray[np.bool_]:
    """Return ``bool[len(observations), NUM_L1_UTILITY_CHOICES]`` valid 10-way L1 utility mask. `near` says whose charge
    is within core's reach of the detonator; None: every charge that is out."""
    base = live_ordnance_mask(observations)
    det_col = np.array(
        [bool(o.body is not None and o.body.charge_out) for o in observations],
        dtype=np.bool_,
    )[:, None]
    if near is not None:
        det_col = det_col & near[: len(observations), None]
    return np.concatenate([base, det_col], axis=-1)


def core_intents(
    actions: jax.Array | npt.NDArray[np.float32],
    observations: Sequence[Observation],
    ticks: float = 1.0,
    *,
    ordered_utility_kind: jax.Array | npt.NDArray[np.int8] | None = None,
    detonate_c4: jax.Array | npt.NDArray[np.bool_] | None = None,
    action_layout_version: int = ACTION_LAYOUT_VERSION,
    hand: Callable[[int, int, bool], tuple[int, bool | None, bool]] | None = None,
) -> list[Intent]:
    """The orders of the model's `actions`, whose first rows belong to the observations. Compiles once per number of
    rows. A turn lasts `ticks` ticks of core: those until the next answer of the brain.

    `hand` is `Hands.act` for the row of an observation, with its ordnance and underhand. Without it a throw knows no
    hold."""
    if not observations:
        return []
    act_arr = jnp.asarray(actions)
    if int(act_arr.shape[-1]) == LEGACY_V2_FLAT_ACTION_DIM:
        action = jax.device_get(_decoded_legacy_v2(act_arr, act_arr.shape[0]))
    elif action_layout_version < LEGACY_V3_ACTION_LAYOUT_VERSION:
        action = jax.device_get(_decoded_legacy_v1(act_arr, act_arr.shape[0]))
    elif (
        action_layout_version == LEGACY_V3_ACTION_LAYOUT_VERSION or int(act_arr.shape[-1]) == LEGACY_V3_FLAT_ACTION_DIM
    ):
        ord_kind_arr = None if ordered_utility_kind is None else jnp.asarray(ordered_utility_kind, dtype=jnp.int8)
        det_arr = None if detonate_c4 is None else jnp.asarray(detonate_c4, dtype=jnp.bool_)
        action = jax.device_get(_decoded_legacy_v3(act_arr, act_arr.shape[0], ord_kind_arr, det_arr))
    elif (
        action_layout_version == LEGACY_V4_ACTION_LAYOUT_VERSION or int(act_arr.shape[-1]) == LEGACY_V4_FLAT_ACTION_DIM
    ):
        ord_kind_arr = None if ordered_utility_kind is None else jnp.asarray(ordered_utility_kind, dtype=jnp.int8)
        det_arr = None if detonate_c4 is None else jnp.asarray(detonate_c4, dtype=jnp.bool_)
        action = jax.device_get(
            _decoded(act_arr, act_arr.shape[0], LEGACY_V4_ACTION_LAYOUT_VERSION, ord_kind_arr, det_arr)
        )
    else:
        ord_kind_arr = None if ordered_utility_kind is None else jnp.asarray(ordered_utility_kind, dtype=jnp.int8)
        det_arr = None if detonate_c4 is None else jnp.asarray(detonate_c4, dtype=jnp.bool_)
        action = jax.device_get(_decoded(act_arr, act_arr.shape[0], action_layout_version, ord_kind_arr, det_arr))
    move, combat, ordnance = action.move, action.combat, action.ordnance
    intents = []
    for row, o in enumerate(observations):
        stance = int(move.want_stance[row, 0])
        fast = MAX_SPEED if move.want_sprint[row, 0] else RUN_SPEED
        cap = {STANCE_CROUCH: MAX_CROUCH_SPEED, STANCE_PRONE: PRONE_SPEED}.get(stance, fast)
        point, speed = _walk(o, move.move_xy[row, 0], cap)
        ord_code = int(ordnance.throw_kind[row, 0])
        hold, under = None, False
        if hand is not None:
            ord_code, hold, under = hand(row, ord_code, bool(ordnance.throw_underhand[row, 0]))
        throw_kind = None if ord_code == ORD_NONE else ORDNANCE[ord_code - ORD_FRAG]
        # -1 keeps the gun; 2 selects the knife (action layout 4 and later).
        to = int(combat.switch_slot[row, 0])
        want_knife = action_layout_version >= KNIFE_ORDER_SINCE and to == WEAPON_SLOT_KNIFE
        gun = None if to < 0 or to == WEAPON_SLOT_KNIFE else _gun_slots(o)[1:][to]
        has_siderail = o.body is not None and (o.body.has_light is True or o.body.has_laser is True)
        # Core throws along the view after the turn of this tick. Its pitch is up, that of the plugin down.
        yaw = o.view[0] + float(move.yaw_delta[row, 0])
        pitch = float(np.clip(-o.view[1] + float(move.pitch_delta[row, 0]), -MAX_VIEW_PITCH, MAX_VIEW_PITCH))
        order = Intent if hold is None else partial(HandIntent, throw_hold=hold, underhand=under)
        intents.append(
            order(
                move_point=point,
                speed=speed,
                view_change=(float(move.yaw_delta[row, 0]) * ticks, float(move.pitch_delta[row, 0]) * ticks, 0.0),
                crouch=stance == STANCE_CROUCH,
                prone=stance == STANCE_PRONE,
                lean=int(move.want_lean[row, 0]),
                jump=bool(move.want_jump[row, 0]),
                slide=bool(move.want_slide[row, 0]),
                fire=bool(combat.fire[row, 0]),
                fire_along_view=True,
                reload=bool(combat.reload[row, 0]),
                sights=bool(combat.sights_up[row, 0]),
                throw_kind=throw_kind,
                throw_view=(yaw, pitch, 0.0) if throw_kind is not None else None,
                detonate=bool(ordnance.detonate_c4[row, 0]),
                weapon_place=None if gun is None or gun.held else gun.place,
                siderail=has_siderail and bool(action.gear_toggles[row, 0, 0]),
                knife=want_knife,
            )
        )
    return intents
