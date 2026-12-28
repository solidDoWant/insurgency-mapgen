"""A model trained in `mapgen.sim.core` for the puppets: load it, make its inputs, read its outputs.

The inputs come from core's own function. This module only turns what the plugin reports into core's `SimState`, one
batch row per puppet, because each puppet knows other things. Slot 0 of a row is the puppet, the other slots are the
enemies that it sees. `CORE_INPUTS` and `CORE_OUTPUTS` name each number of the model and say what the plugin lacks.
`tests/sim/test_core_policy.py` compares both with core.
"""

from __future__ import annotations

import hashlib
import logging
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache, partial
from pathlib import Path
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from mapgen.sim.constants import TICK
from mapgen.sim.core.adapters import (
    FLAT_ACTION_DIM,
    PICKUP_ACTION_DIM,
    PICKUP_ORDER_OBS_DIM,
    decode_flat_action,
    pickup_order_obs_dim,
)
from mapgen.sim.core.checkpoint import (
    META_NAME,
    WEIGHTS_NAME,
    LoadedCorePolicy,
    compute_checkpoint_digest,
    load_core_policy,
)
from mapgen.sim.core.explosives import DEFAULT_THROW_BUSY_SECONDS, ORD_FRAG
from mapgen.sim.core.hierarchy import (
    HIERARCHY_VERSION,
    L1_ACTION_DIM,
    L1_DIRECTIVE_DIM,
    l0_directive_obs_dim,
)
from mapgen.sim.core.map_bridge import MapSpec, _extract_weapon_row, default_game_weapon_stats_doc
from mapgen.sim.core.movement import MAX_VIEW_PITCH
from mapgen.sim.core.sight import DEFAULT_FLASH_FULL_TICKS, cast_ray_ring_sdf
from mapgen.sim.core.state import (
    DEFAULT_FRAG_STOCK,
    DEFAULT_RAYS,
    STANCE_CROUCH,
    STANCE_PRONE,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
    init_empty_state,
)
from mapgen.sim.core.step import (
    DEFAULT_GRENADE_CARRY_LIMITS,
    OBS_LAYOUT_VERSION,
    SimAction,
    build_obs,
    obs_dim,
)
from mapgen.sim.core.train_runner import DEFAULT_STRIDES
from mapgen.sim.guns import stat_row
from mapgen.sim.intent import Intent
from mapgen.sim.jaxsuppression import MAX_LEVEL
from mapgen.sim.limits import MAX_CROUCH_SPEED, MAX_SPEED, RUN_SPEED
from mapgen.sim.map import MAX_RANGE
from mapgen.sim.movement import PRONE_SPEED
from mapgen.sim.policy import Contact, GunCount, Observation, Sound, Vec3
from mapgen.sim.sight import IDLE_CONE

log = logging.getLogger(__name__)

# Seconds of a tick of core when the model doesn't name them.
DEFAULT_DT: Final = 0.1
# The slots of a row: the puppet and the enemies that it sees. The model's inputs don't depend on this number.
SLOTS: Final = 64
# In the folder of a level-1 model: the level-0 model that it steers.
LOWER_DIR: Final = "lower"
# The most frags that a player of core carries: its input counts them as a share of this.
MOST_FRAGS: Final = DEFAULT_GRENADE_CARRY_LIMITS[ORD_FRAG]
# Core's health of a new cache.
FULL_CACHE: Final = 100.0
# The `reported` inputs that belong to the active objective.
OF_THE_OBJECTIVE: Final = frozenset({"counterattack", "cache_health"})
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
    InputField("on_ladder", gap="not yet wired into the puppet bridge"),
    InputField("stance_changing", gap="not yet wired into the puppet bridge"),
    InputField("team"),
    InputField("in_use"),
    InputField("lean", reported=True),
    InputField("crouch_share", reported=True),
    InputField("sights", reported=True),
    InputField("rounds"),
    InputField("spare_rounds"),
    InputField("active_slot", gap="not yet wired into the puppet bridge"),
    InputField("has_other_slot", gap="not yet wired into the puppet bridge"),
    InputField("other_slot_ammo", gap="not yet wired into the puppet bridge"),
    InputField("reloading"),
    InputField("reload_elapsed", gap="not yet wired into the puppet bridge"),
    InputField("weapon_ready", gap="not yet wired into the puppet bridge"),
    InputField("gun_lowered"),
    InputField("crawl_blocks_reload", gap="not yet wired into the puppet bridge"),
    InputField("has_light", gap="not yet wired into the puppet bridge"),
    InputField("light_on", gap="not yet wired into the puppet bridge"),
    InputField("blind", reported=True),
    InputField("deaf", reported=True),
    InputField("suppression", reported=True),
    InputField("enemies_in_sight"),
    InputField("frag_stock", stand_in=DEFAULT_FRAG_STOCK / MOST_FRAGS, reported=True),
    InputField("throw_busy", reported=True),
    InputField("stage"),
    InputField("capture_progress"),
    InputField("cache_health", stand_in=1.0, reported=True),
    InputField("counterattack", reported=True),
    InputField("round_time_rem", gap="the plugin does not report the round clock"),
    InputField("counterattack_time_rem", gap="the plugin does not report the counterattack clock"),
    InputField("in_capture_zone", gap="not yet wired into the puppet bridge"),
    InputField("objective_contested", gap="not yet wired into the puppet bridge"),
    InputField("is_cache"),
)
# A `reported` value that is no input of its own: it changes what the model hears while it is deaf.
SENSE_VALUES: Final = (InputField("deaf_share", reported=True),)
TACTICAL_INPUTS: Final = (
    InputField("enemy_direction", 3),
    InputField("enemy_distance"),
    InputField("enemy_yaw_error"),
    InputField("enemy_pitch_error"),
    InputField("enemy_stance", reported=True),
    InputField("objective", 4),
    InputField("way_point", 4),
    InputField("loudest_shot", 3, reported=True),
    InputField("loudest_footstep", 3, reported=True),
)
# After the tactical block.
WEAPON_INPUTS: Final = (InputField("weapon_stats", 10),)
# After the weapon block.
TEAMMATE_INPUTS: Final = (
    InputField("own_team_alive_frac"),
    InputField("vis_allies_count", gap="the puppet bridge does not populate teammate slots yet"),
    InputField("teammates", 18, gap="the puppet bridge does not populate teammate slots yet"),
)

# In the order of the vector.
CORE_OUTPUTS: Final = (
    OutputField("move_x", ("move_point", "speed")),
    OutputField("move_y", ("move_point", "speed")),
    OutputField("turn_yaw", ("view_change",)),
    OutputField("turn_pitch", ("view_change",)),
    OutputField("stance", ("crouch", "prone")),
    OutputField("lean", ("lean",)),
    OutputField("sprint", ("speed",), "a puppet sprints only ahead and without a fire order"),
    OutputField("jump", ("jump",)),
    OutputField("slide", ("slide",)),
    OutputField("fire", ("fire",), "a teammate in the line of fire holds the shot"),
    OutputField("reload", ("reload",)),
    OutputField("sights", ("sights",)),
    OutputField(
        "throw_frag",
        ("throw_kind", "throw_view"),
        "the frag leaves the hand after the draw and the pull, not at once, and no puppet sprints until then",
    ),
    OutputField("detonate", ("detonate",)),
    OutputField("switch_slot", (), "a puppet keeps its active weapon slot"),
    OutputField("light_on", (), "a puppet does not toggle its weapon light"),
)


def core_inputs(rays: int) -> tuple[InputField, ...]:
    """Every input of a model with `rays` rays, in the order of the vector."""
    ring = (InputField("rays", 3 * rays),) if rays else ()
    return (*BODY_INPUTS, *ring, *TACTICAL_INPUTS, *WEAPON_INPUTS, *TEAMMATE_INPUTS)


def missing_inputs(rays: int) -> dict[int, InputField]:
    """The places in the vector that hold a stand-in value, with their inputs."""
    places: dict[int, InputField] = {}
    start = 0
    for field in core_inputs(rays):
        if field.gap:
            places.update(dict.fromkeys(range(start, start + field.width), field))
        start += field.width
    return places


def _report(o: Observation, name: str) -> Any:
    """What the plugin says of a `reported` input, or None."""
    if name in OF_THE_OBJECTIVE:
        return None if o.objective is None else getattr(o.objective, name)
    if name in ("loudest_shot", "loudest_footstep"):
        return o.sounds
    if name == "enemy_stance":
        return None if any(c.stance is None for c in o.enemies) else o.enemies
    if o.body is None:
        return None
    field, most = {"frag_stock": ("frags", MOST_FRAGS), "throw_busy": ("throw_left", DEFAULT_THROW_BUSY_SECONDS)}.get(
        name, (name, None)
    )
    value = getattr(o.body, field)
    return value if value is None or most is None else min(value / most, 1.0)


def unreported(observations: Sequence[Observation]) -> set[str]:
    """The `reported` values that a request leaves out, so that the model reads their stand-in value. Between two
    objectives there is no counterattack and no cache to report."""
    return {
        field.name
        for field in (*BODY_INPUTS, *SENSE_VALUES, *TACTICAL_INPUTS)
        if field.reported
        for o in observations
        if _report(o, field.name) is None and (field.name not in OF_THE_OBJECTIVE or o.objective is not None)
    }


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
    layout = _named(meta, "obs_layout_version")
    if layout is not None:
        if layout != OBS_LAYOUT_VERSION:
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


def _check_level(meta: Mapping[str, object], level: str) -> None:
    """Refuse a model whose outputs are not the actions of one bot, before their number is looked at."""
    space = _named(meta, "action_space")
    if level == "level2" or _named(meta, "commander_mode") or space == "commander_orders":
        raise CoreModelError(
            "the model commands a team (level 2): its outputs are orders for groups of bots, not the actions of one "
            "bot. The brain plays models of level 0 and level 1"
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


def _without_pickup_orders(policy: LoadedCorePolicy) -> LoadedCorePolicy:
    """A level-0 model with pick-up orders, which then takes and gives the same numbers as one without them.

    Core puts the inputs of the order last and leaves them at zero when there is none. The last action only says "pick
    it up now". It is cut off after the model has made its actions, so the others keep their values."""

    def act(obs: jax.Array, *args: Any, **kwargs: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
        no_order = jnp.zeros((*obs.shape[:-1], PICKUP_ORDER_OBS_DIM), obs.dtype)
        actions, hidden, raw = policy.act_fn(jnp.concatenate([obs, no_order], axis=-1), *args, **kwargs)
        return actions[..., :FLAT_ACTION_DIM], hidden, raw

    return policy._replace(act_fn=act)


def _without_l1_directive(policy: LoadedCorePolicy) -> LoadedCorePolicy:
    """Allow a goal-conditioned level-0 model to run standalone (zeroed directive) or with a directive suffix."""
    expected_dim = int(policy.meta["obs_dim"])

    def act(obs: jax.Array, *args: Any, **kwargs: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
        if int(obs.shape[-1]) == expected_dim:
            return policy.act_fn(obs, *args, **kwargs)
        no_dir = jnp.zeros((*obs.shape[:-1], L1_DIRECTIVE_DIM), obs.dtype)
        return policy.act_fn(jnp.concatenate([obs, no_dir], axis=-1), *args, **kwargs)

    return policy._replace(act_fn=act)


def _fit_to_puppet(path: Path, policy: LoadedCorePolicy, level: str, rays: int) -> LoadedCorePolicy:
    """The model with the inputs and outputs of a puppet. Refuses numbers of them that core doesn't write."""
    caps, meta = BucketCaps(rays=rays), policy.meta
    # The allowed outputs by the inputs. Core trains level 0 with optional directives or pick-up orders,
    # and level 1 with either flat bot actions or 6-dim v2 directives.
    sizes: dict[int, tuple[int, ...]] = {obs_dim(caps): (FLAT_ACTION_DIM,)}
    if level == "level0":
        sizes[l0_directive_obs_dim(caps)] = (FLAT_ACTION_DIM,)
        sizes[pickup_order_obs_dim(caps)] = (PICKUP_ACTION_DIM,)
    elif level == "level1":
        sizes[obs_dim(caps)] = (FLAT_ACTION_DIM, L1_ACTION_DIM)
    saved = {int(meta["obs_dim"]), int(policy.params.enc_w1.shape[0])}
    if len(saved) != 1 or not saved <= sizes.keys():
        expected = " or ".join(map(str, sizes))
        raise CoreModelError(f"{path}: the model has {sorted(saved)} inputs, expected {expected} for {level}")
    (inputs,) = saved
    # A beta model has two numbers for each output.
    heads = 2 if _setting(meta, "action_dist") == "beta" else 1
    saved = {int(meta["action_dim"]), int(policy.params.pi_w.shape[1]) // heads}
    allowed_out = sizes[inputs]
    if len(saved) != 1 or not saved <= set(allowed_out):
        expected_out = " or ".join(map(str, allowed_out))
        raise CoreModelError(
            f"{path}: the model has {sorted(saved)} outputs, expected {expected_out} for its {inputs} inputs"
        )
    if level == "level0" and inputs == l0_directive_obs_dim(caps):
        return _without_l1_directive(policy)
    if level == "level0" and inputs == pickup_order_obs_dim(caps):
        log.warning("the model knows pick-up orders: it gets none, and its pick-up output is not carried out")
        return _without_pickup_orders(policy)
    return policy


def load_core_model(path: Path) -> CoreModel:
    """Load a checkpoint of core. Raises `CoreModelError` for a model that can't play a puppet."""
    try:
        policy = load_core_policy(path)
    except (ValueError, KeyError) as e:
        raise CoreModelError(f"{path}: {e}") from e
    meta = policy.meta
    level = str(meta.get("level"))
    if level not in DEFAULT_STRIDES:
        raise CoreModelError(f"{path}: level {level!r} is not one of {sorted(DEFAULT_STRIDES)}")
    _check_level(meta, level)
    caps = _named(meta, "caps")
    rays = caps.get("rays") if isinstance(caps, Mapping) else _setting(meta, "num_rays")
    rays = DEFAULT_RAYS if rays is None else rays
    if isinstance(rays, bool) or not isinstance(rays, int) or rays < 0:
        raise CoreModelError(f"{path}: num_rays is {rays!r}, expected a whole number from 0")
    policy = _fit_to_puppet(path, policy, level, rays)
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
    )


def _view_cosine(o: Observation, contact: Contact) -> float:
    """The cosine of the angle between the view and a contact.

    Without the stances both heads are at the same height above the feet, so the feet stand for the eyes."""
    yaw, pitch = math.radians(o.view[0]), math.radians(-o.view[1])
    look = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))
    gap = [b - a for a, b in zip(o.position, contact.position, strict=True)]
    return sum(a * b for a, b in zip(look, gap, strict=True)) / max(math.hypot(*gap), 1e-6)


def _in_view(o: Observation) -> list[Contact]:
    """The enemies in the simulator's view cone and sight range, nearest first. The plugin reports those behind too."""
    edge = math.cos(math.radians(IDLE_CONE / 2))
    seen = [c for c in o.enemies if math.dist(o.position, c.position) <= MAX_RANGE and _view_cosine(o, c) >= edge]
    return sorted(seen, key=lambda c: math.dist(o.position, c.position))[: SLOTS - 1]


@cache
def weapon_ids() -> Mapping[str, int]:
    """The rows of core's weapon table by weapon. Core keeps no names: it takes the firearms of the stat table, sorted,
    and leaves out those without a row."""
    doc = default_game_weapon_stats_doc()
    weapons = doc["weapons"]
    names = [name for name in sorted(weapons) if _extract_weapon_row(weapons[name], doc["ammo"]) is not None]
    return {name: row for row, name in enumerate(names)}


def _blinded(o: Observation) -> bool:
    """Whether a flash hides every enemy at this step. Core draws it at each step: the longer the flash still lasts, the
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


class _Known(NamedTuple):
    """What each puppet knows, one row per puppet. The slots hold the puppet, then the enemies that it sees, then those
    that make a sound. An enemy can be in both parts: core reads a sound and a sight apart."""

    position: npt.NDArray[np.float32]  # rows x SLOTS x 3, in the places of the map's tables
    used: npt.NDArray[np.bool_]  # rows x SLOTS
    seen: npt.NDArray[np.bool_]  # rows x SLOTS
    shooting: npt.NDArray[np.bool_]  # rows x SLOTS
    silenced: npt.NDArray[np.bool_]  # rows x SLOTS
    speed: npt.NDArray[np.float32]  # rows x SLOTS: over the ground, for the steps of an enemy
    stance: npt.NDArray[np.int8]  # rows x SLOTS: of an enemy that it sees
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


def _reports(observations: Sequence[Observation]) -> dict[str, npt.NDArray[Any]]:
    """The `reported` inputs by name, one row per puppet, with the stand-in value for what a request leaves out."""
    values = {}
    for field in (*BODY_INPUTS, *SENSE_VALUES):
        if field.reported:
            stand_in = (field.stand_in,) * field.width if field.width > 1 else field.stand_in
            rows = [_report(o, field.name) for o in observations]
            values[field.name] = np.asarray([stand_in if v is None else v for v in rows], np.float32)
    # A dead player of the simulator stands still.
    values["velocity"][[o.health <= 0 for o in observations]] = 0.0
    return values


def _known(
    observations: Sequence[Observation],
    origin: npt.NDArray[np.float64],
    dt: float,
    last: int,
    intervals: npt.NDArray[np.float32],
) -> _Known:
    rows = len(observations)
    position = np.zeros((rows, SLOTS, 3), np.float32)
    used, seen, shooting, silenced = (np.zeros((rows, SLOTS), np.bool_) for _ in range(4))
    speed = np.zeros((rows, SLOTS), np.float32)
    stance = np.zeros((rows, SLOTS), np.int8)
    for row, o in enumerate(observations):
        contacts = [] if _blinded(o) else _in_view(o)
        places = [o.position, *(c.position for c in contacts)]
        stance[row, 1 : len(places)] = [c.stance or 0 for c in contacts]
        seen[row, 1 : len(places)] = True
        near = sorted(o.sounds or (), key=lambda s: math.dist(o.position, s.position))
        for slot, sound in enumerate(near[: SLOTS - len(places)], len(places)):
            shooting[row, slot] = _heard_shot(sound, intervals)
            silenced[row, slot] = sound.shot is not None and sound.shot.silenced
            speed[row, slot] = sound.speed
            places.append(sound.position)
        position[row, : len(places)] = np.asarray(places) - (*origin, 0.0)
        used[row, : len(places)] = True
    guns = [GunCount(0, 0, 0, False) if o.gun is None else o.gun for o in observations]
    return _Known(
        position=position,
        used=used,
        seen=seen,
        shooting=shooting,
        silenced=silenced,
        speed=speed,
        stance=stance,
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
        body=_reports(observations),
        # A round of the training ends at its last tick, so the model never saw a later time.
        tick=np.asarray([min(round(o.time / dt), last) for o in observations], np.int32),
    )


def _core_state(known: _Known, team: int, tables: SimStaticTables, config: SimConfig, cell_size: float) -> SimState:
    """The rows as core's state. What `missing_inputs` names gets its stand-in value here."""
    empty = init_empty_state(jax.random.key(0), known.yaw.shape[0], config.caps)
    own = jnp.arange(SLOTS) == 0
    enemy = TEAM_INSURGENT if team == TEAM_SECURITY else TEAM_SECURITY
    position = jnp.asarray(known.position)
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
        yaw=mine(known.yaw, a.yaw),
        pitch=mine(known.pitch, a.pitch),
        health=mine(known.health, jnp.full_like(a.health, 100.0)),
        alive=mine(known.health > 0, jnp.asarray(known.used)),
        vel=mine(body["velocity"], a.vel.at[..., 0].set(jnp.asarray(known.speed))),
        stance=mine(body["stance"], jnp.asarray(known.stance, a.stance.dtype)),
        # The share of a full bar of 1.
        stamina=mine(body["stamina"], a.stamina),
        # The speed of an enemy is 0 in the air.
        on_ground=mine(body["on_ground"], jnp.ones_like(a.on_ground)),
        area_idx=mine(area, a.area_idx),
        team=jnp.broadcast_to(jnp.where(own, team, enemy), a.team.shape).astype(a.team.dtype),
        active_mask=jnp.asarray(known.used),
        frag_stock=mine(jnp.round(body["frag_stock"] * MOST_FRAGS), a.frag_stock),
        throw_busy_timer=mine(body["throw_busy"] * DEFAULT_THROW_BUSY_SECONDS, a.throw_busy_timer),
        motor=a.motor._replace(
            stamina_max=jnp.ones_like(a.stamina),
            lean=mine(body["lean"], a.motor.lean),
            crouch_frac=mine(body["crouch_share"], a.motor.crouch_frac),
        ),
        weapon=a.weapon._replace(
            sights_up=mine(body["sights"], a.weapon.sights_up),
            # Core only asks whether it is above 0.
            fire_cooldown=jnp.asarray(known.shooting).astype(a.weapon.fire_cooldown.dtype),
            suppressed_weapon=jnp.asarray(known.silenced),
            weapon_id=mine(known.weapon, a.weapon.weapon_id),
            ammo_in_clip=mine(known.rounds, a.weapon.ammo_in_clip),
            ammo_reserve=mine(known.spare_rounds, a.weapon.ammo_reserve),
            reload_kind=mine(known.reloading, a.weapon.reload_kind),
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
    if config.caps.rays and stand is not None:

        def ring(place: jax.Array) -> jax.Array:
            return cast_ray_ring_sdf(
                stand,
                tables.hull_grid,
                jnp.zeros(2, jnp.float32),
                cell_size,
                place,
                jnp.float32(0.0),
                config.caps.rays,
                sdf_crouch=tables.hull_sdf_crouch,
            )

        perception = perception._replace(ray_ring=perception.ray_ring.at[:, 0].set(jax.vmap(ring)(position[:, 0])))
    objectives = empty.objectives._replace(
        stage=jnp.asarray(known.stage),
        cache_health=jnp.asarray(body["cache_health"] * FULL_CACHE, empty.objectives.cache_health.dtype),
        capture_progress=jnp.asarray(known.capture_progress),
        counterattack=jnp.asarray(body["counterattack"]).astype(empty.objectives.counterattack.dtype),
    )
    return empty._replace(tick=jnp.asarray(known.tick), agents=agents, perception=perception, objectives=objectives)


@partial(jax.jit, static_argnames=("team", "config", "cell_size", "max_ticks"))
def _vectors(
    known: _Known, tables: SimStaticTables, *, team: int, config: SimConfig, cell_size: float, max_ticks: int
) -> jax.Array:
    state = _core_state(known, team, tables, config, cell_size)
    return build_obs(state, config, max_ticks=max_ticks, tables=tables)[:, 0]


def input_vectors(observations: Sequence[Observation], team: int, spec: MapSpec, model: CoreModel) -> jax.Array:
    """The model's inputs, one row per observation, from core's own function. Compiles once per number of rows."""
    max_ticks = spec.rules.round_time_ticks if model.max_ticks is None else model.max_ticks
    return _vectors(
        _known(
            observations,
            np.asarray(spec.origin_xy, np.float64),
            model.dt,
            max_ticks,
            np.asarray(spec.tables.weapon_tables.fire_interval),
        ),
        spec.tables,
        team=team,
        config=replace(spec.config, dt=model.dt, caps=replace(spec.config.caps, agents=SLOTS, rays=model.rays)),
        cell_size=spec.cell_size,
        max_ticks=max_ticks,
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


@partial(jax.jit, static_argnames="rows")
def _decoded(actions: jax.Array, rows: int) -> SimAction:
    return decode_flat_action(actions, rows, 2)


def core_intents(
    actions: jax.Array | npt.NDArray[np.float32], observations: Sequence[Observation], ticks: float = 1.0
) -> list[Intent]:
    """The orders of the model's `actions`, whose first rows belong to the observations. Compiles once per number of
    rows. A turn lasts `ticks` ticks of core: those until the next answer of the brain."""
    if not observations:
        return []
    action = jax.device_get(_decoded(jnp.asarray(actions), actions.shape[0]))
    move, combat, ordnance = action.move, action.combat, action.ordnance
    intents = []
    for row, o in enumerate(observations):
        stance = int(move.want_stance[row, 0])
        fast = MAX_SPEED if move.want_sprint[row, 0] else RUN_SPEED
        cap = {STANCE_CROUCH: MAX_CROUCH_SPEED, STANCE_PRONE: PRONE_SPEED}.get(stance, fast)
        point, speed = _walk(o, move.move_xy[row, 0], cap)
        throws = int(ordnance.throw_kind[row, 0]) == ORD_FRAG
        # Core throws along the view after the turn of this tick. Its pitch is up, that of the plugin down.
        yaw = o.view[0] + float(move.yaw_delta[row, 0])
        pitch = float(np.clip(-o.view[1] + float(move.pitch_delta[row, 0]), -MAX_VIEW_PITCH, MAX_VIEW_PITCH))
        intents.append(
            Intent(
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
                throw_kind="frag" if throws else None,
                throw_view=(yaw, pitch, 0.0) if throws else None,
                detonate=bool(ordnance.detonate_c4[row, 0]),
            )
        )
    return intents
