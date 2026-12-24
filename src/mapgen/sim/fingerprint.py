"""What a checkpoint was trained against, and whether the current code still matches it.

A fingerprint has two parts. The **layout** is what the network reads and writes: observation, rays, order
interface and action heads. The **models** are the simulator behaviour the level depends on: movement, gun, recoil,
turn and aim limits, hit model, ladders, weapon lowering and the exam rules. `compare` gives one of three answers:

- `retrain`: a layout field differs. The old weights cannot read the new inputs, so refuse the checkpoint.
- `reexamine`: only model versions differ. Run the level's exams on the checkpoint; keep it if it passes.
- `ok`: nothing the level depends on changed.

A level-0 fingerprint also has a `training` part (the weapons the run drew), a record that `compare` does not
read: a weapon reaches a model as its values alone, on fixed scales (`mapgen.sim.weapon_stats.SCALES`).

A checkpoint with no fingerprint file is `retrain` naming `fingerprint`: its layout cannot be confirmed.

The fingerprint is written beside a checkpoint as `step-N.fingerprint.json` (the checkpoint's own bytes do not
change). The document is plain data from constants, sorted, so the same code gives the same bytes.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, cast

from mapgen.analyze.output import dumps
from mapgen.atomic import write_bytes_atomic
from mapgen.sim import model_versions as mv

SCHEMA_NAME: Final = "checkpoint-fingerprint"
SCHEMA_VERSION: Final = 1
SIDECAR_SUFFIX: Final = ".fingerprint.json"
# The order input of a level-0 network that takes orders (`TrainConfig.orders`); a network that does not records 0.
# 2: level 0 reads the conflict flag and rows. 3: the order-mode input is level 0's own input and the order alone
# (`mapgen.sim.level0io.level0_features`). 4: with `ladder_training` the input holds the order's next link.
# 5: the ray ring is no longer zeroed on a map with a hull field. 6: the conflict rows for a reload or a throw in a
# sprint, a throw during a reload and a reload under a sprint follow the measured engine values. 7: the input holds
# the lookahead, the route point after the order's move point (`mapgen.sim.level0io.lookahead_input`).
# 9: the input holds the ordered target as the bot sees it and the view error of it and of the order's aim point.
# 10: the conflict rows have one more, a crouch with a ladder ahead.
# 14: the throw input has one more kind, the charge with a remote trigger.
# 15: the input says whether the order asks for prone, whether the bot lies down and whether the next link needs a jump
# (reserved), the output has a reserved jump choice, and the orders of a movement episode also ask for a sprint.
# 16: a changed order arrives late (`Level0Config.order_latency`), and the pickup status is level 0's own.
# 17: the input holds the bipod: ordered, and down.
# 18: level 0 presses use for a pickup (a choice after the jump), a pickup that is over leaves the order, and the aim
# point of a pickup within reach puts the eye's line, not the feet's, on the item.
# 19: the point of a primitive is the order's aim point (before: the opening, or a point on the peek's line), a pie
# corner keeps the move point that it goes round, an aim order walks to the next area of its route, and a throw goes to
# the order's area, not to its aim point.
# 20: the input holds the sights: ordered, and how far up.
# 21: the input says whether the order sets off a charge.
# 22: the input holds the fire mode of the gun in hand, and a change of the mode takes time.
# 23: the input has a throw choice for the bundle.
# 24: the input holds the bot's own skill knobs (`mapgen.sim.level0io.SKILLS`).
# 25: the input holds how far the gun points beside the view (`mapgen.sim.gunaim`).
# 26: the input holds the breath (seconds held, cooldown, key) and the output has a choice to hold it.
ORDER_INTERFACE_VERSION: Final = 26
# The way level 0's environment casts the ray ring; a checkpoint with a ring of another version reads other values.
# 2: a map with a hull field is no longer cast as all zeros. 3: the ring is kept by world direction and turned to the
# view at each read.
RAY_CAST_VERSION: Final = 3

if TYPE_CHECKING:
    from mapgen.sim.level1env import Level1Config
    from mapgen.sim.level2env import Level2Config
    from mapgen.sim.trainer import TrainConfig

Fingerprint = dict[str, Any]


def _network(params: Any) -> Any:
    """The layer tree of a network's parameters, whether or not it sits under a `params` key."""
    return params.get("params", params)


def _rows(layers: Any, name: str) -> int:
    """How many inputs the dense layer `name` reads: the rows of its kernel."""
    return int(layers[name]["kernel"].shape[0])


def level0_input_width(params: Any) -> int:
    """The width of the level-0 network's input as saved: the rows of the first dense layer's kernel. A grenade
    stage keeps the level-0 network under `level0`."""
    tree = params.get("level0", params)
    return _rows(_network(tree), "Dense_0")


def level1_input_widths(params: Any) -> dict[str, int]:
    """The widths of the level-1 network's two inputs as saved: the features of an area row, and the pooled areas
    followed by the flat input (the second is the width of `pooled + flat`)."""
    from mapgen.sim.level1areanet import HIDDEN  # noqa: PLC0415

    layers = _network(params)
    widths = {"area_row": _rows(layers, "Dense_0"), "pooled_and_flat": _rows(layers, "Dense_2")}
    value = _rows(layers, "value") if "value" in layers else HIDDEN
    if value != HIDDEN:
        # Only a value head that reads more than the hidden layer (the critic of a training run) is recorded.
        widths["value"] = value
    return widths


@dataclass(frozen=True)
class Verdict:
    """`action` is `ok`, `retrain` (`fields` is the layout field that differs) or `reexamine` (`fields` are the
    models whose version differs)."""

    action: Literal["ok", "retrain", "reexamine"]
    fields: tuple[str, ...] = ()


def level0_fingerprint(config: TrainConfig, params: Any = None, *, throw_head: bool = False) -> Fingerprint:
    """The layout and model versions of a level-0 checkpoint trained with `config`. The layout follows the run's
    configuration, because the switches and the ray ring set the width and the meaning of the network's input.
    With the saved `params`, it also records the input width the network really has, so an input added without
    a change to the config still reads as a layout change. `throw_head` is for the grenade stage, whose checkpoint
    also holds the throw outputs."""
    from mapgen.sim import (  # noqa: PLC0415
        grenadestage,
        human_limits,
        level0draw,
        level0exam,
        level0guns,
        level0loadout,
        level0weapons,
        rays,
        settings,
        trainer,
        weapon_stats,
    )

    layout: dict[str, Any] = {
        "observation": {
            "features": trainer.feature_count(
                config.senses,
                config.weapon_lowering,
                config.episode_loadout,
                config.urgency,
                config.ladder_training,
                orders=config.orders,
                launcher=config.launcher is not None or bool(config.launcher_mix),
                health=config.falling and not config.orders,
                armour_seen=config.armour_seen,
                own_armour=config.own_armour,
                own_weight=config.own_weight,
            ),
            "senses": config.senses,
            "weapon_lowering": config.weapon_lowering,
            "episode_loadout": config.episode_loadout,
            "urgency": config.urgency,
            "ladder_training": config.ladder_training,
            # Only a run with orders records the key, so a checkpoint of an older run compares as it did.
            **({"orders": True} if config.orders else {}),
            # Likewise the launcher inputs (out, switch under way).
            **({"launcher": True} if config.launcher is not None or config.launcher_mix else {}),
            # And the armour read off the target.
            **({"armour_seen": True} if config.armour_seen else {}),
            # And the bot's own armour class.
            **({"own_armour": True} if config.own_armour else {}),
            # And the bot's carried weight.
            **({"own_weight": True} if config.own_weight else {}),
            # And a gun that points beside the view.
            **({"gun_aim": True} if config.gun_aim else {}),
            # And the health input (an order run reads none, so falling leaves its layout as it was).
            **({"falling": True} if config.falling and not config.orders else {}),
        },
        "rays": {
            "inputs": rays.ray_features(config.rays),
            "rays": config.rays,
            "step": config.ray_step,
            "refresh": config.ray_refresh,
            "crouch": config.ray_crouch,
            "ring_encoder": config.ring_encoder,
            "floor_scale": rays.FLOOR_SCALE,
            "range": rays.RANGE,
            # Only a run with a ring records the key.
            **({"cast": RAY_CAST_VERSION} if config.rays > 0 else {}),
        },
        "order_interface": ORDER_INTERFACE_VERSION if config.orders else 0,
        "action_heads": {
            "move": trainer.MOVE,
            "view": trainer.VIEW,
            "choices": trainer.CHOICES,
            "lean": trainer.LEAN_CHOICES,
        },
    }
    if config.launcher is not None or config.launcher_mix:
        layout["action_heads"]["switch"] = trainer.SWITCH_CHOICES
    if config.jumping:
        # A network that never could choose the jump has learnt nothing about it.
        layout["action_heads"]["jump"] = True
    # What the run drew its weapons from: a record only. A model reads a weapon's values, so another table, pool or
    # held-out set does not refuse it (`compare` does not read this part).
    training: dict[str, Any] = {}
    if config.episode_loadout:
        # The loadout inputs are the weapon stat vector and, with `armour_seen`, the armour vector: their layout and
        # their scales are the input's.
        layout["observation"]["weapon_stats"] = weapon_stats.fingerprint()
        # Which values of the vector follow the episode's draw: a checkpoint that learnt that only the damage
        # changes cannot read a vector whose gun values change too.
        # The run switch, not the gun mode: the curriculum's stages fingerprint the run's config, whose `guns` is not
        # the stage's, and every gun stage of a run with the switch plays the drawn gun.
        drawn_gun = config.weapon_draw
        layout["observation"]["weapon_draw"] = level0weapons.WEAPON_DRAW if drawn_gun else level0loadout.WEAPON_DRAW
        if drawn_gun:
            drawn = level0weapons.pool()
            training["weapon_pool"] = list(drawn.weapons)
            training["weapon_held_out"] = sorted(level0draw.DrawConfig().held_out)
            training["weapon_perturbation"] = list(drawn.perturbation)
            training["weapon_upgrades"] = [[w, u] for w, u in drawn.variants]
            training["weapon_upgrade_share"] = drawn.upgrade_share

        # The columns the run fills: a checkpoint that read 0 in a column cannot read it filled. Without the draw,
        # those of the run's gun mode. With it, those of each gun mode, because a curriculum
        # run's stages play the drawn gun and the choice in their own modes while the run's config keeps `guns` off.
        def columns(mode: Literal["off", "aim", "full"], drawn: bool) -> list[str]:
            bursts = level0loadout.plays_bursts(
                mode,
                weapon_draw=config.weapon_draw,
                launcher=config.launcher is not None,
            )
            return list(level0loadout.played_columns(mode, drawn=drawn, bursts=bursts))

        layout["observation"]["weapon_played_columns"] = (
            {mode: columns(mode, drawn_gun) for mode in level0guns.GUN_MODES}
            if drawn_gun
            else columns(config.guns, False)
        )
    if throw_head:
        heads = cast("dict[str, Any]", layout["action_heads"])
        heads["throw"] = {"outputs": grenadestage.ACTIONS, "features": grenadestage.THROW_FEATURES}
    if params is not None:
        layout["input_width"] = level0_input_width(params)
        if throw_head:
            layout["throw_input_width"] = _rows(_network(params["throw"]), "Dense_0")
    models = {
        "aim_model": dict(trainer.AIM_MODEL),
        "exam": level0exam.SCHEMA_VERSION,
        "gun": mv.GUN_VERSION,
        "hit_model": mv.HIT_MODEL_VERSION,
        "human_limits": human_limits.SCHEMA_VERSION,
        "human_limits_mode": settings.HUMAN_LIMITS_MODE,
        "ladders": mv.LADDERS_VERSION,
        "movement": mv.MOVEMENT_VERSION,
        "pickup": mv.PICKUP_VERSION,
        "recoil": mv.RECOIL_VERSION,
        "turn_aim_limits": mv.TURN_AIM_LIMITS_VERSION,
        "weapon_lowering": mv.WEAPON_LOWERING_VERSION,
    }
    document = {"schema": {"name": SCHEMA_NAME, "version": SCHEMA_VERSION}, "layout": layout, "models": models}
    return {**document, "training": training} if training else document


def level1_fingerprint(config: Level1Config, level0: Fingerprint | None = None, params: Any = None) -> Fingerprint:
    """The layout of a level-1 checkpoint trained with `config`, and its models: the exam rules, the fingerprint
    of the level-0 checkpoint beneath it (`scripted` while level 1 plays over the scripted motor), the order
    latency and the perception settings (`mapgen.sim.perceptionsettings`). The switches of `config` set which inputs
    and which heads exist. With the saved `params`, it also records the input widths the network really has."""
    from mapgen.sim import (  # noqa: PLC0415
        areafeatures,
        grenadeperception,
        level0order,
        level1contract,
        level1exam,
        level1guns,
        level1heads,
        level1hints,
        level1items,
        level1known,
        level1learned,
        level1observations,
        level1order,
        perceptionsettings,
        weapon_stats,
    )
    from mapgen.sim.level1env import KNOB_NAMES, ROUTE_WIDTH, URGENCIES  # noqa: PLC0415
    from mapgen.sim.settings import settings_layout  # noqa: PLC0415
    from mapgen.sim.stepperception import SOUND_CLASSES  # noqa: PLC0415

    # Only the heads that are on exist: the urgency head with `urgency`, the pickup, fire-mode, bipod, light and sights
    # heads with `heads` and `contract`, the weapon-switch head with `heads` and more than one gun, the others with
    # `heads`.
    on = {
        "urgency": config.urgency,
        "pickup": config.heads and config.contract,
        "switch": config.heads and config.switches_guns,
        "fire_mode": config.heads and config.contract,
        "bipod": config.heads and config.contract,
        "siderail": config.heads and config.contract,
        "night_vision": config.heads and config.contract,
        "charge": config.heads and config.contract,
        "sights": config.heads and config.contract,
        "suicide": config.heads and config.contract,
    }
    heads = {name: size for name, size in level1heads.HEAD_SIZES.items() if on.get(name, config.heads)}
    layout = {
        "observation": {
            "area_features": list(areafeatures.FEATURES),
            "area_rows": config.area_rows,
            # Where the `mate_here` marks come from: the places the bot knows, once the true areas.
            "mate_here": "known_places",
            "enemy_uncertainty": config.position_noise is not None,
            "team_counts": config.team_counts,
            # `time_left` is the clock of the stage; it was the end of the training round.
            "clock": "stage",
            # The value head reads when the training round ends (`level1learned.critic_input`).
            "critic": "round_end",
            # The rows of the grenades and of the fires join the flat input with their switches on.
            **({"live_grenades": True} if config.live_grenades else {}),
            **({"fire_rows": True} if config.fire_rows else {}),
            **({"footsteps": list(SOUND_CLASSES)} if config.footsteps else {}),
            # The bots jump, and the routes use the links that only a jump passes.
            **({"jumping": True} if config.jumping else {}),
            # Only with the switch on, so the layout of a checkpoint without a team critic is unchanged.
            **({"team_critic": True} if config.team_critic else {}),
            # The grenade rows keep their width with launcher rounds in them, so the layout is named.
            "launcher_rows": grenadeperception.ROUND_ROWS_LAYOUT
            if config.live_grenades and config.stage.features.explosives.launcher
            else None,
            "respawn_lives": config.respawn_lives,
            # What the grenade rows hold: every lying explosive, remembered (`level1known`).
            **({"explosive_memory": level1known.ROWS} if config.live_grenades else {}),
            # The armour one-hots join the input with the switch on.
            **({"armour_classes": True} if config.armour_classes else {}),
            # Whose kits the bots play. A checkpoint trained on the fixed kits of the slots is retrained.
            **({"kits": "drawn"} if config.drawn_kits else {}),
            # What the bot reads off an enemy it saw can be wrong; a checkpoint trained on the truth is retrained.
            **({"enemy_model": "misread"} if config.armour_classes or config.kit_stats else {}),
            # Which gun stats the simulator plays: per-weapon work that plays more of them changes this.
            "kit_stats": {
                "table": weapon_stats.fingerprint(),
                "guns": level1guns.LAYOUT,
                "enemy_gun": config.kit_stats,
                "played": list(weapon_stats.played_columns(bullet_damage=True)),
            }
            if config.sees_guns
            else None,
            "level0_state": config.level0_state,
            # The width of the conflict-row one-hot the own-state input holds when `level0_state` is on.
            **({"conflict_rows": level0order.ROW_WIDTH} if config.level0_state else {}),
            "team_sizes": list(config.team_sizes()),
            # The rows of teammates and of enemies, where they are not the players of the stage.
            **({"player_slots": config.player_slots} if config.player_slots else {}),
            "window_seconds": level1observations.WINDOW_SECONDS,
            "units": areafeatures.UNITS,
            "neighbour_scale": areafeatures.NEIGHBOUR_SCALE,
            "cover_links": areafeatures.COVER_LINKS,
            "flat_input": {
                "kinds": level1learned.KINDS,
                "hit_seconds": level1learned.HIT_SECONDS,
                "count_scale": level1learned.COUNT_SCALE,
                # The spares are full loads of the gun; the scale's name says so.
                "spare_load_scale": level1learned.SPARE_LOAD_SCALE,
                "hint_scales": [
                    level1learned.HINT_COUNT_SCALE,
                    level1learned.REINFORCE_SCALE,
                    level1learned.HINT_AGE_CAP,
                    level1hints.HINT_PERIOD,
                    level1hints.NEVER_AGO,
                    list(level1hints.ANNOUNCED_COUNTDOWNS),
                ],
                "units": level1learned.UNITS,
                "uncertainty_units": level1learned.UNCERTAINTY_UNITS,
                "flame_scale": level1learned.FLAME_SCALE,
                "knob_names": list(KNOB_NAMES),
                "route_width": ROUTE_WIDTH,
                "urgencies": list(URGENCIES),
                "settings": settings_layout(),
                # The order of the parts is the order of the function's body.
                "parts_sha256": hashlib.sha256(inspect.getsource(level1learned.flat_input).encode()).hexdigest(),
            },
        },
        "order_interface": 0,
        "action_heads": {
            "heads": heads,
            "slots": level1heads.SLOTS,
            "nearby": level1heads.NEARBY,
            "throw_kinds": list(level1heads.THROW_KINDS),
        },
    }
    if config.contract:
        # Present only with the switch on, so a layout without it keeps its bytes.
        observation: dict[str, Any] = layout["observation"]
        observation["contract"] = level1contract.FIELDS_LAYOUT
        observation["area_features"] = [*areafeatures.FEATURES, *level1contract.AREA_COLUMNS]
        observation["order"] = level1order.LAYOUT
        # The order rows join the flat input after `flat_input`, and the goal and waypoint areas join the area set.
        observation["order_input"] = {
            "age_cap": level1learned.ORDER_AGE_CAP,
            "parts_sha256": hashlib.sha256(inspect.getsource(level1learned.order_input).encode()).hexdigest(),
        }
        observation["area_set"] = {"waypoints": level1order.WAYPOINTS, "goal": "order"}
        observation["items"] = level1items.LAYOUT
    if params is not None:
        layout["input_widths"] = level1_input_widths(params)
    # How late level 1's orders reach level 0 changes what an order does, not the network's shape. The gun rows:
    # level 1 plays them through `kit_guns`, and the kit stats it reads are built from them. With combat, the rounds
    # hit by hit group, so a new hit model means re-examining the checkpoint.
    models = {
        **mv.played_models(),
        "exam": level1exam.SCHEMA_VERSION,
        "level0": level0 if level0 is not None else "scripted",
        "order_latency": config.order_latency,
        # How an order arrives: with the asked delay on average, and with its primitive's hold.
        "order_delivery": "mean_delay_and_hold",
        # How much noise and which sounds the bots learnt with: the values fill the same inputs, whatever they are.
        # Always recorded, so a later change of a default shows.
        "perception": perceptionsettings.perception_document(config),
        **({"hit_model": mv.HIT_MODEL_VERSION} if config.combat else {}),
    }
    return {"schema": {"name": SCHEMA_NAME, "version": SCHEMA_VERSION}, "layout": layout, "models": models}


def level2_fingerprint(config: Level2Config, params: Any = None) -> Fingerprint:
    """The layout of a level-2 commander checkpoint trained with `config`: the width of a bot's token and, with
    `kit_stats`, the kit layout and the columns the simulator plays, so a checkpoint without them reads `retrain`.
    With the saved `params`, it also records the token width the network really has."""
    from mapgen.sim import kit_items, level2policy, weapon_stats  # noqa: PLC0415
    from mapgen.sim.settings import settings_layout  # noqa: PLC0415
    from mapgen.sim.sightings import KNOWN_ENEMY_SLOTS  # noqa: PLC0415
    from mapgen.sim.soundreport import SOUND_KINDS, SOUND_SLOTS  # noqa: PLC0415

    kit = (
        {
            "kit": weapon_stats.kit_fingerprint(),
            # Every bot plays its own gun and its rounds hit by hit group, so the damage columns are played.
            "played": list(weapon_stats.played_columns(bullet_damage=True)),
        }
        if config.kit_stats
        else None
    )
    layout: dict[str, Any] = {
        "observation": {
            "token": level2policy.token_width(kit_stats=config.kit_stats),
            "enemies": [KNOWN_ENEMY_SLOTS, level2policy.ENEMY_TOKEN],
            "sounds": [SOUND_SLOTS, level2policy.SOUND_TOKEN, list(SOUND_KINDS)] if config.recent_fire else None,
            "kit_stats": kit,
            # The server settings the commander reads, so a checkpoint with other ones reads `retrain`.
            "settings": settings_layout(),
        },
    }
    # The names of the heads: a checkpoint of another encoding reads `retrain`.
    layout["heads"] = list(level2policy.HEAD_NAMES)
    # The pointer of the area head: its classes and what it reads of each.
    layout["area_choices"] = [level2policy.AREA_CHOICES, level2policy.CHOICE_FEATURES]
    # Likewise absent with the switch off: armour changes the damage the bots take.
    if config.armour_classes:
        layout["armour_classes"] = True
    # Whose kits the bots play: a checkpoint trained on the fixed guns is retrained.
    if config.drawn_kits:
        layout["kits"] = "drawn"
    # The weights of the kit head are in every checkpoint, whether or not its stage trains them. What it reads of the
    # commander is under `observation`.
    layout["kit_head"] = {
        "item": list(kit_items.FIELDS),
        "choices": "class, then items",
    }
    if params is not None:
        layout["input_width"] = _rows(_network(params), "Dense_1")
    # The bots play every rule of the simulator, so a change to any of them means re-examining the checkpoint.
    models = {**mv.played_models(), "hit_model": mv.HIT_MODEL_VERSION}
    return {"schema": {"name": SCHEMA_NAME, "version": SCHEMA_VERSION}, "layout": layout, "models": models}


def compare(stored: Mapping[str, Any] | None, current: Mapping[str, Any]) -> Verdict:
    """The tier of the change between a checkpoint's `stored` fingerprint and the `current` one. A field missing
    from either side counts as a difference. A checkpoint with no fingerprint (`stored` is None, as for a
    checkpoint written before fingerprints) cannot have its layout confirmed, so the answer is `retrain` naming
    `fingerprint`."""
    if stored is None:
        return Verdict("retrain", ("fingerprint",))
    stored_layout: Mapping[str, Any] = stored.get("layout", {})
    current_layout: Mapping[str, Any] = current.get("layout", {})
    for field in sorted(set(stored_layout) | set(current_layout)):
        if field not in stored_layout or field not in current_layout or stored_layout[field] != current_layout[field]:
            return Verdict("retrain", (field,))
    stored_models: Mapping[str, Any] = stored.get("models", {})
    current_models: Mapping[str, Any] = current.get("models", {})
    changed = tuple(
        m
        for m in sorted(set(stored_models) | set(current_models))
        if m not in stored_models or m not in current_models or stored_models[m] != current_models[m]
    )
    return Verdict("reexamine", changed) if changed else Verdict("ok")


def order_interface_refusal(checkpoint: Path, config: TrainConfig) -> str | None:
    """Why a level-0 run with `config` cannot load `checkpoint`, or None when it can. A run with `orders` reads the
    order input; a checkpoint of the observation without it (a sidecar that records no order interface, or none)
    cannot be loaded, whatever its shapes."""
    if not config.orders:
        return None
    stored = read_sidecar(checkpoint)
    found = None if stored is None else stored.get("layout", {}).get("order_interface")
    if found == ORDER_INTERFACE_VERSION:
        return None
    what = "the observation without orders" if not found else f"order interface {found!r}"
    return (
        f"{checkpoint} was trained on {what}, this run needs order interface {ORDER_INTERFACE_VERSION}: "
        "train the level-0 stages again"
    )


def sidecar_path(checkpoint: Path) -> Path:
    """`step-N.fingerprint.json` beside `step-N.msgpack`."""
    return checkpoint.with_name(checkpoint.stem + SIDECAR_SUFFIX)


def write_sidecar(checkpoint: Path, fingerprint: Mapping[str, Any]) -> Path:
    """Write the fingerprint beside `checkpoint` and return its path."""
    path = sidecar_path(checkpoint)
    write_bytes_atomic(path, dumps(fingerprint))
    return path


def read_sidecar(checkpoint: Path) -> Fingerprint | None:
    """The fingerprint beside `checkpoint`, or None when there is no sidecar."""
    path = sidecar_path(checkpoint)
    if not path.exists():
        return None
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or loaded.get("schema", {}).get("name") != SCHEMA_NAME:
        raise ValueError(f"{sidecar_path(checkpoint)} is not a checkpoint fingerprint")
    return loaded
