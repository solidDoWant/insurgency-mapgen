"""What a checkpoint was trained against, and whether the current code still matches it.

A fingerprint has two parts. The **layout** is what the network reads and writes: observation, rays, order
interface and action heads. The **models** are the simulator behaviour the level depends on: movement, gun, recoil,
turn and aim limits, hit model, ladders, weapon lowering and the exam rules. `compare` gives one of three answers:

- `retrain`: a layout field differs. The old weights cannot read the new inputs, so refuse the checkpoint.
- `reexamine`: only model versions differ. Run the level's exams on the checkpoint; keep it if it passes.
- `ok`: nothing the level depends on changed.

The fingerprint is written beside a checkpoint as `step-N.fingerprint.json` (the checkpoint's own bytes do not
change). The document is plain data from constants, sorted, so the same code gives the same bytes.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from mapgen.analyze.output import dumps
from mapgen.sim import model_versions as mv

SCHEMA_NAME: Final = "checkpoint-fingerprint"
SCHEMA_VERSION: Final = 1
SIDECAR_SUFFIX: Final = ".fingerprint.json"
# The order input of the level-0 network. It stays 0 until the network takes orders.
ORDER_INTERFACE_VERSION: Final = 0

Fingerprint = dict[str, Any]


@dataclass(frozen=True)
class Verdict:
    """`action` is `ok`, `retrain` (`fields` is the layout field that differs) or `reexamine` (`fields` are the
    models whose version differs)."""

    action: Literal["ok", "retrain", "reexamine"]
    fields: tuple[str, ...] = ()


def level0_fingerprint() -> Fingerprint:
    """The layout and model versions of a level-0 checkpoint under the current code."""
    from mapgen.sim import human_limits, level0exam, rays, trainer  # noqa: PLC0415

    layout = {
        "observation": {
            "base": trainer.FEATURES,
            "senses": trainer.SENSE_FEATURES,
            "weapon": trainer.WEAPON_FEATURES,
            "loadout": trainer.LOADOUT_FEATURES,
            "urgency": trainer.URGENCY_FEATURES,
            "ladders": trainer.LADDER_FEATURES,
        },
        "rays": {
            "range": rays.RANGE,
            "step": rays.STEP,
            "traces_per_ray": rays.TRACES_PER_RAY,
        },
        "order_interface": ORDER_INTERFACE_VERSION,
        "action_heads": {
            "move": trainer.MOVE,
            "view": trainer.VIEW,
            "choices": trainer.CHOICES,
            "lean": trainer.LEAN_CHOICES,
            "crouch": trainer.CROUCH_CHOICES,
        },
    }
    models = {
        "aim_model": dict(trainer.AIM_MODEL),
        "exam": level0exam.SCHEMA_VERSION,
        "gun": mv.GUN_VERSION,
        "hit_model": mv.HIT_MODEL_VERSION,
        "human_limits": human_limits.SCHEMA_VERSION,
        "ladders": mv.LADDERS_VERSION,
        "movement": mv.MOVEMENT_VERSION,
        "recoil": mv.RECOIL_VERSION,
        "weapon_lowering": mv.WEAPON_LOWERING_VERSION,
    }
    return {"schema": {"name": SCHEMA_NAME, "version": SCHEMA_VERSION}, "layout": layout, "models": models}


def level1_fingerprint() -> Fingerprint:
    """The layout of a level-1 checkpoint and its models: the level-0 fingerprint beneath it and the exam rules."""
    from mapgen.sim import areafeatures, level1exam, level1heads, level1observations  # noqa: PLC0415

    layout = {
        "observation": {
            "area_features": list(areafeatures.FEATURES),
            "window_seconds": level1observations.WINDOW_SECONDS,
            "units": areafeatures.UNITS,
            "neighbour_scale": areafeatures.NEIGHBOUR_SCALE,
            "cover_links": areafeatures.COVER_LINKS,
        },
        "order_interface": ORDER_INTERFACE_VERSION,
        "action_heads": {
            "heads": dict(level1heads.HEAD_SIZES),
            "slots": level1heads.SLOTS,
            "nearby": level1heads.NEARBY,
            "throw_kinds": list(level1heads.THROW_KINDS),
        },
    }
    models = {"exam": level1exam.SCHEMA_VERSION, "level0": level0_fingerprint()}
    return {"schema": {"name": SCHEMA_NAME, "version": SCHEMA_VERSION}, "layout": layout, "models": models}


def compare(stored: Mapping[str, Any], current: Mapping[str, Any]) -> Verdict:
    """The tier of the change between a checkpoint's `stored` fingerprint and the `current` one. A field missing
    from either side counts as a difference."""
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


def sidecar_path(checkpoint: Path) -> Path:
    """`step-N.fingerprint.json` beside `step-N.msgpack`."""
    return checkpoint.with_name(checkpoint.stem + SIDECAR_SUFFIX)


def write_sidecar(checkpoint: Path, fingerprint: Mapping[str, Any]) -> Path:
    """Write the fingerprint beside `checkpoint` and return its path."""
    path = sidecar_path(checkpoint)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(dumps(fingerprint))
    temporary.replace(path)
    return path


def read_sidecar(checkpoint: Path) -> Fingerprint:
    loaded = json.loads(sidecar_path(checkpoint).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or loaded.get("schema", {}).get("name") != SCHEMA_NAME:
        raise ValueError(f"{sidecar_path(checkpoint)} is not a checkpoint fingerprint")
    return loaded
