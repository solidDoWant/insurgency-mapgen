"""One version number for each simulator model a trained level depends on.

A checkpoint records these (`mapgen.sim.fingerprint`). Bump a number when the model's behaviour changes, so a
checkpoint trained against the old behaviour is examined again. `tests/sim/test_model_versions.py` pins a hash of
each model's source files and fails when a file changes without its number.

The code that only level 1 and level 2 play in full has no number: their checkpoints record a digest of it
(`rule_digest`), so nobody has to remember a bump. `RULE_SOURCES` lists that code, and a test keeps the list complete.
"""

import functools
import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import Final

from mapgen.hashing import code_only

# Walking, running, jumping, crouching, stairs and slopes.
MOVEMENT_VERSION: Final = 142
# The gun's fire rate, magazine, reload and ammunition rules.
GUN_VERSION: Final = 87
# Recoil, aim punch (and whose bullets follow it) and weapon spread.
RECOIL_VERSION: Final = 33
# Where a bullet lands and what it hits.
HIT_MODEL_VERSION: Final = 92
# Climbing and leaving ladders.
LADDERS_VERSION: Final = 2
# The turn and aim limits of a human player (`turning.py`, `limits.py`, `theater_values.json`).
TURN_AIM_LIMITS_VERSION: Final = 18
# The weapon lowered near a wall, and the time until it is ready.
WEAPON_LOWERING_VERSION: Final = 91
# Which dropped item a use press picks up (`jaxdrops.py`): the reach, the aim rule, the item's box and the sight test
# from the eye that the engagement hook plays; and how long a picked-up gun waits before it fires.
PICKUP_VERSION: Final = 19

# The files whose content each model is, relative to this folder: a change to one needs a bump of the version.
MODEL_SOURCES: Final = {
    "movement": (
        "_jaxmotor_kinematics.py",
        "jaxmotor.py",
        "movement.py",
        "stamina.py",
        "jumping.py",
        "speedfactors.py",
        "water.py",
        "drowning.py",
        "suicide.py",
        "hurt.py",
        "kinematics.py",
        "../../../tests/fixtures/engine_golden.json",
    ),
    "gun": (
        "jaxguns.py",
        "guns.py",
        "level0guns.py",
        "weapon_stats.json",
        "weapon_timings.json",
        "item_measurements.json",
        "weapon_slots.json",
        "theater_reads.json",
    ),
    "recoil": (
        "level0recoil.py",
        "sights.py",
        "viewpunch.py",
        "theater_reads.json",
        "gunaim.py",
        "theater_handling.json",
    ),
    "hit_model": (
        "_jaxmotor_kinematics.py",
        "jaxmotor.py",
        "bullet_hits.py",
        "bullet_damage.py",
        "armour.py",
        "hit_groups/stock.json",
        "hit_groups/tug.json",
        "theater_values.json",
    ),
    "ladders": ("ladders.py",),
    "turn_aim_limits": ("turning.py", "limits.py", "theater_values.json"),
    "weapon_lowering": ("_jaxmotor_kinematics.py", "jaxmotor.py", "sightfield.py"),
    "pickup": ("jaxdrops.py",),
}

# The other modules and data files a level-1 or level-2 round plays, by what they rule.
RULE_SOURCES: Final = {
    # Who fires, who is hit, and the scripted level 0 below the orders.
    "engagement": [
        "agentspec",
        "aimed_zoom",
        "bipod",
        "breaks",
        "bullet_pierce",
        "constants",
        "engagement",
        "_jaxbatch_engagement",
        "_jaxbatch_policies",
        "_jaxbatch_runtime",
        "_jaxbatch_sight",
        "_jaxbatch_together",
        "jaxbatch",
        "jaxbullets",
        "jaxkits",
        "jaxlayered",
        "jaxplay",
        "cacheattack",
        "jaxrestricted",
        "jaxresupply",
        "jaxskills",
        "jaxsuppression",
        "keepapart",
        "kit_catalogue",
        "kit_device",
        "kit_draw",
        "kit_items",
        "kit_sampler",
        "kit_table",
        "kit_values",
        "kits",
        "launcher_flight",
        "launchers",
        "level0draw",
        "leaning",
        "_level0env_fields",
        "_level0env_observe",
        "_level0env_step",
        "_level0env_types",
        "level0env",
        "_level0hook_helpers",
        "_level0hook_motion",
        "level0hook",
        "level0io",
        "level0launcher",
        "level0loadout",
        "level0order",
        "level0orderinput",
        "level0tables",
        "level0weapons",
        "live_classes",
        "loadout",
        "motorconstants",
        "rays",
        "round_order",
        "roundfield",
        "settings",
        "skill_params",
        "skillknobs",
        "sprinklers",
        "stuckguard",
        "target_styles",
        "theater_reads",
        "theater_values",
        "wall_penetration",
        "weapon_slots",
        "weapon_stats",
        "weapon_timings",
        "wallslide",
        "weightmotion",
        "aimed_zoom.json",
        "class_limits.json",
        "kit_shares.json",
        "kit_values.json",
        "launcher_table.json",
        "live_classes.json",
        "weapon_timings.json",
        "item_measurements.json",
    ],
    "explosives": [
        "directhit",
        "explosive_use",
        "explosives",
        "fire",
        "flash",
        "flashlines",
        "grenade_reaction",
        "grenadebounce",
        "grenadeenv",
        "grenadetable",
        "_jaxexplosives_blast",
        "_jaxexplosives_tables",
        "jaxexplosives",
        "thrown",
        "throwtimes",
        "theater_items.json",
        "item_measurements.json",
        "weapon_timings.json",
    ],
    # What a bot sees, hears and is told.
    "perception": [
        "concealment",
        "foliage",
        "deafness",
        "enemyevents",
        "fireperception",
        "firesight",
        "fog",
        "fogsight",
        "glare",
        "grenadeperception",
        "habits",
        "healthbit",
        "jaxsightmemory",
        "kitreport",
        "level1glances",
        "level1device",
        "level1draws",
        "level1guns",
        "level1mates",
        "level1loop",
        "level1memory",
        "level1observe",
        "level1recall",
        "level1reports",
        "lighting",
        "lowcover",
        "sight",
        "sightfield",
        "sightings",
        "soundevents",
        "soundreport",
        "stepperception",
        "teamchannels",
        "voiceperception",
        "weaponlights",
    ],
    # The rules of a round, its orders and the scripted sides.
    "rounds": [
        "areafeatures",
        "botpath",
        "checkpoint",
        "commander",
        "countedareas",
        "intent",
        "jaxprotection",
        "jaxscripted",
        "_jaxstock_aim",
        "_jaxstock_combat",
        "_jaxstock_tables",
        "jaxstock",
        "supply",
        "mapkeys",
        "silhouettes",
        "floorsight",
        "level1areas",
        "level1contract",
        "_level1env_orders",
        "_level1env_senses",
        "_level1env_types",
        "level1env",
        "level1hearing",
        "level1held",
        "level1hints",
        "level1items",
        "level1known",
        "level1order",
        "chargeuse",
        "level1charges",
        "level1own",
        "level1senses",
        "level1sight",
        "level1watch",
        "level2commanders",
        "level2held",
        "_level2env_helpers",
        "level2env",
        "level2kits",
        "level2lower",
        "level2memory",
        "level2orders",
        "level2policy",
        "level2reports",
        "ordercontract",
        "policy",
        "routes",
        "spawnplaces",
        "spawnpoints",
        "team_skills",
        "utilityorder",
    ],
    "world": [
        "areageometry",
        "areagrid",
        "borderledges",
        "boxwalk",
        "breakage",
        "climbs",
        "doors",
        "ground",
        "_hullfield_build",
        "hullfield",
        "hullroutes",
        "inferlinks",
        "jumplinks",
        "map",
        "micromaps",
        "reach",
        "regionmap",
        "regions",
        "terrain",
        "walks",
    ],
}
# The modules that those import and that change no round, each with the reason.
NO_RULE: Final = {
    "_boxwalk_gpu": "walks many boxes on the GPU, with the same result",
    "_cuda_hull_links": "builds and walks hull links on the GPU, with the same result",
    "_cuda_nvrtc": "compiles",
    "_cuda_openings": "computes the openings of a map on the GPU, with the same result",
    "_cuda_openings_kernels": "computes the openings of a map on the GPU, with the same result",
    "_gpu_lock": "lets one thread at a time use the GPU",
    "_hullfield_gpu": "builds hull fields on the GPU, with the same result",
    "_hullfield_gpu_raster": "builds hull fields on the GPU, with the same result",
    "xlaflags": "sets the compiler's flags",
    "aot": "compiles",
    "builderhash": "names the code that built a map",
    "_calibrate_report": "fits the simulator to telemetry",
    "calibrate": "fits the simulator to telemetry",
    "calibration_inputs": "describes a fit",
    "curriculum": "the stages and exams of a run, which the run's own config records",
    "episode_record": "writes recordings",
    "export_check": "checks exported maps",
    "features": "the switches of a stage, which the run's own config records",
    "gpu_raytrace": "GPU raytrace acceleration backend for map geometry (bit-identical to CPU)",
    "items": "makes the item tables and refuses mixed ones",
    "jaxcache": "compiles",
    "mapparts": "shares the work on one map among processes",
    "mdl_sequences": "reads model files for `weapon_timings.json`",
    "ranges": "reports exam results",
    "record": "writes recordings",
    "sanity": "flags odd rounds after they are played",
    # No digest of the values either: a changed server setting must not refuse a checkpoint. What reads them is listed.
    "server_settings": "reads the server's settings from their data file",
    "setuptiming": "times the setup",
    "simdevice": "picks the device",
    "somerows": "runs a function for part of a batch, with the same result",
    "mapshare": "one copy of the arrays of a map on the device, with the same values",
    "level1blast": "counts the damage of the blasts of an exam",
    "joined": "tables of several maps in one array, read with the values of each map's own",
    "sidebyside": "plays environments in one loop, each with the result it has alone",
    "startup": "prints progress",
    "workload": "the speed bench",
    "throwcache": "keeps built throw tables in a file, with the same result",
    "model_versions": "names the versions and digests of the models",
    "gpu_calibrate": "fits calibration parameters with batched GPU optimization",
    "rl_norm": "normalizes RL observations and value targets during training",
    "rl_ppo": "implements PPO update primitives used during training",
    "rl_rnn": "implements recurrent GRU primitives used during training",
}


def code_digest(paths: Iterable[Path]) -> str:
    """The SHA-256 of what files do: the syntax tree of a Python file without docstrings, so a comment changes
    nothing, and the bytes of a data file."""
    digest = hashlib.sha256()
    for path in paths:
        if path.suffix != ".py":
            digest.update(path.name.encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
            continue
        digest.update(path.name.encode() + b"\0" + code_only(path.read_text(encoding="utf-8")) + b"\0")
    return digest.hexdigest()


def rule_files(group: str) -> list[Path]:
    """The files of one group of `RULE_SOURCES`."""
    return [Path(__file__).with_name(name if "." in name else f"{name}.py") for name in RULE_SOURCES[group]]


@functools.cache
def rule_digest(group: str) -> str:
    """The digest of one group of `RULE_SOURCES`, as this process's checkout has it."""
    return code_digest(rule_files(group))


def played_models() -> dict[str, int | str]:
    """Every simulator model that a level-1 or level-2 round plays, but the hit model, which needs combat."""
    return {
        "gun": GUN_VERSION,
        "ladders": LADDERS_VERSION,
        "movement": MOVEMENT_VERSION,
        "pickup": PICKUP_VERSION,
        "recoil": RECOIL_VERSION,
        "turn_aim_limits": TURN_AIM_LIMITS_VERSION,
        "weapon_lowering": WEAPON_LOWERING_VERSION,
        **{f"{group}_rules": rule_digest(group) for group in RULE_SOURCES},
    }
