"""One version number for each simulator model a trained level depends on.

A checkpoint records these (`mapgen.sim.fingerprint`). Bump a number when the model's behaviour changes, so a
checkpoint trained against the old behaviour is examined again. `tests/sim/test_model_versions.py` pins a hash of
each model's source files and fails when a file changes without its number.
"""

from typing import Final

# Walking, running, jumping, crouching, stairs and slopes.
MOVEMENT_VERSION: Final = 25
# The gun's fire rate, magazine, reload and ammunition rules.
GUN_VERSION: Final = 31
# Recoil, aim punch and weapon spread.
RECOIL_VERSION: Final = 6
# Where a bullet lands and what it hits.
HIT_MODEL_VERSION: Final = 30
# Climbing and leaving ladders.
LADDERS_VERSION: Final = 2
# The turn and aim limits of a human player (`turning.py`, `limits.py`, `theater_values.json`).
TURN_AIM_LIMITS_VERSION: Final = 12
# The weapon lowered near a wall, and the time until it is ready.
WEAPON_LOWERING_VERSION: Final = 19
# Which dropped item a use press picks up (`jaxdrops.py`): the reach, the aim rule, the item's box and the sight test
# from the eye that the engagement hook plays; how long a picked-up gun waits before it fires; and which carried
# magazines it loads.
PICKUP_VERSION: Final = 6

# The files whose content each model is, relative to this folder: a change to one needs a bump of the version.
MODEL_SOURCES: Final = {
    "movement": (
        "jaxmotor.py",
        "movement.py",
        "stamina.py",
        "kinematics.py",
        "../../../tests/fixtures/engine_golden.json",
    ),
    "gun": ("jaxguns.py", "guns.py", "level0guns.py", "weapon_stats.json"),
    "recoil": ("level0recoil.py", "theater_reads.json"),
    "hit_model": (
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
    "weapon_lowering": ("jaxmotor.py",),
    "pickup": ("jaxdrops.py",),
}
