"""One version number for each simulator model a trained level depends on.

A checkpoint records these (`mapgen.sim.fingerprint`). Bump a number when the model's behaviour changes, so a
checkpoint trained against the old behaviour is examined again. `tests/sim/test_model_versions.py` pins a hash of
each model's source files and fails when a file changes without its number.
"""

from typing import Final

# Walking, running, jumping, crouching, stairs and slopes.
MOVEMENT_VERSION: Final = 1
# The gun's fire rate, magazine, reload and ammunition rules.
GUN_VERSION: Final = 1
# Recoil, aim punch and weapon spread.
RECOIL_VERSION: Final = 1
# Where a bullet lands and what it hits.
HIT_MODEL_VERSION: Final = 1
# Climbing and leaving ladders.
LADDERS_VERSION: Final = 1
# The turn and aim limits of a human player (`turning.py`, `limits.py`, `theater_values.json`).
TURN_AIM_LIMITS_VERSION: Final = 1
# The weapon lowered near a wall, and the time until it is ready.
WEAPON_LOWERING_VERSION: Final = 1

# The files whose content each model is: a change to one of them needs a bump of the model's version.
MODEL_SOURCES: Final = {
    "movement": ("jaxmotor.py", "movement.py", "kinematics.py"),
    "gun": ("jaxguns.py", "guns.py", "level0guns.py"),
    "recoil": ("level0recoil.py",),
    "hit_model": ("jaxmotor.py", "bullet_hits.py", "bullet_damage.py"),
    "ladders": ("ladders.py",),
    "turn_aim_limits": ("turning.py", "limits.py", "theater_values.json"),
    "weapon_lowering": ("jaxmotor.py",),
}
