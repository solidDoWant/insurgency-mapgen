"""Writes the map script (`maps/<map>.txt`) for a spec, with srctools' KeyValues.

The script lists the control points in stage order, names each stage's spawn zone and
places the caches. Names match what the VMF writer gives the entities: the control point
is the stage's spec ID and the spawn zones are `spawnzone_<n>` for stage index `n - 1`.
"""

from srctools import Keyvalues

from mapgen.spec.model import Spec, Stage

SECURITY = 2
INSURGENTS = 3
# Cache and its control point sit at fixed offsets from the spec's cache position.
CONTROL_POINT_LIFT = 72


def spawn_zone_name(stage_index: int) -> str:
    """The `ins_spawnzone` name for a stage: both teams' zones share it."""
    return f"spawnzone_{stage_index + 1}"


def _vector(values: tuple[int, int, int]) -> str:
    return " ".join(str(v) for v in values)


def _cache_entities(stage: Stage) -> list[Keyvalues]:
    """The cache and its control point. The stock scripts give the control point no team key."""
    goal = stage.objective
    if goal is None or goal.kind != "cache" or goal.position is None:
        return []
    position = goal.position
    x, y, z = position
    return [
        Keyvalues(
            "obj_weapon_cache",
            [
                Keyvalues("origin", _vector((x, y, z))),
                Keyvalues("angles", "0 0 0"),
                Keyvalues("targetname", f"cache_{stage.id}"),
                Keyvalues("teamnumber", str(INSURGENTS)),
                Keyvalues("ControlPoint", stage.id),
                Keyvalues("TakeDamageBullets", "0"),
                Keyvalues("mapgen_id", stage.id),
            ],
        ),
        Keyvalues(
            "point_controlpoint",
            [
                Keyvalues("origin", _vector((x, y, z + CONTROL_POINT_LIFT))),
                Keyvalues("angles", "0 0 0"),
                Keyvalues("targetname", stage.id),
                Keyvalues("mapgen_id", stage.id),
            ],
        ),
    ]


def build_script(spec: Spec) -> str:
    """The map script text for a spec that passed the linter."""
    zones = [Keyvalues(str(i), spawn_zone_name(i)) for i in range(len(spec.stages))]
    caches = [kv for stage in spec.stages for kv in _cache_entities(stage)]
    # Every stock script sets this, cache stages or not.
    zones.insert(0, Keyvalues("disablespawns", "1"))
    block = [Keyvalues("AttackingTeam", "security")]
    block += [Keyvalues("controlpoint", stage.id) for stage in spec.stages]
    block.append(Keyvalues("spawnzones", zones))
    if caches:
        block.append(Keyvalues("entities", caches))
    root = Keyvalues("cpsetup.txt", [Keyvalues("checkpoint", block)])
    return "".join(root.serialise())
