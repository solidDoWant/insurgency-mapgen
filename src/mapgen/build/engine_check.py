"""The round-server runs of one engine check, and how their logs become the check's results.

An engine check (``docs/dev/engine-check.md``) plays ``fixture_measure`` with the measurement puppet and
compares the results with ``tests/fixtures/engine_golden.json``. One round server doing every
measurement takes too long, so the check splits the work into runs on up to ``LANES`` round servers that
play at the same time (a lane plays its runs one after the other):

- ``measure-1`` and ``measure-2``: the measurement steps (``mapgen_puppet_measure_steps``). The weapons
  are split between them, in sorted order, every other weapon; ``measure-1`` also does the jump and the
  mantle tries.
- ``aim`` then ``fire-control``: the aim test (``mapgen_puppet_measure_wall``: ``AIM_ROUNDS`` standing
  rounds at each of the views of ``AIM_VIEWS``) and the fire-control test, which needs three puppets.

Every run plays at ``host_timescale`` ``TIMESCALE``: the plugin measures in game time, so the values do
not change with it.

The compiled map is cached under ``bsp_cache_key``: a new compile happens only when the VMF or the
compile image changes.

``measure.json`` comes from the lines of every run, read in plan order. ``aim.json`` comes from the aim
run only: the other runs fire too, but not at fixed views, so their bullets say nothing about the aim.
The same logs give the same bytes.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from mapgen.build.aim import read_aim
from mapgen.build.measure import WEAPON_CLASSES, read_measurements
from mapgen.build.playtest import MEASURE_FIXTURE

MAP_NAME = MEASURE_FIXTURE
MEASURE_FILE = "measure.json"
AIM_FILE = "aim.json"
TIMESCALE = 4
LANES = 3
# The plugin's limit on mapgen_puppet_measure_weapons.
MAX_WEAPONS = 8
# The views of the aim test, ``PITCH YAW`` in degrees: the four yaws, level and 20 degrees up.
AIM_VIEWS = tuple(f"{pitch} {yaw}" for pitch in (0, -20) for yaw in (0, 90, 180, 270))
AIM_ROUNDS = 5
AIM_STANCES = "stand"
# The fire-control test needs a shooter, a teammate and a target.
FIRE_CONTROL_PUPPETS = 3
MEASURE_PUPPETS = 1
RELOAD_STEPS = ("reload_tactical", "reload_empty", "reload_interrupt")
BODY_STEPS = ("jump", "mantle")
AIM_RUN = "aim"
FIRE_CONTROL_RUN = "fire-control"
# Every run name a plan can hold; the build service serves only the files of these runs.
RUN_NAMES = ("measure-1", "measure-2", AIM_RUN, FIRE_CONTROL_RUN)
# The plugin's last line of a run: the end of the tries, or the fire-control test's result.
MEASURE_END = "mapgen_puppet measure_done "
FIRE_CONTROL_END = "mapgen_puppet measure fire_control "


class EngineCheckError(ValueError):
    """A weapon table the check cannot plan with."""


@dataclass(frozen=True)
class EngineRun:
    """One round server's play: its name, the puppets it starts and the plugin settings it sets."""

    name: str
    puppets: int
    convars: tuple[tuple[str, str], ...]

    def convar_lines(self) -> list[str]:
        """The plugin settings of the run, one server command each."""
        return [f'{key} "{value}"' for key, value in self.convars]

    def config_lines(self) -> list[str]:
        """The server commands of the run, ``host_timescale`` last."""
        return [*self.convar_lines(), f"host_timescale {TIMESCALE}"]

    def finished(self, line: str) -> bool:
        """Whether ``line`` is the plugin's last line of this run."""
        return (FIRE_CONTROL_END if self.name == FIRE_CONTROL_RUN else MEASURE_END) in line


def run_files(name: str) -> tuple[str, str]:
    """The game log and the console file one run leaves in the build folder."""
    return f"engine-{name}.log", f"engine-{name}-console.txt"


def check_weapons(weapons: Mapping[str, str]) -> list[str]:
    """The weapon classnames of a class table, sorted; raises ``EngineCheckError`` on a bad table."""
    if not weapons:
        raise EngineCheckError("the weapon table is empty")
    if len(weapons) > MAX_WEAPONS:
        # The aim run gives every weapon to one round server.
        raise EngineCheckError(f"the weapon table has {len(weapons)} weapons; the limit is {MAX_WEAPONS}")
    for weapon, weapon_class in weapons.items():
        if not weapon.startswith("weapon_") or not weapon[len("weapon_") :].replace("_", "").isalnum():
            raise EngineCheckError(f"{weapon!r} is not a weapon classname")
        if weapon_class not in WEAPON_CLASSES:
            raise EngineCheckError(f"weapon {weapon!r} has class {weapon_class!r}; the classes are {WEAPON_CLASSES}")
    return sorted(weapons)


def _measure_run(name: str, steps: Sequence[str], weapons: Sequence[str]) -> EngineRun:
    return EngineRun(
        name=name,
        puppets=MEASURE_PUPPETS,
        convars=(
            ("mapgen_puppet_measure", "1"),
            ("mapgen_puppet_measure_steps", ",".join(steps)),
            ("mapgen_puppet_measure_weapons", ",".join(weapons)),
        ),
    )


def plan(weapons: Mapping[str, str]) -> list[list[EngineRun]]:
    """The lanes of one check; each lane is a list of runs played one after the other."""
    names = check_weapons(weapons)
    first, second = names[0::2], names[1::2]
    lanes = [[_measure_run("measure-1", (*BODY_STEPS, *RELOAD_STEPS), first)]]
    if second:
        lanes.append([_measure_run("measure-2", RELOAD_STEPS, second)])
    aim = EngineRun(
        name=AIM_RUN,
        puppets=MEASURE_PUPPETS,
        convars=(
            ("mapgen_puppet_measure", "1"),
            ("mapgen_puppet_measure_wall", "1"),
            ("mapgen_puppet_measure_wall_angles", ",".join(AIM_VIEWS)),
            ("mapgen_puppet_measure_wall_rounds", str(AIM_ROUNDS)),
            ("mapgen_puppet_measure_wall_stances", AIM_STANCES),
            ("mapgen_puppet_measure_weapons", ",".join(names)),
        ),
    )
    fire_control = EngineRun(
        name=FIRE_CONTROL_RUN,
        puppets=FIRE_CONTROL_PUPPETS,
        convars=(("mapgen_puppet_measure", "1"), ("mapgen_puppet_measure_fire_control", "1")),
    )
    lanes.append([aim, fire_control])
    return lanes


def bsp_cache_key(vmf: bytes, compile_image: str) -> str:
    """The key of a compiled map in the cache: the SHA-256 of the VMF and of the compile image reference."""
    digest = hashlib.sha256()
    for part in (vmf, compile_image.encode("utf-8")):
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return digest.hexdigest()


def results(
    lanes: Sequence[Sequence[EngineRun]], logs: Mapping[str, Sequence[str]], weapons: Mapping[str, str]
) -> tuple[dict[str, object], dict[str, object] | None]:
    """``measure.json`` and ``aim.json`` of the runs' log lines, by run name.

    A run with no log adds nothing, so its values come out missing; ``aim.json`` is None without the aim
    run's log.
    """
    order = [run.name for lane in lanes for run in lane]
    lines = [line for name in order for line in logs.get(name, ())]
    measure = read_measurements(lines, weapons)
    aim = read_aim(logs[AIM_RUN]) if AIM_RUN in logs else None
    return measure, aim
