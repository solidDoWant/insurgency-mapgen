"""The round-server runs of one engine check, and how their logs become the check's results.

An engine check (``docs/dev/engine-check.md``) plays ``fixture_measure`` with the measurement puppet and
compares the results with ``tests/fixtures/engine_golden.json``. One round server doing every
measurement takes too long, so the check splits the work into runs on up to ``LANES`` round servers that
play at the same time (a lane plays its runs one after the other):

- ``measure-1`` and ``measure-2``: the measurement steps (``mapgen_puppet_measure_steps``): the reloads and
  the slide of each weapon. The weapons are split between them, in sorted order, every other weapon;
  ``measure-1`` also does the jump and the mantle tries.
- ``aim`` then ``fire-control``: the aim test (``mapgen_puppet_measure_wall``: ``AIM_ROUNDS`` standing
  rounds at each of the views of ``AIM_VIEWS``) and the fire-control test, which needs two puppets.

Every run plays at ``host_timescale`` ``TIMESCALE``: the plugin measures in game time, so the values do
not change with it. Each run first turns the game log on (``START_COMMANDS``): the plugin writes its
measurement lines only to the game log, and ``sv_logecho`` copies them to the console the run reads.

A run times out when no step ends for ``STEP_SECONDS``: a run's length grows with its steps, while one
step's does not. The timeout names the last step that ended and the plugin's last line.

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
from mapgen.build.playtest import MEASURE_FIXTURE, timescale_commands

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
# The fire-control test needs a shooter and its teammate; the target is a point on a wall.
FIRE_CONTROL_PUPPETS = 2
MEASURE_PUPPETS = 1
RELOAD_STEPS = ("reload_tactical", "reload_empty", "reload_interrupt")
# The steps each measurement run does for each of its weapons: the reloads, then the slide.
WEAPON_STEPS = (*RELOAD_STEPS, "slide")
BODY_STEPS = ("jump", "mantle")
AIM_RUN = "aim"
FIRE_CONTROL_RUN = "fire-control"
# Every run name a plan can hold; the build service serves only the files of these runs.
RUN_NAMES = ("measure-1", "measure-2", AIM_RUN, FIRE_CONTROL_RUN)
# The plugin's last line of every run, the fire-control test's included, whether it passed or failed.
MEASURE_END = "mapgen_puppet measure_done "
# The line the plugin writes when a step ends, whatever its status.
STEP_END = "mapgen_puppet measure step "
PLUGIN_LINE = "mapgen_puppet "
# Wall seconds a run may go without a step ending; at ``TIMESCALE`` that is 480 game seconds.
STEP_SECONDS = 120.0
# The plugin writes its measurement lines only to the game log; ``sv_logecho`` copies them to the console.
LOG_COMMANDS = ("log on", "sv_logecho 1")
# What a run sends once the server is quiet, before the round starts and the puppets measure.
START_COMMANDS = (*LOG_COMMANDS, *timescale_commands(TIMESCALE))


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
        return MEASURE_END in line


@dataclass
class RunProgress:
    """How far a run got, read from its console: the last step that ended and the plugin's last line."""

    step: str | None = None
    last_line: str | None = None

    def read(self, line: str) -> bool:
        """Note ``line``; whether it ends a step."""
        if PLUGIN_LINE not in line:
            return False
        self.last_line = line
        if STEP_END not in line:
            return False
        fields = dict(part.split("=", 1) for part in line.split(STEP_END, 1)[1].split() if "=" in part)
        self.step = f"{fields.get('name', '?')} weapon={fields.get('weapon', '?')} status={fields.get('status', '?')}"
        return True

    def where(self) -> str:
        """The last step that ended and the plugin's last line."""
        step = f"after step {self.step}" if self.step else "before the first step ended"
        return f"{step}; last plugin line: {self.last_line if self.last_line is not None else 'none'}"

    def timeout_error(self, seconds: float) -> str:
        """Why the run timed out when no step ended in time."""
        return f"no step ended within {seconds:g} s, {self.where()}"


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
    lanes = [[_measure_run("measure-1", (*BODY_STEPS, *WEAPON_STEPS), first)]]
    if second:
        lanes.append([_measure_run("measure-2", WEAPON_STEPS, second)])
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


def aim_groups(weapons: Mapping[str, str]) -> list[tuple[str, float, float]]:
    """The ``(weapon, pitch, yaw)`` groups the aim run fires at: every weapon at every view."""
    views = [tuple(float(part) for part in view.split()) for view in AIM_VIEWS]
    return [(weapon, pitch, yaw) for weapon in sorted(weapons) for pitch, yaw in views]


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
    aim = read_aim(logs[AIM_RUN], aim_groups(weapons)) if AIM_RUN in logs else None
    return measure, aim
