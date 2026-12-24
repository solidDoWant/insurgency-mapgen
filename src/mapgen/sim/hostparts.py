"""What levels 1 and 2 still copy between the host and the device while they play and train. The aim is nothing, as in
level 0: a play and its training step run on the device alone.

`tests/sim/test_learned_transfers.py` compares this list with what a play copies, in both directions: a new copy makes
it fail, and so does a line that is no longer true. The plays there last seconds, so what only a rare
event copies can be missing here. A run of level 1 or 2 prints the list at its start."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True)
class HostPart:
    """One part of a play or of a training step that is not on the device alone yet."""

    what: str
    reads: tuple[str, ...] = ()  # the functions that copy from the device
    uploads: tuple[str, ...] = ()  # and those that copy to it


LEVEL1: Final = "level 1"
LEVEL1_EXAM: Final = "the exam of level 1"
LEVEL2: Final = "level 2"
LEVEL2_SCRIPTED: Final = "level 2 without kit choice"
LEVEL2_LEARNED: Final = "level 2 over a learned level 1"

HOST_PARTS: Final[dict[str, tuple[HostPart, ...]]] = {
    LEVEL2_SCRIPTED: (),
    LEVEL1: (),
    LEVEL1_EXAM: (),
    LEVEL2: (),
    LEVEL2_LEARNED: (
        HostPart(
            "the training step",
            uploads=("level2stage._one_batch",),
        ),
        HostPart(
            "a commander's orders: given, held and started",
            reads=(
                "level2env.Level2Env._name_goals",
                "level2env.Level2Env._start_due_orders",
                "level2env.Level2Env.standing_orders",
            ),
            uploads=(
                "level2env.Level2Env._start_due_orders",
                "level2memory.Level2Memory.give",
                "level2memory.Level2Memory.send",
                "level2orders.no_orders",
            ),
        ),
        HostPart(
            "what a commander reads: reports, statuses, enemies and sounds",
            reads=("level2env.Level2Env.observation",),
            uploads=(
                "level2env.Level2Env.observation",
                "level2memory.Level2Memory.delivered",
            ),
        ),
        HostPart(
            "the commander's network and what is kept of each decision",
            reads=("level2stage._play",),
            uploads=(
                "level2stage._Recorder.__call__",
                "level2stage.NetCommander.__call__",
            ),
        ),
        HostPart(
            "a bot's action: orders, routes, guns, lights and pickups",
            reads=(
                "jaxexplosives.JaxExplosives.throw_reach",
                "joined.host_table",
                "level1env.Level1Env._switch_lights",
                "level1env.Level1Env.gun_choices",
                "level1env.Level1Env.set_action",
            ),
            uploads=(
                "jaxexplosives.JaxExplosives.throw_reach",
                "level1env.Level1Env._feed_items",
                "level1env.Level1Env._hold_pickups",
                "level1env.Level1Env._write_pickups",
                "level1env.Level1Env.report_pickup_status",
                "simdevice.to_device",
            ),
        ),
        HostPart(
            "what a bot remembers: glances at enemies and its own level-0 state",
            uploads=(
                "level1env.Level1Env._own_level0",
                "level1env.Level1Env.end_step",
            ),
        ),
        HostPart(
            "the draws of a bot's errors and glances",
            uploads=(
                "level1device.tracker_draws",
                "level1draws.round_keys",
                "level1env._slow_errors",
                "level1memory.host_draws",
            ),
        ),
        HostPart(
            "the kills a step credits and who killed whom",
            reads=("level1env.Level1Env.step_record",),
            uploads=(
                "level1env.Level1Env._credit_counts",
                "level1env.Level1Env._credit_tick",
            ),
        ),
        HostPart(
            "what a bot makes out in smoke, dark and flash",
            reads=("weaponlights.own_fields",),
        ),
        HostPart(
            "the rest of what a bot reads",
            reads=(
                "jaxexplosives.JaxExplosives.reaches",
                "level1env.Level1Env._area_offset",
                "level1env.Level1Env._heads_reading",
                "level1env.Level1Env._own_guns",
                "level1env.Level1Env._reaches",
                "level1env.Level1Env._resolve_slots",
                "level1env.Level1Env.held_explosives",
                "level1env.Level1Env.knowledge",
                "level1env.Level1Env.magazine_capacity",
                "level1env.Level1Env.spare_loads",
                "level1env.Level1Env.start_step",
                "level1env.Level1Env.worn_armour",
                "level1env._peek_or",
                "level1guns.carried",
                "level1guns.gun_rows",
            ),
            uploads=(
                "level1env.Level1Env._area_rows",
                "level1env.Level1Env._body_reading",
                "level1env.Level1Env._cache_reading",
                "level1env.Level1Env._count_reading",
                "level1env.Level1Env._grenade_reading",
                "level1env.Level1Env._hear",
                "level1env.Level1Env._item_map",
                "level1env.Level1Env._item_reading",
                "level1env.Level1Env._notice",
                "level1env.Level1Env._recall_seats",
                "level1env.Level1Env._recall_tables",
                "level1env.Level1Env._remember",
                "level1env.Level1Env._remembered",
                "level1env.Level1Env._skill_reading",
                "level1env.Level1Env._throws_reach",
                "level1env.Level1Env._watchers",
                "level1env.Level1Env.knowledge",
                "level1env.Level1Env.spare_loads",
                "level1held.held_rows",
                "level1items.catalogue",
                "level1reports.reading",
                "level1reports.send",
            ),
        ),
        HostPart(
            "the loop: inputs of a call, its ticks, its end",
            reads=(
                "jaxbatch.JaxBatch._loop_key",
                "jaxbatch.JaxBatch.finished",
                "jaxbatch.JaxBatch.frames",
            ),
            uploads=(
                "jaxbatch._SharedStep.__call__",
                "jaxbatch.JaxBatch.frames",
            ),
        ),
    ),
}


def host_lines(play: str) -> list[str]:
    """What `play` still copies, for the start of a run."""
    parts = HOST_PARTS[play]
    if not parts:
        return [f"{play}: plays and trains on the device alone"]
    return [f"{play}: still copied between host and device in a play or a training step:"] + [
        f"  {part.what} ({len(part.reads)} functions read, {len(part.uploads)} upload)" for part in parts
    ]
