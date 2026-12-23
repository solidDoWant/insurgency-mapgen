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
LEVEL2: Final = "level 2"
LEVEL2_LEARNED: Final = "level 2 over a learned level 1"

HOST_PARTS: Final[dict[str, tuple[HostPart, ...]]] = {
    LEVEL1: (
        HostPart(
            "the training step",
            reads=("level1trainer._Trainer.update",),
            uploads=("level1trainer._Trainer.update",),
        ),
        HostPart(
            "a bot's network, its masks and its choice",
            reads=(
                "level1trainer.Sampler.__call__",
                "level1trainer._Recorder._first",
                "level1trainer._Recorder._no_heads",
                "level1trainer._critic",
            ),
            uploads=(
                "level1heads._charge_mask",
                "level1heads._fire_lasting",
                "level1heads._gun_masks",
                "level1heads._has_mask",
                "level1heads._kind_reached",
                "level1heads._pickup_head_mask",
                "level1heads._slots",
                "level1heads._speed_mask",
                "level1heads._target_exists",
                "level1heads._target_reached",
                "level1heads._target_rows",
                "level1heads.choose",
                "level1heads.fire_mask",
                "level1heads.head_masks",
                "level1heads.heads_terms",
                "level1heads.hold_mask",
                "level1heads.masked",
                "level1heads.pack_masks",
                "level1heads.primitive_mask",
                "level1heads.row_points",
                "level1heads.slot_points",
                "level1heads.slot_rows",
                "level1heads.stance_mask",
                "level1heads.switch_mask",
                "level1learned.action_for_rows",
                "level1trainer.Sampler.__call__",
            ),
        ),
        HostPart(
            "the scripted policy of level 1",
            reads=(
                "level1policy.ScriptedLevel1Policy.__call__",
                "level1policy.ScriptedLevel1Policy._play_orders",
                "level1policy.ScriptedLevel1Policy._throw_ordered",
            ),
            uploads=(
                "level1policy.ScriptedLevel1Policy.__call__",
                "level1policy.ScriptedLevel1Policy._throw_ordered",
            ),
        ),
        HostPart(
            "a bot's action: orders, routes, guns, lights and pickups",
            reads=(
                "jaxexplosives.JaxExplosives.throw_reach",
                "level1env.Level1Env._hold_pickups",
                "level1env.Level1Env._switch_lights",
                "level1env.Level1Env.set_action",
            ),
            uploads=(
                "jaxexplosives.JaxExplosives.throw_reach",
                "jaxmotor.idle_intents",
            ),
        ),
        HostPart(
            "what a bot remembers: glances at enemies and its own level-0 state",
            reads=(
                "level1env.Level1Env._own_level0",
                "level1own.OwnTrack.advance",
            ),
            uploads=(
                "level1own.OwnTrack._conflict",
                "level1own.OwnTrack.read",
            ),
        ),
        HostPart(
            "what a bot makes out in smoke, dark and flash",
            reads=(
                "level1env.Level1Env._clear_of_smoke_and_flash",
                "level1env.Level1Env._sees_fires",
                "weaponlights.own_fields",
            ),
            uploads=(
                "fireperception.hearing_range",
                "level1env.Level1Env._clear_of_smoke_and_flash",
            ),
        ),
        HostPart(
            "the rest of what a bot reads",
            reads=(
                "grenadeperception._reach",
                "jaxexplosives.JaxExplosives.reaches",
                "level1env.Level1Env._area_offset",
                "level1env.Level1Env._fire_reading",
                "level1env.Level1Env._heads_reading",
                "level1env.Level1Env._health_reading",
                "level1env.Level1Env._item_catalogue",
                "level1env.Level1Env._reaches",
                "level1env.Level1Env._resolve_slots",
                "level1env.Level1Env._round_world",
                "level1env.Level1Env.knowledge",
                "level1env.Level1Env.magazine_capacity",
                "level1env.Level1Env.spare_loads",
                "level1env.observe",
                "level1guns.carried",
                "level1guns.gun_rows",
            ),
            uploads=(
                "level1env.Level1Env._ally_goals",
                "level1env.Level1Env._ally_plan_reading",
                "level1env.Level1Env._area_rows",
                "level1env.Level1Env._cache_reading",
                "level1env.Level1Env._count_reading",
                "level1env.Level1Env._notice",
                "level1env.Level1Env._own_deaf",
                "level1env.Level1Env._recall_seats",
                "level1env.Level1Env._recall_tables",
                "level1env.Level1Env._remember",
                "level1env.Level1Env._remembered",
                "level1env.Level1Env._skill_reading",
                "level1env.Level1Env._throws_reach",
                "level1env.Level1Env._watchers",
                "level1env.Level1Env.knowledge",
                "level1env.Level1Env.observation",
                "level1env.Level1Env.spare_loads",
                "level1env.observe",
                "level1learned.critic_input",
                "level1learned.flat_input",
                "level1learned.order_input",
                "level1learned.with_player_slots",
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
                "jaxbatch.JaxBatch._kept_fn",
                "jaxbatch.JaxBatch.frames",
            ),
        ),
    ),
    LEVEL2: (
        HostPart(
            "the training step",
            reads=(
                "level2policy.head_shares",
                "level2stage.Level2Environment.step",
            ),
            uploads=(
                "level2kits.training_batch",
                "level2stage.Level2Environment.step",
            ),
        ),
        HostPart(
            "a commander's kits: choice, stats and tables",
            reads=(
                "jaxbullets.BulletHits.put_rows",
                "jaxguns.put_guns",
                "level2env.Level2Env._choose_kits",
                "level2env.Level2Env._wear_first_kits",
                "level2kits.policy_of",
            ),
            uploads=(
                "jaxbatch.JaxEngagement._sights_table",
                "jaxbatch.JaxEngagement.refill",
                "jaxbullets.BulletHits.put_rows",
                "jaxguns.gun_tables",
                "jaxguns.put_guns",
                "jaxkits.JaxKits._load",
                "jaxkits.JaxKits.worn",
                "level2env.Level2Env._wear_first_kits",
                "level2kits.policy_of",
                "level2kits.seen",
            ),
        ),
        HostPart(
            "a commander's orders: given, held and started",
            reads=(
                "level2env.Level2Env._walks_there",
                "level2env.Level2Env.set_orders",
                "level2env.Level2Env.standing_orders",
            ),
            uploads=(
                "level2env.Level2Env._walks_there",
                "level2env._center",
                "level2env._outside",
                "level2env.area_centers",
                "level2env.no_orders",
            ),
        ),
        HostPart(
            "what a commander reads: reports, statuses, enemies and sounds",
            reads=(
                "level2env.Level2Env._thrown",
                "level2env.Level2Env.observation",
            ),
            uploads=(
                "level2env.Level2Env.observation",
                "level2env._token_fields",
                "soundreport.AllAreas.loudest",
                "soundreport.SoundReports.delivered",
            ),
        ),
        HostPart(
            "the commander's network and what is kept of each decision",
            reads=("level2stage._play",),
            uploads=(
                "level2policy._enemy_tokens",
                "level2policy._sound_tokens",
                "level2policy.features",
                "level2stage._Recorder.__call__",
                "level2stage.commander_of",
            ),
        ),
        HostPart(
            "outcomes and rewards of level 2",
            reads=("level2env.Level2Env._scored",),
        ),
        HostPart(
            "the loop: inputs of a call, its ticks, its end",
            reads=(
                "jaxbatch.JaxBatch._loop_key",
                "jaxbatch.JaxBatch.finished",
                "jaxbatch.FramesTogether.frames",
            ),
            uploads=(
                "jaxbatch.JaxBatch._kept_fn",
                "jaxbatch.FramesTogether.frames",
                "jaxbatch._patched_tree",
            ),
        ),
    ),
    LEVEL2_LEARNED: (
        HostPart(
            "the training step",
            reads=(
                "level2policy.head_shares",
                "level2stage.Level2Environment.step",
            ),
            uploads=("level2stage.Level2Environment.step",),
        ),
        HostPart(
            "a commander's orders: given, held and started",
            reads=(
                "level2env.Level2Env._start_due_orders",
                "level2env.Level2Env.set_orders",
            ),
            uploads=(
                "level2env.Level2Env._start_due_orders",
                "level2env.no_orders",
            ),
        ),
        HostPart(
            "what a commander reads: reports, statuses, enemies and sounds",
            reads=("level2env.Level2Env.observation",),
            uploads=(
                "level2env.Level2Env.observation",
                "level2env._token_fields",
                "soundreport.AllAreas.loudest",
                "soundreport.SoundReports.delivered",
            ),
        ),
        HostPart(
            "the commander's network and what is kept of each decision",
            reads=("level2stage._play",),
            uploads=(
                "level2stage._Recorder.__call__",
                "level2stage.commander_of",
            ),
        ),
        HostPart(
            "outcomes and rewards of level 2",
            reads=("level2env.Level2Env._scored",),
        ),
        HostPart(
            "a bot's action: orders, routes, guns, lights and pickups",
            reads=(
                "jaxexplosives.JaxExplosives.throw_reach",
                "level1env.Level1Env._hold_pickups",
                "level1env.Level1Env._switch_lights",
                "level1env.Level1Env._write_pickups",
                "level1env.Level1Env.gun_choices",
                "level1env.Level1Env.set_action",
            ),
            uploads=(
                "jaxexplosives.JaxExplosives.throw_reach",
                "jaxmotor.primitive_seconds",
                "level0order.ordered_speed",
                "simdevice.to_device",
            ),
        ),
        HostPart(
            "what a bot remembers: glances at enemies and its own level-0 state",
            reads=(
                "level1env.Level1Env._own_level0",
                "level1own.OwnTrack.advance",
                "level1own.read_level0",
            ),
            uploads=("level1own.read_level0",),
        ),
        HostPart(
            "what a bot makes out in smoke, dark and flash",
            reads=(
                "level1env.Level1Env._clear_of_smoke_and_flash",
                "weaponlights.own_fields",
            ),
            uploads=(
                "fireperception.hearing_range",
                "level1env.Level1Env._clear_of_smoke_and_flash",
            ),
        ),
        HostPart(
            "the rest of what a bot reads",
            reads=(
                "grenadeperception._reach",
                "jaxexplosives.JaxExplosives.reaches",
                "level1env.Level1Env._area_offset",
                "level1env.Level1Env._heads_reading",
                "level1env.Level1Env._health_reading",
                "level1env.Level1Env._item_catalogue",
                "level1env.Level1Env._reaches",
                "level1env.Level1Env._resolve_slots",
                "level1env.Level1Env._round_world",
                "level1env.Level1Env.knowledge",
                "level1env.Level1Env.magazine_capacity",
                "level1env.Level1Env.spare_loads",
                "level1env._peek_or",
                "level1env.observe",
                "level1guns.carried",
                "level1guns.gun_rows",
            ),
            uploads=(
                "level1env.Level1Env._area_rows",
                "level1env.Level1Env._cache_reading",
                "level1env.Level1Env._count_reading",
                "level1env.Level1Env._notice",
                "level1env.Level1Env._own_deaf",
                "level1env.Level1Env._recall_seats",
                "level1env.Level1Env._recall_tables",
                "level1env.Level1Env._remember",
                "level1env.Level1Env._remembered",
                "level1env.Level1Env._skill_reading",
                "level1env.Level1Env._throws_reach",
                "level1env.Level1Env._watchers",
                "level1env.Level1Env.knowledge",
                "level1env.Level1Env.spare_loads",
                "level1env.observe",
                "level1held.held_rows",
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
                "jaxbatch.JaxBatch._kept_fn",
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
