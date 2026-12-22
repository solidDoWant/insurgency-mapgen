"""Every setting that is off in the final stage of a level needs a reason here, so no built rule stays off unseen.

A rule counts only when a bot plays it. When this test names a setting: turn it on in `trainer/config.yaml`,
`trainer/level1.yaml` or `trainer/level2.yaml`, or add it below with the reason. When it names an entry that is not off
any more, delete the entry.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import pytest

from mapgen.sim.curriculum_run import environments
from mapgen.sim.explosive_use import ExplosiveFeatures
from mapgen.sim.features import ClimbFeatures, CurriculumStage, DoorFeatures, Features
from mapgen.sim.level1run import settings_of, stage_mappings
from mapgen.sim.level2stage import LEVEL2, Level2Environment
from mapgen.sim.settings import Concealment, Darkness, Glare, PositionNoise
from mapgen.sim.trainer import read_config

TRAINER: Final = Path(__file__).parents[2] / "trainer"
NESTED: Final = (
    *(CurriculumStage, Features, DoorFeatures, ClimbFeatures, ExplosiveFeatures),
    *(PositionNoise, Concealment, Darkness, Glare),
)

# By configuration: a reason, and the settings that are off for it. An "open" reason is work, not a decision.
OFF: Final[dict[str, dict[str, tuple[str, ...]]]] = {
    "level0 run": {
        "a training aid, a run option or a path, no rule of the game": (
            *("rays", "ray_crouch", "layer_norm", "ppo_chunk_episodes", "critic_context", "entropy_coef", "value_clip"),
            *("aim_lr_decay_iterations", "shoot_lr_decay_iterations", "positional_lr_decay_iterations"),
            *("grenade_lr_decay_iterations", "min_log_std", "min_log_std_view", "exam_rewards", "episode_seconds"),
            *("fixed_weapon", "adapt_draw_shares", "urgency", "low_cover", "start_rounds", "memory_every"),
            *("free_exam_programs", "corpus", "region_files", "extra_region_files", "extra_region_maps"),
            *("community_region_files", "region_cache", "region_maps", "continue_after_cap", "advance_on_fail"),
            *("rehearsal_own_lengths", "force_pass", "run_to_cap", "stop_on_collapse"),
        ),
        "each stage sets its own gun": ("guns",),
        "open: the bot's own armour and weight as inputs, which a run with orders refuses (`ORDER_REFUSED_SWITCHES`)": (
            "own_armour",
            "own_weight",
        ),
        "one launcher for a whole run, which excludes the mix": ("launcher",),
        "open: rockets and grenade launchers": ("launcher_mix", "launcher_share"),
        "the positional stage turns it on for itself": ("target_fires",),
        "open: the lean": ("lean",),
        "the settings of another level": (
            *("level2_train_maps", "level2_holdout_maps", "level2_routeless_stages", "level1", "level2"),
        ),
    },
    "level0 stages": {
        "level 0 plays one bot and one target and does not read the feature": (
            *("stage.features.respawns", "stage.features.training_waves", "stage.features.counterattacks"),
            *("stage.features.objectives", "stage.features.stages", "stage.features.teammates"),
            *("stage.features.explosives.frag", "stage.features.explosives.smoke", "stage.features.explosives.flash"),
            *("stage.features.explosives.launcher", "stage.features.explosives.fire", "stage.features.flash"),
            *("stage.features.explosives.player_burn", "stage.features.explosives.fuse_timing"),
            "stage.features.explosives.c4",
            *("stage.features.loadout_variety", "stage.features.drops"),
            *("stage.features.armour", "stage.features.aimed_zoom", "stage.features.doors.doors"),
            *("stage.features.doors.glass_blocks", "stage.features.climbs.ladders", "stage.features.climbs.surfaces"),
        ),
        "a choice of maps, episodes or exams, no rule of the game": (
            *("holdout", "split_region_maps", "region_sources", "held_out", "min_height_span", "vertical_targets"),
            *("require_ranges", "fixed_maps", "min_route_points", "min_areas", "min_degree", "min_hull_cells"),
            *("low_cover", "exam_weapon", "exam_class", "_regions"),
        ),
        "a training aid or an input, no rule of the game": ("rays", "ray_crouch", "urgency", "urgency_value"),
        "one fixed gun or armour for tests; each episode draws its own": ("gun", "target_armour"),
        "the gait and stance come from the order": ("crouch",),
        "stock guns have no barrel length in the theater": ("weapon_reach",),
        "open: the bot's own armour and weight as inputs, which a run with orders refuses (`ORDER_REFUSED_SWITCHES`)": (
            "own_armour",
            "own_weight",
        ),
        "one launcher for a whole run, which excludes the mix": ("launcher",),
        "open: rockets and grenade launchers": ("launcher_mix", "launcher_share"),
        "open: the lean and the slide": ("lean", "stage.features.slide"),
        "open: TUG allows a reload in a sprint": ("allow_reload_sprint",),
    },
    "level1": {
        "level 2 teaches objectives and counterattacks": (
            *("stage.features.counterattacks", "stage.features.objectives", "stage.features.stages"),
        ),
        "open: level 0 does not carry out the order of a launcher shot yet": ("launcher_orders",),
        "a rule of a server plugin, not of the game": ("stage.features.explosives.player_burn",),
        "`Features.flash` turns the flash on": ("stage.features.explosives.flash",),
        "the old kill-rate path, which only the calibration plays": ("stage.features.armour",),
        "it zooms with every sight, and only magnified optics zoom, by an owner decision": (
            "stage.features.aimed_zoom",
        ),
        "the respawns are a rule of a server plugin, and plugins come later, by an owner decision": ("respawn_lives",),
        "the maps give no foliage": ("position_noise.concealment.foliage",),
        "a training aid, no rule of the game": ("team_critic",),
        "the order gives the urgency, drawn for each task": ("urgency", "task_urgency"),
        "level 2 draws the chance of a lost report": ("report_drop",),
        "open: the slide": ("stage.features.slide",),
        "a drawn kit brings its own second gun": ("secondary_gun",),
        "off means that each round draws its supply points from the range": ("kit_budget",),
        "the exam sets it for its games against the server's own bots": ("stock_team",),
        "players whose flashlight is always on; a bot switches its own on by order": ("position_noise.glare.lit",),
        "open: the C4 and the IED": ("stage.features.explosives.c4",),
        "open: the state of the bot's level 0, once the bots in the second seat of a league game have it": (
            "level0_state",
        ),
    },
    "level2": {
        "a drawn kit brings its own armour": ("armour_classes",),
        "off means that each round draws its supply points from the range": ("kit_budget",),
        "level 1 trains with it": ("stage.features.training_waves",),
        "every checkpoint of the map is played": ("stage.features.stages",),
        "a rule of a server plugin, not of the game": ("stage.features.explosives.player_burn",),
        "the old kill-rate path, which only the calibration plays": (
            *("stage.features.loadout_variety",),
            "stage.features.armour",
        ),
        "it zooms with every sight, and only magnified optics zoom, by an owner decision": (
            "stage.features.aimed_zoom",
        ),
        "the trainer and the exam set it for each game": ("opponent_commanded", "stock_defenders"),
        "open: no input of the network reads it": ("recent_fire",),
        "open: the flash and the time of the fuse": (
            *("stage.features.explosives.flash", "stage.features.explosives.fuse_timing", "stage.features.flash"),
        ),
        "open: the C4 and the IED": ("stage.features.explosives.c4",),
        "open: the slide": ("stage.features.slide",),
        "open: the level-2 maps are loaded without their ladders and low surfaces": (
            *("stage.features.climbs.ladders", "stage.features.climbs.surfaces"),
        ),
    },
}


def _is_off(value: Any) -> bool:
    if isinstance(value, bool | int | float):
        return not value
    return value is None or value in ("off", "none") or (isinstance(value, tuple | Mapping) and not value)


def _settings(value: Any, prefix: str = "") -> dict[str, bool]:
    """The settings of `value` and of the settings classes inside it, by dotted name, and whether each is off."""
    names = type(value).model_fields if hasattr(type(value), "model_fields") else dataclasses.fields(value)
    out: dict[str, bool] = {}
    for name in (n if isinstance(n, str) else n.name for n in names):
        inner = getattr(value, name)
        if isinstance(inner, NESTED):
            out |= _settings(inner, f"{prefix}{name}.")
        else:
            out[prefix + name] = _is_off(inner)
    return out


def _final(level: str, folder: Path) -> dict[str, bool]:
    if level == "level0 run":
        return _settings(read_config(TRAINER / "config.yaml"))
    if level == "level0 stages":
        # Each level-0 stage trains one skill, so a setting counts as off when no stage has it on.
        stages = [
            _settings(getattr(e, "train_config", None) or vars(e)["trainer"].env)
            for e in environments(read_config(TRAINER / "config.yaml"), folder).values()
        ]
        return {name: all(s[name] for s in stages) for name in stages[0]}
    if level == "level1":
        return _settings(settings_of(stage_mappings(read_config(TRAINER / "level1.yaml").level1)[-1])[0])
    maps = {"level2_train_maps": ("a.bsp",), "level2_holdout_maps": ("b.bsp",)}
    config = read_config(TRAINER / "level2.yaml").model_copy(update=maps)
    return _settings(Level2Environment(config, folder, len(LEVEL2) - 1).env)


@pytest.mark.parametrize("level", OFF)
def test_a_setting_that_is_off_in_the_final_stage_has_a_reason(level: str, tmp_path: Path) -> None:
    off = {name for name, is_off in _final(level, tmp_path).items() if is_off}
    named = [name for names in OFF[level].values() for name in names]
    assert len(named) == len(set(named))
    assert {"off without a reason": sorted(off - set(named)), "not off any more": sorted(set(named) - off)} == {
        "off without a reason": [],
        "not off any more": [],
    }
