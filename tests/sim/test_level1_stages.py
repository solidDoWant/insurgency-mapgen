from __future__ import annotations

from dataclasses import replace

from mapgen.sim.climbs import ClimbFeatures
from mapgen.sim.curriculum import CURRICULUM, curriculum_json
from mapgen.sim.doors import DoorFeatures
from mapgen.sim.explosive_use import FIRE, INCENDIARY, ExplosiveFeatures
from mapgen.sim.features import Features

_BASE = Features(
    respawns=False,
    counterattacks=False,
    objectives="none",
    teammates=False,
    explosives=ExplosiveFeatures(frag=True, smoke=True, launcher=False, c4=True, fuse_timing=True),
    flash=True,
    loadout_variety=False,
    # The dead drop what they carry from the first stage on, so that no bot learns that every lying grenade is live.
    drops=True,
    doors=DoorFeatures(doors=True, glass_blocks=True),
    climbs=ClimbFeatures(ladders=True, surfaces=True),
    slide=True,
)


def _features(name: str) -> Features:
    return next(s.stage.features for s in CURRICULUM if s.name == name)


def test_one_v_one_stage_has_a_single_bot_per_team_and_no_waves_or_objectives() -> None:
    assert _features("level1-1-one-v-one") == _BASE


def test_many_v_many_stage_adds_only_teammates() -> None:
    assert _features("level1-2-many-v-many") == Features(**{**_BASE.__dict__, "teammates": True})


def test_respawn_stage_adds_respawns_and_class_mix_but_no_counterattacks() -> None:
    expected = Features(
        **{
            **_BASE.__dict__,
            "teammates": True,
            "respawns": True,
            "training_waves": True,
            "loadout_variety": True,
        }
    )
    assert _features("level1-3-many-v-many-respawns") == expected


def test_fire_stage_is_the_respawn_stage_with_fire_and_launchers_switched_on() -> None:
    expected = Features(
        **{
            **_BASE.__dict__,
            "teammates": True,
            "respawns": True,
            "training_waves": True,
            "loadout_variety": True,
            "explosives": ExplosiveFeatures(frag=True, smoke=True, launcher=True, fire=True, c4=True, fuse_timing=True),
        }
    )
    assert _features("level1-4-many-v-many-fire") == expected
    assert not _features("level1-3-many-v-many-respawns").explosives.fire


def test_the_cache_stage_is_the_fire_stage_with_a_cache() -> None:
    fire, cache = _features("level1-4-many-v-many-fire"), _features("level1-5-weapon-cache")
    assert cache.objectives == "cache"
    assert cache.explosives.launcher
    assert replace(cache, objectives="none") == fire


def test_curriculum_json_lists_level1_stages_after_level0() -> None:
    stages = curriculum_json()["stages"]
    assert isinstance(stages, list)
    level1 = [s for s in stages if s["level"] == 1]
    assert [s["name"] for s in level1] == [
        "level1-1-one-v-one",
        "level1-2-many-v-many",
        "level1-3-many-v-many-respawns",
        "level1-4-many-v-many-fire",
        "level1-5-weapon-cache",
        "level1-6-charges",
    ]
    assert stages[-6:] == level1
    assert level1[0]["starts_from"] == "level0-5-grenades"


def test_the_fire_stage_throws_fire_from_a_scripted_opponent() -> None:
    from mapgen.sim.curriculum import LEVEL1_FIRE  # noqa: PLC0415
    from mapgen.sim.level1env import Level1Config, Level1Env  # noqa: PLC0415
    from tests.sim.test_level1env import _region_map, _tables  # noqa: PLC0415

    config = Level1Config(stage=LEVEL1_FIRE.stage, learners=2, opponents_count=2, rounds=2, episode_seconds=30.0)
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables())
    held = env.held_explosives()
    assert held.shape[-1] == len(config.stage.features.explosives.kinds())
    assert (held[..., [FIRE, INCENDIARY]] == 1).all(), "the kit has a molotov and an incendiary"
    hook = env._explosives
    assert hook is not None
    own = env.batch.hook_state[env.batch.hooks.index(hook)]
    thrown = [(int(k), int(a)) for k, a in zip(own["command_kind"][0], own["command_agent"][0], strict=True)][:2]
    assert thrown == [(FIRE, 2), (INCENDIARY, 2)], "the first opponent throws a molotov and then an incendiary"
    assert config.scripted_fire
