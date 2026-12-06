from __future__ import annotations

from mapgen.sim.climbs import ClimbFeatures
from mapgen.sim.curriculum import CURRICULUM, curriculum_json
from mapgen.sim.doors import DoorFeatures
from mapgen.sim.explosive_use import ExplosiveFeatures
from mapgen.sim.features import Features

_BASE = Features(
    respawns=False,
    counterattacks=False,
    objectives="none",
    teammates=False,
    explosives=ExplosiveFeatures(frag=True, smoke=True, launcher=False),
    flash=True,
    loadout_variety=False,
    doors=DoorFeatures(doors=True, glass_blocks=True),
    climbs=ClimbFeatures(ladders=True, surfaces=True),
)


def _features(name: str) -> Features:
    return next(s.stage.features for s in CURRICULUM if s.name == name)


def test_one_v_one_stage_has_a_single_bot_per_team_and_no_waves_or_objectives() -> None:
    assert _features("level1-1-one-v-one") == _BASE


def test_many_v_many_stage_adds_only_teammates() -> None:
    assert _features("level1-2-many-v-many") == Features(**{**_BASE.__dict__, "teammates": True})


def test_respawn_stage_adds_respawns_and_class_mix_but_no_counterattacks() -> None:
    expected = Features(**{**_BASE.__dict__, "teammates": True, "respawns": True, "loadout_variety": True})
    assert _features("level1-3-many-v-many-respawns") == expected


def test_curriculum_json_lists_level1_stages_after_level0() -> None:
    stages = curriculum_json()["stages"]
    assert isinstance(stages, list)
    level1 = [s for s in stages if s["level"] == 1]
    assert [s["name"] for s in level1] == [
        "level1-1-one-v-one",
        "level1-2-many-v-many",
        "level1-3-many-v-many-respawns",
    ]
    assert stages[-3:] == level1
    assert level1[0]["starts_from"] == "level0-5-grenades"
