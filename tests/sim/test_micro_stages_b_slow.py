"""Consolidated micro-tests: stages b slow."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import pytest

from mapgen.sim import level2exam, level2stage, trainer, weapon_stats
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.curriculum import LEVEL0_AIM, LEVEL1, StageDeclaration
from mapgen.sim.curriculum_trainer import CurriculumTrainer
from mapgen.sim.level2env import Level2Config
from mapgen.sim.map import SimMap
from mapgen.sim.trainer import TrainConfig
from tests.sim.stage_bars_level1 import check_bar
from tests.sim.test_stage_bars_level2 import OBJECTIVE_STAGES, _idle, _sim

# --- test_ordered_aim_stage ---

HELD_OUT = ("weapon_l85a2", "weapon_sr25", "weapon_mk46", "weapon_p90", "weapon_kar98", "weapon_m590")


@pytest.mark.xdist_group("curriculum_run")
def test_the_ordered_aim_stage_reads_its_own_weapon_and_sits_the_exam_on_every_held_out_weapon(tmp_path: Path) -> None:
    config = TrainConfig(
        curriculum="level0",
        hidden=8,
        aim_iterations=1,
        rollout_episodes=2,
        exam_episodes=1,
        episode_seconds=1.0,
        checkpoint_every=1,
        orders=True,
        episode_loadout=True,
        weapon_draw=True,
    )
    CurriculumTrainer(
        tmp_path,
        {LEVEL0_AIM.name: AimEnvironment(config)},
        stages=(replace(LEVEL0_AIM, step_cap=1),),
        checkpoint_every=1,
    ).run()
    sidecars = sorted((tmp_path / "checkpoints").glob("*.fingerprint.json"))
    assert sidecars
    layout = json.loads(sidecars[-1].read_text())["layout"]
    observation = layout["observation"]
    assert observation["orders"] is True
    assert observation["weapon_draw"] == "drawn_gun_racked"
    assert "armour_seen" not in observation
    without_loadout = trainer.feature_count(orders=True)
    assert layout["input_width"] == without_loadout + len(weapon_stats.LAYOUT)
    exams = json.loads((tmp_path / "exams.json").read_text())["exams"]
    on_weapons = [sorted(e["weapons"]) for e in exams if e["stage"] == LEVEL0_AIM.name]
    assert on_weapons
    assert all(w == sorted(HELD_OUT) for w in on_weapons)


# --- test_stage_bars_level1_fire ---


@pytest.mark.parametrize("stage", LEVEL1[3:4], ids=lambda s: s.name)
def test_a_good_scripted_bot_reaches_the_bar_and_a_bot_that_does_nothing_does_not_stage_bars_level1_fire(
    stage: StageDeclaration,
) -> None:
    check_bar(stage)


# --- test_stage_bars_level1_respawns ---


@pytest.mark.parametrize("stage", LEVEL1[2:3], ids=lambda s: s.name)
def test_a_good_scripted_bot_reaches_the_bar_and_a_bot_that_does_nothing_does_not_stage_bars_level1_respawns(
    stage: StageDeclaration,
) -> None:
    check_bar(stage)


# --- test_stage_bars_level2_defend ---


def _idle_defenders(_sim: SimMap) -> Any:
    return jax.jit(_idle)


@pytest.mark.parametrize("stage", OBJECTIVE_STAGES, ids=lambda s: s.name)
def test_defenders_without_orders_fail_the_defend_exam(stage: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    config = Level2Config(stage=stage.stage, attackers=4, defenders=6, drawn_kits=True)
    rule = {level2exam.MID_CELL: level2exam.cells(config)[level2exam.MID_CELL]}
    monkeypatch.setattr(level2exam, "cells", lambda _config: rule)
    report = level2exam.run_defend(
        _idle_defenders,
        level2stage._ExamCommanders("scripted_defend", config),
        level2stage._ExamCommanders("scripted_attack", config),
        maps={"map": _sim(stage.stage.features.objectives)},
        rounds=8,
        seconds=90.0,
        config=config,
    )
    print(stage.name, report["mean"], report["gain"])
    assert not report["passed"], report["results"]
