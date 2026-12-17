"""The aim stage of a level-0 run with orders, the episode loadout and the weapon draw: a small curriculum run of that
one stage plays the drawn gun, reads its own weapon's stat vector and no armour, and sits its exam on every held-out
weapon."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from mapgen.sim import trainer, weapon_stats
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.curriculum import LEVEL0_AIM
from mapgen.sim.curriculum_trainer import CurriculumTrainer
from mapgen.sim.trainer import TrainConfig

HELD_OUT = ("weapon_l85a2", "weapon_sr25", "weapon_mk46", "weapon_p90", "weapon_kar98", "weapon_m590")


@pytest.mark.xdist_group("curriculum_run")
def test_the_ordered_aim_stage_reads_its_own_weapon_and_sits_the_exam_on_every_held_out_weapon(
    tmp_path: Path,
) -> None:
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
    # The saved network reads the order input plus the own weapon's stat vector, and nothing for the armour.
    without_loadout = trainer.feature_count(orders=True)
    assert layout["input_width"] == without_loadout + len(weapon_stats.LAYOUT)

    exams = json.loads((tmp_path / "exams.json").read_text())["exams"]
    on_weapons = [sorted(e["weapons"]) for e in exams if e["stage"] == LEVEL0_AIM.name]
    assert on_weapons
    assert all(w == sorted(HELD_OUT) for w in on_weapons)
