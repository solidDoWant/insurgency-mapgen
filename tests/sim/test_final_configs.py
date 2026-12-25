"""A small run of each configuration for levels 1 and 2 in `trainer/` trains with all of its switches on. What stays off
is listed in `test_off_switches.py`."""

from __future__ import annotations

import ast
import dataclasses
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, level1run
from mapgen.sim.curriculum import LEVEL1, LEVEL1_CACHE, LEVEL1_CHARGES
from mapgen.sim.curriculum_run import environments
from mapgen.sim.level1env import Level1Config
from mapgen.sim.level1run import settings_of, stage_mappings
from mapgen.sim.level1trainer import Level1TrainConfig, train
from mapgen.sim.level2pin import Level2PinError
from mapgen.sim.level2stage import LEVEL2, Level2Environment
from mapgen.sim.trainer import TrainConfig, read_config
from tests.conftest import release_compiled_loops
from tests.sim.support import load_world

pytestmark = pytest.mark.xdist_group("final_configs")

TRAINER = Path(__file__).parents[2] / "trainer"
BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
MESH = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))


class _MapsAskedFor(Exception):
    """The start got as far as it can without maps."""


@pytest.mark.parametrize("name", sorted(p.name for p in TRAINER.glob("*.yaml") if p.name != "sweep_space.yaml"))
def test_a_shipped_configuration_starts(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every check that a run makes before it reads its maps lets the file through."""
    config = read_config(TRAINER / name)
    if config.curriculum != "level1":
        maps = {"level2_train_maps": ("a.bsp",), "level2_holdout_maps": ("b.bsp",)}
        assert environments(config.model_copy(update=maps if config.curriculum == "level2" else {}), tmp_path)
        return

    def no_maps(*_: object) -> None:
        raise _MapsAskedFor

    monkeypatch.setattr(level1run, "training_sources", no_maps)
    with pytest.raises(_MapsAskedFor):
        level1run.train_level1(tmp_path / "run", config=TRAINER / name)
    for stage in stage_mappings(config.level1):
        _, trainer = settings_of(stage)
        assert trainer.critic_warmup_iterations < trainer.iterations


def test_the_level1_run_goes_through_the_curriculum_and_fills_every_player_row() -> None:
    level1 = read_config(TRAINER / "level1.yaml").level1
    configs = [settings_of(m)[0] for m in stage_mappings(level1)]
    # `read_config` has checked that each stage can take over the network of the one before it.
    # The stage that is all about a weapon cache is no part of the chain: its end is not the policy that level 2 leads.
    assert [c.stage for c in configs] == [d.stage for d in LEVEL1 if d not in (LEVEL1_CACHE, LEVEL1_CHARGES)]
    team, enemies = configs[-1].team_sizes()
    assert team - 1 >= configs[-1].player_slots > 0
    assert enemies >= configs[-1].player_slots


def test_the_level1_run_trains_with_every_switch_on() -> None:
    """One PPO step of the last stage, over the scripted level 0."""
    level1, _ = settings_of(stage_mappings(read_config(TRAINER / "level1.yaml").level1)[-1])
    noise = level1.position_noise
    assert noise is not None
    assert None not in (noise.concealment, level1.low_light, noise.glare, level1.health_noise)
    small = dataclasses.replace(level1, learners=2, opponents_count=2, rounds=1, episode_seconds=1.0)
    sim = load_world(BSP)
    tables = explosives.build_tables(sim, MESH)
    config = Level1TrainConfig(iterations=1, episodes_per_iteration=2, ppo_epochs=1)
    result = train([sim], small, config, tables_for=lambda _: tables)
    update = [m for m in result.metrics if m["phase"] == "ppo"][-1]
    assert update["examples"] > 0
    assert all(np.isfinite(v) for v in update.values() if isinstance(v, float))


def test_the_level2_run_trains_its_last_stage(tmp_path: Path) -> None:
    """One PPO step of two episodes: the policy leads the attackers in one and the defenders in the other."""
    release_compiled_loops()  # what the level-1 runs above compiled is not needed, and this needs the room
    hold = tmp_path / "holdout_copy" / "holdout_copy.bsp"
    hold.parent.mkdir()
    for suffix in (".bsp", ".nav", ".txt"):
        shutil.copy(BSP.with_suffix(suffix), hold.with_suffix(suffix))
    small = {
        **{"level2_train_maps": (str(BSP),), "level2_holdout_maps": (str(hold),)},
        **{"level2_attackers": 2, "level2_exam_defenders": (2,), "level2_rounds": 1, "level2_seconds": 4.0},
        **{"rollout_episodes": 2, "ppo_epochs": 1, "hidden": 16},
        "level2_group_size": 2,  # a place for each episode: the 8 of the file would hold 6 idle copies of a round
    }
    stage = Level2Environment(read_config(TRAINER / "level2.yaml").model_copy(update=small), tmp_path, len(LEVEL2) - 1)
    state = stage.step(stage.start(None), 0)
    assert state.step == 1
    line = json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8"))
    assert line["epochs"] == 1
    assert line["defend_share"] == 0.5
    assert all(np.isfinite(v) for v in line.values() if isinstance(v, float))


@pytest.mark.parametrize("index", range(len(LEVEL2)))
def test_the_switches_of_a_level2_run_reach_every_stage(index: int, tmp_path: Path) -> None:
    config = read_config(TRAINER / "level2.yaml").model_copy(
        update={"level2_train_maps": ("a.bsp",), "level2_holdout_maps": ("b.bsp",)}
    )
    env = Level2Environment(config, tmp_path, index).env
    assert (env.kit_stats, env.drawn_kits) == (True, True)
    plain = Level2Environment(config.model_copy(update={"level2": {}}), tmp_path, index).env
    assert (plain.kit_stats, plain.drawn_kits) == (False, True)
    fixed = config.model_copy(update={"level2": {"drawn_kits": False, "armour_classes": True}})
    old = Level2Environment(fixed, tmp_path, index).env
    assert (old.armour_classes, old.drawn_kits) == (True, False)


def test_the_bots_of_every_level1_and_level2_stage_raise_their_sights(tmp_path: Path) -> None:
    level1 = [settings_of(m)[0] for m in stage_mappings(read_config(TRAINER / "level1.yaml").level1)]
    maps = {"level2_train_maps": ("a.bsp",), "level2_holdout_maps": ("b.bsp",)}
    config = read_config(TRAINER / "level2.yaml").model_copy(update=maps)
    level2 = [Level2Environment(config, tmp_path, index).env for index in range(len(LEVEL2))]
    assert len(level1) == sum(d not in (LEVEL1_CACHE, LEVEL1_CHARGES) for d in LEVEL1)
    assert [c.sights for c in (*level1, *level2)] == [True] * (len(level1) + len(LEVEL2))


def test_the_bots_of_every_level1_stage_can_order_their_lights() -> None:
    # The two orders for the flashlight or laser and for the night vision goggles come with `contract`, open for each
    # bot that carries the item (`level1heads.head_masks`). An exam plays the configuration of its stage.
    stages = [settings_of(m)[0] for m in stage_mappings(read_config(TRAINER / "level1.yaml").level1)]
    assert [(c.contract, c.combat) for c in stages] == [(True, True)] * len(stages)


def test_no_exam_closes_the_orders_for_lights() -> None:
    # An exam builds its environments from the configuration that it is given (a stage's, or the defaults) with
    # `replace`. The orders for lights stay open as long as no exam names one of the two switches that hold them.
    assert (Level1Config().contract, Level1Config().combat) == (True, True)
    exams = sorted(Path(level1run.__file__).parent.glob("*exam*.py"))
    named = {
        (path.name, keyword.arg)
        for path in exams
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg in ("contract", "combat")
    }
    assert {"level1exam.py", "level1cacheexam.py", "level2exam.py"} <= {p.name for p in exams}
    assert named == set()


@pytest.mark.parametrize("level2", [{"kit_stats": "yes"}, {"kit_stats": 1}, {"kit_stat": True}])
def test_a_wrong_level2_switch_is_refused(level2: dict[str, Any]) -> None:
    with pytest.raises(Level2PinError, match="kit_stat"):
        TrainConfig(curriculum="level2", level2=level2)
