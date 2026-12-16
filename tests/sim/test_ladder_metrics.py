from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from mapgen.sim.trainer import METRICS_NAME, TrainConfig, Trainer, write_log_line
from tests.sim.test_regions import _ladder_sources


def test_the_metrics_lines_carry_the_ladders_the_training_regions_hold_and_the_ladders_there_are(
    tmp_path: Path,
) -> None:
    config = TrainConfig(hidden=8, rollout_episodes=4, bc_steps=1, stage="movement", ladder_training=True)
    trainer = Trainer(tmp_path, config)
    trainer.sources = _ladder_sources()
    trainer.env = dataclasses.replace(
        trainer._env(4),
        region_sources=trainer.sources,
        held_out=("b_coop",),
        region_radius=300.0,
        region_max_areas=8,
        region_count=3,
    )
    assert trainer._ladder_cover() == {"ladders_available": 8, "ladders_distinct": 8}
    write_log_line(tmp_path, {"step": 1, **trainer._ladder_cover()})
    line = json.loads((tmp_path / METRICS_NAME).read_text(encoding="utf-8"))
    assert (line["ladders_distinct"], line["ladders_available"]) == (8, 8)


def test_a_run_without_ladder_training_has_no_ladder_counts(tmp_path: Path) -> None:
    trainer = Trainer(tmp_path, TrainConfig(hidden=8, rollout_episodes=4, bc_steps=1))
    assert trainer._ladder_cover() == {}
