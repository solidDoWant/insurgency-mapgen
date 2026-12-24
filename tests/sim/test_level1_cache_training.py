"""A run of the level-1 stage with a weapon cache in every round, and the exam of its checkpoint. It compiles for
minutes, so it has a file of its own."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.sim import level1exam, level1trainer
from mapgen.sim.league import LeagueConfig
from mapgen.sim.level1env import Level1Config
from mapgen.sim.level1exam import Task, scripted_benchmark
from mapgen.sim.level1trainer import Level1TrainConfig, default_net, load_params, policy_factory, train
from tests.sim.level0_shared import quick_compiles
from tests.sim.test_level1_cache_stage import STAGE, _stage_config
from tests.sim.test_level1env import _region_world, _tables


def _even_games(sim_map: Any, config: Level1Config, *_args: Any, **_kw: Any) -> Any:
    return (np.full(config.rounds, 0.5), np.zeros(config.rounds), np.zeros(config.rounds))


def test_the_stage_trains_and_its_exam_plays_the_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mapgen.sim.level1env.CACHE_KIT", ())
    config = _stage_config(1.0, kit=(("frag", 2),))
    training = Level1TrainConfig(
        seed=5, iterations=1, episodes_per_iteration=2, checkpoint_every=1, unguarded_share=1.0, league=LeagueConfig()
    )
    drawn = []
    real = level1trainer.play_recorded

    def recorded(*args: Any, **kw: Any) -> Any:
        drawn.append([t for a in args if isinstance(a, tuple) for t in a if isinstance(t, Task)])
        return real(*args, **kw)

    monkeypatch.setattr(level1trainer, "play_recorded", recorded)
    regions = [_region_world()]
    with quick_compiles():
        train(regions, config, training, tmp_path, tables_for=lambda _m: _tables())
        assert drawn
        assert all(attack.cache and not guard.guarded for attack, guard in drawn)
        # The games of the other cells are stand-ins: they play the same rounds as the training did. The order cells of
        # the contract are left out: their programs are their own, and their own files play them.
        monkeypatch.setattr(level1exam, "play_group", _even_games)
        monkeypatch.setattr(level1exam, "order_cells", lambda *_args, **_kw: {})
        report = level1exam.run(
            policy_factory(load_params(tmp_path / "checkpoints" / "level1-00001.msgpack"), default_net(config)),
            warm_start=scripted_benchmark,
            regions=regions,
            inference_p99_ms=0.5,
            config=config,
            episodes=2,
            elo_games=2,
            tables_for=lambda _m: _tables(),
        )
    assert report["stage"] == STAGE.name
    assert set(report[level1exam.CACHE_KEY]["rules"]) <= set(report["rules"])
    # The pairs of goals that this stage does not play are left out.
    assert set(report["setup_balance"][regions[0].map_name]) == {"take vs hold"}
