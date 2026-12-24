"""One exam of each level builds with the switches of the run configurations in `trainer/`: JAX traces its programs
(`tests.sim.trace_only`), so nothing here checks a value."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mapgen.sim import level0exam, level1exam, level1loop, level1trainer
from mapgen.sim.curriculum import LEVEL0_MOVE_AND_SHOOT
from mapgen.sim.level2stage import LEVEL2
from tests.sim.run_configs import STAGES1, level0_stages, level1_stage, level2_stage
from tests.sim.trace_only import trace_only


def test_a_level0_exam_traces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(level0exam, "EXAM_HEIGHT_SPAN", 0.0)  # the fixture map is flat
    env = level0_stages(tmp_path, monkeypatch)[LEVEL0_MOVE_AND_SHOOT.name]
    with trace_only():
        env.exam(env.start(None))


def test_the_exam_of_the_last_level1_stage_traces_five_programs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The games of the cells, the Elo games of one round, the two seatings against one holder, and the ledge. The Elo
    games and the cells do not need one for each pair of policies, nor for each seating. A program takes minutes to
    compile."""
    made: list[Any] = []
    program = level1loop._Loop.program

    def noted(self: Any, *args: Any) -> Any:
        made.append(args)
        return program(self, *args)

    monkeypatch.setattr(level1loop._Loop, "program", noted)
    sim, small, one, tables_for = level1_stage(list(STAGES1)[-1], monkeypatch)
    with trace_only():
        net = level1trainer.default_net(small)
        params = level1trainer.initial_params([sim], small, net, one.seed, None, tables_for)
        policy = level1trainer.policy_factory(params, net)
        level1exam.run(
            policy,
            warm_start=policy,
            regions=[sim],
            inference_p99_ms=0.0,
            config=small,
            episodes=1,
            elo_games=1,
            tables_for=tables_for,
        )
    assert len(made) == 5


def test_the_exam_of_the_last_level2_stage_traces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = level2_stage(LEVEL2[-1].name, tmp_path, monkeypatch)
    with trace_only():
        env.exam(env.start(None))
