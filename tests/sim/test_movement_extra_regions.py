"""With ladder training, the movement stage trains on regions of a map outside the corpus."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from mapgen.sim import trainer as trainer_module
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.regions import STOCK_MAPS, Region, RegionSource
from mapgen.sim.trainer import TrainConfig, Trainer

EXTRA = "extra_map"
STEP = 96.0


def _line(name: str, ladder: bool) -> SimMap:
    areas = tuple(
        SimArea(
            i,
            (x, 0.0, z),
            0,
            ((x - 40.0, -40.0, z), (x + 40.0, -40.0, z), (x + 40.0, 40.0, z), (x - 40.0, 40.0, z)),
            None,
        )
        for i in range(40)
        for x, z in [(i * STEP, i * 40.0)]
    )
    edges = tuple(
        e
        for i in range(39)
        for e in (
            SimEdge(i, i + 1, STEP, 1.0, "ladder" if ladder and i % 8 == 3 else "walk"),
            SimEdge(i + 1, i, STEP, 1.0, "ladder" if ladder and i % 8 == 3 else "walk"),
        )
    )
    everyone = {a.id: [b.id for b in areas] for a in areas}
    return SimMap(name, None, areas, edges, visibility_matrix([a.id for a in areas], everyone), ())


def _fake_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    def shared(folder: Path, names: Collection[str] = STOCK_MAPS, *, exported: bool = False) -> dict[str, Any]:
        # Only the extra folder's map has a ladder, so a ladder region can only come from it.
        return {n: RegionSource(_line(n, ladder=(n == EXTRA)), None) for n in sorted(names)}

    monkeypatch.setattr(trainer_module, "shared_sources", shared)


def _config(**changes: Any) -> TrainConfig:
    base: dict[str, Any] = {
        "hidden": 16,
        "region_files": "stock",
        "region_count": 12,
        "stage": "movement",
        "extra_region_files": "extra",
        "extra_region_maps": (EXTRA,),
        "ladder_training": True,
        "exam_episodes": 4,
        "rollout_episodes": 4,
    }
    return TrainConfig(**(base | changes))


def _ladder_share(trainer: Trainer, holdout: bool) -> tuple[int, int]:

    maps = [m for m in replace(trainer.env, holdout=holdout).maps() if isinstance(m, Region)]
    return sum("ladder" in m.edge_kinds.values() for m in maps), len(maps)


def test_extra_regions_train_the_movement_stage_with_ladders_and_never_enter_the_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_sources(monkeypatch)
    run = Trainer(tmp_path / "run", _config())
    training, total = _ladder_share(run, holdout=False)
    held, _ = _ladder_share(run, holdout=True)
    assert training > 0
    assert total == 12
    assert held == 0


def test_without_the_switch_the_extra_map_is_not_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_sources(monkeypatch)
    run = Trainer(tmp_path / "run", _config(ladder_training=False, extra_region_files=None, extra_region_maps=()))
    assert run.sources is not None
    assert EXTRA not in run.sources
    assert _ladder_share(run, holdout=False)[0] == 0


def test_extra_regions_are_not_loaded_outside_the_movement_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_sources(monkeypatch)
    run = Trainer(tmp_path / "run", _config(stage="aim"))
    assert run.sources is not None
    assert EXTRA not in run.sources


@pytest.mark.parametrize(
    "changes",
    [
        {"ladder_training": False},
        {"extra_region_maps": ()},
        {"extra_region_maps": ("market_coop",)},
        {"region_files": None},
    ],
)
def test_extra_region_settings_that_cannot_work_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"extra_region|extra regions|stock"):
        _config(**changes)


def test_the_exam_on_regions_holds_ladder_micro_maps_when_the_held_out_stock_maps_have_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_sources(monkeypatch)
    run = Trainer(tmp_path / "run", _config())
    held = replace(run.env, holdout=True).maps()
    ladders = [m for m in held if getattr(m, "name", "").startswith("ladder")]
    assert ladders
    off = Trainer(tmp_path / "off", _config(ladder_training=False, extra_region_files=None, extra_region_maps=()))
    assert not [m for m in replace(off.env, holdout=True).maps() if getattr(m, "name", "").startswith("ladder")]


def test_the_movement_exam_plays_ladder_episodes_on_the_mixed_exam_maps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mapgen.sim import level0env, movementexam  # noqa: PLC0415

    _fake_sources(monkeypatch)
    run = Trainer(tmp_path / "run", _config(exam_episodes=64))
    env = replace(run.env, holdout=True, batch=64)
    played = movementexam.play(level0env.scripted_policy, movementexam.exam_config(env, batch=64), 3)
    assert sum(e["kind"] == "ladder" for e in played) > 0
