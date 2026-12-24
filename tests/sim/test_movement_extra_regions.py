"""With ladder training, the movement stage trains on regions of a map outside the corpus."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from mapgen.sim import trainer as trainer_module
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.regions import STOCK_MAPS, Region, RegionSource, clear_memory, community_held_out, ladder_edge_held_out
from mapgen.sim.trainer import TrainConfig, Trainer

EXTRA = "extra_map"
STEP = 96.0
COUNT = 200


def _line(name: str, ladder: bool, *, one_way: bool = False, rise: float = 40.0, ladder_length: float = STEP) -> SimMap:
    areas = tuple(
        SimArea(
            i,
            (x, 0.0, z),
            0,
            ((x - 40.0, -40.0, z), (x + 40.0, -40.0, z), (x + 40.0, 40.0, z), (x - 40.0, 40.0, z)),
            None,
        )
        for i in range(COUNT)
        for x, z in [(i * STEP, i * rise)]
    )
    edges = tuple(
        e
        for i in range(COUNT - 1)
        for e in (
            ()
            if one_way
            else (
                SimEdge(
                    i,
                    i + 1,
                    ladder_length if ladder and i % 8 == 3 else STEP,
                    1.0,
                    "ladder" if ladder and i % 8 == 3 else "walk",
                ),
            )
        )
        + (
            SimEdge(
                i + 1,
                i,
                ladder_length if ladder and i % 8 == 3 else STEP,
                1.0,
                "ladder" if ladder and i % 8 == 3 else "walk",
            ),
        )
    )
    everyone = {a.id: [b.id for b in areas] for a in areas}
    return SimMap(name, None, areas, edges, visibility_matrix([a.id for a in areas], everyone), ())


def _fake_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    def shared(
        folder: Path,
        names: Collection[str] = STOCK_MAPS,
        *,
        exported: bool = False,
        jumps: bool = False,
        plants: bool = True,
    ) -> dict[str, Any]:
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


def _extra_regions(trainer: Trainer, holdout: bool) -> list[Region]:
    maps = replace(trainer.env, holdout=holdout).maps()
    return [m for m in maps if isinstance(m, Region) and m.map_name == EXTRA]


def _ladder_edges(regions: list[Region]) -> set[tuple[int, int]]:
    """The ladder edges inside `regions`, as (low, high) pairs of area ids."""
    return {
        (min(r.area_ids[i], r.area_ids[j]), max(r.area_ids[i], r.area_ids[j]))
        for r in regions
        for (i, j), kind in r.edge_kinds.items()
        if kind == "ladder"
    }


def test_extra_map_regions_are_split_by_ladder_between_training_and_the_exam(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_sources(monkeypatch)
    run = Trainer(tmp_path / "run", _config(region_count=24))
    training, total = _ladder_share(run, holdout=False)
    held, held_total = _ladder_share(run, holdout=True)
    assert training > 0
    # The movement stage covers every training ladder: the 24 drawn regions plus one for each ladder they miss.
    # The exam side draws the 24 and adds none.
    assert total > 24
    assert held_total == 24
    assert held > 0
    train, held_regions = _extra_regions(run, False), _extra_regions(run, True)
    assert train
    assert held_regions
    assert not set().union(*(r.area_ids for r in train)) & set().union(*(r.area_ids for r in held_regions))
    assert not _ladder_edges(train) & _ladder_edges(held_regions)


@pytest.mark.parametrize("key", ["region_files", "corpus"])
def test_a_run_loads_only_the_maps_that_region_maps_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    _fake_sources(monkeypatch)
    named = ("market_coop", "siege_coop")
    off = {"ladder_training": False, "extra_region_files": None, "extra_region_maps": (), "region_files": None}
    run = Trainer(tmp_path / "run", _config(**{**off, key: "stock", "region_maps": named}))
    assert run.sources is not None
    assert set(run.sources) == set(named)


def test_a_held_out_ladder_region_holds_both_ends_of_its_ladder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_sources(monkeypatch)
    run = Trainer(tmp_path / "run", _config(region_count=24))
    held_regions = _extra_regions(run, True)
    ladders = _ladder_edges(held_regions)
    assert ladders
    assert all(ladder_edge_held_out(EXTRA, low, high) for low, high in ladders)
    for r in held_regions:
        assert r.anchor in r.area_ids
        at = r.area_ids.index(r.anchor)
        # The region keeps a held-out ladder of its own anchor, with both its ends.
        assert any(
            kind == "ladder"
            and at in (i, j)
            and ladder_edge_held_out(EXTRA, min(r.area_ids[i], r.area_ids[j]), max(r.area_ids[i], r.area_ids[j]))
            for (i, j), kind in r.edge_kinds.items()
        )


def test_the_region_split_is_the_same_in_every_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_sources(monkeypatch)
    first = Trainer(tmp_path / "a", _config(region_count=24))
    clear_memory()
    second = Trainer(tmp_path / "b", _config(region_count=24))
    for side in (True, False):
        assert [r.name for r in _extra_regions(first, side)] == [r.name for r in _extra_regions(second, side)]


def test_the_exam_reports_ladder_reach_on_real_regions_apart_from_micro_maps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mapgen.sim import level0env, movementexam  # noqa: PLC0415

    _fake_sources(monkeypatch)
    run = Trainer(tmp_path / "run", _config(region_count=24, exam_episodes=64))
    env = replace(run.env, holdout=True, batch=64)
    played = movementexam.play(level0env.scripted_policy, movementexam.exam_config(env, batch=64), 3)
    ladders = [e for e in played if e["kind"] == "ladder"]
    real = [e for e in ladders if e.get("real_map")]
    assert real
    assert len(real) < len(ladders)
    out = movementexam.scores(played)
    assert out["episodes_ladder_real"] == len(real)
    assert out["episodes_ladder_micro"] == len(ladders) - len(real)
    assert out["episodes_ladder"] == len(ladders)
    assert "reach_rate_ladder_real" in out
    assert "reach_rate_ladder_micro" in out


def test_without_extra_maps_the_exam_scores_have_no_real_ladder_entries() -> None:
    from mapgen.sim import movementexam  # noqa: PLC0415

    played = [
        {
            "kind": "ladder",
            "reached": True,
            "time": 1.0,
            "fell": False,
            "fall_lost": 0.0,
            "start_distance": 5.0,
            "final_distance": 1.0,
            "closest_distance": 1.0,
        }
    ]
    assert not [k for k in movementexam.scores(played) if k.endswith(("_real", "_micro"))]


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


def _hold_out(extra: SimMap, stock: SimMap, **changes: Any) -> tuple[Region, ...]:
    from mapgen.sim.regions import sample_regions  # noqa: PLC0415

    sources = {EXTRA: RegionSource(extra, None), "stock_map": RegionSource(stock, None)}
    return sample_regions(sources, 24, 3, holdout=True, held_out={"stock_map"}, split_maps={EXTRA}, **changes)


def test_held_out_regions_of_a_one_way_ladder_keep_the_ladder_partner() -> None:
    clear_memory()
    regions = _hold_out(_line(EXTRA, True, one_way=True), _line("stock_map", False))
    extra = [r for r in regions if r.map_name == EXTRA]
    assert extra
    for r in extra:
        at = r.area_ids.index(r.anchor)
        assert any(
            kind == "ladder"
            and at in (i, j)
            and ladder_edge_held_out(EXTRA, min(r.area_ids[i], r.area_ids[j]), max(r.area_ids[i], r.area_ids[j]))
            for (i, j), kind in r.edge_kinds.items()
        )


def test_a_split_map_with_no_usable_held_out_anchor_is_left_out_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clear_memory()
    # Only the stock map rises 64 units within a region; the extra map is flat, so no held-out region of it can.
    with caplog.at_level("WARNING"):
        regions = _hold_out(_line(EXTRA, True, rise=0.0), _line("stock_map", False), min_height_span=64.0)
    assert regions
    assert {r.map_name for r in regions} == {"stock_map"}
    assert any(EXTRA in rec.getMessage() for rec in caplog.records)


def test_a_held_out_region_keeps_the_end_of_a_ladder_longer_than_the_region_radius() -> None:
    clear_memory()
    regions = _hold_out(_line(EXTRA, True, ladder_length=800.0), _line("stock_map", False))
    extra = [r for r in regions if r.map_name == EXTRA]
    assert extra
    for r in extra:
        assert any(
            kind == "ladder"
            and ladder_edge_held_out(EXTRA, min(r.area_ids[i], r.area_ids[j]), max(r.area_ids[i], r.area_ids[j]))
            for (i, j), kind in r.edge_kinds.items()
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"extra_region_maps": ("mg_first_coop",)},
        {"extra_region_maps": (EXTRA, "mg_gen_coop")},
        {"region_files": None, "corpus": "corpus", "region_maps": ("market_coop", "mg_first_coop")},
    ],
)
def test_generated_maps_are_refused_in_training_configs(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"generated maps"):
        _config(**changes)


COMMUNITY = ("alpha_map", "beta_map", "cementplant", "gamma_map", "operation_intrude_v2", "prophet_coop2021")


def _community_folder(tmp_path: Path, names: tuple[str, ...] = COMMUNITY) -> Path:
    folder = tmp_path / "community"
    folder.mkdir()
    for name in names:
        (folder / f"{name}.simmap.json").write_text("{}", encoding="utf-8")
    return folder


def _community_trainer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **changes: Any) -> Trainer:
    _fake_sources(monkeypatch)
    folder = _community_folder(tmp_path)
    config = _config(
        extra_region_files=None,
        extra_region_maps=(),
        ladder_training=False,
        community_region_files=str(folder),
        **changes,
    )
    return Trainer(tmp_path / "run", config)


def _region_maps(trainer: Trainer, holdout: bool) -> set[str]:
    return {m.map_name for m in replace(trainer.env, holdout=holdout).maps() if isinstance(m, Region)}


def test_community_maps_split_by_name_with_the_pinned_maps_held_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = _community_trainer(tmp_path, monkeypatch, region_count=120)
    training, held = _region_maps(trainer, False), _region_maps(trainer, True)
    pinned = {"cementplant", "operation_intrude_v2", "prophet_coop2021"}
    assert held <= pinned | {"contact_coop", "ministry_coop", "siege_coop", "sinjar_coop"}
    assert pinned <= held
    assert training & {"alpha_map", "beta_map", "gamma_map"} == {"alpha_map", "beta_map", "gamma_map"}
    assert not training & pinned


def test_a_night_variant_is_held_out_with_its_day_map() -> None:
    assert community_held_out(["cementplant", "cementplant_night", "other", "other_night"]) == {
        "cementplant",
        "cementplant_night",
    }


def test_community_maps_are_not_loaded_outside_the_movement_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = _community_trainer(tmp_path, monkeypatch, stage="aim")
    assert trainer.sources is not None
    assert "alpha_map" not in trainer.sources


def test_a_community_folder_with_a_generated_map_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_sources(monkeypatch)
    folder = _community_folder(tmp_path, ("alpha_map", "mg_first_coop"))
    config = _config(
        extra_region_files=None, extra_region_maps=(), ladder_training=False, community_region_files=str(folder)
    )
    with pytest.raises(ValueError, match=r"generated maps"):
        Trainer(tmp_path / "run", config)


def test_a_community_folder_with_a_stock_map_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_sources(monkeypatch)
    folder = _community_folder(tmp_path, ("alpha_map", "market_coop"))
    config = _config(
        extra_region_files=None, extra_region_maps=(), ladder_training=False, community_region_files=str(folder)
    )
    with pytest.raises(ValueError, match=r"already in use"):
        Trainer(tmp_path / "run", config)


def test_community_regions_need_a_region_source() -> None:
    with pytest.raises(ValueError, match=r"community_region_files"):
        _config(region_files=None, extra_region_files=None, extra_region_maps=(), community_region_files="x")


def test_the_curriculum_movement_stage_plays_community_regions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mapgen.sim.movementstage import MovementEnvironment  # noqa: PLC0415

    _fake_sources(monkeypatch)
    config = _config(
        extra_region_files=None,
        extra_region_maps=(),
        ladder_training=False,
        community_region_files=str(_community_folder(tmp_path)),
        curriculum="level0",
        fixed_weapon=True,
    )
    stage = MovementEnvironment(config, tmp_path / "stage")
    assert stage.config.community_region_files == config.community_region_files
    assert stage.trainer.sources is not None
    assert set(COMMUNITY) <= set(stage.trainer.sources)
    assert stage.trainer.env.held_out is not None
    assert "operation_intrude_v2" in stage.trainer.env.held_out
