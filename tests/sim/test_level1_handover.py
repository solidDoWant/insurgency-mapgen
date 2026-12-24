"""What a level-1 stage takes over from the stage before it, and what it refuses."""

from __future__ import annotations

import functools
import json
import threading
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import fingerprint, jaxbatch, level1handover, level1run, level1trainer
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.level1cache import cache_round, cache_sites, is_cache_stage
from mapgen.sim.level1env import Level1Config, Level1Env
from mapgen.sim.level1exam import Task
from mapgen.sim.level1handover import STAGE_NAMES, HandoverError
from mapgen.sim.level1learned import MATE_ROWS, network_input, with_player_slots
from mapgen.sim.level1trainer import RESUME_FILE, START_FILE, load_params, save_params
from mapgen.sim.settings import HealthNoise, PositionNoise
from mapgen.sim.trainer import TrainerError
from tests.sim.test_level1env import _region_map, _region_world, _tables
from tests.sim.test_level1run import LEVEL1 as SMALL
from tests.sim.test_level1run import TRAINER, _files, _sources

__all__ = ["_sources"]  # the autouse fixture that gives the runs the fixture map

pytestmark = pytest.mark.xdist_group("level1trainer")

FIRST, SECOND = STAGE_NAMES[:2]
CHAIN = [
    {"stage": FIRST, "iterations": 1},
    {"stage": SECOND, "iterations": 3, "learners": 2, "opponents_count": 2, "critic_warmup_iterations": 1},
]


def _write(folder: Path, level1: dict[str, Any]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "config.yaml"
    document = {"curriculum": "level1", "region_files": str(folder.parent), "region_count": 2, "level1": level1}
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _chain(folder: Path) -> Path:
    return _write(folder, {**SMALL, **TRAINER, "player_slots": 2, "stages": CHAIN})


def _layers(path: Path) -> dict[str, list[np.ndarray[Any, Any]]]:
    return {name: [np.asarray(x) for x in jax.tree.leaves(v)] for name, v in load_params(path)["params"].items()}


def _moved(before: Path, after: Path) -> set[str]:
    old, new = _layers(before), _layers(after)
    assert set(old) == set(new)
    return {n for n in old if not all(np.array_equal(a, b) for a, b in zip(old[n], new[n], strict=True))}


def _checkpoint(run: Path, update: int) -> Path:
    return run / "checkpoints" / f"level1-{update:05d}.msgpack"


@pytest.fixture(autouse=True, scope="module")
def _two_programs() -> Iterator[None]:
    """Keep the programs of one kind of opponent, one for each seat. A stage meets each kind in one iteration, so none
    is needed again, and those of all the kinds together don't fit in the memory of a CI stage."""
    jaxbatch.keep_steps(2)
    yield
    jaxbatch.keep_steps(jaxbatch.STEP_ROOM)


@pytest.fixture(scope="module")
def chain(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A finished run of the first two stages. `kept.json`: the compiled steps in memory as each stage starts."""
    run = tmp_path_factory.mktemp("chains") / "whole"
    kept: list[int] = []
    train = level1run._train_level1

    def counted(*args: Any) -> Any:
        kept.append(len(jaxbatch._steps))
        return train(*args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(level1run, "shared_sources", _shared())
        patch.setattr(level1run, "_train_level1", counted)
        assert not level1run.train_level1(run, config=_chain(run)).stopped
    (run.parent / "kept.json").write_text(json.dumps(kept))
    return run


def _shared() -> Any:
    from tests.sim.test_level1run import _source  # noqa: PLC0415

    return lambda *_a, **_k: {"fixture_checkpoint": _source()}


def test_the_second_stage_starts_with_the_policy_of_the_first_and_warms_its_critic_first(chain: Path) -> None:
    first, second = chain / FIRST, chain / SECOND
    assert (second / START_FILE).read_bytes() == _checkpoint(first, 1).read_bytes()
    # The first update trains the new value layer alone, the later ones everything.
    assert _moved(_checkpoint(first, 1), _checkpoint(second, 1)) == {level1handover.VALUE_LAYER}
    assert _moved(_checkpoint(second, 1), _checkpoint(second, 3)) == set(_layers(_checkpoint(second, 3)))
    lines = [json.loads(x) for x in (second / "metrics.jsonl").read_text().splitlines()]
    assert [line["phase"] for line in lines] == ["critic", "ppo", "ppo"]
    assert np.isfinite(lines[0]["value_explained"])
    assert fingerprint.read_sidecar(_checkpoint(second, 3))["stage"] == SECOND  # ty: ignore[not-subscriptable]
    states = json.loads((chain / "stages.json").read_text())["stages"]
    assert states == {FIRST: {"state": "passed"}, SECOND: {"state": "passed"}}


def test_a_stage_starts_without_the_programs_of_the_one_before_it(chain: Path) -> None:
    assert json.loads((chain.parent / "kept.json").read_text())[1:] == [0]


def test_a_chain_stopped_in_the_warm_up_goes_on_to_the_bytes_of_an_unbroken_one(
    chain: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken, stop = tmp_path / "broken", threading.Event()
    real = level1trainer._update

    def update(net: Any, loss: Any, *args: Any) -> Any:
        if loss is level1trainer._critic_loss:
            stop.set()
        return real(net, loss, *args)

    monkeypatch.setattr(level1trainer, "_update", update)
    config = _chain(broken)
    assert level1run.train_level1(broken, config=config, stop=stop).stopped
    assert (broken / SECOND / RESUME_FILE).is_file()
    assert not level1run.train_level1(broken, config=config).stopped
    resumed, whole = _files(broken), _files(chain)
    assert sorted(resumed) == sorted(whole)
    assert [name for name in whole if resumed[name] != whole[name]] == []


def _refused(run: Path, match: str, **level1: Any) -> None:
    keys = {**SMALL, **TRAINER, "player_slots": 2, "stage": SECOND, "critic_warmup_iterations": 1}
    keys |= {"learners": 2, "opponents_count": 2, **level1}
    with pytest.raises(TrainerError, match=match):
        level1run.train_level1(run, config=_write(run, keys))
    assert not list(run.glob("checkpoints/*"))


def test_a_run_with_a_missing_or_wrong_checkpoint_refuses_to_start(chain: Path, tmp_path: Path) -> None:
    good = _checkpoint(chain / FIRST, 1)
    _refused(tmp_path / "unnamed", "continues an earlier one")
    _refused(tmp_path / "missing", "no level-1 checkpoint", start_from=str(tmp_path / "nothing.msgpack"))
    _refused(tmp_path / "unfinished", "has not finished", start_from=str(tmp_path))
    _refused(tmp_path / "later", "is not before", start_from=str(chain / SECOND))
    _refused(tmp_path / "input", "team_counts", start_from=str(good), team_counts=True)
    _refused(tmp_path / "slots", "player_slots", start_from=str(good), player_slots=3)
    _refused(tmp_path / "warm-up", "must be below iterations", start_from=str(good), critic_warmup_iterations=2)
    stored = fingerprint.read_sidecar(good)
    assert stored is not None

    def copy(name: str, document: dict[str, Any] | None) -> str:
        path = tmp_path / f"{name}.msgpack"
        path.write_bytes(good.read_bytes())
        if document is not None:
            fingerprint.write_sidecar(path, document)
        return str(path)

    changed = {**stored, "models": {**stored["models"], "movement": -1}}
    _refused(tmp_path / "version", "movement", start_from=copy("version", changed))
    _refused(tmp_path / "bare", "no fingerprint file", start_from=copy("bare", None))
    other = {"source": "checkpoint", "path": "elsewhere", "sha256": "0" * 64}
    _refused(tmp_path / "level0", "trained over", start_from=copy("level0", {**stored, "level0_checkpoint": other}))


def test_a_checkpoint_with_other_layers_is_refused_though_its_fingerprint_fits(tmp_path: Path) -> None:
    level1 = Level1Config(stage=LEVEL1[1].stage, learners=2, opponents_count=2, rounds=1, area_rows=4, player_slots=2)
    net = level1trainer.default_net(level1)
    fresh = level1trainer.initial_params([_region_world()], level1, net, 0, tables_for=lambda _: _tables())
    path = tmp_path / "first.msgpack"
    before = replace(level1, stage=LEVEL1[0].stage)
    stored = {**fingerprint.level1_fingerprint(before, None, fresh), "stage": FIRST}
    fingerprint.write_sidecar(path, stored)
    save_params(path, fresh)
    level1handover.take_over(path, load_params(path), fresh, level1, None)
    narrow = {**fresh, "params": {k: v for k, v in fresh["params"].items() if k != "slot"}}
    with pytest.raises(HandoverError, match="other layers"):
        level1handover.take_over(path, narrow, fresh, level1, None)


@functools.cache
def _switched(index: int) -> Level1Env:
    """A stage of the curriculum with every switch of the input that a run can turn on."""
    config = Level1Config(
        stage=LEVEL1[index].stage,
        learners=2,
        opponents_count=3,
        rounds=2,
        area_rows=6,
        heads=True,
        level0_state=True,
        kit_stats=True,
        armour_classes=True,
        live_grenades=True,
        fire_rows=True,
        team_counts=True,
        respawn_lives=True,
        health_noise=HealthNoise(),
        position_noise=PositionNoise(),
        player_slots=3,
    )
    sim = _region_map()
    if is_cache_stage(config):
        # Every round of this stage has a cache, which the round puts on the map.
        site = cache_sites(sim)[-1]
        sim, config = cache_round(sim, config, (Task("take", site, cache=True), Task("hold", site, cache=True)))
    return Level1Env(sim, config, 3, explosive_tables=_tables())


def test_every_stage_reads_an_input_of_one_width_with_every_switch_on() -> None:
    widths = {np.asarray(network_input(_switched(i).observation())).shape[-1] for i in range(len(LEVEL1))}
    assert len(widths) == 1
    level1handover.check_chain([_switched(i).config for i in range(len(LEVEL1))])


def test_a_fingerprint_with_every_switch_on_equals_the_one_read_back_from_its_file() -> None:
    now = fingerprint.level1_fingerprint(_switched(0).config)
    assert json.loads(json.dumps(now)) == now


def _team(slots: int) -> Any:
    """What the first of five learners knows of its four teammates and of five enemies, as the network reads it."""
    config = Level1Config(stage=LEVEL1[1].stage, learners=5, opponents_count=5, rounds=1, player_slots=slots)
    obs = Level1Env(_region_map(), config, 3, explosive_tables=_tables()).observation()
    away = np.zeros((1, 5, 5, 3), np.float32)
    away[0, 0, :, 0] = [0.0, 400.0, 300.0, 100.0, 200.0]
    known, alive = np.ones((1, 5, 5), bool), np.ones((1, 5, 5), bool)
    known[0, 0, 3] = False  # the nearest one's place is not known
    alive[0, 0, 4] = False  # the next one is dead
    seen = np.broadcast_to(np.arange(1.0, 6.0, dtype=np.float32), (1, 5, 5))
    obs = obs._replace(ally_position=away, ally_place_known=known, ally_alive=alive, enemy_seen_ago=seen)
    return with_player_slots(obs)


def test_a_large_team_gives_its_nearest_known_teammates_and_the_enemies_seen_last() -> None:
    read = _team(2)
    assert np.asarray(read.ally_position)[0, 0, :, 0].tolist() == [300.0, 400.0]
    assert np.asarray(read.enemy_seen_ago)[0, 0].tolist() == [1.0, 2.0]


def test_the_rows_past_the_players_are_empty_and_the_bot_itself_has_none() -> None:
    read = _team(6)
    assert np.asarray(read.ally_mask)[0, 0].tolist() == [True] * 4 + [False] * 2
    # The living ones first, a known place before an unknown one, then the dead one.
    assert np.asarray(read.ally_position)[0, 0, :, 0].tolist() == [300.0, 400.0, 100.0, 200.0, 0.0, 0.0]
    assert np.asarray(read.enemy_seen_ago)[0, 0].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 0.0]
    for name in MATE_ROWS:
        value = getattr(read, name)
        assert value is None or not np.asarray(value)[:, :, 4:].any(), name


def test_an_entry_of_the_chain_goes_over_the_shared_keys() -> None:
    shared = {"rounds": 2, "rewards": {"kill": 2.0, "death": 3.0}}
    first, second = level1run.stage_mappings(
        {**shared, "stages": [{"stage": FIRST}, {"stage": SECOND, "rounds": 4, "rewards": {"kill": 5.0}}]}
    )
    assert first == {**shared, "stage": FIRST}
    assert second == {"stage": SECOND, "rounds": 4, "rewards": {"kill": 5.0, "death": 3.0}}


@pytest.mark.parametrize(
    ("level1", "match"),
    [
        ({"stages": []}, "list of mappings"),
        ({"stage": FIRST, "stages": [{"stage": FIRST}]}, "not both"),
        ({"stages": [{"iterations": 1}]}, "must name its stage"),
        ({"stages": [{"stage": FIRST, "workers": 2}]}, "whole chain"),
        ({"stages": [{"stage": SECOND}, {"stage": FIRST}]}, "follow each other"),
        ({"stages": [{"stage": FIRST}, {"stage": STAGE_NAMES[2]}]}, "follow each other"),
        ({"stages": [{"stage": FIRST}, {"stage": SECOND}]}, "player_slots"),
        ({"player_slots": 3, "stages": [{"stage": FIRST}, {"stage": SECOND, "team_counts": True}]}, "team_counts"),
    ],
)
def test_a_chain_that_cannot_run_is_refused_before_it_starts(level1: dict[str, Any], match: str) -> None:
    with pytest.raises(TrainerError, match=match):
        level1run.check_level1({"kit_stats": True, **level1})
