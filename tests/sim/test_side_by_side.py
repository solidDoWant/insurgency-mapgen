"""Environments that play side by side in one loop: each gets the bytes that it gets alone, whatever the group."""

from __future__ import annotations

import functools
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import jaxbatch, level2stage, mapshare
from mapgen.sim.jaxbatch import FramesTogether, JaxBatch, play_together
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.level2env import KNOB_RANGES, Level2Config, Level2Env, scripted_commander
from mapgen.sim.level2kits import KitCommander
from mapgen.sim.level2stage import KIT_ROWS, LEVEL2, Level2Environment, scripted_defend_commander
from mapgen.sim.sidebyside import Playing, play_alone, play_side_by_side
from tests.sim import test_level2_kit_choice as kit_choice
from tests.sim.support import load_world
from tests.sim.test_level2_cache import _tables
from tests.sim.test_level2_frames import CONFIG as ONE
from tests.sim.test_level2_frames import _walled
from tests.sim.test_level2stage import FIXTURE
from tests.sim.test_level2stage import _config as training_config

BSP = FIXTURE / "fixture_checkpoint.bsp"
# Each environment draws its own latency, so their orders come into force in different ticks.
CONFIG = replace(
    ONE,
    rounds=2,
    time_limit=4.5,
    kit_rows=KIT_ROWS,
    knob_ranges={**KNOB_RANGES, "latency": (0.1, 0.9), "replan_interval": (1.0, 1.0)},
)
SEEDS = (4, 5, 6, 7)


def _env(seed: int, config: Level2Config = CONFIG) -> Level2Env:
    return Level2Env(_walled(), config, seed, explosive_tables=_tables())


def _round(seed: int, seconds: int) -> Playing[dict[str, Any]]:
    """The rewards and the whole state of an environment after `seconds`, or after its rounds."""
    env = _env(seed)
    attack, defend = scripted_commander(env.sim_map, tables=env.tables), scripted_defend_commander(env.sim_map)
    paid = []
    for _ in range(seconds):
        reward = yield from env.playing(attack, defend)
        paid.append(np.stack([*reward]))
    saved = env.save()
    return {**saved.arrays, "paid": np.stack(paid), "meta": np.array(repr(saved.meta))}


@functools.cache
def _alone() -> list[dict[str, Any]]:
    # The second environment stops while the others go on.
    return [play_alone(_round(seed, seconds)) for seed, seconds in zip(SEEDS, (6, 2, 6, 6), strict=True)]


@pytest.mark.parametrize("most", [2, 4])
def test_a_group_of_any_size_gives_the_bytes_of_each_environment_alone(
    most: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    sizes, frames = [], FramesTogether.frames

    def counted(self: FramesTogether, count: int, playing: Any = None) -> list[Iterator[int]]:
        sizes.append((self.size, len(self.batches)))
        return frames(self, count, playing)

    monkeypatch.setattr(FramesTogether, "frames", counted)
    plays = [_round(seed, seconds) for seed, seconds in zip(SEEDS, (6, 2, 6, 6), strict=True)]
    ended: list[int] = []
    together = play_side_by_side(plays, most, ended.append)
    assert set(sizes) == {(most, most)}
    assert ended == [1, 2, 3, 4]
    for seed, one, other in zip(SEEDS, _alone(), together, strict=True):
        assert one.keys() == other.keys()
        differ = [k for k in one if one[k].dtype != other[k].dtype or one[k].tobytes() != other[k].tobytes()]
        assert not differ, seed


def test_a_group_that_is_not_full_gives_the_same_bytes() -> None:
    together = play_side_by_side([_round(seed, 6) for seed in (SEEDS[0], *SEEDS[2:])], 4)
    for one, other in zip([_alone()[0], *_alone()[2:]], together, strict=True):
        assert [k for k in one if one[k].tobytes() != other[k].tobytes()] == []


def _kit_round(seed: int, seconds: int) -> Playing[dict[str, Any]]:
    """The whole state of an environment whose commander chooses kits, another one after the first deaths."""
    # Kit tables of one size, as in training: without it each environment's tables, and so its programs, depend on the
    # kits that it drew.
    config = replace(kit_choice.CONFIG, knob_ranges={**kit_choice.KNOBS, "latency": (0.1, 0.9)}, kit_rows=KIT_ROWS)
    env = Level2Env(kit_choice._sim(), config, seed, explosive_tables=_tables())
    _, gun, launcher = kit_choice._names()
    lead = scripted_commander(env.sim_map, tables=env.tables)
    first, second = [(gun,), (gun, launcher)][:: 1 if seed % 2 else -1]
    chosen = []
    for k in range(seconds):
        yield from env.playing(KitCommander(lead, kit_choice._policy(env, *(first if k < 2 else second))))
        chosen.append(len(env._chosen))
        if k == 1 + seed % 2:
            kit_choice._kill(env, 0)
    # The tables of its guns and kits changed while it played.
    assert chosen[-1] > chosen[0] > 0
    saved = env.save()
    return {**saved.arrays, "meta": np.array(repr(saved.meta))}


def test_a_group_whose_commanders_choose_kits_gives_the_bytes_of_each_environment_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    alone = [play_alone(_kit_round(seed, 5)) for seed in SEEDS]
    sizes, frames = set(), FramesTogether.frames

    def counted(self: FramesTogether, count: int, playing: Any = None) -> list[Iterator[int]]:
        sizes.add(len(self.batches))
        return frames(self, count, playing)

    monkeypatch.setattr(FramesTogether, "frames", counted)
    together = play_side_by_side([_kit_round(seed, 5) for seed in SEEDS], 4)
    assert sizes == {4}
    for one, other in zip(alone, together, strict=True):
        assert [k for k in one if one[k].dtype != other[k].dtype or one[k].tobytes() != other[k].tobytes()] == []


def test_a_group_is_formed_without_cutting_up_the_states(monkeypatch: pytest.MonkeyPatch) -> None:
    """A play starts with a look at the shapes. States that lie in a group's arrays stay there."""
    envs = [_env(seed) for seed in SEEDS[:2]]

    def second(env: Level2Env) -> Playing[Any]:
        return env.playing(scripted_commander(env.sim_map, tables=env.tables))

    play_side_by_side([second(env) for env in envs], 2)
    monkeypatch.setattr(jaxbatch._Row, "device", lambda _: pytest.fail("cut an entry out of the group"))
    assert play_together(envs[0].batch) == play_together(envs[1].batch)


def test_environments_on_one_map_hold_one_copy_of_its_walls_and_throws() -> None:
    first, second = _env(4), _env(5)
    assert play_together(first.batch) == play_together(second.batch)
    for name in ("_sight_grid", "_solid_grid", "_blast_grid", "_hull_grid", "_wall_grid"):
        for one, other in zip(getattr(first.batch, name), getattr(second.batch, name), strict=True):
            assert one is other
    throws = [next(h for h in env.batch.hooks if isinstance(h, JaxExplosives)) for env in (first, second)]
    assert throws[0]._land_point is throws[1]._land_point


def _shapes_of(batch: JaxBatch) -> dict[str, Any]:
    """The shape of every input and every entry of the state, by name."""
    named = {
        f"{type(owner).__name__}{jax.tree_util.keystr(path)}": (leaf.shape, str(leaf.dtype))
        for owner in batch._owners()
        for path, leaf in jax.tree_util.tree_flatten_with_path(jaxbatch._device_inputs(owner))[0]
    }
    own = {type(h).__name__: state for h, state in zip(batch.hooks, batch.hook_state, strict=True)}
    states = {"core": batch.state} | own
    for owner, state in states.items():
        named |= {f"{owner}.{name}": (np.shape(v), str(v.dtype)) for name, v in jaxbatch._spec(state).items()}
    return named


@pytest.mark.parametrize(("kind", "side"), [("scripted", "attack"), ("stock", "attack"), ("model", "defend")])
def test_the_environments_of_a_training_step_on_one_map_can_all_play_together(
    kind: str, side: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever the seed draws (kits, team size, difficulty) it changes no shape, else each seed plays by itself."""
    monkeypatch.setattr(Level2Environment, "_kind", lambda *_: kind)
    monkeypatch.setattr(level2stage, "MID_SHARE", 0.0)
    level2: Any = {"level2_attackers": 6, "level2_defenders": 15, "level2_defender_range": (5, 24), "level2_rounds": 16}
    stage = Level2Environment(training_config(tmp_path).model_copy(update=level2), tmp_path / "run", len(LEVEL2) - 1)
    state = stage.start(None)
    sim = load_world(BSP)
    first: Any = None
    for seed in range(100_003, 100_013):
        batch = play_alone(stage._episode(sim, side, seed, state, 0, 0))[0].batch
        shapes, together = _shapes_of(batch), play_together(batch)
        first = first or (shapes, together)
        differ = {n: (first[0].get(n), shapes.get(n)) for n in first[0] | shapes if first[0].get(n) != shapes.get(n)}
        assert differ == {}
        assert together == first[1]


def test_shared_arrays_belong_to_their_source_and_name() -> None:
    source, other = np.arange(3), np.arange(3)
    built = []

    def build() -> Any:
        built.append(1)
        return jnp.asarray(source)

    held = mapshare.shared_arrays([source], "a", build)
    assert mapshare.shared_arrays([source], "a", build) is held
    assert mapshare.shared_arrays([source], "b", build) is not held
    assert mapshare.shared_arrays([other], "a", build) is not held
    assert len(built) == 3
    del held
    mapshare.shared_arrays([source], "a", build)
    assert len(built) == 4
