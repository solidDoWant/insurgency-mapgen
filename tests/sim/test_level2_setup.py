"""What a training step of level 2 does on the host besides its play: what a map or a set of kits gives is built once
in a process, and the environments of a step are gone after it."""

from __future__ import annotations

import gc
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import jax
import numpy as np

from mapgen.sim import jaxbatch, kit_table, level2commanders, level2env, level2stage, spawnplaces
from tests.sim.test_level2stage import _config

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _stage(root: Path, patch: pytest.MonkeyPatch) -> level2stage.Level2Environment:
    """The last stage without a choice of kits: every play a fresh round against the same model."""
    patch.setattr(level2stage, "MID_SHARE", 0.0)
    patch.setattr(level2stage, "KIT_SETS", 2)
    patch.setattr(level2stage.Level2Environment, "_kind", lambda *_: "model")
    config = _config(root, level2={"choose_kits": False}, level2_group_size=2)
    config = config.model_copy(update={"level2_seconds": 4.0, "rollout_episodes": 2})
    return level2stage.Level2Environment(config, root / "run", len(level2stage.LEVEL2) - 1)


def _counted(patch: pytest.MonkeyPatch, calls: Counter[str], owner: Any, name: str) -> None:
    real = getattr(owner, name)

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls[name] += 1
        return real(*args, **kwargs)

    patch.setattr(owner, name, counting)


def test_an_environment_after_the_first_ones_builds_no_table_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    level2env._kit_set.cache_clear()
    level2commanders._ROW_SHAPES.clear()
    stage = _stage(tmp_path, monkeypatch)
    state = stage.start(None)
    calls: Counter[str] = Counter()
    for owner, name in (
        (kit_table, "table"),
        (kit_table, "bullet_rows"),
        (jaxbatch, "gun_tables"),
        (spawnplaces, "areas_of"),
        (jax, "eval_shape"),
    ):
        _counted(monkeypatch, calls, owner, name)

    def set_up(step: int) -> Counter[str]:
        calls.clear()
        for i in range(2):  # one attacks and one defends, each with a set of kits
            next(stage._rollout(state, step, i, 0.2))
        return Counter(calls)

    first = set_up(0)
    assert first["table"] == first["gun_tables"] == 2
    assert first["areas_of"] > 0
    assert first["eval_shape"] > 0
    # A step has other seeds than the one before.
    assert set_up(1) == set_up(2) == Counter()


def test_an_environment_of_kept_tables_is_the_one_built_anew(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stage = _stage(tmp_path, monkeypatch)
    sim = next(iter(stage.maps()[0].values()))

    def built(seed: int, sets: int) -> list[np.ndarray[Any, Any]]:
        env = level2env.Level2Env(sim, replace(stage.env, kit_sets=sets), seed)
        return [np.asarray(x) for x in jax.tree.leaves(jax.tree.map(_plain, env.batch._loop_args()))]

    spawnplaces._UNDER.clear()
    level2env._MAP_TABLES.clear()
    anew = built(3, 0)
    built(1, 4)
    kept = built(3, 4)
    assert [x.tobytes() for x in kept] == [x.tobytes() for x in anew]
    # Beyond the sets only the kits repeat.
    assert [x.tobytes() for x in built(7, 4)] != [x.tobytes() for x in anew]


def _plain(value: Any) -> Any:
    """The numbers of a random key; every other array as it is."""
    keyed = isinstance(value, jax.Array) and jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key)
    return jax.random.key_data(value) if keyed else value


def test_a_step_leaves_no_array_on_the_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stage = _stage(tmp_path, monkeypatch)
    state = stage.start(None)
    held = []
    # Beside the objects of a real map the collector does not run by itself for hundreds of steps.
    gc.disable()
    try:
        for step in range(3):
            state = stage.step(state, step)
            jax.block_until_ready(state.params)
            held.append(sum(x.nbytes for x in jax.live_arrays()))
    finally:
        gc.enable()
        gc.unfreeze()
    print("HELD", held)
    assert held[2] <= held[1] + 2**20
