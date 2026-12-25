"""What a training step of level 2 does on the host besides its play: what a map or a set of kits gives is built once
in a process, and the environments of a step are gone after it."""

from __future__ import annotations

import gc
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import jax
import numpy as np
import optax

from mapgen.sim import (
    jaxbatch,
    kit_device,
    kit_sampler,
    kit_table,
    level2commanders,
    level2env,
    level2stage,
    mapshare,
    spawnplaces,
)
from mapgen.sim import map as map_module
from tests.sim.test_level2stage import _config

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _stage(root: Path, patch: pytest.MonkeyPatch) -> level2stage.Level2Environment:
    """The last stage without a choice of kits: every play a fresh round against the same model."""
    patch.setattr(level2stage, "MID_SHARE", 0.0)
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
    kit_sampler._stock.cache_clear()
    kit_device._shared.clear()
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
        (map_module.SimMap, "graph"),
        (level2env, "area_centers"),
        (level2env, "defend_tables"),
        (level2env, "resupply_areas"),
    ):
        _counted(monkeypatch, calls, owner, name)

    def set_up(step: int) -> Counter[str]:
        calls.clear()
        for i in range(2):  # one attacks and one defends
            next(stage._rollout(state, step, i, 0.2))
        return Counter(calls)

    first = set_up(0)
    assert first["table"] == first["gun_tables"] == 1
    assert first["areas_of"] > 0
    assert first["eval_shape"] > 0
    assert first["defend_tables"] == first["resupply_areas"] == 1
    # A step has other seeds than the one before.
    assert set_up(1) == set_up(2) == Counter()


def test_an_environment_of_kept_tables_is_the_one_built_anew(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stage = _stage(tmp_path, monkeypatch)
    sim = next(iter(stage.maps()[0].values()))

    def built(seed: int) -> list[bytes]:
        env = level2env.Level2Env(sim, replace(stage.env, device_kits=True), seed)
        return [np.asarray(x).tobytes() for x in jax.tree.leaves(jax.tree.map(_plain, env.batch._loop_args()))]

    spawnplaces._UNDER.clear()
    level2env._MAP_TABLES.clear()
    mapshare._BY_MAP.clear()
    anew = built(3)
    other = built(1)
    assert built(3) == anew
    assert other != anew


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


def test_a_training_step_of_other_seeds_and_starts_compiles_nothing_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rounds that begin in the middle bring fewer decisions, and the sides have teams of other sizes."""
    stage = _stage(tmp_path, monkeypatch)
    stage.env = replace(stage.env, attackers=2, time_limit=12.0)
    assert stage.env.defenders == 3
    state = stage.start(None)
    seen: list[Any] = []
    real: Any = stage._epochs

    def update(params: Any, opt_state: Any, batch: Any) -> Any:
        seen.append((jax.tree.map(lambda x: (x.shape, str(x.dtype)), batch), int(batch["alive"].any(axis=1).sum())))
        return real(params, opt_state, batch)

    monkeypatch.setattr(stage, "_epochs", update)
    monkeypatch.setattr(level2stage, "start_time", lambda *_: 4.0)
    for step, (share, sides) in enumerate(
        ((0.0, ("attack", "defend")), (1.0, ("attack", "defend")), (0.0, ("attack", "attack")))
    ):
        monkeypatch.setattr(level2stage, "MID_SHARE", share)
        monkeypatch.setattr(level2stage, "SIDES", sides)
        state = stage.step(state, step)
    assert len(seen) == 3
    shapes, decided = zip(*seen, strict=True)
    # The steps did bring other numbers of decisions, or the test would show nothing.
    assert len(set(decided)) > 1
    assert shapes[0] == shapes[1] == shapes[2]
    assert real._cache_size() == 1
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(jax.device_get(state.params)))


def _updated(stage: level2stage.Level2Environment, state: Any, rows: list[dict[str, Any]]) -> tuple[Any, Any]:
    """The weights after the update of one training step on `rows`, as `Level2Environment.step` makes it, with its
    numbers."""
    batch = level2stage._one_batch(rows)
    batch["advantage"] = level2stage._normalized(batch["advantage"], batch["alive"])
    params, _, stats, _ = stage._epochs(state.params, state.opt_state, batch)
    shares = level2stage.head_share_counts(batch["actions"], batch["alive"])
    return jax.device_get(params), jax.device_get({**stats, **shares})


def _gradients(stage: level2stage.Level2Environment, params: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The gradients of an update on `rows`, before the optimizer: this one leaves the weights and keeps the gradients
    as its state."""

    def update_fn(updates: Any, state: Any, params: Any = None) -> tuple[Any, Any]:
        del state, params
        return jax.tree.map(lambda x: 0 * x, updates), updates

    keep = optax.with_extra_args_support(
        optax.GradientTransformation(lambda params: jax.tree.map(np.zeros_like, params), update_fn)
    )
    stage.optimizer = keep
    update = jax.jit(stage._epochs_fn)
    batch = level2stage._one_batch(rows)
    batch["advantage"] = level2stage._normalized(batch["advantage"], batch["alive"])
    _, found, _, epochs = update(params, keep.init(params), batch)
    assert int(epochs) >= 1
    leaves = jax.tree_util.tree_leaves_with_path(jax.device_get(found))
    return {jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf in leaves}


def _apart(new: dict[str, Any], old: dict[str, Any]) -> dict[str, float]:
    """How far apart the gradients of each leaf are, as a share of the largest of that leaf."""
    return {n: float(np.abs(new[n] - old[n]).max() / max(np.abs(old[n]).max(), 1e-30)) for n in old}


def test_what_nobody_decided_counts_nowhere_in_an_update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One training step on the rows of every second and seat gives the weights of the step on the decisions alone, the
    shape of before; and no value of a second without a decision, or of a seat without a living bot, changes it."""
    stage = _stage(tmp_path, monkeypatch)
    state = stage.start(None)
    # Plain gradient steps: Adam divides by the size of a gradient, so it makes a last digit of a gradient of almost
    # nothing as large as a real step.
    stage.optimizer = optax.sgd(1e-2)
    state = replace(state, opt_state=stage.optimizer.init(state.params))
    rows = [f for f, _ in stage._rollouts(state, 0, 1.0) if f is not None]
    assert len(rows) == 2
    kept = [np.flatnonzero(np.asarray(f["context"]).any(axis=-1)) for f in rows]
    # Both have seconds that nobody decided in, or the comparison would show nothing.
    assert all(0 < len(k) < len(f["alive"]) for k, f in zip(kept, rows, strict=True))
    before = [{name: value[k] for name, value in f.items()} for k, f in zip(kept, rows, strict=True)]
    weights, numbers = _updated(stage, state, rows)
    old_weights, old_numbers = _updated(stage, state, before)
    first = jax.tree.leaves(jax.device_get(state.params))
    moved = max(np.abs(a - b).max() for a, b in zip(jax.tree.leaves(weights), first, strict=True))
    assert moved > 1e-5
    for name, value in old_numbers.items():
        np.testing.assert_allclose(numbers[name], value, rtol=1e-3, atol=1e-5, err_msg=name)
    for new, old in zip(jax.tree.leaves(weights), jax.tree.leaves(old_weights), strict=True):
        np.testing.assert_allclose(new, old, rtol=0, atol=1e-3 * moved)
    planted = []
    for f in rows:
        dead = ~np.asarray(f["alive"], bool)
        changed = {name: np.array(value) for name, value in f.items()}
        for name in ("advantage", "target", "value", "logp"):
            changed[name][dead] = 50.0
        changed["tokens"][dead] = 3.0
        changed["context"][dead.all(axis=1)] = 3.0
        planted.append(changed)
    same, _ = _updated(stage, state, planted)
    for new, old in zip(jax.tree.leaves(same), jax.tree.leaves(weights), strict=True):
        np.testing.assert_array_equal(new, old)


def test_the_gradients_of_an_update_are_those_of_the_decisions_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before the optimizer, the two shapes differ only by the rounding of sums of other lengths. In single precision
    that is up to 3.4e-5 of a leaf's largest gradient (the attention's queries and keys, whose gradients are a
    thousandth of the others'); in double precision it is 3e-14, so no row of padding is counted."""
    stage = _stage(tmp_path, monkeypatch)
    state = stage.start(None)
    rows = [jax.device_get(f) for f, _ in stage._rollouts(state, 0, 1.0) if f is not None]
    kept = [np.flatnonzero(f["context"].any(axis=-1)) for f in rows]
    assert all(0 < len(k) < len(f["alive"]) for k, f in zip(kept, rows, strict=True))
    before = [{name: value[k] for name, value in f.items()} for k, f in zip(kept, rows, strict=True)]
    params = jax.device_get(state.params)
    single = _apart(_gradients(stage, params, rows), _gradients(stage, params, before))

    def double(tree: Any) -> Any:
        return jax.tree.map(lambda x: np.asarray(x, np.float64) if np.asarray(x).dtype == np.float32 else x, tree)

    with jax.enable_x64(True):
        old = _gradients(stage, double(params), double(before))
        twice = _apart(_gradients(stage, double(params), double(rows)), old)
    print("DTYPES", {str(v.dtype) for v in old.values()})
    for name in sorted(single, key=lambda n: -single[n]):
        largest = np.abs(old[name]).max()
        print(f"APART {name}: single {single[name]:.1e}, double {twice[name]:.1e}, largest {largest:.1e}")
    assert sum(np.abs(v).max() > 0 for v in old.values()) > len(old) // 2
    # The same bias on every key changes no attention, so its gradient is zero and holds nothing but rounding.
    top = max(np.abs(v).max() for v in old.values())
    nothing = {n for n, v in old.items() if 0 < np.abs(v).max() < 1e-12 * top}
    assert nothing <= {"['params']['MultiHeadDotProductAttention_0']['key']['bias']"}
    assert max(apart for name, apart in twice.items() if name not in nothing) < 1e-10
    # Which way a sum rounds depends on the processor: 5 to 11 rounding steps of the largest gradient were seen.
    assert max(single[n] * np.abs(old[n]).max() for n in old) < 32 * np.finfo(np.float32).eps * top
