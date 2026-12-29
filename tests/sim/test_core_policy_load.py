"""A model that core saved loads for the game with its own values, or it is refused with the reason."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.build.core_policy import LOWER_DIR, CoreModelError, load_core_model
from mapgen.sim.core import train_runner
from mapgen.sim.core.adapters import FLAT_ACTION_DIM
from mapgen.sim.core.checkpoint import META_NAME, compute_checkpoint_digest, load_core_policy
from mapgen.sim.core.hierarchy import eval_frozen_policy_single
from mapgen.sim.core.map_bridge import MapSpec, map_spec_from_simmap
from mapgen.sim.core.train_runner import CoreLevel, _build_checkpoint_extra_meta
from mapgen.sim.rl_trainer_core import ActionDistMode, RecurrentActorCritic, TrainerConfig
from tests.sim.test_core_map_bridge import _corridor_simmap
from tests.sim.test_core_policy import ENV, L0_WIDTH, PICKUP, PLAIN, RAYS, WIDTH, save_model


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save_model(tmp_path_factory.mktemp("model") / "latest")


@pytest.fixture(scope="module")
def spec() -> MapSpec:
    return map_spec_from_simmap(replace(_corridor_simmap(), doors=()), num_agents=4, num_rays=RAYS)


def test_the_values_that_core_writes_are_read(tmp_path: Path, spec: MapSpec) -> None:
    extra = _build_checkpoint_extra_meta([spec], stride=4, max_ticks=1200)
    own = load_core_model(save_model(tmp_path / "own", {**extra, "dt": 0.05}))
    assert (own.dt, own.stride, own.max_ticks, own.rays) == (0.05, 4, 1200, RAYS)


def test_a_beta_model_loads_only_with_a_layout(tmp_path: Path, spec: MapSpec) -> None:
    with pytest.raises(CoreModelError, match="beta"):
        load_core_model(save_model(tmp_path / "old", dist="beta"))
    extra = _build_checkpoint_extra_meta([spec], stride=4, max_ticks=1200)
    model = load_core_model(save_model(tmp_path / "new", extra, "beta"))
    # The trainer samples from -1..1 and the loaded model answers there too.
    assert RecurrentActorCritic.from_spec(ENV, TrainerConfig(action_dist="beta")).beta_signed
    actions, _, raw = model.policy.act_fn(jnp.linspace(-3.0, 3.0, 4 * WIDTH).reshape(4, WIDTH))
    assert raw.shape == (4, 2 * FLAT_ACTION_DIM)
    assert float(actions.min()) < 0.0 < float(actions.max())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m: m.update(schema_version=99), "schema_version"),
        (lambda m: m.update(level="level7"), "level7"),
        (lambda m: m.update(level="level2"), "commands a team"),
        (lambda m: m.update(extra_meta={"commander_mode": True}), "commands a team"),
        (lambda m: m.update(extra_meta={"action_space": "commander_orders"}), "commands a team"),
        (lambda m: m.update(extra_meta={"action_space": "other"}), "action_space is 'other'"),
        (lambda m: m.update(extra_meta={"lower_checkpoint": "/runs/l0/latest"}), "Copy the level-0 model to"),
        (lambda m: m.update(obs_dim=WIDTH + 7), "inputs"),
        (lambda m: m.update(action_dim=FLAT_ACTION_DIM + 1), "pi_log_std|outputs"),
        (lambda m: m["config"].update(num_rays=32), "inputs"),
        (lambda m: m.update(extra_meta={"obs_layout_version": 99}), "layout"),
        (lambda m: m.update(extra_meta={"dt": 0}), "dt"),
    ],
)
def test_a_model_that_does_not_fit_is_refused(
    saved: Path, tmp_path: Path, change: Callable[[dict[str, Any]], None], message: str
) -> None:
    for file in saved.iterdir():
        (tmp_path / file.name).write_bytes(file.read_bytes())
    meta = json.loads((saved / META_NAME).read_text())
    change(meta)
    (tmp_path / META_NAME).write_text(json.dumps(meta))
    with pytest.raises(CoreModelError, match=message):
        load_core_model(tmp_path)


@pytest.mark.parametrize("dist", ["tanh_gaussian", "beta"])
@pytest.mark.parametrize("sizes", [PLAIN, PICKUP], ids=["plain", "pick-up orders"])
@pytest.mark.parametrize("below", [False, True], ids=["alone", "lower"])
def test_a_level_0_model_acts_as_in_core(
    tmp_path: Path,
    spec: MapSpec,
    caplog: pytest.LogCaptureFixture,
    *,
    dist: ActionDistMode,
    sizes: tuple[int, int],
    below: bool,
) -> None:
    folder = tmp_path / LOWER_DIR if below else tmp_path
    if below:
        save_model(tmp_path, {"lower_checkpoint": "/runs/l0/latest"})
    save_model(folder, _build_checkpoint_extra_meta([spec], stride=1, max_ticks=1200), dist, "level0", sizes=sizes)
    loaded = load_core_model(tmp_path)
    model = loaded.lower if below else loaded
    assert model is not None
    assert caplog.text.count("pick-up output is not carried out") == (sizes == PICKUP)

    seen = jax.random.normal(jax.random.key(2), (4, L0_WIDTH))
    hidden = jax.random.normal(jax.random.key(3), (4, 8))
    fresh = jnp.asarray([True, False, False, True])
    actions, after, _ = model.policy.act_fn(seen, hidden, prev_done=fresh)
    # Core's own function fills in the missing order, and its environment reads only the first actions as movement.
    wanted, wanted_after = eval_frozen_policy_single(load_core_policy(folder), seen, hidden, fresh)
    assert wanted.shape == (4, sizes[1])
    assert actions.shape == (4, FLAT_ACTION_DIM)
    np.testing.assert_allclose(actions, wanted[:, :FLAT_ACTION_DIM], atol=1e-6)
    np.testing.assert_allclose(after, wanted_after, atol=1e-6)


@pytest.mark.parametrize(
    ("level", "sizes", "message"),
    [
        ("level0", (PICKUP[0], PLAIN[1]), f"outputs, expected {PICKUP[1]} for its"),
        ("level0", (PLAIN[0], PICKUP[1]), f"outputs, expected {PLAIN[1]} for its"),
        ("level0", (WIDTH + 1, PLAIN[1]), "inputs, expected"),
        ("level1", PICKUP, "inputs, expected .* for level1"),
    ],
)
def test_a_model_with_half_of_the_pickup_orders_is_refused(
    tmp_path: Path, level: CoreLevel, sizes: tuple[int, int], message: str
) -> None:
    with pytest.raises(CoreModelError, match=message):
        load_core_model(save_model(tmp_path / "latest", level=level, sizes=sizes))


def test_a_commander_that_core_saves_is_refused(tmp_path: Path, spec: MapSpec) -> None:
    extra = _build_checkpoint_extra_meta([spec], stride=10, max_ticks=1200, level="level2")
    with pytest.raises(CoreModelError, match="commands a team"):
        load_core_model(save_model(tmp_path / "latest", extra, level="level2"))


def test_a_level_0_model_with_a_lower_checkpoint_is_refused(tmp_path: Path) -> None:
    with pytest.raises(CoreModelError, match="only level 1 has"):
        load_core_model(save_model(tmp_path / "l0_lower", {"lower_checkpoint": "/runs/l0"}, level="level0"))


@pytest.mark.parametrize(
    ("level", "extra", "message"),
    [("level1", {}, "expected level0"), ("level0", {"dt": 0.05}, r"ticks of 0\.05 s")],
)
def test_a_lower_model_that_does_not_fit_is_refused(
    tmp_path: Path, level: CoreLevel, extra: dict[str, Any], message: str
) -> None:
    folder = save_model(tmp_path / "latest", {"lower_checkpoint": "/runs/l0/latest"})
    save_model(folder / LOWER_DIR, extra, level=level)
    with pytest.raises(CoreModelError, match=message):
        load_core_model(folder)


def test_a_lower_model_of_another_training_is_refused(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    trained = save_model(tmp_path / "l0", level="level0", seed=1)
    named = {"lower_checkpoint": str(trained), "lower_checkpoint_digest": compute_checkpoint_digest(trained)}
    folder = save_model(tmp_path / "latest", named)
    shutil.copytree(trained, folder / LOWER_DIR)
    load_core_model(folder)
    assert "digest" not in caplog.text
    # It has the same shape and settings, only other weights.
    save_model(folder / LOWER_DIR, level="level0", seed=2)
    with pytest.raises(CoreModelError, match=f"lower is not the level-0 model .* {named['lower_checkpoint_digest']}"):
        load_core_model(folder)
    older = save_model(tmp_path / "older", {"lower_checkpoint": str(trained)})
    shutil.copytree(trained, older / LOWER_DIR)
    load_core_model(older)
    assert "names no digest of its level-0 model" in caplog.text


def test_core_still_has_the_digest_of_one_map() -> None:
    # Core gives it no public name. `build.core_players` imports it, so without it the brain can't load any model.
    assert callable(getattr(train_runner, "_compute_single_map_digest", None)), (
        "mapgen.sim.core.train_runner._compute_single_map_digest is gone. mapgen.build.core_players checks the map "
        "files of a model with it: import core's new function there"
    )
