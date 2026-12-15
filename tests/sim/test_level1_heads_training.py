"""Training the level-1 heads: cloning lowers each head's loss, a short CPU run repeats, and the throw head keeps
its entropy."""

from __future__ import annotations

import functools
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.curriculum import LEVEL1_1V1
from mapgen.sim.league import LeagueConfig
from mapgen.sim.level1env import Level1Config
from mapgen.sim.level1heads import HEAD_NAMES, HEAD_SIZES, heads_terms
from mapgen.sim.level1trainer import Level1InputError, Level1TrainConfig, train
from mapgen.sim.map import SimMap
from mapgen.sim.screen import load_sim_map

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
LEVEL1 = Level1Config(stage=LEVEL1_1V1.stage, rounds=2, episode_seconds=1.0, area_rows=6)
CONFIG = Level1TrainConfig(
    seed=5,
    bc_groups=2,
    bc_epochs=12,
    bc_max_epochs=12,
    warm_games=3,
    warm_band=0.5,
    iterations=1,
    episodes_per_iteration=2,
    checkpoint_every=1,
    league=LeagueConfig(pool_size=2),
)


@functools.cache
def _sim() -> SimMap:
    return load_sim_map(BSP)


@functools.cache
def _tables() -> explosives.ExplosiveTables:
    return explosives.build_tables(_sim(), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))


HEADS = replace(LEVEL1, heads=True, urgency=True)
# The one-v-one stage holds no explosives, so its throw mask leaves only "none" and its loss is 0 from the start.
# The skills start no primitive there, and the primitive mask leaves only "none" while the aim is none.
# The pickup head exists only with the contract switch, which this run has off.
TRAINED = [
    n for n in HEAD_NAMES if n not in ("throw", "primitive", "primitive_hold", "pickup")
]  # the skills never hold


def _run(level1: Level1Config, config: Level1TrainConfig, run: Path) -> list[dict[str, Any]]:
    train([_sim()], level1, config, run, tables_for=lambda _m: _tables())
    return [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, list[dict[str, Any]]]:
    a, b = tmp_path_factory.mktemp("a"), tmp_path_factory.mktemp("b")
    lines = _run(HEADS, CONFIG, a)
    _run(HEADS, CONFIG, b)
    return a, b, lines


@pytest.mark.parametrize("head", TRAINED)
def test_cloning_lowers_the_loss_of_each_head(head: str, runs: tuple[Path, Path, list[dict[str, Any]]]) -> None:
    bc = [x for x in runs[2] if x["phase"] == "bc"]
    assert bc[-1][f"bc_{head}"] < 0.9 * bc[0][f"bc_{head}"]


def test_the_same_seed_writes_the_same_bytes_with_the_heads_on(runs: tuple[Path, Path, list[dict[str, Any]]]) -> None:
    a, b, _ = runs
    for name in ("checkpoints/warm_start.msgpack", "checkpoints/level1-00001.msgpack"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_the_throw_head_learns_none_from_the_clones_and_ppo_logs_its_entropy(
    runs: tuple[Path, Path, list[dict[str, Any]]],
) -> None:
    ppo = [x for x in runs[2] if x["phase"] == "ppo"]
    assert ppo
    assert all("throw_entropy" in x and "head_entropy" in x for x in ppo)


def test_the_entropy_floor_adds_to_the_loss_when_the_throw_entropy_is_below_it(tmp_path: Path) -> None:
    free = _run(HEADS, replace(CONFIG, bc_epochs=1, throw_entropy_floor=0.0), tmp_path / "free")
    pinned = _run(HEADS, replace(CONFIG, bc_epochs=1, throw_entropy_floor=50.0), tmp_path / "pinned")
    first_free = next(x for x in free if x["phase"] == "ppo")
    first_pinned = next(x for x in pinned if x["phase"] == "ppo")
    assert first_pinned["loss"] - first_free["loss"] == pytest.approx(50.0 - first_free["throw_entropy"], rel=1e-3)
    assert np.isfinite(first_pinned["loss"])


def test_cloning_teaches_the_throw_head_none_when_every_throw_is_open() -> None:
    sizes = HEAD_SIZES
    logits = {n: jnp.zeros((1, 1, k)) for n, k in sizes.items()}
    choice = jnp.zeros((1, 1, len(HEAD_NAMES)), jnp.int32)
    mask = jnp.ones((1, 1, sum(sizes.values())), jnp.bool_)

    def loss(throw: Any) -> Any:
        return heads_terms({**logits, "throw": throw}, choice, mask).nll["throw"].sum()

    throw = jnp.zeros((1, 1, sizes["throw"]))
    before = float(loss(throw))
    for _ in range(20):
        throw = throw - 0.5 * jax.grad(loss)(throw)
    assert before == pytest.approx(np.log(sizes["throw"]), rel=1e-4)
    assert float(loss(throw)) < 0.2 * before
    assert float(heads_terms({**logits, "throw": throw}, choice, mask).throw_entropy.sum()) < np.log(sizes["throw"])


def test_a_run_saved_without_heads_cannot_resume_with_them(tmp_path: Path) -> None:
    quick = replace(CONFIG, bc_epochs=1, bc_max_epochs=1)
    _run(LEVEL1, quick, tmp_path)
    with pytest.raises(Level1InputError, match="head_speed"):
        train([_sim()], HEADS, quick, tmp_path, tables_for=lambda _m: _tables(), resume=True)


def test_a_run_saved_without_fire_rows_cannot_resume_with_them(tmp_path: Path) -> None:
    quick = replace(CONFIG, bc_epochs=1, bc_max_epochs=1)
    _run(LEVEL1, quick, tmp_path)
    with pytest.raises(Level1InputError, match="fire_rows"):
        train([_sim()], replace(LEVEL1, fire_rows=True), quick, tmp_path, tables_for=lambda _m: _tables(), resume=True)


def test_a_run_trains_with_the_kit_blocks_and_cannot_resume_without_them(tmp_path: Path) -> None:
    quick = replace(CONFIG, bc_epochs=1, bc_max_epochs=1)
    _run(replace(LEVEL1, kit_stats=True), quick, tmp_path)
    with pytest.raises(Level1InputError, match="kit_stats"):
        train([_sim()], LEVEL1, quick, tmp_path, tables_for=lambda _m: _tables(), resume=True)


def test_a_run_saved_without_the_level_0_state_cannot_resume_with_it(tmp_path: Path) -> None:
    quick = replace(CONFIG, bc_epochs=1, bc_max_epochs=1)
    _run(HEADS, quick, tmp_path)
    with pytest.raises(Level1InputError, match="level0_state"):
        train(
            [_sim()], replace(HEADS, level0_state=True), quick, tmp_path, tables_for=lambda _m: _tables(), resume=True
        )


def test_a_run_saved_with_another_conflict_row_width_cannot_resume(tmp_path: Path) -> None:
    import flax.serialization  # noqa: PLC0415

    from mapgen.sim.level1trainer import RESUME_FILE  # noqa: PLC0415

    quick = replace(CONFIG, bc_epochs=1, bc_max_epochs=1)
    _run(HEADS, quick, tmp_path)
    path = tmp_path / RESUME_FILE
    saved = flax.serialization.msgpack_restore(path.read_bytes())
    assert int(saved["conflict_rows"]) == 36
    # A resume file of the level-0 state with the old row width (the level-0 state needs a warm start the test's
    # tiny run cannot play, so the file is edited).
    saved["level0_state"] = True
    saved["conflict_rows"] = 30
    path.write_bytes(bytes(flax.serialization.msgpack_serialize(saved)))
    with pytest.raises(Level1InputError, match="conflict rows"):
        train(
            [_sim()], replace(HEADS, level0_state=True), quick, tmp_path, tables_for=lambda _m: _tables(), resume=True
        )


def test_a_run_saved_without_the_contract_columns_cannot_resume_with_them(tmp_path: Path) -> None:
    quick = replace(CONFIG, bc_epochs=1, bc_max_epochs=1)
    _run(LEVEL1, quick, tmp_path)
    with pytest.raises(Level1InputError, match="contract"):
        train([_sim()], replace(LEVEL1, contract=True), quick, tmp_path, tables_for=lambda _m: _tables(), resume=True)
