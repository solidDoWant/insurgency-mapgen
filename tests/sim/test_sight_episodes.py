"""Episodes must show the target for part of the episode, and the hit measures count only the steps in sight."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import aimexam, level0env, positionalexam
from mapgen.sim.level0env import MIN_SIGHT_SHARE, Level0Config, StepInfo
from mapgen.sim.level0exam import exam_config
from mapgen.sim.regions import SIGHT_GRID, Region

G = SIGHT_GRID
CENTERS = np.array([[0, 0, 0], [300, 0, 0], [600, 0, 0], [900, 0, 0]], np.float32)
BOUNDS = np.array([[-20, -20, 20, 20], [280, -20, 320, 20], [580, -20, 620, 20], [880, -20, 920, 20]], np.float32)


def _region(name: str, open_sight: bool) -> Region:
    """A corridor of four areas; either every area sees every other, or walls hide each from all (itself too)."""
    sight = np.full((4, 4, G, G), open_sight, np.bool_)
    return Region(
        name,
        0,
        (0, 1, 2, 3),
        CENTERS,
        ((1,), (0, 2), (1, 3), (2,)),
        np.full((4, 4), open_sight, np.bool_),
        bounds=BOUNDS,
        sight=sight,
    )


def _config(*regions: Region, **changes: object) -> Level0Config:
    config = Level0Config(batch=32, episode_seconds=3.0, fixed_maps=regions)
    return replace(config, **changes)  # type: ignore[arg-type]


# One map where the walls hide everything and an open one, and no rule about sight.
WITHOUT_THE_RULE = _config(_region("a_walled", False), _region("b_open", True))


def test_a_setup_with_a_wall_between_the_route_and_the_target_has_no_sight_share_and_an_open_one_has_all() -> None:
    state, _ = level0env.reset(jax.random.key(4), WITHOUT_THE_RULE)
    share, played = np.asarray(level0env.sight_share(state)), np.asarray(state.map_id)
    assert set(played.tolist()) == {0, 1}
    assert (share[played == 0] == 0.0).all()
    assert (share[played == 1] == 1.0).all()


def test_rejected_setups_are_drawn_again_and_counted_per_map() -> None:
    config = _config(_region("a_walled", False), _region("b_open", True), min_sight_share=MIN_SIGHT_SHARE)
    state, _ = level0env.reset(jax.random.key(4), config)
    setups = level0env.reset_setups(jax.random.key(4), config)
    assert int(np.sum(setups.unmet)) == 0
    assert (np.asarray(state.map_id) == 1).all()
    assert int(setups.rejected[0]) > 0
    assert int(setups.rejected[1]) == 0
    assert int(np.sum(setups.kept)) == config.batch
    assert (np.asarray(level0env.sight_share(state)) >= MIN_SIGHT_SHARE).all()


def test_a_config_without_the_rule_keeps_every_setup() -> None:
    setups = level0env.reset_setups(jax.random.key(4), WITHOUT_THE_RULE)
    assert int(np.sum(setups.rejected)) == 0
    assert int(np.sum(setups.kept)) == WITHOUT_THE_RULE.batch


def _flags(*values: bool) -> jax.Array:
    return jnp.asarray(values, jnp.bool_)[:, None]


def test_the_hit_rate_in_sight_ignores_the_steps_with_the_target_out_of_sight() -> None:
    # 4 steps x 1 episode: counted in steps 1-3, in sight in steps 1 and 2, hits in steps 0 and 1 and 3.
    zero = jnp.zeros((4, 1))
    info = StepInfo(
        zero,
        _flags(True, True, False, True),
        _flags(False, True, True, True),
        _flags(False, False, False, False),
        _flags(False, False, False, False),
        _flags(False, False, False, False),
        jnp.zeros((4, 1), jnp.int32),
        jnp.zeros((4, 1), jnp.int32),
        _flags(True, True, True, False),
    )
    out = level0env.sight_scores(info, 0.5)
    assert out["hit_rate_in_sight"] == 0.5  # 1 hit in 2 counted steps in sight
    assert out["hits_per_visible_second"] == 1.0  # 1 hit in 1.0 s
    assert out["sight_share"] == 2 / 3


def test_the_exam_keeps_no_rejected_setup_and_reports_how_many_it_drew_again() -> None:
    training = _config(
        _region("a_walled", False), _region("b_open", True), reward_weights={"path_error": 0.0, "hit": 1.0}
    )
    exam = aimexam.aim_config(exam_config(training, "mixed", 32))
    kinds = jnp.full(32, aimexam.KINDS.index("static"), jnp.int32)
    counts = aimexam.setup_counts(7, exam, kinds)
    assert counts["setups_unmet"] == 0.0
    assert counts["setups_rejected"] > 0.0
    state, _ = aimexam.reset_kinds(jax.random.split(jax.random.key(7))[0], exam, kinds)
    assert (np.asarray(level0env.sight_share(state)) >= MIN_SIGHT_SHARE).all()
    scored = aimexam.kind_scores(level0env.scripted_policy, exam, 7, "static")
    assert scored["setups_rejected"] == counts["setups_rejected"]
    assert "hit_rate_in_sight" in scored


def test_the_scripted_positional_controller_does_not_read_the_true_target_position() -> None:
    config = positionalexam.positional_config(_config(_region("open", True)))
    kinds = jnp.zeros(config.batch, jnp.int32)
    _, obs = positionalexam.reset_kinds(jax.random.key(3), config, kinds)
    moved = obs._replace(target_position=obs.target_position + jnp.asarray([0.0, 500.0, 0.0]))
    key = jax.random.key(0)
    a = positionalexam.scripted_positional(obs, key)
    b = positionalexam.scripted_positional(moved, key)
    assert all(
        np.array_equal(x, y, equal_nan=True) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)
    )


def test_a_positional_setup_whose_target_cannot_see_the_opening_is_rejected() -> None:
    walled = _config(_region("walled", False))
    opened = _config(_region("open", True))
    kinds = jnp.zeros(32, jnp.int32)
    state, _ = positionalexam.reset_kinds(jax.random.key(2), positionalexam.positional_config(walled), kinds)
    assert not np.asarray(positionalexam.peekable(state)).any()
    state, _ = positionalexam.reset_kinds(jax.random.key(2), positionalexam.positional_config(opened), kinds)
    assert np.asarray(positionalexam.peekable(state)).all()
