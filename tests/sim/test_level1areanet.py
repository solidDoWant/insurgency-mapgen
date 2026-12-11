"""The level-1 area network: a masked, permutation-equivariant reading of the area set."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.areafeatures import FEATURES
from mapgen.sim.level1areanet import MASKED, AreaNet

ROWS, FLAT = 6, 5


def _inputs(seed: int = 0) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    rng = np.random.default_rng(seed)
    areas = rng.normal(size=(2, 3, ROWS, len(FEATURES))).astype(np.float32)
    mask = np.ones((2, 3, ROWS), bool)
    mask[:, :, 4:] = False
    areas[~mask] = 0.0
    return jnp.asarray(areas), jnp.asarray(mask), jnp.asarray(rng.normal(size=(2, 3, FLAT)).astype(np.float32))


def _init(areas: jnp.ndarray, mask: jnp.ndarray, flat: jnp.ndarray) -> tuple[AreaNet, Any]:
    net = AreaNet()
    return net, net.init(jax.random.PRNGKey(0), areas, mask, flat)


def test_the_net_scores_every_row_and_values_every_learner() -> None:
    areas, mask, flat = _inputs()
    net, params = _init(areas, mask, flat)
    scores, value = net.apply(params, areas, mask, flat)
    scores, value = jnp.asarray(scores), jnp.asarray(value)
    assert scores.shape == (2, 3, ROWS)
    assert value.shape == (2, 3)
    assert np.isfinite(np.asarray(value)).all()
    assert (np.asarray(scores)[~np.asarray(mask)] == MASKED).all()
    assert (np.asarray(scores)[np.asarray(mask)] > MASKED).all()


def test_what_a_masked_row_holds_does_not_change_the_scores() -> None:
    areas, mask, flat = _inputs()
    net, params = _init(areas, mask, flat)
    noisy = jnp.where(mask[..., None], areas, 7.0)
    a, va = net.apply(params, areas, mask, flat)
    b, vb = net.apply(params, noisy, mask, flat)
    assert np.allclose(np.asarray(a), np.asarray(b), atol=1e-5)
    assert np.allclose(np.asarray(va), np.asarray(vb), atol=1e-5)


def test_the_scores_follow_the_rows_when_the_rows_are_reordered() -> None:
    areas, mask, flat = _inputs()
    net, params = _init(areas, mask, flat)
    order = jnp.asarray([2, 0, 3, 1, 4, 5])
    base, value = net.apply(params, areas, mask, flat)
    moved, moved_value = net.apply(params, areas[:, :, order], mask[:, :, order], flat)
    assert np.allclose(np.asarray(moved), np.asarray(base)[:, :, np.asarray(order)], atol=1e-5)
    assert np.allclose(np.asarray(value), np.asarray(moved_value), atol=1e-5)


def test_a_learner_with_no_rows_still_gives_finite_output() -> None:
    areas, mask, flat = _inputs()
    mask = jnp.zeros_like(mask)
    net, params = _init(areas, mask, flat)
    scores, value = net.apply(params, jnp.zeros_like(areas), mask, flat)
    assert np.isfinite(np.asarray(value)).all()
    assert (np.asarray(scores) == MASKED).all()


def test_the_parameters_stay_far_inside_a_few_million() -> None:
    areas, mask, flat = _inputs()
    _, params = _init(areas, mask, flat)
    count = sum(int(np.prod(p.shape)) for p in jax.tree_util.tree_leaves(params))
    assert 10_000 < count < 300_000
