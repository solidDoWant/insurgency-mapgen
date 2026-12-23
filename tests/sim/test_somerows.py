"""`for_some` gives what a run for every row gives, whatever number of rows needs the function."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.somerows import PART, for_some

# Not a multiple of the rows that run at a time.
SIZE = 4 * PART + 3


def _far(point: Any, scale: Any, table: Any) -> jax.Array:
    return jnp.sum(table * point) * scale


@pytest.mark.parametrize("count", [0, 1, SIZE // PART, SIZE // PART + 1, SIZE])
def test_the_chosen_rows_get_the_function_and_the_others_the_other_value(count: int) -> None:
    chosen = for_some(_far, -1.0)
    rng = np.random.default_rng(count)
    needed = np.zeros(SIZE, bool)
    needed[rng.choice(SIZE, count, replace=False)] = True
    points, table = rng.normal(size=(SIZE, 3)).astype(np.float32), jnp.asarray([1.0, 2.0, 3.0])

    def one(want: Any, point: Any) -> Any:
        return chosen(want, (point, jnp.float32(2.0)), table)

    found = np.asarray(jax.jit(jax.vmap(one))(jnp.asarray(needed), jnp.asarray(points)))
    np.testing.assert_allclose(found, np.where(needed, points @ np.asarray(table) * 2.0, -1.0), rtol=1e-5)


def test_only_the_needed_rows_run() -> None:
    """The compiled program holds the function for an eighth of the batch alone, in a loop."""

    def one(want: Any, point: Any) -> Any:
        return for_some(_far, 0.0)(want, (point, jnp.float32(1.0)), jnp.ones(3))

    text = str(jax.make_jaxpr(jax.vmap(one))(jnp.zeros(SIZE, bool), jnp.zeros((SIZE, 3))))
    assert "while" in text
    assert f"f32[{SIZE // PART},3]" in text
    assert text.count("mul") == 2


def test_a_shared_argument_that_the_batch_maps_is_refused() -> None:
    with pytest.raises(ValueError, match="same for the whole batch"):
        jax.vmap(lambda t: for_some(_far, 0.0)(True, (jnp.ones(3), jnp.float32(1.0)), t))(jnp.ones((2, 3)))
