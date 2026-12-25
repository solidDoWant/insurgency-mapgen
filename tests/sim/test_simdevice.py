from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.level1env import Level1Env
from mapgen.sim.level2env import Level2Env
from mapgen.sim.simdevice import DEVICE_ENV, KEPT_BYTES, device_choice, on_sim_device, to_device


@pytest.fixture
def entered(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Records the device each `jax.default_device` context is entered with."""
    log: list[Any] = []

    @contextmanager
    def fake(device: Any) -> Any:
        log.append(device)
        yield

    monkeypatch.setattr(jax, "default_device", fake)
    return log


def test_device_defaults_to_jax_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DEVICE_ENV, raising=False)
    assert device_choice() == "default"


def test_device_override_and_bad_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DEVICE_ENV, "cpu")
    assert device_choice() == "cpu"
    monkeypatch.setenv(DEVICE_ENV, "default")
    assert device_choice() == "default"
    monkeypatch.setenv(DEVICE_ENV, "tpu")
    with pytest.raises(ValueError, match=DEVICE_ENV):
        device_choice()


def test_decorated_methods_use_jax_default_when_unset(monkeypatch: pytest.MonkeyPatch, entered: list[Any]) -> None:
    monkeypatch.delenv(DEVICE_ENV, raising=False)

    @on_sim_device
    class Thing:
        def __init__(self) -> None:
            self.made = 1

        def work(self, x: int) -> int:
            return x + 1

        @staticmethod
        def plain(x: int) -> int:
            return x * 2

    thing = Thing()
    assert thing.work(1) == 2
    assert Thing.plain(3) == 6
    assert entered == []


def test_cpu_override_pins_decorated_methods_to_cpu(monkeypatch: pytest.MonkeyPatch, entered: list[Any]) -> None:
    monkeypatch.setenv(DEVICE_ENV, "cpu")

    @on_sim_device
    class Thing:
        def __init__(self) -> None:
            self.made = 1

        def work(self, x: int) -> int:
            return x + 1

    assert Thing().work(1) == 2
    assert entered == [jax.devices("cpu")[0]] * 2  # __init__ and work


def test_override_leaves_the_jax_default(monkeypatch: pytest.MonkeyPatch, entered: list[Any]) -> None:
    monkeypatch.setenv(DEVICE_ENV, "default")

    @on_sim_device
    class Thing:
        def work(self) -> int:
            return 1

    assert Thing().work() == 1
    assert entered == []


@pytest.mark.parametrize("env", [Level1Env, Level2Env])
def test_level_envs_are_wrapped(env: type, monkeypatch: pytest.MonkeyPatch, entered: list[Any]) -> None:
    monkeypatch.delenv(DEVICE_ENV, raising=False)
    # `step` is the call that dominates a team exam; it must enter the CPU device context.
    assert env.step.__wrapped__ is not None  # ty: ignore[missing-attribute]
    assert env.__init__.__wrapped__ is not None  # ty: ignore[missing-attribute]


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64, np.bool_])
def test_an_array_put_on_the_device_is_the_one_jax_makes_and_later_writes_do_not_reach_it(dtype: Any) -> None:
    host = np.array([[0, 1, 0], [1, 1, 0]], dtype)
    plain, kept = jnp.asarray(host), to_device(host)
    assert (kept.dtype, kept.shape, kept.weak_type) == (plain.dtype, plain.shape, plain.weak_type)
    np.testing.assert_array_equal(kept, plain)
    host[0, 0] = 1
    np.testing.assert_array_equal(kept, plain)
    np.testing.assert_array_equal(to_device(host), host)


def test_small_arrays_of_the_same_content_share_one_device_array() -> None:
    zeros = np.zeros((2, 3), np.float32)
    assert to_device(zeros) is to_device(zeros.copy())
    # The same bytes in another shape or type are another array.
    assert to_device(zeros.reshape(3, 2)).shape == (3, 2)
    assert to_device(np.zeros((2, 3), np.int32)).dtype == jnp.int32
    large = np.zeros(KEPT_BYTES, np.float32)
    assert to_device(large) is not to_device(large)
