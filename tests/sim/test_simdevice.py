from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import jax
import pytest

from mapgen.sim.level1env import Level1Env
from mapgen.sim.level2env import Level2Env
from mapgen.sim.simdevice import DEVICE_ENV, device_choice, on_sim_device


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


def test_device_defaults_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DEVICE_ENV, raising=False)
    assert device_choice() == "cpu"


def test_device_override_and_bad_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DEVICE_ENV, "default")
    assert device_choice() == "default"
    monkeypatch.setenv(DEVICE_ENV, "tpu")
    with pytest.raises(ValueError, match=DEVICE_ENV):
        device_choice()


def test_decorated_methods_run_on_the_cpu_device_by_default(
    monkeypatch: pytest.MonkeyPatch, entered: list[Any]
) -> None:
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
    assert entered == [jax.devices("cpu")[0]] * 2  # __init__ and work; the static method is left alone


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
