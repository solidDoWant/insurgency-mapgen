"""The worker's idle exit, on a fake clock."""

from __future__ import annotations

import asyncio

from mapgen.build.worker import IDLE_CHECK_SECONDS, IdleTracker, idle_exit_after, stop_when_idle


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_default_is_five_minutes_and_the_variable_overrides_it() -> None:
    assert idle_exit_after({}) == 300.0
    assert idle_exit_after({"MAPGEN_WORKER_IDLE_EXIT_AFTER": "42"}) == 42.0


def test_idle_expires_at_exactly_the_limit() -> None:
    clock = Clock()
    tracker = IdleTracker(300, clock)
    clock.now = 299.9
    assert not tracker.expired()
    clock.now = 300
    assert tracker.expired()


def test_a_running_activity_keeps_the_worker_alive_and_restarts_the_count_when_it_ends() -> None:
    clock = Clock()
    tracker = IdleTracker(300, clock)
    tracker.started()
    clock.now = 10_000
    assert not tracker.expired()
    tracker.finished()
    clock.now = 10_299
    assert not tracker.expired()
    clock.now = 10_300
    assert tracker.expired()


def test_zero_turns_the_idle_exit_off() -> None:
    clock = Clock()
    tracker = IdleTracker(0, clock)
    clock.now = 10**9
    assert not tracker.expired()


def test_the_watcher_stops_the_worker_once_idle_without_real_waiting() -> None:
    clock = Clock()
    tracker = IdleTracker(300, clock)
    stopped: list[float] = []

    async def sleep(seconds: float) -> None:
        assert seconds == IDLE_CHECK_SECONDS
        clock.now += seconds

    async def stop() -> None:
        stopped.append(clock.now)

    asyncio.run(stop_when_idle(tracker, stop, sleep))
    assert stopped == [300.0]


def test_the_worker_does_not_shut_down_while_an_activity_runs_and_does_once_it_ends() -> None:
    stops: list[str] = []
    clock = Clock()
    tracker = IdleTracker(300, clock, on_first_finish=lambda: stops.append("stop"))
    tracker.started()
    clock.now = 7000  # longer than the graceful shutdown timeout
    assert stops == []
    assert not tracker.expired()
    tracker.finished()
    assert stops == ["stop"]
    tracker.started()
    tracker.finished()
    assert stops == ["stop"]


def test_a_worker_that_never_gets_an_activity_still_exits_when_idle() -> None:
    clock = Clock()
    stops: list[str] = []
    tracker = IdleTracker(300, clock, on_first_finish=lambda: stops.append("stop"))
    clock.now = 300
    assert tracker.expired()
    assert stops == []
