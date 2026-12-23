"""A worker that dies (in CI: out of its stage's memory) costs the test that it was running, and no other.

pytest-xdist's `--dist loadgroup` scheduler cannot do that by itself: it gives a replacement worker a single unit of
work, a worker starts a test only once it knows the next one, and so the run waits until the stage's hang guard. It
also queues the test that killed the worker again. What a dead worker had started (the trainers' pools) lives on and
keeps its memory, so that is ended too.
"""

from __future__ import annotations

import contextlib
import os
import signal
from pathlib import Path
from typing import Any

import pytest


def started_by(run: str, worker: str) -> list[int]:
    """The processes that `worker` of the test run `run` started, by the environment that they got from it."""
    marks = {f"PYTEST_XDIST_TESTRUNUID={run}".encode(), f"PYTEST_XDIST_WORKER={worker}".encode()}
    found = []
    for entry in Path("/proc").glob("[0-9]*"):
        with contextlib.suppress(OSError):
            if marks <= set((entry / "environ").read_bytes().split(b"\0")):
                found.append(int(entry.name))
    return found


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: Any, error: object) -> None:
    if not error:
        return
    for pid in started_by(node.workerinput["testrunuid"], node.workerinput["workerid"]):
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_make_scheduler(config: pytest.Config, log: Any) -> Any:
    if config.getoption("dist") != "loadgroup":
        return None
    from xdist.scheduler import LoadGroupScheduling  # noqa: PLC0415 - a run without xdist has no such module

    class Recovering(LoadGroupScheduling):
        def remove_node(self, node: Any) -> str | None:
            workload = self.assigned_work.pop(node)
            crashed = None
            for scope, unit in workload.items():
                left = [nodeid for nodeid, done in unit.items() if not done]
                if left and crashed is None:
                    # It is reported as failed: playing it again would take the next worker down too.
                    crashed = left.pop(0)
                    unit[crashed] = True
                if left:
                    self.workqueue[scope] = unit
            for other in self.assigned_work:
                self._reschedule(other)
            return crashed

        def schedule(self) -> None:
            if self.collection is None:
                super().schedule()
                return
            # A replacement worker: it needs a second test to start the first one, or the word that none follows.
            for node in self.nodes:
                while self.workqueue and not node.shutting_down and self._pending_of(self.assigned_work[node]) < 2:
                    self._assign_work_unit(node)
                if not self.workqueue and not node.shutting_down:
                    node.shutdown()

    return Recovering(config, log)
