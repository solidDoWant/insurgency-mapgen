from __future__ import annotations

from collections.abc import Iterator

import pytest

from mapgen.sim.examcache import clear_shared_scores
from tests.sim import servers

# Before a test module imports the environments, which take the function by its name.
servers.install()


@pytest.fixture(autouse=True, scope="module")
def _server_of_the_module(request: pytest.FixtureRequest) -> Iterator[None]:
    """For environments that a fixture of the module builds: they follow the marker of the module."""
    with servers.drawn_servers(request.node.get_closest_marker("drawn_server") is not None):
        yield


@pytest.fixture(autouse=True)
def _server_of_the_test(request: pytest.FixtureRequest, _server_of_the_module: None) -> Iterator[None]:
    with servers.drawn_servers(request.node.get_closest_marker("drawn_server") is not None):
        yield


@pytest.fixture(autouse=True)
def forget_shared_scripted_scores() -> Iterator[None]:
    """Each test plays its own scripted references: tests on one worker never reuse another test's scores."""
    clear_shared_scores()
    yield
    clear_shared_scores()
