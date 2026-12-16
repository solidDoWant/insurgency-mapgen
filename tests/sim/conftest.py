from __future__ import annotations

from collections.abc import Iterator

import pytest

from mapgen.sim.examcache import clear_shared_scores


@pytest.fixture(autouse=True)
def forget_shared_scripted_scores() -> Iterator[None]:
    """Each test plays its own scripted references: tests on one worker never reuse another test's scores."""
    clear_shared_scores()
    yield
    clear_shared_scores()
