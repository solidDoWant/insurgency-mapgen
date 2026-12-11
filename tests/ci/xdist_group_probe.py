"""Run by test_xdist_group.py (not collected by itself): records which worker ran each test."""

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.xdist_group("probe")


@pytest.mark.parametrize("n", range(6))
def test_probe(n: int) -> None:
    with Path(os.environ["XDIST_PROBE_FILE"]).open("a", encoding="utf-8") as out:
        out.write(f"{os.getpid()}\n")
