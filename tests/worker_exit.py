"""Ends an xdist worker as soon as it has reported its results.

A JAX or XLA thread that never stops keeps a worker process alive at interpreter exit (the
interpreter joins every non-daemon thread), and the controller waits for that exit without a limit:
a stage whose tests all passed then runs until its hang guard. The controller already holds the
worker's results when `pytest_unconfigure` runs, so the worker leaves at once.
"""

import os
import sys

import pytest


def pytest_unconfigure(config: pytest.Config) -> None:
    if not hasattr(config, "workerinput"):
        return
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
