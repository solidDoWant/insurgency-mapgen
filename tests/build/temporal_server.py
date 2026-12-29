"""Start the Temporal time-skipping test server, retrying when a loaded machine is slow to start it."""

import asyncio
import os

import pytest
from temporalio.testing import WorkflowEnvironment

START_ATTEMPTS = 10
MAX_PAUSE_SECONDS = 5


async def start_test_server() -> WorkflowEnvironment:
    """Start a test server. The SDK gives each start 5 s, which parallel test workers can exceed."""
    server = os.environ.get("MAPGEN_TEMPORAL_TEST_SERVER")
    if not server:
        # Without the pinned binary the SDK would download one at test time.
        pytest.fail("MAPGEN_TEMPORAL_TEST_SERVER is not set; run inside the dev shell (nix develop), which provides it")
    for attempt in range(START_ATTEMPTS):
        try:
            return await WorkflowEnvironment.start_time_skipping(test_server_existing_path=server)
        except RuntimeError as err:
            if "did not start" not in str(err) or attempt == START_ATTEMPTS - 1:
                raise
            await asyncio.sleep(min(1 + attempt, MAX_PAUSE_SECONDS))
    raise AssertionError("unreachable")
