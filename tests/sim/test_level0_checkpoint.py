"""The level-0 network inside a stage checkpoint, for the exams of earlier stages."""

from __future__ import annotations

import numpy as np
from flax import serialization

from mapgen.sim.trainer import level0_checkpoint


def test_a_head_stage_checkpoint_gives_the_level0_parameters_alone() -> None:
    level0 = {"Dense_0": {"kernel": np.arange(6, dtype=np.float32).reshape(2, 3)}}
    data = bytes(serialization.to_bytes({"params": {"level0": level0, "throw": {"w": np.ones(2, np.float32)}}}))
    out = serialization.msgpack_restore(level0_checkpoint(data))
    assert set(out) == {"params"}
    assert np.array_equal(out["params"]["Dense_0"]["kernel"], level0["Dense_0"]["kernel"])


def test_a_plain_level0_checkpoint_is_returned_as_it_is() -> None:
    data = bytes(serialization.to_bytes({"params": {"Dense_0": {"kernel": np.zeros((2, 3), np.float32)}}}))
    assert level0_checkpoint(data) == data
