"""A per-environment memo of the scripted reference of an exam.

The scripted controller plays the same maps with the same seed at every checkpoint of a stage, so its scores
never change. An exam computes them once for each split and reuses them. The cache lives on the environment
object, so a different stage (a new environment) always computes its own.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class ScriptedReference:
    """The scripted scores of each split, computed on first use."""

    def __init__(self) -> None:
        self._scores: dict[str, dict[str, Any]] = {}

    def get(self, split: str, compute: Callable[..., dict[str, Any]], *args: Any) -> dict[str, Any]:
        """The scores of `split`: a copy of the cached ones, or `compute(*args)` stored on the first call."""
        if split not in self._scores:
            self._scores[split] = compute(*args)
        return dict(self._scores[split])


__all__ = ["ScriptedReference"]
