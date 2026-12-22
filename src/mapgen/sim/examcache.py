"""A memo of the scripted reference of an exam.

The scripted controller plays the same maps with the same seed at every checkpoint of a stage, so its scores
never change. An exam computes them once for each split and reuses them.

The scores are also kept for the whole process, keyed by a digest of everything that decides them: the function
that computes them, the split, its arguments and the caller's `context` (the run's whole configuration and the
environment configuration it plays). So a stage built again with the same setup in one process (a run stopped at a
checkpoint and resumed) reuses them, and a setup that differs in any field computes its own. A context the digest cannot
read (an object of an unknown type) is never shared: those scores stay on the one cache object.
`clear_shared_scores` forgets them all.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import types
from collections import OrderedDict
from collections.abc import Callable, Mapping
from pathlib import PurePath
from typing import Any

import numpy as np
from pydantic import BaseModel

# How many sets of scripted scores the process keeps. Each is a small dict of floats; a curriculum run stores two
# splits per stage (and per exam urgency), so this holds many runs.
SHARED_LIMIT = 256

_memo: OrderedDict[str, dict[str, Any]] = OrderedDict()


class _Unreadable(TypeError):
    """A context holds a value the digest has no rule for."""


def _feed(h: Any, value: Any) -> None:  # noqa: PLR0912 - one branch per kind of value
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        h.update(repr((type(value).__name__, value)).encode())
    elif isinstance(value, enum.Enum):
        h.update(repr((type(value).__qualname__, value.name)).encode())
    elif isinstance(value, PurePath):
        h.update(repr(("path", str(value))).encode())
    elif isinstance(value, BaseModel):
        h.update(type(value).__qualname__.encode())
        h.update(value.model_dump_json().encode())
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        h.update(type(value).__qualname__.encode())
        # A field the constructor does not take is derived state (`Level0Config._regions`, sampled lazily from the
        # other fields): the key must not depend on whether it was filled yet.
        for f in dataclasses.fields(value):
            if not f.init:
                continue
            h.update(f.name.encode())
            _feed(h, getattr(value, f.name))
    elif hasattr(value, "digest") and isinstance(getattr(value, "digest", None), str):
        # A region source: its own hash of everything a sampled region depends on.
        h.update(repr((type(value).__qualname__, value.digest)).encode())
    elif isinstance(value, Mapping):
        h.update(b"{")
        for key in sorted(value, key=repr):
            _feed(h, key)
            _feed(h, value[key])
        h.update(b"}")
    elif isinstance(value, (tuple, list)):
        h.update(f"[{len(value)}".encode())
        for item in value:
            _feed(h, item)
        h.update(b"]")
    elif isinstance(value, (frozenset, set)):
        h.update(b"set")
        _feed(h, sorted(value, key=repr))
    elif isinstance(value, np.ndarray) or type(value).__module__.startswith("jax"):
        try:
            array = np.asarray(value)
        except TypeError as error:
            raise _Unreadable(type(value).__qualname__) from error
        if array.dtype == object:
            raise _Unreadable("object array")
        h.update(repr(("array", array.dtype.str, array.shape)).encode())
        h.update(np.ascontiguousarray(array).tobytes())
    elif isinstance(value, np.generic):
        _feed(h, value.item())
    elif isinstance(value, types.FunctionType) and "<" not in value.__qualname__ and value.__closure__ is None:
        # A module-level function (a scripted policy): its name names its code.
        h.update(repr(("function", value.__module__, value.__qualname__)).encode())
    else:
        raise _Unreadable(type(value).__qualname__)


def context_digest(*parts: Any) -> str | None:
    """A hash of `parts` and every field inside them, or None when one of them has no rule here."""
    h = hashlib.sha256()
    try:
        for part in parts:
            _feed(h, part)
    except _Unreadable:
        return None
    return h.hexdigest()


class ScriptedReference:
    """The scripted scores of each split, computed on first use."""

    def __init__(self) -> None:
        self._scores: dict[str, dict[str, Any]] = {}

    def get(
        self, split: str, compute: Callable[..., dict[str, Any]], *args: Any, context: tuple[Any, ...] | None = None
    ) -> dict[str, Any]:
        """The scores of `split`: a copy of the cached ones, or `compute(*args)` stored on the first call.

        With a `context`, scores computed by another cache object for the same function, split, arguments and
        context are reused."""
        if split not in self._scores:
            self._scores[split] = self._from_memo(split, compute, args, context)
        return dict(self._scores[split])

    @staticmethod
    def _from_memo(
        split: str, compute: Callable[..., dict[str, Any]], args: tuple[Any, ...], context: tuple[Any, ...] | None
    ) -> dict[str, Any]:
        name = f"{compute.__module__}.{compute.__qualname__}"  # ty: ignore[missing-attribute]
        key = None if context is None else context_digest(name, split, args, context)
        if key is None:
            return compute(*args)
        if key in _memo:
            _memo.move_to_end(key)
            return dict(_memo[key])
        scores = compute(*args)
        _memo[key] = dict(scores)
        while len(_memo) > SHARED_LIMIT:
            _memo.popitem(last=False)
        return scores


def clear_shared_scores() -> None:
    """Forget every scripted score kept for the process, so the next exam of any setup plays its reference again."""
    _memo.clear()


def stage_context(env: Any) -> tuple[Any, ...]:
    """What decides a stage environment's scripted scores: its run configuration, the environment it plays, and
    its trainer's configuration, environment and exam urgency."""
    trainer = env.trainer
    return (env.config, env.train_config, trainer.config, trainer.env, trainer.exam_urgency)


__all__ = ["SHARED_LIMIT", "ScriptedReference", "clear_shared_scores", "context_digest", "stage_context"]
