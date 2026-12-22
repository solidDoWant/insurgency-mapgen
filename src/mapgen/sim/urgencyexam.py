"""Judge a level-0 exam at fixed urgencies.

With `Level0Config.urgency` on (never with `orders`, which refuses it), the exams of the movement, aim,
move-and-shoot and positional stages run once at each urgency in `URGENCIES`: every episode, of the policy and of
the scripted controller alike, has that urgency. The scripted controllers ignore it; only the scores (the
time-weighted return) use it. The policy passes the stage only when it passes at every urgency
(`mapgen.sim.curriculum.StageDeclaration.passes`).

An exam's JSON holds the exam of the run's own episodes as before, and under `urgencies` the exam at each urgency
(`{"0": {...}, "0.5": {...}, "1": {...}}`, each with the `training` and `holdout` parts). With the switch off
nothing is added.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator
from dataclasses import replace
from typing import Any, Final

from mapgen.sim.examcache import ScriptedReference
from mapgen.sim.ordercontract import URGENCIES

EXAMS_KEY: Final = "urgencies"


def urgency_name(urgency: float) -> str:
    """The key of an urgency in the exam JSON: `0`, `0.5`, `1`."""
    return f"{urgency:g}"


def switched_on(env: Any) -> bool:
    """Whether the stage environment `env` trains with the urgency switch and reads urgency, so that a fixed-urgency
    exam differs from another. The grenade stage does not read it (`judged_at_urgencies` is False): it is not judged."""
    if not getattr(env, "judged_at_urgencies", True):
        return False
    trainer = getattr(env, "trainer", None)
    return bool(trainer is not None and trainer.config.urgency and hasattr(trainer, "exam_urgency"))


@contextlib.contextmanager
def at_urgency(env: Any, urgency: float) -> Generator[None]:
    """Run the body with every exam episode of `env` at `urgency`, and with scripted scores cached per urgency."""
    trainer = env.trainer
    saved = (trainer.exam_urgency, trainer.env, trainer._scripted, getattr(env, "train_config", None))
    saved_env_cache = getattr(env, "_scripted", None)
    # The replay records of a checkpoint are those of the exam of the drawn urgencies, not of the last fixed one.
    saved_played = getattr(env, "_played", None)
    caches: dict[float, tuple[ScriptedReference, ScriptedReference]] = env.__dict__.setdefault("_urgency_caches", {})
    mine = caches.setdefault(urgency, (ScriptedReference(), ScriptedReference()))
    trainer.exam_urgency = urgency
    trainer.env = replace(trainer.env, urgency_value=urgency)
    trainer._scripted = mine[0]
    if saved[3] is not None:
        env.train_config = replace(saved[3], urgency_value=urgency)
    if saved_env_cache is not None:
        env._scripted = mine[1]
    try:
        yield
    finally:
        trainer.exam_urgency, trainer.env, trainer._scripted = saved[:3]
        if saved[3] is not None:
            env.train_config = saved[3]
        if saved_env_cache is not None:
            env._scripted = saved_env_cache
        if hasattr(env, "_played"):
            env._played = saved_played


def exam_at_urgencies(env: Any, exam: Callable[[Any], dict[str, Any]], state: Any) -> dict[str, Any]:
    """The exam of `state` as `exam` gives it, with the exam at each urgency under `urgencies`."""
    result = exam(state)
    if not switched_on(env):
        return result
    by_urgency: dict[str, Any] = {}
    for urgency in URGENCIES:
        with at_urgency(env, urgency):
            fixed = exam(state)
        by_urgency[urgency_name(urgency)] = {split: fixed[split] for split in ("training", "holdout")}
    return {**result, EXAMS_KEY: by_urgency}


__all__ = ["EXAMS_KEY", "URGENCIES", "at_urgency", "exam_at_urgencies", "switched_on", "urgency_name"]
