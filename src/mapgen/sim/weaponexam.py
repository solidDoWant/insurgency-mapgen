"""Judge a level-0 exam on each held-out weapon.

With `weapon_draw` on, a stage that plays a gun (`Level0Config.draws_weapon`) sits its exam once more for each
weapon of the held-out set (`level0draw.DrawConfig.held_out`): every exam episode of the policy and of the scripted
benchmark alike has the learner play that weapon (`Level0Config.exam_weapon`), perturbed by the episode's draw as in
training. The stage passes only when it passes at every held-out weapon
(`mapgen.sim.curriculum.StageDeclaration.passes`), by the stage's own rules.

The exam of the drawn weapons is also sat once for each weapon class (`level0draw.GROUPS`: rifle, bolt, shotgun,
smg, lmg), with the learner's weapon drawn from that class alone (`Level0Config.exam_class`) and the scripted
benchmark playing the same class, so a weak rare class cannot hide behind the common ones. The JSON holds them under
`classes`, each with the `training` and `holdout` parts, and a stage passes only when it passes at every class too.
`mapgen.sim.curriculum.StageDeclaration.class_rows` is the per-class report.

Neither of these exams plays a launcher (`launcher_share` is 0 in them), so each judges the weapon or class it names.

The exam's JSON holds the exam of the drawn weapons as before, and under `weapons` the exam on each held-out weapon
(`{"weapon_l85a2": {...}, ...}`, each with the `training` and `holdout` parts). With the switch off nothing is
added. `mapgen.sim.curriculum.StageDeclaration.weapon_rows` is the report: one row per weapon with the learner's
score, the benchmark's score and the verdict.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator
from dataclasses import replace
from typing import Any, Final

from mapgen.sim import level0draw, level0weapons
from mapgen.sim.examcache import ScriptedReference

EXAMS_KEY: Final = "weapons"
CLASSES_KEY: Final = "classes"


def switched_on(env: Any) -> bool:
    """Whether the stage environment `env` plays a drawn weapon, so that an exam on a held-out weapon differs from
    another."""
    trainer = getattr(env, "trainer", None)
    return bool(trainer is not None and getattr(getattr(trainer, "env", None), "draws_weapon", False))


@contextlib.contextmanager
def _at(env: Any, cache: str, name: str, **changes: Any) -> Generator[None]:
    """Run the body with every exam episode of `env` set by `changes` (fields of the stage's `Level0Config`), and with
    scripted scores cached in `env.<cache>` under `name`."""
    trainer = env.trainer
    saved = (trainer.env, trainer._scripted, getattr(env, "train_config", None))
    saved_env_cache = getattr(env, "_scripted", None)
    # The replay records of a checkpoint are those of the exam of the drawn weapons, not of the last extra exam.
    saved_played = getattr(env, "_played", None)
    caches: dict[str, tuple[ScriptedReference, ScriptedReference]] = env.__dict__.setdefault(cache, {})
    mine = caches.setdefault(name, (ScriptedReference(), ScriptedReference()))
    trainer.env = replace(trainer.env, **changes)
    trainer._scripted = mine[0]
    if saved[2] is not None:
        env.train_config = replace(saved[2], **changes)
    if saved_env_cache is not None:
        env._scripted = mine[1]
    try:
        yield
    finally:
        trainer.env, trainer._scripted = saved[:2]
        if saved[2] is not None:
            env.train_config = saved[2]
        if saved_env_cache is not None:
            env._scripted = saved_env_cache
        if hasattr(env, "_played"):
            env._played = saved_played


def at_weapon(env: Any, weapon: str) -> contextlib.AbstractContextManager[None]:
    """Run the body with every exam episode of `env` playing held-out `weapon`, and with scripted scores cached per
    weapon."""
    return _at(env, "_weapon_caches", weapon, exam_weapon=weapon, launcher_share=0.0)


def at_class(env: Any, group: str) -> contextlib.AbstractContextManager[None]:
    """Run the body with every exam episode of `env` drawing its weapon from share group `group` alone, and with
    scripted scores cached per group."""
    return _at(env, "_class_caches", group, exam_class=group, launcher_share=0.0)


def exam_on_weapons(env: Any, exam: Callable[[Any], dict[str, Any]], state: Any) -> dict[str, Any]:
    """The exam of `state` on each held-out weapon, as `{"weapons": {name: {split: ...}}}`; empty with the draw off."""
    if not switched_on(env):
        return {}
    by_weapon: dict[str, Any] = {}
    for weapon in level0weapons.held_out():
        with at_weapon(env, weapon):
            held = exam(state)
        by_weapon[weapon] = {split: held[split] for split in ("training", "holdout")}
    return {EXAMS_KEY: by_weapon}


def exam_on_classes(env: Any, exam: Callable[[Any], dict[str, Any]], state: Any) -> dict[str, Any]:
    """The exam of `state` on each class of the drawn weapons, as `{"classes": {group: {split: ...}}}`; empty with the
    draw off. Each class is judged against the scripted bot playing weapons of the same class."""
    if not switched_on(env):
        return {}
    by_class: dict[str, Any] = {}
    for group in level0draw.GROUPS:
        with at_class(env, group):
            held = exam(state)
        by_class[group] = {split: held[split] for split in ("training", "holdout")}
    return {CLASSES_KEY: by_class}


__all__ = ["CLASSES_KEY", "EXAMS_KEY", "at_class", "at_weapon", "exam_on_classes", "exam_on_weapons", "switched_on"]
