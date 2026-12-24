"""Levels 1 and 2 are to play and train on the device alone, as level 0 does: between the start and the end of a play,
and in the training step after it, nothing is copied to the host or from it. Until then `hostparts` names what is."""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import (
    explosives,
    jaxbatch,
    level1exam,
    level1film,
    level1loop,
    level1trainer,
    level2commanders,
    level2stage,
)
from mapgen.sim.hostparts import HOST_PARTS, LEVEL1, LEVEL1_EXAM, LEVEL2, LEVEL2_LEARNED, LEVEL2_SCRIPTED
from mapgen.sim.level1blast import BlastTally
from mapgen.sim.level1concentration import Concentration
from mapgen.sim.level1env import sample_episode
from mapgen.sim.level1observations import Counts
from mapgen.sim.level1run import settings_of, stage_mappings
from mapgen.sim.level1trainer import Level1TrainConfig
from mapgen.sim.trainer import TrainConfig, read_config
from tests.conftest import release_compiled_loops
from tests.sim.host_transfers import READ, UPLOAD, transfers
from tests.sim.level0_shared import quick_compiles
from tests.sim.lower_levels import level0_checkpoint, level1_checkpoint
from tests.sim.support import load_world
from tests.sim.test_final_configs import BSP, MESH, TRAINER
from tests.sim.test_level2lowerrun import _named
from tests.sim.test_level2stage import _config

Seen = frozenset[tuple[str, str]]
# What makes a run of level 2 small.
SMALL = {
    *("level2_train_maps", "level2_holdout_maps", "level2_attackers", "level2_exam_defenders", "level2_defender_range"),
    *("level2_rounds", "ppo_epochs", "hidden"),
}

READS: dict[str, Callable[[Any], Any]] = {
    "asarray": np.asarray,
    "concatenate": lambda x: np.concatenate([x, x]),
    "stack": lambda x: np.stack([x, x]),
    "index": lambda x: np.arange(9)[x],
    "float": lambda x: float(x.sum()),
    "device_get": jax.device_get,
    "to_host": jaxbatch.to_host,
    "state": lambda x: jaxbatch.DeviceState(a=x)["a"],
}


@pytest.mark.parametrize("read", READS)
def test_a_read_is_seen(read: str, monkeypatch: pytest.MonkeyPatch) -> None:
    value = jnp.arange(3) + 1
    with transfers(monkeypatch) as found:
        found.start()
        READS[read](value)
        found.stop()
    assert sum(n for (_, way), n in found.seen.items() if way == READ) >= 1


UPLOADS: dict[str, Callable[[], Any]] = {
    "argument": lambda: jax.jit(lambda x: x + 1)(np.ones(3)),
    "asarray": lambda: jnp.asarray(np.ones(3)),
    "device_put": lambda: jax.device_put(np.ones(3)),
}


@pytest.mark.parametrize("upload", UPLOADS)
def test_an_upload_is_seen(upload: str, monkeypatch: pytest.MonkeyPatch) -> None:
    with transfers(monkeypatch) as found:
        found.start()
        UPLOADS[upload]()
        found.stop()
    assert sum(n for (_, way), n in found.seen.items() if way == UPLOAD) >= 1


def test_work_on_the_device_is_no_transfer(monkeypatch: pytest.MonkeyPatch) -> None:
    step, value = jax.jit(lambda x: x * x), jnp.arange(3)
    step(value)
    with transfers(monkeypatch) as found:
        found.start()
        jax.block_until_ready(step(step(value)))
        found.stop()
    assert not found.seen


def _watched(train: Callable[[], Any], opens: list[tuple[Any, str]], closes: list[tuple[Any, str]]) -> Seen:
    """What `train` copies between each call of `opens` and the next one of `closes`: the plays and the training steps,
    without the start of a play and the lines of the log. The same run has compiled everything before."""
    train()
    with pytest.MonkeyPatch.context() as patch, transfers(patch) as found:

        def wrap(owner: Any, name: str, before: Callable[[], None]) -> None:
            real = getattr(owner, name)

            @functools.wraps(real, updated=())
            def called(*args: Any, **kw: Any) -> Any:
                before()
                return real(*args, **kw)

            patch.setattr(owner, name, called)

        for owner, name in opens:
            wrap(owner, name, found.start)
        for owner, name in closes:
            wrap(owner, name, found.stop)
        train()
        found.stop()
    assert found.starts >= len(opens)
    for (name, way), count in sorted(found.seen.items()):
        print(f"SEEN {name} {way} {count}")
    return frozenset(found.seen)


def _level1(_root: Path) -> Seen:
    """Two games and one PPO step of the last stage of the shipped configuration, over the scripted level 0."""
    level1, _ = settings_of(stage_mappings(read_config(TRAINER / "level1.yaml").level1)[-1])
    small = replace(level1, learners=2, opponents_count=2, rounds=1, episode_seconds=1.0)
    sim = load_world(BSP)
    tables = explosives.build_tables(sim, MESH)
    config = Level1TrainConfig(iterations=1, episodes_per_iteration=2, ppo_epochs=1)
    return _watched(
        lambda: level1trainer.train([sim], small, config, tables_for=lambda _: tables),
        # A play is one call: its rewards, advantages and score are worked out inside.
        [(level1loop, "run"), (level1trainer._Trainer, "update")],
        [(level1trainer, "_once_per_play"), (level1trainer._Trainer, "record")],
    )


def _level1_exam(_root: Path) -> Seen:
    """A game of the exam of the same stage, with all that the report counts, by the scripted policy."""
    level1, _ = settings_of(stage_mappings(read_config(TRAINER / "level1.yaml").level1)[-1])
    small = replace(level1, learners=2, opponents_count=2, rounds=1, episode_seconds=1.0)
    sim, scripted = load_world(BSP), level1exam.scripted_benchmark
    tables, episode = explosives.build_tables(sim, MESH), sample_episode(small, 5, 4)
    _, tasks, seed = level1exam.group_inputs([sim], small, 0, 1)
    counts: dict[str, Any] = {"observed": Counts(), "concentrated": Concentration(), "blasts": BlastTally()}
    return _watched(
        lambda: level1exam.play_group(sim, small, scripted, scripted, tasks, episode, seed, tables, **counts),
        # What the report counts is read from the log of the play, once, after it.
        [(level1loop, "run")],
        [(level1film, "_once_per_play")],
    )


def _level2_run(config: TrainConfig, root: Path, index: int, *, whole: bool = False) -> Seen:
    stage = level2stage.Level2Environment(config, root / "run", index)
    start = stage.start(None)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(level2stage, "MID_SHARE", 0.0)  # every play is a fresh round
        # A rollout that is one call is watched from the call on, and its advantages are worked out inside.
        play = (level2commanders, "_play_compiled") if whole else (level2stage, "_play")
        ends = (level2stage, "_once_per_play") if whole else (level2stage, "advantages")
        return _watched(
            lambda: stage.step(start, 0),
            [play, (level2stage, "_one_batch")],
            # Plays that go side by side take turns: the next one is built while the one before it is watched. A play
            # starts by looking up its maps, and is watched again from its first decision.
            [
                ends,
                (level2stage.Level2Environment, "_training_log"),
                (level2stage.Level2Environment, "_log"),
                (level2stage.Level2Environment, "maps"),
            ],
        )


def _level2(root: Path, *, kit_choice: bool = True) -> Seen:
    """Two episodes, one for each side, and one PPO step of the last stage of the shipped configuration."""
    small = _config(root).model_dump(include=SMALL)
    config = read_config(TRAINER / "level2.yaml").model_copy(update={**small, "level2_seconds": 4.0})
    update: dict[str, Any] = {"rollout_episodes": 2}
    if not kit_choice:
        update["level2"] = {**config.level2, "choose_kits": False}
    last = len(level2stage.LEVEL2) - 1
    return _level2_run(config.model_copy(update=update), root, last, whole=True)


def _level2_scripted(root: Path) -> Seen:
    """`_level2` without the kit choice, over the scripted skills."""
    return _level2(root, kit_choice=False)


def _level2_learned(root: Path) -> Seen:
    level0 = level0_checkpoint(root)
    lower = {"level1": _named(level1_checkpoint(root, level0=level0)), "level0": _named(level0)}
    config = _config(root, level2={**lower, "choose_kits": False}).model_copy(update={"level2_seconds": 4.0})
    return _level2_run(config, root, 0)


PLAYS = {
    LEVEL1: _level1,
    LEVEL1_EXAM: _level1_exam,
    LEVEL2: _level2,
    LEVEL2_SCRIPTED: _level2_scripted,
    LEVEL2_LEARNED: _level2_learned,
}
_done: dict[str, Seen] = {}


def _seen(play: str, factory: pytest.TempPathFactory) -> Seen:
    if play not in _done:
        release_compiled_loops()  # an earlier play's programs and this one's do not both fit the stage
        with quick_compiles():
            _done[play] = PLAYS[play](factory.mktemp("play"))
    return _done[play]


def _listed(play: str) -> Seen:
    parts = HOST_PARTS[play]
    return frozenset({(f, READ) for p in parts for f in p.reads} | {(f, UPLOAD) for p in parts for f in p.uploads})


def _each_play(*, copies_nothing: bool = False) -> pytest.MarkDecorator:
    """One case for each play; with `copies_nothing`, expected to fail while the play's list is not empty."""
    listed = pytest.mark.xfail(strict=True, raises=AssertionError, reason="hostparts.HOST_PARTS lists what is copied")
    return pytest.mark.parametrize(
        "play",
        [
            pytest.param(p, marks=[pytest.mark.xdist_group(p), *([listed] if copies_nothing and HOST_PARTS[p] else [])])
            for p in PLAYS
        ],
    )


@_each_play()
def test_the_list_names_what_a_play_and_its_training_copy(play: str, tmp_path_factory: pytest.TempPathFactory) -> None:
    seen, listed = _seen(play, tmp_path_factory), _listed(play)
    wrong = {"copied, and not in the list": sorted(seen - listed), "no longer copied": sorted(listed - seen)}
    assert not any(wrong.values()), wrong


@_each_play(copies_nothing=True)
def test_a_play_and_its_training_copy_nothing(play: str, tmp_path_factory: pytest.TempPathFactory) -> None:
    assert not _seen(play, tmp_path_factory)
