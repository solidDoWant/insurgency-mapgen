"""The hand-over over the PPO stages of the level-0 curriculum, with the switches of the gate run's config
(`trainer/config.yaml`) and tiny sizes: each stage loads the checkpoint of the one before it, warms its critic, takes
one PPO step, runs its exam and saves.

A hand-over needs only the checkpoint of the stage before it. So the sequence is played in parts, one per test file
(`HandOver`), and the parts can run side by side."""

from __future__ import annotations

import gc
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import jax
import numpy as np
import pytest

from mapgen.sim import curriculum_run, skillexam
from mapgen.sim.rehearsal import ppo_on_mix, warm_pending_critic
from mapgen.sim.skillsources import LEVEL0_SOURCES, rehearsed_sources, source_named
from mapgen.sim.skillstage import SkillEnvironment
from mapgen.sim.trainer import TrainConfig, _is_critic_leaf, features, level0_checkpoint, read_config
from tests.conftest import trim_heap
from tests.sim.level0_shared import quick_compiles

# The PPO stages in the order of the gate run, by the names of their skill sources. A stage added to the
# table is played by the part of its group.
SEQUENCE = tuple(s.name for s in LEVEL0_SOURCES if s.name != "grenades")
# The groups that a test file plays.
PARTS = ("movement", "aim", "move-and-shoot", "positional")
# Those that start a group, and so start with the initial noise. Every other stage keeps the noise it loads.
NEW_NOISE = {"walk", "turn", "move-and-shoot", "positional"}
# The rounds of the critic on one batch, and the least share of each source's variance it explains after them.
ROUNDS = 40
EXPLAINED = 0.1
# What a stage that pays for hits alone also pays for the time here. An untrained bot hits nothing, so without this all
# its episodes would pay 0 and leave the critic nothing to explain.
TIME_PAY = 0.5
GATE_CONFIG = Path(__file__).parents[2] / "trainer" / "config.yaml"
TINY = {
    "hidden": 8,
    # Enough that each earlier stage of a mix has five episodes at the gate's rehearsal share.
    "rollout_episodes": 64,
    "exam_episodes": 4,
    "episode_seconds": 3.0,
    "critic_warmup_iterations": 2,
    # An untrained bot hits nothing. More episodes of each earlier stage make it earn something in every source of so
    # small a batch.
    "rehearsal_share": 0.5,
    "ppo_learning_rate": 3e-3,
    "ppo_iterations": 2,
    "skill_iterations": 2,
    "aim_iterations": 2,
    "shoot_iterations": 2,
    "positional_iterations": 2,
}


def part(group: str) -> tuple[str, ...]:
    """The stages of `group`, in order: the hand-overs that one test file plays."""
    assert group in PARTS
    return tuple(name for name in SEQUENCE if source_named(name).group == group)


def gate_config() -> TrainConfig:
    """The gate run's config with sizes small enough for CPU JAX; every switch is the gate's."""
    return read_config(GATE_CONFIG).model_copy(update=TINY)


def _free_programs() -> None:
    """Drop the programs a stage compiled. Kept over the whole sequence they fill a CI pod's memory."""
    jax.clear_caches()  # type: ignore[no-untyped-call]
    gc.collect()
    trim_heap()


def _leave_out_the_scripted_bots(env: Any, params: Any) -> None:
    """Give the exam of `env` the learner's own scores in the place of the scripted bots'. Those bots read nothing that
    a hand-over passes on, and compiling their games takes most of an exam's time here."""
    if isinstance(env, SkillEnvironment):

        def own_table(_split: str, _reference: Any, holdout: bool, seed: int, **_context: Any) -> dict[str, Any]:
            played = skillexam.play(env.skill, env._exam_config(holdout), seed, env._act, params)
            return dict(zip(("numbers", "groups"), played, strict=True))

        env._scripted = SimpleNamespace(get=own_table)  # type: ignore[assignment]
        return
    if not hasattr(env, "_score"):  # the movement stage's exam belongs to its trainer
        return
    scores: dict[bool, Any] = {}
    score = env._score

    def scored(policy: Any, holdout: bool, seed: int) -> Any:
        result = score(policy, holdout, seed)
        scores.setdefault(holdout, result)
        return result

    env._score = scored
    env._scripted = SimpleNamespace(get=lambda split, *_args, **_context: scores[split == "holdout"])


def _actor_outputs(env: Any, params: Any, obs: Any) -> tuple[np.ndarray, np.ndarray]:
    mean, logits, _, _ = env.trainer._apply(params, features(obs, env.trainer.config.senses))
    return np.asarray(mean), np.asarray(logits)


def _explained_by_source(env: Any, params: Any, key: Any) -> list[list[float]]:
    """How much of each source's variance the critic explains while it trains alone on one batch of the stage's mix, at
    every tenth round. The batch stays the same: at this size, new episodes pay too seldom to tell a critic that learns
    from one that does not. A critic that cannot tell the sources apart, or that a hand-over left with the values of
    another stage, stays at or below 0 for one of them."""
    opt_state = env.trainer.ppo_optimizer.init(params)
    history = []
    for iteration in range(ROUNDS + 1):
        params, opt_state, logged = ppo_on_mix(env, env.trainer, params, opt_state, key, iteration=0, critic_only=True)
        if iteration % 10 == 0:
            history.append([float(logged[f"unseen_explained_{i}"]) for i in range(1 + len(env.rehearsed))])
    return history


def _actor(env: Any, params: Any) -> dict[str, np.ndarray]:
    """The parameters of `params` by name without the critic's own, whose input has another width in some stages, and
    without the noise, which starts anew at some hand-overs."""
    depth = env.trainer.net.depth
    leaves = jax.tree_util.tree_leaves_with_path(jax.device_get(params))
    named = {jax.tree_util.keystr(path): leaf for path, leaf in leaves if not _is_critic_leaf(path, depth)}
    return {name: np.asarray(leaf) for name, leaf in named.items() if "log_std" not in name}


def _pay_for_time(env: Any) -> None:
    """Let the training episodes of `env` pay for time too, when they pay for hits alone (`TIME_PAY`)."""
    weights = env.episode_config().reward_weights
    if not any(weight for term, weight in weights.items() if term != "hit"):
        env.train_config = replace(env.train_config, reward_weights={**weights, "time": TIME_PAY})


def _critic_moved(before: Any, after: Any) -> bool:
    """Whether a parameter differs. The warm-up leaves the actor's alone, which has a check of its own."""
    pairs = zip(jax.tree.leaves(before), jax.tree.leaves(after), strict=True)
    return any(not np.array_equal(a, b) for a, b in pairs)


def _log_std(params: Any) -> np.ndarray:
    return np.asarray(params["params"]["log_std"])


def _loaded(giver: Any, env: Any, saved: bytes, state: Any, obs: Any) -> dict[str, Any]:
    """What `env` holds right after it loads `saved`, beside what the stage before (`giver`) does with it."""
    # What the stage before computes with its own network, so a load that changes the actor shows.
    carried = giver.trainer.params_from_bytes(level0_checkpoint(saved))
    return {
        "before": _actor_outputs(giver, carried, obs),
        "at_load": _actor_outputs(env, state.params, obs),
        "actor_before": _actor(giver, carried),
        "actor_at_load": _actor(env, state.params),
        "carried_log_std": _log_std(carried),
        "start_log_std": _log_std(state.params),
    }


def _check_actor(record: dict[str, Any], name: str) -> None:
    """The actor of `record` at `name` is the one that was saved, to the bit, and plays the same."""
    where = f"{record['name']} {name}"
    # The network itself stays the same to the bit.
    given, taken = record["actor_before"], record[f"actor_{name}"]
    assert given
    assert set(taken) == set(given), where
    for leaf in given:
        np.testing.assert_array_equal(taken[leaf], given[leaf], err_msg=f"{where} {leaf}")
    # And it plays the same. Two computations of the same numbers can differ in the last digits.
    for want, got in zip(record["before"], record[name], strict=True):
        np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-5, err_msg=where)


def check_that_a_changed_load_is_found(folder: Path, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A planted fault for the hand-over to the stage `name`: its load changes the network a little, and the check
    of the actor at load says so. The stage before only saves what it starts with, so nothing is trained here."""
    config = gate_config()
    by_stage = curriculum_run.environments(config, folder)
    env: Any = by_stage[str(source_named(name).stage)]
    giver: Any = by_stage[str(source_named(SEQUENCE[SEQUENCE.index(name) - 1]).stage)]
    saved = giver.save(giver.start(None))
    start = env.start

    def changed(checkpoint: bytes | None) -> Any:
        state = start(checkpoint)
        return replace(state, params=jax.tree.map(lambda x: x * 1.01, state.params))

    monkeypatch.setattr(env, "start", changed)
    state = env.start(saved)
    obs = env.draw_episodes(jax.random.key(7), env.episode_config())[1]
    record = {"name": name, **_loaded(giver, env, saved, state, obs)}
    with pytest.raises(AssertionError, match=f"{name} at_load"):
        _check_actor(record, "at_load")


def _hand_over(folder: Path, names: tuple[str, ...]) -> list[dict[str, Any]]:
    """What each hand-over to the stages `names` did. The stage before the first of them only trains one step."""
    config = gate_config()
    by_stage = curriculum_run.environments(config, folder)
    envs: dict[str, Any] = {name: by_stage[str(source_named(name).stage)] for name in SEQUENCE}
    for env in envs.values():
        _pay_for_time(env)
    first = SEQUENCE.index(names[0])
    saved = None
    records = []
    if first:
        before_it = envs[SEQUENCE[first - 1]]
        saved = before_it.save(before_it.step(before_it.start(None), 0))
        _free_programs()
    for name in names:
        env, position = envs[name], SEQUENCE.index(name)
        drawn = rehearsed_sources(name, SEQUENCE[:position])
        env.rehearse_with(config.rehearsal_share, [envs[n] for n in drawn])
        # Every rehearsed stage is a source of the mix, or the critic is not tested on it.
        counts = env.episode_counts(config.rollout_episodes)
        assert len(counts) == len(drawn)
        assert not counts or min(counts) >= 1
        record: dict[str, Any] = {"name": name, "env": env, "previous": saved, "sources": 1 + len(drawn)}
        state = env.start(saved)
        assert state.step == 0
        key = jax.random.key(7)
        if saved is None:  # the first stage of the run takes over nothing
            stepped = env.step(state, 0)
        else:
            obs = env.draw_episodes(key, env.episode_config())[1]
            record |= _loaded(envs[SEQUENCE[position - 1]], env, saved, state, obs)
            warmed = warm_pending_critic(env, state, key)
            _free_programs()  # each part of a hand-over compiles its own: all of them held at once are too many
            record |= {
                "warm_history": env.warm_history,
                "critic_moved": _critic_moved(state.params, warmed.params),
                "explained": _explained_by_source(env, state.params, key),
                "actor_after_warm_up": _actor(env, warmed.params),
                "after_warm_up": _actor_outputs(env, warmed.params, obs),
            }
            _free_programs()
            stepped = env.step(warmed, 0)
            record["after_step"] = _actor_outputs(env, stepped.params, obs)
        _free_programs()
        _leave_out_the_scripted_bots(env, stepped.params)
        record["exam"] = env.exam(stepped)
        record["saved"] = saved = env.save(stepped)
        records.append(record)
        _free_programs()
    return records


class HandOver:
    """The checks of the hand-overs to the stages `NAMES`, one part of `SEQUENCE`."""

    NAMES: ClassVar[tuple[str, ...]]

    @pytest.fixture(scope="class")
    def records(self, tmp_path_factory: pytest.TempPathFactory) -> Iterator[list[dict[str, Any]]]:
        with quick_compiles():
            yield _hand_over(tmp_path_factory.mktemp("movement"), self.NAMES)

    @pytest.fixture(scope="class")
    def taken_over(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The records of the stages that have a stage before them."""
        return [r for r in records if r["previous"] is not None]

    def test_the_learner_can_lean_in_every_stage(self, records: list[dict[str, Any]]) -> None:
        for record in records:
            assert record["env"].episode_config().lean, record["name"]
            assert record["env"].trainer.config.lean, record["name"]

    def test_the_learner_can_slide_in_the_stages_where_it_moves_on_an_order(
        self, records: list[dict[str, Any]]
    ) -> None:
        for record in records:
            slides = record["env"].episode_config().stage.features.slide
            assert slides == (record["name"] in {"movement", "move-and-shoot", "positional"}), record["name"]

    def test_each_stage_keeps_the_actor_it_loads_while_the_critic_warms(self, taken_over: list[dict[str, Any]]) -> None:
        for record in taken_over:
            for name in ("at_load", "after_warm_up"):
                _check_actor(record, name)

    def test_each_stage_warms_its_critic_on_every_source(self, taken_over: list[dict[str, Any]]) -> None:
        for record in taken_over:
            assert len(record["warm_history"]) == record["sources"], record["name"]
            assert all(len(source) > 0 for source in record["warm_history"]), record["name"]
            assert record["critic_moved"], record["name"]

    def test_each_stage_trains_the_actor_after_the_warm_up(self, taken_over: list[dict[str, Any]]) -> None:
        for record in taken_over:
            assert not np.array_equal(record["after_step"][0], record["after_warm_up"][0]), record["name"]

    def test_the_noise_starts_anew_with_a_group_and_is_kept_inside_it(self, taken_over: list[dict[str, Any]]) -> None:
        initial = gate_config().initial_log_std
        for record in taken_over:
            assert not np.allclose(record["carried_log_std"], initial, atol=1e-6), record["name"]
            want = initial if record["name"] in NEW_NOISE else record["carried_log_std"]
            np.testing.assert_allclose(record["start_log_std"], want, err_msg=record["name"])

    def test_the_critic_explains_variance_on_every_source(self, taken_over: list[dict[str, Any]]) -> None:
        explained = {r["name"]: r["explained"] for r in taken_over}
        for record in taken_over:
            # The stage's own episodes and those of every stage it rehearses. A source whose episodes all paid the same
            # stays at 0 and fails here too.
            assert len(record["explained"][-1]) == record["sources"]
        low = {name: history for name, history in explained.items() if min(history[-1]) <= EXPLAINED}
        assert not low, explained

    def test_each_stage_runs_its_exam_and_saves_a_checkpoint_the_next_stage_loads(
        self, records: list[dict[str, Any]]
    ) -> None:
        for record in records:
            assert set(record["exam"]) >= {"training", "holdout"}, record["name"]
            assert record["saved"] != record["previous"], record["name"]
