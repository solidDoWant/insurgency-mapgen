"""Observations are built from a per-bot knowledge structure alone, and each part of it is one kind of source."""

from __future__ import annotations

import typing
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env, level1env, level2env
from mapgen.sim.observation_sources import LEVEL0, LEVEL1, LEVEL2, Source
from mapgen.sim.trainer import features
from tests.sim.test_level1env import _env

# The source each part of a knowledge structure stands for.
PARTS: dict[str, Source] = {
    "own": Source.OWN_STATE,
    "perception": Source.PERCEPTION,
    "memory": Source.MEMORY,
    "team": Source.TEAM_CHANNEL,
    "map": Source.MAP_KNOWLEDGE,
    "area_ids": Source.HOST_ONLY,
    "key": Source.HOST_ONLY,
    "round_key": Source.HOST_ONLY,
    "host": Source.HOST_ONLY,
    "skill_intent": Source.HOST_ONLY,
    "skill_aim_slot": Source.HOST_ONLY,
    "team_truth": Source.HOST_ONLY,
    "round_left": Source.HOST_ONLY,
}


def _tokens(structure: Any) -> tuple[Any, dict[int, str]]:
    """`structure` filled with a distinct boolean array in every leaf, and the part each array came from."""
    where: dict[int, str] = {}

    def fill(kind: Any, part: str) -> Any:
        if isinstance(kind, type) and issubclass(kind, tuple) and hasattr(kind, "_fields"):
            return kind(*(fill(t, part) for t in typing.get_type_hints(kind).values()))
        leaf = np.zeros(2, bool)
        where[id(leaf)] = part
        return leaf

    hints = typing.get_type_hints(structure)
    return structure(**{name: fill(kind, name) for name, kind in hints.items()}), where


@pytest.mark.parametrize(
    ("observe", "knowledge", "observation"),
    [
        (level1env.observe, level1env.Knowledge, level1env.Observation),
        (level2env.observe, level2env.CommanderKnowledge, level2env.CommanderObs),
    ],
)
def test_the_observation_builder_takes_only_the_knowledge(observe: Any, knowledge: Any, observation: Any) -> None:
    assert typing.get_type_hints(observe) == {"knowledge": knowledge, "return": observation}


def test_the_level0_builder_takes_only_the_knowledge_and_the_host_view() -> None:
    hints = typing.get_type_hints(level0env.observe)
    assert hints == {"known": level0env.Knowledge, "host": level0env.HostView, "return": level0env.Observation}


@pytest.mark.parametrize(
    ("observe", "knowledge", "sources", "derived"),
    [
        # `stamina` is None until the environment plays stamina, so no knowledge part holds it yet.
        # Of `player_slots` the network reads the width alone, and the environment adds it after `observe`.
        (level1env.observe, level1env.Knowledge, LEVEL1, {"sees_enemy", "stamina", "player_slots"}),
        (level2env.observe, level2env.CommanderKnowledge, LEVEL2, set()),
    ],
)
def test_each_observed_field_comes_from_the_part_of_its_source(
    observe: Any, knowledge: Any, sources: dict[str, Source], derived: set[str]
) -> None:
    """Built from arrays made in code (no world exists here), every field is one leaf of the part that matches its
    declared source. A field that still leaks may sit in any part until its channel is modelled."""
    filled, where = _tokens(knowledge)
    built = observe(filled)
    unplaced = set()
    for field, value in zip(built._fields, built, strict=True):
        part = where.get(id(value))
        if part is None:
            unplaced.add(field)
        elif sources[field] is not Source.UNMODELLED:
            assert PARTS[part] is sources[field], field
    assert unplaced == derived


def test_the_level1_environment_observes_its_knowledge() -> None:
    env = _env(1)
    direct, built = env.observation(), level1env.observe(env.knowledge())
    for field, a, b in zip(direct._fields, direct, built, strict=True):
        assert (a is None) == (b is None), field
        if a is not None:
            assert np.asarray(a).tobytes() == np.asarray(b).tobytes(), field


def _level0() -> tuple[level0env.Knowledge, level0env.HostView, level0env.Observation]:
    config = level0env.Level0Config(batch=4, episode_seconds=1.0, map_seeds=2, guns="aim")
    state, _ = level0env.reset(jax.random.PRNGKey(0), config)
    episode = state._replace(
        **{
            name: jax.tree.map(lambda a: a[0], value)
            for name, value in zip(state._fields, state, strict=True)
            if name not in level0env.SHARED_FIELDS
        }
    )
    known, host = level0env.knowledge(episode), level0env.host_view(episode)
    return known, host, level0env.observe(known, host)


def _moved(host: level0env.HostView) -> level0env.HostView:
    return level0env.HostView(
        target_position=host.target_position + jnp.array([123.0, -45.0, 6.0]),
        target_visible=~host.target_visible,
    )


def _forgotten(known: level0env.Knowledge) -> level0env.Knowledge:
    """`known` with the target never seen."""
    times = jnp.full_like(known.memory.seen_times, jnp.nan)
    return known._replace(memory=known.memory._replace(seen_times=times))


@pytest.mark.parametrize("seen", [True, False])
def test_a_changed_host_view_changes_only_the_host_fields_of_a_level0_observation(seen: bool) -> None:
    known, host, _ = _level0()
    known = known if seen else _forgotten(known)
    before, after = level0env.observe(known, host), level0env.observe(known, _moved(host))
    changed = {
        f
        for f, a, b in zip(before._fields, before, after, strict=True)
        if a is not None and np.asarray(a).tobytes() != np.asarray(b).tobytes()
    }
    assert changed == {f for f, s in LEVEL0.items() if s is Source.HOST_ONLY}


@pytest.mark.parametrize("seen", [True, False])
@pytest.mark.parametrize("senses", [False, True])
def test_the_level0_policy_never_reads_the_target_position_or_visibility(senses: bool, seen: bool) -> None:
    known, host, _ = _level0()
    known = known if seen else _forgotten(known)
    before = level0env.observe(known, host)
    after = level0env.observe(known, _moved(host))
    assert np.asarray(features(before, senses)).tobytes() == np.asarray(features(after, senses)).tobytes()
