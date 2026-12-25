"""Consolidated micro-tests: weapons."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam, level0env, level0io, ranges, weapon_stats
from mapgen.sim.explosive_use import smoke_blocks, smoke_radii
from mapgen.sim.trainer import features

# --- test_aim_kind_scores ---

_aim_kind_scores_STEPS = 10

HEIGHTS = np.array([0.0, 100.0, -100.0, -100.0])


def _mixed_rollout() -> level0env.Rollout:
    """The bot hits the level target at each step, the higher one at each second step and never a lower one."""
    shape = (_aim_kind_scores_STEPS, len(HEIGHTS))
    on, zero = (jnp.ones(shape, jnp.bool_), jnp.zeros(shape))
    hit = jnp.stack([on[:, 0], jnp.arange(_aim_kind_scores_STEPS) % 2 == 1, ~on[:, 0], ~on[:, 0]], axis=1)
    nothing: Any = dict.fromkeys(level0env.StepInfo._fields)
    info = level0env.StepInfo(
        **{**nothing, "counted": on, "in_sight": on, "hit": hit, "reached": on, "path_error": zero}
    )
    bot = jnp.zeros((*shape, 3))
    unseen: Any = dict.fromkeys(level0env.Observation._fields)
    seen = level0env.Observation(**unseen)._replace(
        position=bot, target_position=bot.at[..., 2].set(jnp.asarray(HEIGHTS)).at[..., 0].set(500.0)
    )
    actions: Any = None
    return level0env.Rollout(seen, actions, zero, info)


@pytest.mark.parametrize(("kind", "episodes", "rate"), [("static", 4, 0.375), ("above", 1, 0.5), ("below", 2, 0.0)])
def test_a_kind_is_scored_on_its_own_episodes(
    kind: str, episodes: int, rate: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    none = np.zeros(1)
    setups = level0env.Setups(none, none, none, none, none)
    monkeypatch.setattr(aimexam, "rollout", lambda *_: _mixed_rollout())
    monkeypatch.setattr(aimexam, "reset_counted", lambda *_: (None, None, setups))
    config = level0env.Level0Config(batch=len(HEIGHTS))
    scores = aimexam.kind_scores(level0env.scripted_policy, config, 0, kind)
    assert (scores["episodes"], scores["hit_rate"], scores["hit_rate_in_sight"]) == (episodes, rate, rate)


# --- test_hold_fire_scores ---

_hold_fire_scores_STEPS, EPISODES = (10, 4)

HOLDS = np.arange(EPISODES) % 2 == 1


def _played(hit: np.ndarray, order_fire: np.ndarray | None) -> Any:
    shape = (_hold_fire_scores_STEPS, EPISODES)
    on = np.ones(shape, np.bool_)
    values = dict.fromkeys(level0env.StepInfo._fields)
    info = level0env.StepInfo(**{**values, "counted": on, "in_sight": on, "hit": hit, "reached": on})
    spot = np.zeros((*shape, 3))
    seen = SimpleNamespace(position=spot, target_position=spot + 100.0)
    return SimpleNamespace(observations=seen, info=info._replace(order_fire=order_fire))


def _rates(played: Any) -> tuple[Any, ...]:
    sight = level0env.sight_scores(played.info, 0.1)
    near = ranges.summarise(ranges.from_rollout(played, 0.1), _hold_fire_scores_STEPS * 0.1)
    names = ("hit_rate_in_sight_close", "time_to_first_hit_close")
    return (sight["hit_rate_in_sight"], sight["hits_per_visible_second"], *(near[n] for n in names))


def test_a_bot_that_fires_against_its_order_scores_as_one_that_obeys() -> None:
    order = np.broadcast_to(~HOLDS, (_hold_fire_scores_STEPS, EPISODES))
    always = np.broadcast_to(
        (np.arange(_hold_fire_scores_STEPS) % 2 == 1)[:, None], (_hold_fire_scores_STEPS, EPISODES)
    )
    obeys = _rates(_played(always & order, order))
    assert _rates(_played(always, order)) == obeys
    assert obeys[0] == 0.5
    assert _rates(_played(always & order, None))[0] == 0.25


def test_a_bot_that_misses_when_ordered_to_fire_is_not_saved_by_its_other_hits() -> None:
    order = np.broadcast_to(~HOLDS, (_hold_fire_scores_STEPS, EPISODES))
    assert _rates(_played(~order, order))[:3] == (0.0, 0.0, 0.0)


# --- test_weapon_stat_audit ---

PAGE = Path(__file__).resolve().parents[2] / "docs" / "design" / "game-mechanics.md"

HEADING = "### Audit of the weapon stat-vector columns"

STATUSES = {"theater as is", "derived", "measured (interim)", "placeholder"}


def _audited() -> dict[str, set[str]]:
    """The status of each column named in the audit, by column name: each `Status:` line is followed by a fenced
    block that lists its columns, one per line."""
    text = PAGE.read_text(encoding="utf-8")
    section = text.split(HEADING, 1)[1].split("\n## ", 1)[0]
    found: dict[str, set[str]] = {}
    for status, block in re.findall("^Status: ([a-z ()]+)\\.[^\\n]*\\n\\n```text\\n(.*?)```", section, re.S | re.M):
        assert status in STATUSES
        for name in block.split():
            found.setdefault(name, set()).add(status)
    return found


def test_every_layout_column_is_in_the_audit() -> None:
    missing = [name for name in weapon_stats.LAYOUT if name not in _audited()]
    assert missing == []


def test_the_audit_lists_no_column_the_layout_lacks() -> None:
    extra = [name for name in _audited() if name not in weapon_stats.LAYOUT]
    assert extra == []


# --- test_smoke_sphere ---


def test_the_smoke_sphere_grows_from_the_start_radius_to_the_peak_and_back_and_ends_at_its_life() -> None:
    life = 600
    until = np.array([1000])
    start = until - life - 1

    def radius(tick: int) -> float:
        return float(smoke_radii(np, until, peak=270.0, tick=tick, life=life)[0])

    assert radius(int(start[0])) == 67.5
    assert radius(int(start[0]) + 25) == 67.5 + (270.0 - 67.5) / 2
    assert radius(int(start[0]) + 50) == 270.0
    assert radius(int(start[0]) + 300) == 270.0
    assert radius(int(until[0]) - 25) == 67.5 + (270.0 - 67.5) / 2
    assert radius(int(until[0]) - 1) == 67.5 + (270.0 - 67.5) / 50


def test_a_target_behind_the_sphere_edge_is_blocked_at_full_radius_and_not_at_the_start_radius() -> None:
    life = 600
    eyes = np.array([[-400.0, 0.0, 0.0], [400.0, 0.0, 0.0]])
    eyes[:, 1] = 150.0
    centers = np.zeros((1, 3))
    until = np.array([1000])
    start = 1000 - life - 1

    def blocked(tick: int) -> bool:
        return bool(smoke_blocks(np, eyes, centers, until, radius=270.0, tick=tick, life=life)[0, 1])

    assert not blocked(start + 1), "the new cloud is still a small sphere"
    assert blocked(start + 100), "the full-size cloud blocks the line"
    assert not blocked(1000 - 1), "the cloud is a small sphere again at the end of its life"
    assert not blocked(1000), "a cloud older than its life blocks nothing"
    assert not blocked(1000 + 500)


# --- test_view_error_features ---


def _observation(yaw: float, pitch: float, target: tuple[float, float, float]) -> level0env.Observation:
    zeros3 = jnp.zeros((1, 3), jnp.float32)
    return level0env.Observation(
        time=jnp.zeros(1, jnp.float32),
        position=zeros3,
        yaw=jnp.full(1, yaw, jnp.float32),
        pitch=jnp.full(1, pitch, jnp.float32),
        knobs=jnp.zeros((1, len(level0env.KNOBS)), jnp.float32),
        skill=jnp.ones((1, len(level0io.SKILLS)), jnp.float32),
        waypoint=zeros3,
        route_point=zeros3,
        target_position=jnp.asarray([target], jnp.float32),
        target_visible=jnp.ones(1, jnp.bool_),
        target_seen=jnp.asarray([target], jnp.float32),
        target_velocity=zeros3,
        target_age=jnp.zeros(1, jnp.float32),
        target_never_seen=jnp.zeros(1, jnp.bool_),
        view_rate=jnp.zeros((1, 2), jnp.float32),
        ray_dist=jnp.zeros((1, 0), jnp.float32),
        ray_floor=jnp.zeros((1, 0), jnp.float32),
        ray_low=jnp.zeros((1, 0), jnp.float32),
        speed=jnp.zeros(1, jnp.float32),
        on_ground=jnp.ones(1, jnp.bool_),
        exposure=jnp.zeros(1, jnp.float32),
        last_choices=jnp.zeros((1, 4), jnp.float32),
    )


def _error(yaw: float, pitch: float, target: tuple[float, float, float]) -> np.ndarray:
    x = np.asarray(features(_observation(yaw, pitch, target)))[0]
    start = 3 * 3 + 5 + len(level0env.KNOBS) + len(level0env.SKILL_RANGES)
    return np.asarray(x[start : start + 3])


def test_the_features_hold_the_view_error_to_the_seen_target() -> None:
    assert np.allclose(_error(0.0, 0.0, (100.0, 0.0, 0.0)), [0.0, 1.0, 0.0], atol=1e-06)
    assert np.allclose(_error(0.0, 0.0, (0.0, 100.0, 0.0)), [1.0, 0.0, 0.0], atol=1e-06)
    assert np.allclose(_error(90.0, 0.0, (0.0, 100.0, 0.0)), [0.0, 1.0, 0.0], atol=1e-06)
    assert np.allclose(_error(0.0, 0.0, (100.0, 0.0, 100.0))[2], 0.5, atol=1e-06)
