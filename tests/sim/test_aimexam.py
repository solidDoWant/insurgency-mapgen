"""The aim sub-stage: target kinds, the exam against a stronger and a height-blind aimer, and the human limits."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam, aimstage, ranges
from mapgen.sim.curriculum import LEVEL0_AIM, LEVEL0_MOVE_AND_SHOOT
from mapgen.sim.hullfield import STEP_HEIGHT, WALKABLE_NZ
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import (
    VERTICAL_GAP,
    Level0Config,
    Observation,
    Policy,
    scripted_policy,
)
from mapgen.sim.level0exam import SETTINGS, exam_config
from mapgen.sim.limits import MAX_SPEED, RUN_SPEED
from mapgen.sim.settings import MEASURED_AIM_SPREAD
from mapgen.sim.trainer import TrainConfig
from tests.sim.test_hull_clip import _yard
from tests.sim.test_regions import HELD, NAMES, _sources

STEP = 0.1

# Each test compiles its own loops; kept until the module ends they pile up.
pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")


def _training(**changes: object) -> Level0Config:
    config = Level0Config(batch=8, episode_seconds=3.0, region_sources=_sources(*NAMES), region_count=6)
    return replace(config, held_out=tuple(HELD), **changes)


def _height_blind(obs: Observation, key: jax.Array) -> IntentArrays:
    """Fires at the target's position as if it stood at the bot's own height."""
    flat = obs.target_position.at[:, 2].set(obs.position[:, 2])
    return scripted_policy(obs, key)._replace(
        aim_at=jnp.full(obs.time.shape[0], -1, jnp.int32),
        has_aim_point=jnp.ones(obs.time.shape[0], jnp.bool_),
        aim_point=flat,
    )


def _never_fires(obs: Observation, key: jax.Array) -> IntentArrays:
    return scripted_policy(obs, key)._replace(fire=jnp.zeros(obs.time.shape[0], jnp.bool_))


def _exam(policy: Policy, benchmark: Policy) -> dict[str, Any]:
    return aimexam.run(policy, benchmark=benchmark, warm_start=_never_fires, training=_training(), batch=16)


@pytest.fixture(scope="module")
def stronger_aimer_exam() -> dict[str, Any]:
    """One exam of the scripted aimer against the height-blind benchmark, shared by the tests that read it."""
    return _exam(scripted_policy, _height_blind)


@pytest.fixture(scope="module")
def stage_exam() -> dict[str, Any]:
    """One exam of the untrained stage policy, shared by the tests that read its report."""
    env = _environment()
    return env.exam(env.start(None))


def test_each_kind_places_its_target() -> None:
    config = replace(_training(batch=32), holdout=True, min_height_span=64.0)
    for kind, sign in (("above", 1.0), ("below", -1.0)):
        kinds = jnp.full(32, aimexam.KINDS.index(kind), jnp.int32)
        state, _ = aimexam.reset_kinds(jax.random.key(3), config, kinds)
        pos = np.asarray(state.motors.position)
        assert (sign * (pos[:, 1, 2] - pos[:, 0, 2]) >= VERTICAL_GAP).all()
    moved = aimexam.rollout(
        jax.random.key(3), config, scripted_policy, jnp.full(32, aimexam.KINDS.index("static"), jnp.int32)
    )
    target = np.asarray(moved.observations.target_position)
    assert (target == target[0]).all()
    walked = aimexam.rollout(
        jax.random.key(3), config, scripted_policy, jnp.full(32, aimexam.KINDS.index("moving"), jnp.int32)
    )
    assert (
        np.asarray(walked.observations.target_position)[-1] != np.asarray(walked.observations.target_position)[0]
    ).any()


@pytest.mark.xdist_group("aimexam_exams")
def test_the_exam_passes_a_stronger_aimer_and_fails_one_that_ignores_height(
    stronger_aimer_exam: dict[str, Any],
) -> None:
    passed = stronger_aimer_exam
    assert all(passed["near_benchmark"].values())
    assert all(passed["beats_warm_start"].values())
    assert all(passed["monotone"].values())
    failed = _exam(_height_blind, scripted_policy)
    assert not failed["passed"]
    assert not failed["near_benchmark"]["above"]
    assert not failed["near_benchmark"]["below"]


@pytest.mark.xdist_group("aimexam_exams")
def test_the_exam_is_the_same_bytes_twice(stronger_aimer_exam: dict[str, Any]) -> None:
    again = _exam(scripted_policy, _height_blind)
    assert again["results"] == stronger_aimer_exam["results"]


def _greedy(obs: Observation, key: jax.Array) -> IntentArrays:
    """Asks for impossible speed, aim and firing from the first instant."""
    count = obs.time.shape[0]
    return scripted_policy(obs, key)._replace(
        move_point=obs.position + jnp.array([1e6, 0.0, 0.0]), speed=jnp.full(count, 1e6, jnp.float32)
    )


STEEPEST_WALKABLE_RISE_PER_RUN = float(np.sqrt(1.0 - WALKABLE_NZ**2) / WALKABLE_NZ)


def test_no_request_beats_the_horizontal_speed_and_reaction_limits() -> None:
    config = _training(batch=16)
    kinds = jnp.full(16, aimexam.KINDS.index("static"), jnp.int32)
    played = aimexam.rollout(jax.random.key(1), config, _greedy, kinds)
    position = np.asarray(played.observations.position)
    steps = np.diff(position, axis=0)
    # The game limits the ground speed: a climb adds its height on top (a step up, or a walkable ramp over the
    # ground the step covers), and a fall adds gravity.
    run = np.linalg.norm(steps[..., :2], axis=-1)
    assert (run <= MAX_SPEED * config.dt + 1e-3).all()
    assert (steps[..., 2] <= np.maximum(STEP_HEIGHT, run * STEEPEST_WALKABLE_RISE_PER_RUN) + 1e-3).all()
    knobs = np.asarray(played.observations.knobs)
    early = np.asarray(played.observations.time)[:, :] < knobs[:, :, 0]
    assert not (np.asarray(played.info.hit) & early).any()


def _environment() -> aimstage.AimEnvironment:
    config = TrainConfig(
        hidden=8, rollout_episodes=8, exam_episodes=8, episode_seconds=1.0, ppo_iterations=2, ppo_epochs=1
    )
    return aimstage.AimEnvironment(config)


def test_the_smoke_run_gives_the_same_checkpoint_and_exam_for_a_seed() -> None:
    def run() -> tuple[bytes, dict[str, object]]:
        env = _environment()
        state = env.start(None)
        for step in range(2):
            state = env.step(state, step)
        return env.save(state), env.exam(state)

    first, second = run(), run()
    assert first == second
    exam = first[1]
    assert {f"hit_rate_{k}" for k in aimexam.KINDS} <= set(exam["holdout"]["policy"])  # ty: ignore[not-subscriptable]
    assert "spread" in exam["training"]  # ty: ignore[unsupported-operator]


def test_the_recorded_replay_names_the_map_each_episode_was_played_on(tmp_path: Path) -> None:
    env = _environment()
    env.record(env.start(None), 3, tmp_path)
    document = json.loads((tmp_path / "replays" / "step-00000003.json").read_text(encoding="utf-8"))
    assert len(set(document["episode_map"])) > 1
    for route, index in zip(document["route_points"], document["episode_map"], strict=True):
        centers = np.asarray(document["area_maps"][index]["areas"])
        assert np.linalg.norm(centers - np.asarray(route[0]), axis=1).min() < 1.0


def _walking_target_trace(lead_degrees: float, *, in_sight: bool = True, moving: bool = True) -> aimexam.ViewTrace:
    """A bot at the origin; the target walks along a line 1000 units away, and the view is `lead_degrees` ahead of
    the line to the target's current position, in the direction the target moves."""
    steps = 20
    x = np.full(steps, 1000.0)
    y = np.arange(steps) * 20.0 if moving else np.zeros(steps)
    target = np.stack([x, y, np.zeros(steps)], axis=-1)[:, None, :]
    bot = np.zeros((steps, 1, 3))
    yaw = np.degrees(np.arctan2(y, x)) + lead_degrees
    return aimexam.ViewTrace(
        yaw[:, None],
        np.zeros((steps, 1)),
        bot,
        target,
        np.full((steps, 1), in_sight),
        np.ones((steps, 1), dtype=bool),
    )


def test_a_view_ahead_of_the_walking_target_has_a_positive_lead() -> None:
    lead = aimexam.lead_angle(_walking_target_trace(2.0))
    assert lead is not None
    assert lead == pytest.approx(2.0)


def test_a_view_on_the_current_position_has_no_lead_and_one_behind_is_negative() -> None:
    on = aimexam.lead_angle(_walking_target_trace(0.0))
    behind = aimexam.lead_angle(_walking_target_trace(-2.0))
    assert on is not None
    assert on == pytest.approx(0.0, abs=1e-9)
    assert behind is not None
    assert behind == pytest.approx(-2.0)


def test_the_lead_counts_only_steps_where_the_target_moves_in_sight() -> None:
    assert aimexam.lead_angle(_walking_target_trace(2.0, moving=False)) is None
    assert aimexam.lead_angle(_walking_target_trace(2.0, in_sight=False)) is None


@pytest.mark.xdist_group("aimexam_exams")
def test_the_exam_reports_the_lead_and_a_negative_lead_does_not_fail_it(monkeypatch: pytest.MonkeyPatch) -> None:
    # The lead is measured after the rollouts that score the exam, and no score reads it, so the scored rollouts
    # of the first run are replayed for the runs that only change the lead.
    scored: dict[tuple[str, int, int, int], Any] = {}

    def replaying(real: Any) -> Any:
        def wrapper(policy: Policy, training: Level0Config, batch: int, seed: int) -> Any:
            key = (real.__name__, id(policy), batch, seed)
            if key not in scored:
                scored[key] = real(policy, training, batch, seed)
            return scored[key]

        return wrapper

    monkeypatch.setattr(aimexam, "_scores", replaying(aimexam._scores))
    monkeypatch.setattr(aimexam, "_style_scores", replaying(aimexam._style_scores))
    assert _exam(scripted_policy, scripted_policy)["passed"]
    for lead, leads in ((1.5, True), (-3.0, False)):
        monkeypatch.setattr(aimexam, "lead_angle", lambda trace, lead=lead: lead)
        report = _exam(scripted_policy, scripted_policy)
        assert report["results"]["lead"]["policy"]["mixed"] == lead
        assert report["leads_moving_target"] is leads
        assert report["passed"]
    monkeypatch.setattr(aimexam, "lead_angle", lambda trace: None)
    assert _exam(scripted_policy, scripted_policy)["passed"]


def test_a_target_walking_along_the_line_of_sight_gives_no_lead() -> None:
    steps = 20
    target = np.zeros((steps, 1, 3))
    target[:, 0, 0] = 1000.0 + np.arange(steps) * 20.0
    target[:, 0, 1] = np.arange(steps) * 1e-5  # float noise: its sign must not decide the lead
    trace = aimexam.ViewTrace(
        np.full((steps, 1), 1.0), np.zeros((steps, 1)), np.zeros((steps, 1, 3)), target,
        np.ones((steps, 1), dtype=bool), np.ones((steps, 1), dtype=bool),
    )  # fmt: skip
    assert aimexam.lead_angle(trace) is None


def test_a_view_still_turning_toward_the_target_is_not_a_lead() -> None:
    far = _walking_target_trace(60.0)
    assert aimexam.lead_angle(far) is None


def test_the_scripted_controller_aims_at_the_current_position_so_it_does_not_lead() -> None:
    for setting in ("low", "high"):
        config = aimexam.aim_config(exam_config(Level0Config(batch=16), setting, 16))
        kinds = jnp.full(16, aimexam.KINDS.index("moving"), jnp.int32)
        _, trace = aimexam.rollout_with_views(jax.random.key(7), config, scripted_policy, kinds)
        lead = aimexam.lead_angle(trace)
        assert lead is not None
        assert lead < 0.0


@pytest.mark.xdist_group("aimexam_stage")
def test_the_stage_exam_reports_the_lead_on_the_moving_target_for_both_players_and_splits(
    stage_exam: dict[str, Any],
) -> None:
    exam = stage_exam
    for split in ("training", "holdout"):
        for who in ("policy", "scripted"):
            entry = exam[split][who]
            assert entry["lead_measured"] in (0.0, 1.0)
            assert ("lead" in entry) == (entry["lead_measured"] == 1.0)
    assert any("lead" in exam[s]["scripted"] for s in ("training", "holdout"))


SPLITS = ("training", "holdout")


SHOWN_ONLY = ("lead", "fire_on_target", "path_error", "reach_rate_close", "reach_rate_mid", "reach_rate_long")


def test_how_the_bot_aims_and_where_it_walks_is_shown_and_never_judged_in_the_aim_stage() -> None:
    assert {m.key for m in LEVEL0_AIM.metrics} >= set(SHOWN_ONLY)
    assert {r.metric for r in LEVEL0_AIM.rules}.isdisjoint(SHOWN_ONLY)


# What decides whether the aim stage passes: the health removed from each kind of target and at each range, the time an
# ordered reload takes, and the return in training. Each is compared with the scripted bot.
AIM_GATES = (
    *(f"health_removed_{group}" for group in (*aimexam.KINDS, "close", "mid", "long")),
    "reload_seconds",
    "return",
)


def _aim_stage_passes(**learner: float) -> bool:
    """Whether the aim stage passes a bot that does as well as the scripted one, but for the numbers in `learner`."""
    scripted = {**dict.fromkeys(AIM_GATES, 70.0), "health_removed": 70.0}
    counts = {f"episodes_{group}": 100.0 for group in (*aimexam.KINDS, "close", "mid", "long", "reload")}
    exam = {
        split: {
            "policy": {**scripted, **counts, **learner},
            "scripted": scripted,
            "spread": {"health_removed_moving": 5.0},
        }
        for split in SPLITS
    }
    # It started from a bot that removed less health, so it has learned something.
    return LEVEL0_AIM.passes(exam, {split: {"policy": {**scripted, "health_removed": 30.0}} for split in SPLITS})


def test_the_rules_that_gate_the_aim_stage() -> None:
    assert sorted(r.metric for r in LEVEL0_AIM.rules if r.gate) == sorted(AIM_GATES)
    assert all(r.reference == "scripted" for r in LEVEL0_AIM.rules)
    assert _aim_stage_passes()


@pytest.mark.parametrize("metric", AIM_GATES)
def test_a_bot_that_fails_one_rule_of_the_aim_stage_fails_its_exam(metric: str) -> None:
    worse = 80.0 if metric == "reload_seconds" else 60.0
    assert not _aim_stage_passes(**{metric: worse})


def test_a_bot_that_aims_well_and_never_hits_fails_the_aim_stage() -> None:
    aims_well = {"fire_on_target": 1.0, "path_error": 0.0, **{f"reach_rate_{r}": 1.0 for r in ("close", "mid", "long")}}
    removes_nothing = {m: 0.0 for m in ("health_removed", *AIM_GATES) if m.startswith("health_removed")}
    assert _aim_stage_passes(**aims_well)
    assert not _aim_stage_passes(**aims_well, **removes_nothing)


def test_a_shortfall_inside_the_noise_of_the_exam_passes_the_aim_stage() -> None:
    # Exactly the exam's spread below the scripted bot passes, and one point more fails.
    assert _aim_stage_passes(health_removed_moving=65.0)
    assert not _aim_stage_passes(health_removed_moving=64.0)


def _shots_trace(
    hits: list[bool], *, fire: bool = True, in_sight: bool = True, exposed: bool = True, counted: bool = True
) -> aimexam.ViewTrace:
    """One episode with a step for each entry of `hits`: the simulator's decision for each shot."""
    steps = len(hits)
    return aimexam.ViewTrace(
        np.zeros((steps, 1)),
        np.zeros((steps, 1)),
        np.zeros((steps, 1, 3)),
        np.zeros((steps, 1, 3)),
        np.full((steps, 1), exposed),
        np.full((steps, 1), counted),
        np.full((steps, 1), fire),
        np.asarray(hits)[:, None],
        np.full((steps, 1), in_sight),
    )


def test_shots_on_target_are_the_share_of_counted_shots_the_simulator_scored_as_hits() -> None:
    assert aimexam.fire_on_target(_shots_trace([True, False, False, False])) == 0.25
    assert aimexam.fire_on_target(_shots_trace([True, True, True])) == 1.0
    assert aimexam.fire_on_target(_shots_trace([False, False])) == 0.0


def test_only_steps_with_the_trigger_held_and_the_target_in_sight_count_as_shots() -> None:
    assert aimexam.fire_on_target(_shots_trace([True], fire=False)) is None
    assert aimexam.fire_on_target(_shots_trace([True], in_sight=False)) is None
    assert aimexam.fire_on_target(_shots_trace([True], counted=False)) is None
    # The target seeing the bot is not the bot seeing the target.
    assert aimexam.fire_on_target(_shots_trace([True], exposed=False)) == 1.0
    assert aimexam.fire_on_target(_shots_trace([True])._replace(fire=None)) is None
    assert aimexam.fire_on_target(_shots_trace([True])._replace(hit=None)) is None


def test_shots_on_target_are_at_least_the_hits_over_the_rounds_fired_in_sight_in_every_episode() -> None:
    config = replace(_training(), batch=4)
    for kind in ("moving", "static"):
        kinds = jnp.full(4, aimexam.KINDS.index(kind), jnp.int32)
        played, trace = aimexam.rollout_with_views(jax.random.key(0), config, scripted_policy, kinds)
        info = played.info
        counted = np.asarray(info.counted)
        rounds = (np.asarray(info.fired) > 0) & np.asarray(info.in_sight) & counted
        hits = np.asarray(info.hit) & counted
        assert rounds.sum() > 0
        for e in range(4):
            one = jax.tree.map(lambda a, e=e: a[:, e : e + 1], trace)
            share = aimexam.fire_on_target(one)
            if rounds[:, e].sum() == 0:
                assert share is None
            else:
                assert share is not None
                assert share >= hits[:, e].sum() / rounds[:, e].sum() - 1e-9


@pytest.mark.xdist_group("aimexam_stage")
def test_the_stage_exam_reports_the_share_of_shots_on_target_for_both_players(stage_exam: dict[str, Any]) -> None:
    exam = stage_exam
    for split in ("training", "holdout"):
        for who in ("policy", "scripted"):
            entry = exam[split][who]
            assert entry["fire_measured"] in (0.0, 1.0)
            assert ("fire_on_target" in entry) == (entry["fire_measured"] == 1.0)
            assert 0.0 <= entry.get("fire_on_target", 0.0) <= 1.0
    assert any("fire_on_target" in exam[s]["scripted"] for s in ("training", "holdout"))


def test_the_stage_exam_reports_the_range_fallbacks_of_each_map_for_both_players(stage_exam: dict[str, Any]) -> None:
    for split in ("training", "holdout"):
        for who in ("policy", "scripted"):
            entry = stage_exam[split][who]
            keys = [k for k in entry if k.startswith("map_fallbacks_")]
            assert keys
            for bucket in ranges.RANGE_NAMES:
                assert sum(entry[k] for k in keys if k.endswith(f"_{bucket}")) == entry[f"range_fallbacks_{bucket}"]


def test_the_stop_and_aim_benchmark_does_not_wait_for_its_aim_punch() -> None:
    config = aimexam.aim_config(Level0Config(batch=16, episode_seconds=6.0, guns="full"))
    kinds = jnp.full(config.batch, aimexam.KINDS.index("static"), jnp.int32)
    played = aimexam.rollout(jax.random.key(2), config, aimexam.stop_and_aim_policy, kinds)
    settled = np.asarray(played.observations.recoil_settled)
    fire = np.asarray(played.actions.fire)
    assert (fire & ~settled).any()


def _scripted_lead(decision_noise: float) -> float:
    config = aimexam.aim_config(exam_config(Level0Config(batch=512), "high", 512))
    # No range rule: the lag from the decision noise is measured on targets from any distance.
    noise = {**config.knob_ranges, "decision_noise": (decision_noise, decision_noise)}
    config = replace(config, knob_ranges=noise, range_shares={})
    kinds = jnp.full(config.batch, aimexam.KINDS.index("moving"), jnp.int32)
    lead = aimexam.lead_angle(aimexam.rollout_with_views(jax.random.key(4), config, scripted_policy, kinds)[1])
    assert lead is not None
    return lead


def test_decision_noise_holds_back_the_scripted_aim_on_a_moving_target() -> None:
    # The scripted aim turns toward the target as of the decision the noise picked, so it lags more. The lead of one
    # episode scatters by more than the noise adds: over 16 episodes the difference changes its sign with the seed.
    # Over 512 episodes with this noise it is -0.13 to -0.19 degrees for seeds 4 to 7.
    assert _scripted_lead(0.6) < _scripted_lead(0.0) - 0.1


def test_aim_reset_runs_inside_jit_on_regions_with_a_hull_field() -> None:
    names = ("yard_coop",)
    config = Level0Config(batch=4, episode_seconds=1.0, region_sources={n: _yard(n) for n in names}, region_count=1)
    config = replace(config, held_out=())
    kinds = jnp.zeros(4, jnp.int32)
    state, obs = jax.jit(lambda k: aimexam.reset_kinds(k, config, kinds))(jax.random.key(1))
    assert bool(state.has_hull.all())
    assert obs.position.shape[0] == 4


def test_leaving_the_route_costs_no_reward_in_the_aim_stage() -> None:
    weights = aimexam.aim_config(Level0Config()).reward_weights
    assert weights["path_error"] == 0.0
    assert weights["hit"] > 0.0


@pytest.mark.xdist_group("aimexam_exams")
def test_the_exam_reports_the_path_error_and_fails_a_policy_that_leaves_the_route(
    stronger_aimer_exam: dict[str, Any],
) -> None:
    assert all(stronger_aimer_exam["keeps_route"].values())
    assert "path_error" in stronger_aimer_exam["results"]["policy"]["moving"]["mixed"]
    results = stronger_aimer_exam["results"]
    results = {
        **results,
        "policy": {
            k: {
                s: {**v, "path_error": results["benchmark"][k][s]["path_error"] + aimexam.PATH_MARGIN + 1.0}
                for s, v in by.items()
            }
            for k, by in results["policy"].items()
        },
    }
    assert not any(aimexam._rules(results)["keeps_route"].values())
    results["policy"] = {
        k: {
            s: {**v, "path_error": results["benchmark"][k][s]["path_error"] + aimexam.PATH_MARGIN}
            for s, v in by.items()
        }
        for k, by in results["policy"].items()
    }
    assert all(aimexam._rules(results)["keeps_route"].values())


def test_reaching_the_goal_is_a_gated_rule_of_the_move_and_shoot_stage() -> None:
    rules = {r.metric: r for r in LEVEL0_MOVE_AND_SHOOT.rules}
    for name in ("close", "mid", "long"):
        rule = rules[f"reach_rate_{name}"]
        assert rule.reference == "scripted"
        assert rule.gate is True
        assert rule.count_key == f"episodes_{name}"


def test_the_aim_exam_fails_a_policy_that_never_arrives_where_the_benchmark_does() -> None:
    def results(reach: float) -> dict[str, Any]:
        cell = {"reach_rate_close": reach, "reach_rate_mid": None}
        return {k: {s: dict(cell) for s in SETTINGS} for k in aimexam.KINDS}

    assert all(aimexam._reaches_goal(results(0.9), results(0.9)).values())
    assert not any(aimexam._reaches_goal(results(0.0), results(0.9)).values())


def _played(policy: Policy, kind: str) -> tuple[Any, Any]:
    config = aimexam.aim_config(_training(batch=32, episode_seconds=4.0))
    kinds = jnp.full(config.batch, aimexam.KINDS.index(kind), jnp.int32)
    played = aimexam.rollout(jax.random.key(5), config, policy, kinds)
    return played, config


def test_the_stop_and_aim_benchmark_stops_only_in_sight_and_within_the_slack() -> None:
    played, _ = _played(aimexam.stop_and_aim_policy, "static")
    obs = played.observations
    seen = np.asarray(obs.target_visible)
    fire = np.asarray(played.actions.fire)
    walks = np.asarray(played.actions.has_move_point)
    behind = np.linalg.norm(np.asarray(obs.route_point - obs.position)[..., :2], axis=-1)
    within_slack = behind <= RUN_SPEED * aimexam.STOP_SLACK
    assert fire.any()
    assert not (fire & ~seen).any()
    assert (walks == ~(seen & within_slack)).all()
    assert (seen & within_slack).any()
    assert (seen & ~within_slack).any()


def _sweep_results(policy: float, bench: float, walker: float | None) -> dict[str, Any]:
    def cell(rate: float) -> dict[str, Any]:
        return {"hit_rate_in_sight": rate, "time_to_first_hit": 1.0, "path_error": 0.0}

    def scores(rate: float) -> dict[str, Any]:
        return {k: {s: cell(rate) for s in SETTINGS} for k in aimexam.KINDS}

    results = {"policy": scores(policy), "benchmark": scores(bench), "warm_start": scores(0.0)}
    if walker is not None:
        results["walker"] = scores(walker)
    return results


def test_the_skill_sweep_hit_rate_bar_is_the_walker_when_it_is_higher() -> None:
    margin = aimexam.HIT_MARGIN
    assert all(aimexam._rules(_sweep_results(0.5, 0.4, 0.5 + margin))["near_benchmark"].values())
    assert not any(aimexam._rules(_sweep_results(0.5, 0.4, 0.5 + margin + 0.01))["near_benchmark"].values())


def test_the_skill_sweep_hit_rate_bar_is_stop_and_aim_when_it_is_higher() -> None:
    margin = aimexam.HIT_MARGIN
    assert all(aimexam._rules(_sweep_results(0.5, 0.5 + margin, 0.3))["near_benchmark"].values())
    assert not any(aimexam._rules(_sweep_results(0.5, 0.5 + margin + 0.01, 0.3))["near_benchmark"].values())


def _scripted_hit_rate(*, measured_aim: bool, monkeypatch: pytest.MonkeyPatch) -> float:
    """The scripted aim's hit rate over the aim exam's kinds at the measured aim angle, with the measured aim
    model on or off. Both runs draw the same seeds and the same angle knob."""
    monkeypatch.setattr("mapgen.sim.settings.HUMAN_AIM", measured_aim)
    jax.clear_caches()
    config = aimexam.aim_config(exam_config(Level0Config(batch=64), "mid", 64))
    knobs = {**config.knob_ranges, "aim_spread": (MEASURED_AIM_SPREAD, MEASURED_AIM_SPREAD)}
    config = replace(config, knob_ranges=knobs, range_shares={})
    kinds = jnp.arange(config.batch, dtype=jnp.int32) % len(aimexam.KINDS)
    played = aimexam.rollout(jax.random.key(7), config, scripted_policy, kinds)
    return aimexam.aim_scores(played, config)["hit_rate"]


def test_the_measured_aim_model_lowers_the_scripted_aims_hit_rate(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    off = _scripted_hit_rate(measured_aim=False, monkeypatch=monkeypatch)
    on = _scripted_hit_rate(measured_aim=True, monkeypatch=monkeypatch)
    with capsys.disabled():
        print(f"\nscripted aim hit rate: aim off {off:.4f}, aim on {on:.4f}")
    assert on < off


def test_a_bound_policy_plays_the_same_rollout_as_the_same_policy_closed_over_its_params() -> None:
    config = aimexam.aim_config(_training())
    kinds = jnp.arange(config.batch) % len(aimexam.KINDS)
    key = jax.random.key(3)
    offset = jnp.float32(0.5)

    def bound(params: Any, obs: Observation, k: jax.Array) -> IntentArrays:
        base = scripted_policy(obs, k)
        return base._replace(fire=base.fire & (params > 0))

    def closed(obs: Observation, k: jax.Array) -> IntentArrays:
        return bound(offset, obs, k)

    a, views_a = aimexam.rollout_with_views(key, config, aimexam.BoundPolicy(bound, offset), kinds)
    b, views_b = aimexam.rollout_with_views(key, config, closed, kinds)
    for x, y in zip(jax.tree.leaves((a, views_a)), jax.tree.leaves((b, views_b)), strict=True):
        np.testing.assert_allclose(np.asarray(x, np.float64), np.asarray(y, np.float64), rtol=1e-6, atol=1e-4)


def test_new_params_of_a_bound_policy_reuse_the_compiled_rollout() -> None:
    config = aimexam.aim_config(_training())
    kinds = jnp.arange(config.batch) % len(aimexam.KINDS)

    def act(params: Any, obs: Observation, k: jax.Array) -> IntentArrays:
        base = scripted_policy(obs, k)
        return base._replace(fire=base.fire & (params > 0))

    aimexam.rollout(jax.random.key(1), config, aimexam.BoundPolicy(act, jnp.float32(1.0)), kinds)
    size = aimexam._scan_views._cache_size()  # ty: ignore[missing-attribute]
    fired = aimexam.rollout(jax.random.key(1), config, aimexam.BoundPolicy(act, jnp.float32(1.0)), kinds)
    silent = aimexam.rollout(jax.random.key(1), config, aimexam.BoundPolicy(act, jnp.float32(-1.0)), kinds)
    assert aimexam._scan_views._cache_size() == size  # ty: ignore[missing-attribute]
    assert np.asarray(fired.actions.fire).any()
    assert not np.asarray(silent.actions.fire).any()
