"""Every metric that a curriculum stage declares comes out of its exam, and can change.

A stage names its metrics, its main metric and the metrics and counts of its rules as text. A name that no exam gives
is a rule that judges nothing. A metric with one value for every player is a rule that nobody can fail. Two metrics
that always agree are one measurement under two names. So each stage's own exam runs here at a tiny size with the
switches of the gate run, on small maps that have every kind of ground and sight, and with other players in the
learner's place."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam, curriculum_run, grenadeenv, level0env, movementexam, positionalexam, skillexam
from mapgen.sim.curriculum import (
    CURRICULUM,
    FALL_HEALTH_CASES,
    LEVEL0_MOVEMENT,
    LEVEL1,
    ExamRule,
    StageDeclaration,
)
from mapgen.sim.grenadeenv import Action, Episode, scripted_policy
from mapgen.sim.jaxmotor import NO_PRIMITIVE
from mapgen.sim.level0env import Observation
from mapgen.sim.level2stage import LEVEL2
from mapgen.sim.regions import Region
from mapgen.sim.skillstage import SkillEnvironment
from mapgen.sim.trainer import TrainConfig, read_config
from tests.sim.level0_shared import quick_compiles
from tests.sim.test_grenadeexam import FLOOR, WALL, _config
from tests.sim.test_movementexam import _line, _maps
from tests.sim.test_positionalexam import _training

pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")

GATE_CONFIG = Path(__file__).parents[2] / "trainer" / "config.yaml"
TINY = {"hidden": 8, "rollout_episodes": 8, "exam_episodes": 32, "episode_seconds": 2.0}
SETTINGS: TrainConfig = read_config(GATE_CONFIG).model_copy(update=TINY)
STAGES: dict[str, StageDeclaration] = {s.name: s for s in curriculum_run.stages_for(SETTINGS)}
# The stages whose rules and exams are designed after the simulator phase. This list may only shrink.
NOT_DESIGNED = {
    "level1-1-one-v-one",
    "level1-2-many-v-many",
    "level1-3-many-v-many-respawns",
    "level1-4-many-v-many-fire",
    "level2-many-v-many-respawns",
    "level2-one-checkpoint",
    "level2-several-checkpoints",
    "level2-caches",
    "level2-counterattacks",
}
DESIGNED = [name for name in STAGES if name not in NOT_DESIGNED]
KEY = jax.random.key(0)
Player = Callable[[Observation], Any]


def _ordered(obs: Observation) -> Any:
    """Plays as a stage's reference does: it carries out its order and shoots."""
    intents = level0env.scripted_policy(obs, KEY)
    assert obs.order is not None
    return intents._replace(
        reload=jnp.zeros_like(intents.fire),  # as the learner: only its order starts a reload
        primitive=obs.order.primitive,
        primitive_point=obs.order.primitive_point,
        primitive_side=obs.order.primitive_side,
    )


def _obeys_by_gait(obs: Observation) -> jax.Array:
    """The first part of the episodes: none of them for the first gait of the hold exam, more for each later one. So
    each gait has its own share of orders carried out, and no two agree by chance."""
    gaits = positionalexam.GAITS
    speeds, crouches = jnp.array([speed for _, speed, _ in gaits]), jnp.array([crouch for *_, crouch in gaits])
    assert obs.order is not None
    apart = jnp.abs(obs.order.speed[:, None] - speeds) + 1e3 * (obs.order.crouch[:, None] != crouches)
    batch = obs.time.shape[0]
    return jnp.arange(batch) * len(gaits) < jnp.argmin(apart, axis=-1) * batch


def _careless(obs: Observation) -> Any:
    """Holds the trigger and, two steps in three, walks off along x, whatever the order says. It carries out a peek or a
    corner only in the episodes of `_obeys_by_gait`."""
    follows = jnp.round(obs.time * 10.0) % 3 == 0
    intents = _ordered(obs)
    obeys = (intents.primitive != NO_PRIMITIVE) & _obeys_by_gait(obs)
    stray = obs.position + jnp.array([400.0, 0.0, 0.0])
    return intents._replace(
        move_point=jnp.where((follows | obeys)[:, None], obs.waypoint, stray),
        fire=jnp.ones_like(intents.fire),
        primitive=jnp.where(obeys, intents.primitive, NO_PRIMITIVE),
    )


def _unsteady_thrower() -> grenadeenv.Policy:
    """The reference's throw with a shaking hand, another shake at each throw: some throws land and some miss. Every
    other throw leaves the hand at once, so its grenade lies on the ground before it goes off."""
    rng = np.random.default_rng(0)

    def thrower(ep: Episode, seed: int) -> Action:
        action = scripted_policy(ep, seed)
        cook = np.where(np.arange(len(action.cook)) % 2, action.cook, 0.0)
        return action._replace(yaw=action.yaw + rng.normal(0.0, 1.0, action.yaw.shape), cook=cook)

    return thrower


def _step_by_step(policy: Any, params: Any, state: Any, obs: Any, keys: Any) -> Any:
    """`aimexam._scan_views` with the one compiled step that all players share, not a compiled scan for each player."""
    steps = []
    for key in keys:
        action = policy(obs, key) if params is None else policy(params, obs, key)
        result = level0env.step(state, action)
        fired = action.fire if result.info.shots is None else result.info.shots > 0
        view = aimexam._view(state, result.info, fired)
        steps.append((obs, action, result.reward, result.info, view))
        state, obs = result.state, result.observation
    *played, views = jax.tree.map(lambda *each: jnp.stack(each), *steps)
    return level0env.Rollout(*played), views


def _movement_maps() -> tuple[Region, ...]:
    """A line of areas for each kind of ground and each way a route can meet a drop."""
    beside = _line("beside a drop", [0.0] * 5)
    beside.centers[2][2] = 250.0
    beside = replace(beside, edge_kinds={**beside.edge_kinds, (2, 3): "drop"})
    # Few episodes are left for flat ground when each other kind takes its share, so more maps than one have it.
    level = (_line(f"level {i}", [0.0] * 5) for i in range(6))
    return (*_maps(), _line("damaging drop", [-250.0] * 5, "drop"), beside, *level)


def _shooting_maps() -> tuple[Any, ...]:
    """The run's own maps, one with floors above and below each other, and one on which no area sees another."""
    own = level0env.Level0Config().maps()
    stairs = _line("stairs", [60.0] * 5)
    screened = _line("screened", [0.0] * 5)
    return (*own, stairs, replace(screened, visible=np.eye(len(screened.centers), dtype=np.bool_)))


def _maps_with_cover() -> tuple[Any, ...]:
    """Maps with walls: a peek or a corner is carried out only from a place that the target does not see."""
    return _training().maps()


def _some_bots_fall(play: Any) -> Any:
    """`play` with falls that no player here has on level ground: every bot loses a health of its own."""
    rng = np.random.default_rng(0)

    def played(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return [{**e, "fell": True, "fall_lost": float(rng.uniform(1.0, 90.0))} for e in play(*args, **kwargs)]

    return played


def _some_games_have_falls(numbers: Any) -> Any:
    """The numbers of a walking exam with falls that no player here has on level ground."""
    rng = np.random.default_rng(0)

    def played(*args: Any) -> dict[str, Any]:
        found = numbers(*args)
        size = found["fall_health"].size
        return {**found, "fall_health": rng.uniform(1.0, 90.0, size) * (rng.random(size) < 0.5)}

    return played


def _turns_by_height(obs: Observation, reference: Any) -> Any:
    """Turns as `reference` onto three in four points above it, one in four below it and no level one."""
    intents = reference(obs, KEY)
    assert obs.order is not None
    rise = obs.order.aim_point[:, 2] - obs.position[:, 2]
    way = jnp.linalg.norm(obs.order.aim_point[:, :2] - obs.position[:, :2], axis=-1)
    level = jnp.abs(rise) <= jnp.tan(jnp.radians(skillexam.LEVEL_SLOPE)) * way
    fourth = jnp.arange(rise.shape[0]) % 4 == 0
    obeys = ~level & ((rise > 0.0) ^ fourth)
    return intents._replace(view_change=jnp.where(obeys[:, None], intents.view_change, 0.0))


def _exams(name: str, folder: Path, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The exam of the stage `name` with each player in the learner's place, the good one first."""
    # An ordered peek needs more time than the other stages' setups: the way out, the shortest hold and the way back.
    seconds = {"episode_seconds": 6.0} if "positional" in name else {}
    env: Any = curriculum_run.environments(SETTINGS.model_copy(update=seconds), folder)[name]
    if "grenades" in name:
        # The throws need a collision mesh, and no step is compiled. A fresh network's throws all miss.
        env.train_config = replace(_config(FLOOR, WALL), batch=TINY["rollout_episodes"])
        network, table = env.exam(env.start(None)), env._table
        thrower = _unsteady_thrower()
        monkeypatch.setattr(env, "_table", lambda _policy, *args: table(thrower, *args))
        return [env.exam(env.start(None)), network]
    monkeypatch.setattr(level0env, "_SCANNABLE_POLICIES", frozenset())
    monkeypatch.setattr(aimexam, "_scan_views", _step_by_step)
    monkeypatch.setattr(positionalexam, "PRIMITIVE_HOLDS", positionalexam.PRIMITIVE_HOLDS[:1])
    state = env.start(None)

    def exam(player: Player) -> dict[str, Any]:
        monkeypatch.setattr(env.trainer, "_intent", lambda _params, obs: player(obs))
        if isinstance(env, SkillEnvironment):
            # Its games are compiled for the player they are given.
            monkeypatch.setattr(env, "_act", lambda _params, obs: player(obs))
        with quick_compiles():
            return dict(env.exam(state))

    if isinstance(env, SkillEnvironment):
        maps = _movement_maps() if env.trainer.config.stage == "movement" else _shooting_maps()
        env.train_config = replace(env.train_config, fixed_maps=maps)
        good = exam(lambda obs: env.skill.reference(obs, KEY))
        if env.skill.name == "turn":
            return [good, exam(lambda obs: _turns_by_height(obs, env.skill.reference))]
        exams = [good, exam(_careless)]
        if env.trainer.config.stage != "movement":
            return exams
        monkeypatch.setitem(skillexam._NUMBERS, env.skill.name, _some_games_have_falls(skillexam._move))
        return [*exams, exam(_careless)]
    if "movement" not in name:
        maps = _maps_with_cover() if "positional" in name else _shooting_maps()
        env.train_config = replace(env.train_config, fixed_maps=maps)
        return [exam(_ordered), exam(_careless)]
    maps, sit = _movement_maps(), movementexam.sit_episodes
    env.trainer.env = replace(env.trainer.env, fixed_maps=maps)
    monkeypatch.setattr(
        movementexam,
        "sit_episodes",
        lambda policy, config, seed, _maps=None, **kwargs: sit(policy, config, seed, maps, **kwargs),
    )
    exams = [exam(_ordered), exam(_careless)]
    monkeypatch.setattr(movementexam, "play", _some_bots_fall(movementexam.play))
    return [*exams, exam(_ordered)]


def _keys(rule: ExamRule) -> list[str]:
    return [key for key in (rule.metric, rule.count_key, rule.sample_key) if key is not None]


def _missing(stage: StageDeclaration, exam: dict[str, Any]) -> set[str]:
    """What `stage` names and its exam does not give."""
    learner = exam["holdout"]["policy"]
    missing = {m.key for m in stage.metrics if m.key not in learner}
    missing |= {key for r in stage.rules for key in _keys(r) if key not in exam[r.split]["policy"]}
    compared = [r for r in stage.rules if r.reference == "scripted"]
    missing |= {r.metric for r in compared if r.metric not in exam[r.split]["scripted"]}
    return missing | ({stage.main_metric or "no main metric"} - set(learner))


def _values(key: str, exams: list[dict[str, Any]]) -> tuple[Any, ...]:
    """What the exams give for `key`: each player's value on each split, and how far it moves with another seed."""
    return tuple(
        exam[split].get(who, {}).get(key)
        for exam in exams
        for split in ("training", "holdout")
        for who in ("policy", "spread")
    )


def _fixed(stage: StageDeclaration, exams: list[dict[str, Any]]) -> set[str]:
    """The metrics of `stage` with one value for every player and every seed."""

    def moves(key: str) -> bool:
        values = _values(key, exams)
        if key.startswith("setups_rejected"):
            # The maps move it, not the player: two seeds can draw equally many setups again.
            return any(values)
        return len(set(values[::2]) - {None}) > 1 or any(values[1::2])

    return {m.key for m in stage.metrics if not moves(m.key)}


def _twins(stage: StageDeclaration, exams: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """The pairs of metrics of `stage` that agree for every player and every seed. The setups drawn again are left out:
    they describe the maps, and the kinds of one exam share their map draw."""
    keys = [m.key for m in stage.metrics if not m.key.startswith("setups_rejected")]
    return {(a, b) for a, b in itertools.combinations(keys, 2) if _values(a, exams) == _values(b, exams)}


@pytest.mark.parametrize("name", DESIGNED)
def test_the_exam_gives_every_declared_metric_and_each_can_change(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage, exams = STAGES[name], _exams(name, tmp_path, monkeypatch)
    assert _missing(stage, exams[0]) == set()
    assert _fixed(stage, exams) == set()
    assert _twins(stage, exams) == set()


@pytest.mark.parametrize("name", DESIGNED)
def test_a_stage_has_a_rule_that_can_fail_it_and_every_rule_judges_a_declared_metric(name: str) -> None:
    stage = STAGES[name]
    declared = {m.key for m in stage.metrics}
    assert any(rule.gate and not rule.unused for rule in stage.rules)
    assert {rule.metric for rule in stage.rules} <= declared
    assert stage.main_metric in declared


def test_only_stages_above_level_0_wait_for_their_design() -> None:
    waiting = {s.name: s for s in (*CURRICULUM, *LEVEL2) if s.name in NOT_DESIGNED}
    assert set(waiting) == NOT_DESIGNED
    assert all(s.level > 0 for s in waiting.values())
    # A level-1 stage that has rules is designed: it leaves the list.
    assert not [s.name for s in LEVEL1 if s.rules]


def test_a_run_whose_bots_can_fall_is_judged_on_the_health_its_falls_cost() -> None:
    movement = LEVEL0_MOVEMENT.name
    without = curriculum_run.stages_for(SETTINGS.model_copy(update={"falling": False, "target_fires": False}))
    cases = {f"fall_health_{case}" for case in FALL_HEALTH_CASES}
    assert cases <= {r.metric for r in STAGES[movement].rules if r.gate}
    assert not cases & {r.metric for s in without if s.name == movement for r in s.rules}


def test_the_aim_exam_counts_only_targets_that_are_really_above_or_below() -> None:
    heights = np.array([0.0, 0.0, aimexam.VERTICAL_GAP, -aimexam.VERTICAL_GAP, -500.0])
    bot = np.zeros((1, len(heights), 3))
    nowhere = level0env.Observation(**dict.fromkeys(level0env.Observation._fields))
    target = bot + heights[None, :, None] * np.array([0.0, 0.0, 1.0])
    seen = nowhere._replace(position=bot, target_position=target)
    nothing: Any = None
    played = level0env.Rollout(seen, nothing, nothing, nothing)
    counts = {kind: int(aimexam.of_kind(played, kind).sum()) for kind in aimexam.KINDS}
    assert counts == {"static": 5, "moving": 5, "above": 1, "below": 2}
    # The scores of a kind come from its own episodes alone.
    below = np.asarray(aimexam.kind_only(played, "below").observations.target_position)
    assert (below[0, :, 2] <= -aimexam.VERTICAL_GAP).all()
    assert below.shape == (1, 2, 3)


def test_a_run_with_orders_has_no_rule_on_the_reloads_that_its_orders_start() -> None:
    name = "level0-3-move-and-shoot"
    without = {s.name: s for s in curriculum_run.stages_for(SETTINGS.model_copy(update={"orders": False}))}
    assert "bad_reload_seconds" in {r.metric for r in without[name].rules}
    assert "bad_reload_seconds" not in {m.key for m in STAGES[name].metrics} | {r.metric for r in STAGES[name].rules}


@pytest.fixture(scope="module")
def throws(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[StageDeclaration, list[dict[str, Any]]]]:
    """The grenade stage, whose exam compiles no step."""
    name = next(n for n in DESIGNED if "grenades" in n)
    with pytest.MonkeyPatch.context() as patch:
        yield STAGES[name], _exams(name, tmp_path_factory.mktemp("throws"), patch)


def test_a_name_that_no_exam_gives_is_found(throws: tuple[StageDeclaration, list[dict[str, Any]]]) -> None:
    stage, exams = throws
    assert _missing(replace(stage, main_metric="error_open_frag"), exams[0]) == {"error_open_frag"}
    first = stage.rules[0]
    for change in ({"metric": "success_frag"}, {"count_key": "throws_frag"}, {"sample_key": "few_throws"}):
        wrong = replace(first, **change)  # type: ignore[arg-type]
        assert _missing(replace(stage, rules=(wrong,)), exams[0]) == set(change.values())


def test_a_metric_that_never_moves_and_a_metric_that_copies_another_are_found(
    throws: tuple[StageDeclaration, list[dict[str, Any]]],
) -> None:
    stage, exams = throws
    one, two = stage.metrics[0].key, stage.metrics[1].key
    for exam in exams:
        for split in ("training", "holdout"):
            exam[split] = {
                "policy": {**exam[split]["policy"], one: 0.5},
                "spread": {**exam[split]["spread"], one: 0.0},
            }
    assert _fixed(stage, exams) == {one}
    for exam in exams:
        for split in ("training", "holdout"):
            for who in ("policy", "spread"):
                exam[split][who][one] = exam[split][who][two]
    assert (one, two) in _twins(stage, exams)
