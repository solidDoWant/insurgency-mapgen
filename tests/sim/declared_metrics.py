"""Every metric that a curriculum stage declares comes out of its exam, and can change.

A stage names its metrics, its main metric and the metrics and counts of its rules as text. A name that no exam gives
is a rule that judges nothing. A metric with one value for every player is a rule that nobody can fail. Two metrics
that always agree are one measurement under two names. So each stage's own exam runs here at a tiny size with the
switches of the gate run, on small maps that have every kind of ground and sight, and with other players in the
learner's place."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam, curriculum_run, grenadeenv, level0env, movementexam, positionalexam, skillexam
from mapgen.sim.curriculum import (
    ExamRule,
    StageDeclaration,
)
from mapgen.sim.grenadeenv import GRENADES, OPEN, OVER, Action, Episode, aimed, cooking, scripted_policy
from mapgen.sim.jaxmotor import NO_PRIMITIVE
from mapgen.sim.level0env import Observation
from mapgen.sim.regions import Region
from mapgen.sim.skillstage import SkillEnvironment
from mapgen.sim.trainer import TrainConfig, read_config
from tests.sim.level0_shared import quick_compiles
from tests.sim.test_grenadeexam import FLOOR, _box, _config
from tests.sim.test_movementexam import _line, _maps
from tests.sim.test_positionalexam import _training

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
    "level1-5-weapon-cache",
    "level2-many-v-many-respawns",
    "level2-one-checkpoint",
    "level2-several-checkpoints",
    "level2-caches",
    "level2-counterattacks",
    "level2-kits",
}
DESIGNED = [name for name in STAGES if name not in NOT_DESIGNED]
# The stages whose exams each test file plays, so that no file takes too long. A new stage must be put here.
FILES = {
    "test_declared_metrics.py": ("level0-5-grenades",),
    "test_declared_metrics_movement.py": ("level0-1-movement",),
    "test_declared_metrics_aim.py": ("level0-2-aim",),
    "test_declared_metrics_shooting.py": ("level0-static-fire", "level0-3-move-and-shoot"),
    "test_declared_metrics_positional.py": ("level0-4-positional-primitives", "level0-track"),
    "test_declared_metrics_walking.py": ("level0-walk", "level0-ladders", "level0-turn"),
}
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


# A wall that blocks the low arc between the first and the third area, and that a slightly higher one clears.
LOWER_WALL = _box((580.0, -400.0, 0.0), (620.0, 400.0, 150.0))


def _just_over_the_wall(ep: Episode, seed: int) -> Action:
    """The reference's throw, but a flash and an incendiary over cover take an arc just above `LOWER_WALL`. They go off
    near the target, where the reference's high arc leaves them far above it."""
    short = np.isin(ep.grenade, [GRENADES.index("flash"), GRENADES.index("incendiary")]) & (ep.geometry == OVER)
    low = aimed(ep._replace(geometry=np.full_like(ep.geometry, OPEN)), seed)
    higher = cooking(lambda *_: low._replace(pitch=low.pitch + 0.08))(ep, seed)
    action = scripted_policy(ep, seed)
    return action._replace(
        pitch=np.where(short, higher.pitch, action.pitch), cook=np.where(short, higher.cook + 0.15, action.cook)
    )


def _unsteady_thrower() -> grenadeenv.Policy:
    """`_just_over_the_wall` with a shaking hand, another shake at each throw: some throws land and some miss. Every
    other throw leaves the hand at once, so its grenade lies on the ground before it goes off. One in four is steady."""
    rng = np.random.default_rng(0)

    def thrower(ep: Episode, seed: int) -> Action:
        action = _just_over_the_wall(ep, seed)
        count = np.arange(len(action.cook))
        shake = np.where(count % 4 == 1, 0.0, rng.normal(0.0, 1.0, action.yaw.shape))
        return action._replace(yaw=action.yaw + shake, cook=np.where(count % 2, action.cook, 0.0))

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


def exams_of(name: str, folder: Path, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The exam of the stage `name` with each player in the learner's place, the good one first."""
    # An ordered peek needs more time than the other stages' setups: the way out, the shortest hold and the way back.
    seconds = {"episode_seconds": 6.0} if "positional" in name else {}
    env: Any = curriculum_run.environments(SETTINGS.model_copy(update=seconds), folder)[name]
    if "grenades" in name:
        # The throws need a collision mesh, and no step is compiled. A fresh network's throws all miss.
        env.train_config = replace(_config(FLOOR, LOWER_WALL), batch=TINY["rollout_episodes"])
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
        # A steady hand: of the few episodes at long range, a large drawn aim error can leave a good shooter no hit.
        steady = dict(level0env.DEFAULT_KNOB_RANGES) | {"aim_spread": (0.5, 0.5)}
        env.train_config = replace(env.train_config, fixed_maps=maps, knob_ranges=steady)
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


def missing(stage: StageDeclaration, exam: dict[str, Any]) -> set[str]:
    """What `stage` names and its exam does not give."""
    learner = exam["holdout"]["policy"]
    lost = {m.key for m in stage.metrics if m.key not in learner}
    lost |= {key for r in stage.rules for key in _keys(r) if key not in exam[r.split]["policy"]}
    compared = [r for r in stage.rules if r.reference == "scripted"]
    lost |= {r.metric for r in compared if r.metric not in exam[r.split]["scripted"]}
    return lost | ({stage.main_metric or "no main metric"} - set(learner))


def _values(key: str, exams: list[dict[str, Any]]) -> tuple[Any, ...]:
    """What the exams give for `key`: each player's value on each split, and how far it moves with another seed."""
    return tuple(
        exam[split].get(who, {}).get(key)
        for exam in exams
        for split in ("training", "holdout")
        for who in ("policy", "spread")
    )


def fixed(stage: StageDeclaration, exams: list[dict[str, Any]]) -> set[str]:
    """The metrics of `stage` with one value for every player and every seed."""

    def moves(key: str) -> bool:
        values = _values(key, exams)
        if key.startswith("setups_rejected"):
            # The maps move it, not the player: two seeds can draw equally many setups again.
            return any(values)
        return len(set(values[::2]) - {None}) > 1 or any(values[1::2])

    return {m.key for m in stage.metrics if not moves(m.key)}


def twins(stage: StageDeclaration, exams: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """The pairs of metrics of `stage` that agree for every player and every seed. The setups drawn again are left out:
    they describe the maps, and the kinds of one exam share their map draw."""
    keys = [m.key for m in stage.metrics if not m.key.startswith("setups_rejected")]
    return {(a, b) for a, b in itertools.combinations(keys, 2) if _values(a, exams) == _values(b, exams)}


def check_exam(name: str, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The exam of the stage `name` gives every declared metric, each can change, and no two are the same."""
    stage, exams = STAGES[name], exams_of(name, folder, monkeypatch)
    assert missing(stage, exams[0]) == set()
    assert fixed(stage, exams) == set()
    assert twins(stage, exams) == set()
