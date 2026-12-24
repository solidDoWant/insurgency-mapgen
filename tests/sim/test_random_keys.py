"""Each random draw of a level-1 round has a key of its own: no two purposes and no two rounds share one, and another
seed gives other keys. The test records the keys while rounds are played with smoke, fire, fog, a flash, grenades, a
death and a respawn, so a new draw is checked without a change here. The seeds of the host's own numpy streams are
recorded too."""

from __future__ import annotations

import ast
import importlib
import traceback
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mapgen
from mapgen.sim import jaxbatch, level1draws, level1env, level1hearing, sight
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosive_use import FRAG, ExplosiveFeatures
from mapgen.sim.level1env import OPPONENT_TEAM, Level1Config, Level1Env
from mapgen.sim.settings import PositionNoise
from tests.sim.test_fire_rows import _cloud, _light
from tests.sim.test_level1env import _region_map, _tables
from tests.sim.test_live_grenades import _throw

ROUNDS = 3
STEPS = 3
SOURCES = str(Path(mapgen.__file__).parent)
DRAWS = ("uniform", "normal", "gumbel", "randint", "bernoulli", "categorical", "exponential", "choice", "permutation")
Key = tuple[int, ...]


def _purpose(name: str, shape: Any) -> str:
    """What the running draw is for: the lines that led to it. A held look is one look with several readers in a tick,
    so its purpose is the rule that asks for it and the shape of what is looked at. A flash blinds a player once,
    whatever the player looks at. The rounds of a step go in one order, which who fires, who dies and who is hit last
    all read (`round_order`)."""
    stack = [f for f in traceback.extract_stack() if f.filename.startswith(SOURCES)]
    names = [f.name for f in stack]
    if "flash_passes" in names:
        return f"flash {name} {names[names.index('flash_passes') :]}:{stack[-1].lineno}"
    if "round_order.py" in {Path(f.filename).name for f in stack[-1:]}:
        return f"order of the rounds {shape} {name}:{stack[-1].lineno}"
    if "held_draws" in names:
        at = names.index("held_draws")
        return f"look of {names[at - 1]} {shape} {name}:{stack[-1].lineno}"
    return name + " " + " < ".join(f"{Path(f.filename).name}:{f.lineno}" for f in reversed(stack[-4:]))


class Recorder:
    """The keys of every draw, by tick and purpose, while `on`."""

    def __init__(self) -> None:
        self.on = False
        self.tick = 0
        self.keys: dict[tuple[int, str], set[Key]] = defaultdict(set)
        self.seeds: dict[Key, set[str]] = defaultdict(set)

    def add(self, purpose: str, keys: Any) -> None:
        if self.on:
            self.keys[self.tick, purpose] |= {tuple(k) for k in np.asarray(keys).reshape(-1, 2).tolist()}

    def wrap(self, name: str, draw: Callable[..., Any]) -> Callable[..., Any]:
        def recorded(key: Any, *args: Any, **kwargs: Any) -> Any:
            shape = kwargs.get("shape", args[0] if args else ())
            purpose = _purpose(name, shape)
            typed = jnp.issubdtype(key.dtype, jax.dtypes.prng_key)
            jax.debug.callback(lambda k: self.add(purpose, k), jax.random.key_data(key) if typed else key)
            return draw(key, *args, **kwargs)

        return recorded

    def wrap_seeds(self, sequence: Callable[..., Any]) -> Callable[..., Any]:
        def recorded(entropy: Any = None, **kwargs: Any) -> Any:
            assert entropy is not None, "a stream without a seed"
            parts = [int(part) for part in np.atleast_1d(np.asarray(entropy, dtype=object))]
            while parts[-1:] == [0]:
                parts.pop()  # numpy fills a short seed up with zeros, so these are one stream
            stack = [f for f in traceback.extract_stack() if f.filename.startswith(SOURCES) and f.name != "_draws"]
            self.seeds[tuple(parts)].add(f"seed {Path(stack[-1].filename).name}:{stack[-1].lineno}")
            return sequence(entropy, **kwargs)

        return recorded

    def faults(self, rounds: int) -> list[str]:
        """The keys that two purposes share in a tick, and the purposes that have not one key (or n) per round."""
        found = []
        for tick in {t for t, _ in self.keys}:
            users: dict[Key, set[str]] = defaultdict(set)
            for (at, purpose), keys in self.keys.items():
                if at == tick:
                    for key in keys:
                        users[key].add(purpose)
                    if len(keys) % rounds:
                        found.append(f"{purpose}: {len(keys)} keys for {rounds} rounds")
            shared = Counter(tuple(sorted(u)) for u in users.values() if len(u) > 1)
            found += [f"{n} keys shared by {who}" for who, n in shared.items()]
        found += [f"seed {seed} shared by {sorted(who)}" for seed, who in self.seeds.items() if len(who) > 1]
        return sorted(set(found))

    def all_keys(self) -> set[Key]:
        return set().union(*self.keys.values())

    def clear(self) -> None:
        self.keys.clear()
        self.seeds.clear()


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Iterator[Recorder]:
    """Records the draws of everything that is traced in the test; nothing compiled before or in it is used outside."""
    record = Recorder()
    jaxbatch.clear_loop_cache()
    jax.clear_caches()
    for name in (*DRAWS, "split"):
        monkeypatch.setattr(jax.random, name, record.wrap(name, getattr(jax.random, name)))
    monkeypatch.setattr(np.random, "SeedSequence", record.wrap_seeds(np.random.SeedSequence))
    yield record
    monkeypatch.undo()
    jaxbatch.clear_loop_cache()
    jax.clear_caches()


def _replace_dead(env: Level1Env) -> None:
    """Every dead agent comes back where it was, by the one step that all respawn rules use."""
    batch = env.batch
    state = {name: jnp.asarray(value) for name, value in batch.state.items()}
    batch.state = jax.vmap(lambda s: batch.place_round(s, ~s["alive"], s["area_index"]))(state)


def _play(record: Recorder, seed: int) -> None:
    """Some steps of rounds with everything in play that hides a player, and one bot that dies and comes back."""
    stage = LEVEL1[1].stage
    kinds = ExplosiveFeatures(frag=True, smoke=True, flash=True, launcher=True, fire=True)
    config = Level1Config(
        stage=replace(stage, features=replace(stage.features, explosives=kinds, respawns=True)),
        learners=2,
        opponents_count=2,
        rounds=ROUNDS,
        episode_seconds=20.0,
        contract=False,
        live_grenades=True,
        fire_rows=True,
        footsteps=True,
        kit_stats=True,
        position_noise=PositionNoise(),
    )
    record.clear()
    env = Level1Env(_region_map(), config, seed, explosive_tables=_tables())
    env.batch.set_fog((0.0, 4000.0, 0.5))
    _cloud(env, 150.0)
    _light(env, (300.0, 0.0, 0.0))
    _throw(env, thrower=2, target=0, kind=FRAG, landed_ago=1, fuse_left=2)
    state = env.batch.state
    blinded = np.asarray(state["blind_peak"]).shape
    state["blind_peak"] = jnp.full(blinded, 0.5, jnp.float32)
    state["blind_from"], state["blind_ticks"] = jnp.zeros(blinded, jnp.int32), jnp.full(blinded, 200, jnp.int32)
    before, died = np.array(state["respawns"])[:, 0], False
    record.on = True
    for step in range(STEPS):
        if step == 1:
            health = np.asarray(env.batch.state["health"])
            env.batch.state["health"] = np.where(np.arange(blinded[1]) == 0, 0.0, health)
        if step == 2:
            died = not np.asarray(env.batch.state["alive"])[:, 0].any()
            _replace_dead(env)
        env.observation()
        env.observation(OPPONENT_TEAM)
        env.step(None)
        jax.effects_barrier()
        record.tick = int(env.batch.tick)
    record.on = False
    assert died
    assert (np.asarray(env.batch.state["respawns"])[:, 0] > before).all()


# Where the draws of the things in play come from: without these the play would prove nothing about them.
MUST_DRAW = (
    "flash ",
    "look of through_smoke",  # at the point that a round hits, and at the gun it came from
    "fireperception.py",
    "jaxbullets.py",
    "jaxexplosives.py",
    "jaxguns.py",
    "jaxskills.py",
    "level1draws.py",
    "level0recoil.py",
    "stepperception.py",
    "seed level1env.py",
    "seed level1guns.py",
)


def test_no_two_purposes_or_rounds_share_a_key_and_another_seed_gives_other_keys(recorder: Recorder) -> None:
    _play(recorder, 3)
    keys, seeds, faults = recorder.all_keys(), set(recorder.seeds), recorder.faults(ROUNDS)
    purposes = {purpose for _, purpose in recorder.keys} | set().union(*recorder.seeds.values())
    assert not [need for need in MUST_DRAW if not any(need in purpose for purpose in purposes)]
    assert not faults
    _play(recorder, 4)
    assert not keys & recorder.all_keys()
    assert not seeds & recorder.seeds.keys()


def test_each_kind_of_thing_that_a_bot_looks_at_has_a_stream_of_its_own() -> None:
    """The recorder takes all readers of a held look for one purpose, so it can't tell two kinds of things apart."""
    streams = {name: value for name, value in vars(level1hearing).items() if name.endswith("_LOOK_STREAM")}
    streams |= {name: value for name, value in vars(sight).items() if name.endswith("_SEED")}
    assert {"CHARGE_LOOK_STREAM", "GRENADE_LOOK_STREAM", "LOOK_SEED", "POINT_SEED"} <= streams.keys()
    assert len(set(streams.values())) == len(streams), streams


# `SeedSequence` fills a short list up with zeros, so `[seed, n]` is the stream `[seed, n, 0]`: two draws of one round
# may never start with the same number, whatever follows it. These files draw from the seed of a level's rounds.
_ROUND_DRAWS = {1: ("level1*.py", "kit_table.py"), 2: ("level2*.py", "kit_table.py")}
# These start from a seed of their own: an exam's, from which its rounds get theirs, or a training run's.
_OTHER_SEEDS = {("level1exam.py", "group_inputs"), ("level2exam.py", "_skills"), ("level2stage.py", "_draw"),
                ("level2stage.py", "_episode"),
                ("level2stage.py", "_pick")}  # fmt: skip


def _stream_numbers(path: Path) -> set[tuple[str, int]]:
    """`(function, number)` of each numpy stream of a file: the entry of its list after the seed."""
    module = importlib.import_module(f"mapgen.sim.{path.stem}")
    found = set()
    for function in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(function, ast.FunctionDef) or (path.name, function.name) in _OTHER_SEEDS:
            continue
        for call in (n for n in ast.walk(function) if isinstance(n, ast.Call)):
            name = ast.unparse(call.func)
            if name.endswith("SeedSequence") and isinstance(call.args[0], ast.List) and len(call.args[0].elts) > 1:
                number = call.args[0].elts[1]
            else:
                continue
            value = number.value if isinstance(number, ast.Constant) else getattr(module, ast.unparse(number))
            assert isinstance(value, int), f"{path.name} {function.name}: no stream number"
            found.add((function.name, value))
    return found


@pytest.mark.parametrize("level", sorted(_ROUND_DRAWS))
def test_no_two_numpy_streams_of_a_round_start_with_the_same_number(level: int) -> None:
    users: dict[int, set[str]] = defaultdict(set)
    for pattern in _ROUND_DRAWS[level]:
        for path in sorted(Path(level1env.__file__).parent.glob(pattern)):
            for function, number in _stream_numbers(path):
                users[number].add(f"{path.name} {function}")
    assert len(users) >= 5, "the streams were not found, so this shows nothing"
    assert not {number: sorted(who) for number, who in users.items() if len(who) > 1}


def test_each_draw_from_the_key_of_a_round_has_a_number_of_its_own() -> None:
    numbers = {n: v for n, v in vars(level1draws).items() if n.isupper() and isinstance(v, int)}
    assert {"SLOW", "SPOKEN", "CALL", "TRACKER", "SEEN", "GLANCE"} <= numbers.keys()
    assert len(set(numbers.values())) == len(numbers), numbers
