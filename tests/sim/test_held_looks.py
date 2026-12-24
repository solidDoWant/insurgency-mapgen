"""What hides a target hides it from every reader, and a look holds for a time: fog, smoke, darkness, glare, flash."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import jaxbatch, sight, weaponlights
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import DEFAULT_SMOKE_LIFE_TICKS
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, JaxPolicies, JaxTeam, device_tree
from mapgen.sim.jaxsightmemory import NEVER, JaxSightMemory
from mapgen.sim.settings import Concealment, Darkness, Glare, PositionNoise
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_position_noise import SHOOTER, TARGET, _record

ROUNDS = 64
DISTANCE = 1000.0
# The ticks in a row that a bot must see a target before it can fire at it.
READY_TICKS = 3
RADIUS = 200.0


def _noise(**parts: Any) -> PositionNoise:
    return PositionNoise(near=0.0, per_range=0.0, fire_time=0.0, **parts)


def _batch(
    noise: PositionNoise | None = None,
    light: float = 1000.0,
    agents: int = 2,
    seed: int = 5,
    dark: Darkness | None = None,
) -> JaxBatch:
    """An attacker and `agents - 1` defenders that see each other along a corridor, with a sight memory and guns."""
    base = corridor_map(sight=4)
    sim_map = replace(
        base, areas=(replace(base.areas[0], light=300.0), *(replace(a, light=light) for a in base.areas[1:]))
    )
    init = lambda players, *_: jnp.zeros((agents, 3), jnp.float32)  # noqa: E731
    teams = {t: JaxTeam(_record, init, jnp.float32(0)) for t in (ATTACK, DEFEND)}
    return JaxBatch(
        sim_map,
        [AgentSpec(ATTACK, ((TARGET,),)), *[AgentSpec(DEFEND, ((SHOOTER,),))] * (agents - 1)],
        seed=seed,
        rounds=ROUNDS,
        time_limit=60.0,
        hooks=(
            JaxSightMemory(),
            JaxEngagement(["rifle"] * agents),
            JaxPolicies(sim_map, teams, [TARGET], fire_perception=True, position_noise=noise),
        ),
        ends_on_arrival=False,
        low_light=dark,
        low_light_strength=1.0,
    )


def _looks(batch: JaxBatch, ticks: int, where: Any = None, **state: Any) -> np.ndarray[Any, Any]:
    """Ticks x R: whether agent 0 sees agent 1 in the batch's sight at each tick, with the bots at `where`."""
    count = len(batch.agents)
    places = np.zeros((ROUNDS, count, 3), np.float32)
    places[:] = np.array([[i * DISTANCE, 0.0, 0.0] for i in range(count)]) if where is None else where
    full = {**dict(batch.state), "positions": places, "eye_z": places[..., 2].copy()}
    full |= {k: np.broadcast_to(np.asarray(v), (ROUNDS, *np.shape(v))).copy() for k, v in state.items()}
    see = jax.jit(jax.vmap(batch.pair_sight, in_axes=(0, None)))
    return np.stack([np.asarray(see(device_tree(full), jnp.int32(t)))[:, 0, 1] for t in range(ticks)])


def _ready(looks: np.ndarray[Any, Any]) -> float:
    """The share of ticks at which the last `READY_TICKS` looks all saw the target."""
    kept = [looks[k : len(looks) - READY_TICKS + 1 + k] for k in range(READY_TICKS)]
    return float(np.logical_and.reduce(kept).mean())


def _stock(batch: JaxBatch) -> JaxBatch:
    batch._stock_viewers = jnp.ones(len(batch.agents), jnp.bool_)
    return batch


def _smoke(batch: JaxBatch, centre: tuple[float, float, float]) -> dict[str, Any]:
    """The state of one cloud at its full size, which stays through the ticks a test looks at."""
    batch.smoke_radius, batch.smoke_life_ticks = RADIUS, DEFAULT_SMOKE_LIFE_TICKS * 100
    return {
        "smoke_center": np.asarray([centre], np.float32),
        "smoke_until": np.asarray([DEFAULT_SMOKE_LIFE_TICKS * 50], np.int32),
    }


@pytest.mark.parametrize("dark", [True, False])
def test_an_enemy_missed_in_the_dark_is_not_remembered_and_not_shot_at(dark: bool) -> None:
    low = Darkness(full_light=100.0, per_dark=0.0, miss_dark=1.0)
    batch = _batch(light=0.0 if dark else 100.0, dark=low)
    shot = np.zeros(ROUNDS, bool)
    for _ in range(30):
        batch.step()
        shot |= (np.asarray(batch.state["fired_at"]) >= 0).any(axis=1)
    known = np.asarray(batch.hook_state[0]["last_tick"])[:, 0, 1] != NEVER
    assert known.any() != dark
    assert shot.any() != dark
    assert not (dark and (known.any() or shot.any()))


def test_light_fog_does_not_make_a_target_blink() -> None:
    batch = _batch()
    batch.set_fog((0.0, 2 * DISTANCE, 0.32))  # hides 16% at this range
    looks = _looks(batch, 400)
    assert looks.mean() == pytest.approx(0.84, abs=0.03)
    # With a draw of its own for every tick this was 0.84 cubed, 0.59.
    assert _ready(looks) == pytest.approx(0.84, abs=0.05)
    changes = (looks[1:] != looks[:-1]).sum(axis=0)
    assert changes.max() <= 2 * len(looks) / sight.LOOK_TICKS


def test_a_stock_bot_sees_through_fog_that_hides_a_target_from_our_bots_and_not_through_full_fog() -> None:
    ours, stock = _batch(), _stock(_batch())
    for batch in (ours, stock):
        batch.set_fog((0.0, 2 * DISTANCE, 1.2))  # hides 60% at this range
    assert _looks(ours, 1000).mean() == pytest.approx(0.4, abs=0.05)
    assert _looks(stock, 40).all()
    stock.set_fog((0.0, DISTANCE, 0.96))
    assert not _looks(stock, 40).any()


def test_our_bots_see_into_smoke_by_depth_and_a_stock_bot_never_does() -> None:
    def seen(depth: float, density: float = 1.0, stock: bool = False) -> float:
        """How often a target `depth` units inside the near edge of a cloud is seen."""
        batch = _batch(_noise(concealment=Concealment(moving_scale=1.0, smoke_density=density)))
        cloud = _smoke(batch, (DISTANCE + RADIUS - depth, 0.0, 69.0))
        return float(_looks(_stock(batch) if stock else batch, 600, **cloud).mean())

    rate = Concealment().miss_per_depth
    edge, deep = seen(10.0), seen(300.0)
    assert edge == pytest.approx(np.exp(-rate * 10.0), abs=0.02)
    assert deep == pytest.approx(np.exp(-rate * 300.0), abs=0.05)
    assert seen(300.0, density=0.0) == 1.0
    assert seen(10.0, stock=True) == seen(300.0, stock=True) == 0.0
    # Beside the cloud everybody sees.
    assert seen(-5.0, stock=True) == seen(-5.0) == 1.0


@pytest.mark.parametrize(
    ("yaw", "smoke", "line", "ahead"),
    [(180.0, False, True, True), (0.0, False, True, False), (180.0, True, False, True)],
)
def test_a_stock_bot_has_a_line_to_an_enemy_behind_it_and_none_through_smoke(
    monkeypatch: pytest.MonkeyPatch, yaw: float, smoke: bool, line: bool, ahead: bool
) -> None:
    monkeypatch.setattr(jaxbatch, "movement_of", lambda policy: "stock_bot")
    # The two areas see each other in every case, which is not what the game asks before a bot turns to a shot.
    batch = _stock(_batch())
    cloud = _smoke(batch, (DISTANCE / 2, 0.0, 69.0)) if smoke else {}
    places = np.asarray([[0.0, 0.0, 0.0], [DISTANCE, 0.0, 0.0]], np.float32)
    given = {"positions": places, "eye_z": places[:, 2], "view": np.asarray([[0.0, 0.0], [yaw, 0.0]], np.float32)}
    state = {name: jnp.asarray(value)[0] for name, value in batch.state.items()}
    state |= {name: jnp.asarray(value) for name, value in (given | cloud).items()}
    policies, own = batch.hooks[2], {k: jnp.asarray(v)[0] for k, v in batch.hook_state[2].items()}
    assert isinstance(policies, JaxPolicies)
    area = state["area_index"]
    assert bool(batch._vis[area[1], area[0]])
    seen, _ = batch._sight(state, jnp.int32(1))
    facts = policies._stock_facts(batch, seen, own, jnp.zeros((2, 2), jnp.bool_), DEFEND, jnp.int32(1))
    assert facts is not None
    assert (bool(facts.agent_open[0, 0]), bool(facts.agent_ahead[0, 0])) == (line, ahead)


def test_our_bot_fires_at_a_target_that_it_sees_in_smoke() -> None:
    def shots(density: float) -> int:
        batch = _batch(_noise(concealment=Concealment(miss_per_depth=1.0, smoke_density=density)))
        there = np.asarray(batch.state["positions"])[0, 1]
        for name, value in _smoke(batch, (float(there[0]), float(there[1]), 69.0)).items():
            batch.state[name] = np.broadcast_to(value, (ROUNDS, *value.shape)).copy()
        fired = 0
        for _ in range(30):
            batch.step()
            fired += int((np.asarray(batch.state["fired_at"])[:, 0] == 1).sum())
        return fired

    assert shots(0.0) > 0
    assert shots(1.0) == 0


def test_smoke_is_looked_through_from_the_eye_of_the_stance() -> None:
    batch = _stock(_batch())
    # The lowest point of the cloud is between the eye of a crouched bot and that of a standing one.
    cloud = _smoke(batch, (DISTANCE / 2, 0.0, RADIUS + 55.0))
    assert not _looks(batch, 2, crouched=[False, False], **cloud).any()
    assert _looks(batch, 2, crouched=[True, True], **cloud).all()


def test_a_flashlight_in_the_eyes_hides_the_enemy_beside_it_and_not_when_it_is_aimed_away() -> None:
    lit = _batch(_noise(glare=Glare(lit=(2,), range=1e9)), agents=3)  # full strength at any range: hidden for certain
    beside = np.array([[0.0, 0.0, 0.0], [60.0, 0.0, 0.0], [60.0, 0.0, 0.0]], np.float32)
    assert not _looks(lit, 5, beside, look_yaw=np.array([0.0, 0.0, 180.0], np.float32)).any()
    assert _looks(lit, 5, beside, look_yaw=np.array([0.0, 0.0, 0.0], np.float32)).all()


def test_a_flashlight_that_its_bearer_switches_on_blinds_like_one_the_settings_light_and_a_laser_does_not() -> None:
    batch = _batch(_noise(glare=Glare(range=1e9)), agents=3)
    beside = np.array([[0.0, 0.0, 0.0], [60.0, 0.0, 0.0], [60.0, 0.0, 0.0]], np.float32)
    back = np.array([0.0, 0.0, 180.0], np.float32)  # the bearer looks at the viewer

    def looks(kind: int, on: bool) -> np.ndarray[Any, Any]:
        rail = np.asarray([0, 0, kind], np.asarray(batch.state["siderail_kind"]).dtype)
        return _looks(batch, 5, beside, look_yaw=back, siderail_kind=rail, siderail_on=np.asarray([False, False, on]))

    assert not looks(weaponlights.FLASHLIGHT, True).any()
    assert looks(weaponlights.FLASHLIGHT, False).all()
    assert looks(weaponlights.LASER, True).all()


def test_a_blinded_bot_gets_its_sight_back_and_does_not_flicker() -> None:
    ticks = 100
    flash = {
        "blind_peak": np.ones(2, np.float32),
        "blind_from": np.zeros(2, np.int32),
        "blind_ticks": np.full(2, ticks, np.int32),
    }
    looks = _looks(_batch(), ticks + 1, **flash)
    assert not looks[0].any()
    assert looks[-1].all()
    assert looks[60:80].mean() > looks[20:40].mean()
    assert (looks[1:] != looks[:-1]).sum(axis=0).max() <= 2 * ticks / sight.LOOK_TICKS


def test_the_draws_of_a_round_are_its_own_and_hold_for_the_look() -> None:
    keys = jnp.asarray(_batch().keys)
    shape = (4, 4)
    at = lambda key, t: np.asarray(sight.held_draws(key, sight.LOOK_SEED, shape, t))  # noqa: E731
    first = np.stack([at(keys[0], t) for t in range(200)])
    assert not np.array_equal(first[0], at(keys[1], 0))
    assert not np.array_equal(first[0], np.asarray(sight.held_draws(keys[0], sight.DETECT_SEED, shape, 0)))
    # Every entry changes once in each look, and not all at the same tick.
    changed = first[1:] != first[:-1]
    assert np.all(np.isin(changed.sum(axis=0), (200 // sight.LOOK_TICKS - 1, 200 // sight.LOOK_TICKS)))
    assert changed.any(axis=(1, 2)).sum() > 200 // sight.LOOK_TICKS
    assert round(sight.LOOK_SECONDS / TICK) == sight.LOOK_TICKS
