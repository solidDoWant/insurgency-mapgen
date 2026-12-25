"""Consolidated micro-tests: explosives slow."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import curriculum_run, explosives, kit_device, kit_items, kit_table, level1env, weightmotion
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.curriculum import LEVEL0_AIM, LEVEL0_MOVE_AND_SHOOT
from mapgen.sim.curriculum_run import environments
from mapgen.sim.explosive_use import ExplosiveCommand, ExplosiveFeatures
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.level0order import to_intents
from mapgen.sim.trainer import TrainConfig
from tests.sim import parity_world
from tests.sim.handover_sequence import gate_config
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.level0_shared import quick_compiles
from tests.sim.support import BACKENDS, new_batch
from tests.sim.test_explosive_use import ALL_ON, FRAG_FUSE, _batch

# --- test_blast_hit_record ---


def test_a_frag_records_its_place_and_tick_for_the_agent_it_struck() -> None:
    sim = corridor_map()
    batch, _ = _batch("jax", sim, (1, 6), [{"frag": 1}, {}], [ExplosiveCommand(0, 1, 0, "frag", 6)], features=ALL_ON)
    assert (np.asarray(batch.state["blast_hit_tick"]) == -1).all()
    for _ in range(FRAG_FUSE + 2):
        batch.step()
    ticks = np.asarray(batch.state["blast_hit_tick"])[0]
    assert ticks[1] == 1 + FRAG_FUSE
    centre = np.asarray(next(a.center for a in sim.areas if a.id == 6), np.float32)
    assert np.allclose(np.asarray(batch.state["blast_from"])[0, 1], centre)


# --- test_flash_effects ---

NO_WALL = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))

BLIND_WINDOW = (20, 36)

AFTER_FADE = (150, 195)

ROUNDS = 16

FIRE_ROUNDS, BLAST, HALF_BLIND, FADED = (64, 19, 59, 99)


def _play(backend: str, *, flash: bool, fire: bool = False, ticks: int = 200) -> tuple[np.ndarray[Any, Any], bytes]:
    """The agents seeing each other (a sum over rounds) at each tick, and the played document."""
    seen, document, _ = _play_alive(backend, flash=flash, fire=fire, ticks=ticks)
    return (seen, document)


def _weak_shooters(backend: str) -> Any:
    """An engagement model whose shooters are slow enough that agents are still alive when the flash goes off."""
    return JaxEngagement(["rifle", "rifle"], rate_scales=[0.05, 0.05])


def _play_alive(
    backend: str, *, flash: bool, fire: bool, ticks: int, rounds: int = ROUNDS
) -> tuple[np.ndarray[Any, Any], bytes, list[int]]:
    """`_play`, and how many agents are alive after each tick."""
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((3,),))]
    tables = explosives.build_tables(sim, NO_WALL)
    features = ExplosiveFeatures(flash=flash, frag=True)
    commands = [ExplosiveCommand(r, 1, 0, "flash", 2) for r in range(rounds)]
    cls: Any = JaxExplosives
    counts = [{"flash": 1, "frag": 1}] * 2
    hook = cls(tables, counts, commands, features=features)
    seen: list[int] = []
    hooks: list[Any] = [hook, lambda _batch, sight: seen.append(int(np.asarray(sight).sum()))]
    if fire:
        hooks.append(_weak_shooters(backend))
    batch = new_batch(
        backend, sim, agents, seed=3, rounds=rounds, time_limit=30.0, hooks=tuple(hooks), ends_on_arrival=False
    )
    alive = []
    for _ in range(ticks):
        batch.step()
        alive.append(int(np.asarray(batch.state["alive"]).sum()))
    return (np.asarray(seen), dumps(batch.document()), alive)


def _window(seen: np.ndarray[Any, Any], bounds: tuple[int, int]) -> int:
    return int(seen[bounds[0] : bounds[1]].sum())


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_blinded_agent_detects_enemies_less_and_recovers_after_the_fade(backend: str) -> None:
    plain, _ = _play(backend, flash=False)
    flashed, _ = _play(backend, flash=True)
    assert _window(plain, BLIND_WINDOW) > 0
    assert _window(flashed, BLIND_WINDOW) < 0.3 * _window(plain, BLIND_WINDOW)
    assert _window(flashed, AFTER_FADE) == _window(plain, AFTER_FADE)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_blinded_agent_hits_less_and_recovers_after_the_fade(backend: str) -> None:

    def alive(flash: bool) -> list[int]:
        return _play_alive(backend, flash=flash, fire=True, ticks=200, rounds=FIRE_ROUNDS)[2]

    def share_killed(living: list[int]) -> float:
        return 1.0 - living[HALF_BLIND] / living[BLAST]

    plain, flashed = (alive(False), alive(True))
    assert plain[BLAST] - plain[HALF_BLIND] >= 10
    assert share_killed(flashed) < 0.5 * share_killed(plain)
    assert flashed[FADED] > flashed[-1]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_flash_round_with_fire_plays_the_same_bytes_twice(backend: str) -> None:
    assert _play(backend, flash=True, fire=True)[1] == _play(backend, flash=True, fire=True)[1]


# --- test_kit_device ---

CARTS = 600


def _random_choices(items: kit_items.Items, klass: jax.Array, budget: jax.Array, key: jax.Array) -> jax.Array:

    def step(cart: kit_items.Cart, k: jax.Array) -> tuple[kit_items.Cart, jax.Array]:
        legal = kit_items.mask(items, cart)
        logits = jnp.where(legal, 0.0, -jnp.inf).at[kit_items.DONE].add(-3.0)
        choice = jnp.where(cart.finished, kit_items.DONE, jax.random.categorical(k, logits))
        return (kit_items.take(items, cart, choice), choice)

    keys = jax.random.split(key, kit_items.MAX_CHOICES)
    return jax.lax.scan(step, kit_items.start(items, klass, budget), keys)[1]


def test_a_chosen_kit_on_the_device_is_the_kit_table_s() -> None:
    shop = kit_items.live()
    drawn = kit_table.plan(shop.pool, 0, 2, (0, 0, 1, 1))
    began = time.monotonic()
    catalogue = kit_device.build(shop, drawn)
    print("build", round(time.monotonic() - began, 1), "s", len(catalogue.table.guns), "rows")
    rng = np.random.default_rng(0)
    klass = jnp.asarray(rng.integers(len(shop.classes), size=CARTS), jnp.int32)
    budget = jnp.asarray(rng.integers(3, 16, size=CARTS), jnp.int32)
    keys = jax.random.split(jax.random.key(0), CARTS)
    choices = jax.jit(jax.vmap(_random_choices, in_axes=(None, 0, 0, 0)))(shop.items, klass, budget, keys)
    cart = jax.jit(jax.vmap(kit_device.cart_of, in_axes=(None, 0, 0, 0)))(shop.items, klass, budget, choices)
    got = jax.device_get(jax.jit(jax.vmap(kit_device.kit_of, in_axes=(None, 0)))(catalogue.tables, cart))
    kits = [shop.kit(int(k), row.tolist()) for k, row in zip(np.asarray(klass), np.asarray(choices), strict=True)]
    none = np.zeros((1, 1, 1), np.int32)
    want = kit_table.table(shop.pool, kits, none, none[0])
    blocks, armour_classes = (kit_table.kit_blocks(want), kit_table.armour_classes(want))
    assert len(set(want.items[:, 0][want.items[:, 0] >= 0].tolist())) > 1, "the carts hold one frag item at most"
    full = catalogue.table

    def gun(table: kit_table.KitTable, row: int) -> tuple[str, str, str, bytes] | None:
        if row < 0:
            return None
        rows = kit_table.of_guns(table, [row])
        leaves = jax.tree.leaves((vars(rows.bullets.damage), vars(rows.bullets.pierce), rows.bullets.suppression))
        data = b"".join(np.asarray(a).tobytes() for a in leaves) + rows.slots.tobytes()
        return (rows.names[0].weapon, repr(rows.guns[0]), rows.ammo[0], data)

    for i, kit in enumerate(kits):
        assert [gun(full, int(r)) for r in got.guns[i]] == [gun(want, int(r)) for r in want.kit_guns[i]], kit
        for name, value, expected in (
            ("explosives", got.explosives[i], want.explosives[i]),
            ("launcher", got.launcher[i], want.launchers[i]),
            ("items", got.items[i], want.items[i]),
            ("launcher under a gun", got.under[i], want.under[i]),
            ("armour", got.armour[i], want.armour[i]),
            ("armour class", got.armour_class[i], armour_classes[i]),
            ("weight", got.weight[i], want.weights[i]),
            ("motion", got.motion[i], np.asarray(weightmotion.curves_at(float(want.weights[i])), np.float32)),
            ("night vision", got.night_vision[i], want.night_vision[i]),
            ("class", got.klass[i], want.kit_class[i]),
            ("capacity", got.capacity[i], want.capacity[i]),
            ("block", got.block[i], blocks[i]),
        ):
            assert np.asarray(value).tobytes() == np.asarray(expected, np.asarray(value).dtype).tobytes(), (name, kit)


# --- test_spares_observation ---

TUBE = 8


def _asks_to_reload(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    del params, own
    return (to_intents(order)._replace(reload=jnp.bool_(True)), carry)


def _spares(env: level1env.Level1Env, team: int = level1env.LEARNER_TEAM) -> float:
    return float(np.asarray(env.observation(team).magazines)[0, 0])


def test_the_spares_of_a_shotgun_fall_with_each_shell_and_those_of_a_magazine_gun_are_its_magazines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(level1env, "attacker_weapons", lambda count: ["weapon_m590", "weapon_mk18"][:count])
    env = parity_world.level1_env(parity_world.yard(sees=False), parity_world.FLOOR_START, _asks_to_reload)
    guns = parity_world._held_guns(env)
    carried = np.asarray(guns["gun_mags"])[0]
    assert carried[0, 0] > TUBE
    assert _spares(env) == carried[0, 0] / TUBE
    assert _spares(env, level1env.OPPONENT_TEAM) == (carried[1] > 0).sum() > 1
    shells, clip = (np.asarray(guns["gun_mags"]).copy(), np.asarray(guns["gun_clip"]).copy())
    shells[0, 0] = 0
    shells[0, 0, 0], clip[0, 0] = (3, 2)
    guns["gun_mags"], guns["gun_clip"] = (shells, clip)
    parity_world._ready_guns(env)
    stay = parity_world.move_to_area(env, parity_world.nearest_area(parity_world.yard(), parity_world.FLOOR_START))
    seen = [_spares(env)]
    for _ in range(60):
        env.step(stay)
        core = np.asarray(env.batch.state["magazines"])[0]
        assert _spares(env) * TUBE == core[0]
        assert _spares(env, level1env.OPPONENT_TEAM) == core[1]
        if _spares(env) != seen[-1]:
            seen.append(_spares(env))
    assert seen == [3 / TUBE, 2 / TUBE, 1 / TUBE, 0.0]


# --- test_curriculum_launcher_mix ---

ROWS = ("weapon_m203_he+underbarrel_m203_he", "weapon_rpg7")


def test_the_aim_stage_of_a_curriculum_run_trains_on_launcher_episodes(tmp_path: Path) -> None:
    config = TrainConfig(
        curriculum="level0",
        fixed_weapon=True,
        hidden=16,
        rollout_episodes=16,
        episode_seconds=1.0,
        launcher_mix=ROWS,
        launcher_share=0.5,
    )
    stage = environments(config, tmp_path / "run")[LEVEL0_AIM.name]
    assert isinstance(stage, AimEnvironment)
    state = stage.start(None)
    for step in range(2):
        state = stage.step(state, step)
    layout = stage.fingerprint(state)["layout"]
    assert layout["observation"]["launcher"] is True
    assert layout["action_heads"]["switch"] > 0
    drawn, obs = stage.draw_episodes(jax.random.key(3), stage.episode_config())
    kind = np.asarray(drawn.launcher_kind)
    assert (kind == 0).any()
    assert set(kind[kind > 0].tolist()) == {1, 2}
    assert np.asarray(obs.launcher_out)[kind > 0].all()
    assert not np.asarray(obs.launcher_out)[kind == 0].any()


# --- test_launcher_mix_training ---


@pytest.mark.parametrize("stage", [LEVEL0_AIM.name, LEVEL0_MOVE_AND_SHOOT.name])
def test_the_shipped_configuration_trains_a_step_with_launchers_and_own_armour(stage: str, tmp_path: Path) -> None:
    config = gate_config()
    assert config.launcher_mix
    assert config.launcher_share > 0.0
    assert config.own_armour
    env: Any = curriculum_run.environments(config, tmp_path)[stage]
    with quick_compiles():
        drawn, obs = env.draw_episodes(jax.random.key(3), env.episode_config())
        assert set(np.asarray(drawn.launcher_kind).tolist()) == set(range(1 + len(config.launcher_mix)))
        assert len(set(np.asarray(drawn.own_armour_class).tolist())) > 1
        assert obs.launcher_out is not None
        assert obs.own_armour is not None
        before = env.start(None)
        after = env.step(before, 0)
    assert after.step == before.step + 1
    pairs = list(zip(jax.tree.leaves(before.params), jax.tree.leaves(after.params), strict=True))
    assert any((not np.array_equal(old, new) for old, new in pairs))
    assert all((np.isfinite(np.asarray(new)).all() for _, new in pairs))
    assert not [name for name, value in env.logged.items() if not np.isfinite(np.asarray(value)).all()]
