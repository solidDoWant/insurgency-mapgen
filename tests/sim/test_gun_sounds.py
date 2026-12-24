"""What others hear of a gun's handling: the magazine and the bolt of a reload, the bolt after a shot, the dry click and
a swing that hits. The sounds, their shares of each gesture and their levels are the data's
(`item_measurements.json`); the expected times here are those of the gun's own reload."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import guns, soundevents, stepperception, weapon_stats
from mapgen.sim.constants import TICK
from mapgen.sim.guns import NOISE_PHASES, Gun
from mapgen.sim.jaxguns import gun_noise, gun_state, gun_tables, gun_tick, noise_state
from mapgen.sim.level1env import Level1Env
from mapgen.sim.settings import AmmoNoise
from tests.sim.test_level1env import _config, _region_map, _tables
from tests.sim.test_reload_phases import _gun

QUIET = AmmoNoise(shot=0.0, under_fire=0.0, per_burst_round=0.0, per_second=0.0)


def _play(gun: Gun, *, clip: int, seconds: float, fire: float = 0.0, press: bool = False) -> list[tuple[float, float]]:
    """(time, loudness) of each sound, from the first tick: the trigger held for `fire` seconds, a reload press in the
    first tick where `press`."""
    tables = gun_tables([gun])
    state = {k: jnp.asarray(v[0]) for k, v in gun_state([gun], tables, 1).items()}
    state |= {"clip": jnp.asarray([clip]), "wait": jnp.zeros(1, jnp.float32), "racked": jnp.ones(1, bool)}
    yes = jnp.ones(1, bool)

    @jax.jit
    def one(g: Any, clock: Any, aiming: Any, asked: Any) -> Any:
        new = gun_tick(
            tables,
            g,
            alive=yes,
            aiming=aiming,
            live=yes,
            tick=jnp.int32(1),
            target=jnp.zeros(1, jnp.int32),
            key=jax.random.key(0),
            noise=QUIET,
            reload_request=asked,
        )
        loud, clock = gun_noise(tables, g, new, clock, alive=yes, fresh=~yes, aiming=aiming)
        return new, clock, loud

    clock = {k: jnp.asarray(v) for k, v in noise_state((1,)).items()}
    heard = []
    for tick in range(round(seconds / TICK)):
        state, clock, loud = one(state, clock, jnp.asarray([tick * TICK < fire]), jnp.asarray([press and tick == 0]))
        if loud[0] > 0.0:
            heard.append((tick * TICK, float(loud[0])))
    return heard


def _shares(gun: Gun, phase: str) -> list[float]:
    return sorted({share for p, share, _ in gun.noises if NOISE_PHASES[p] == phase})


def test_a_reload_is_heard_at_the_times_of_its_gesture() -> None:
    gun = _gun("weapon_ak74")
    assert gun.tactical is not None
    assert gun.empty is not None
    for clip, phase, length in (
        (1, "reload", gun.tactical + (gun.reload_fire_gap or 0.0)),
        (0, "reload_empty", gun.empty + (gun.empty_fire_gap or 0.0)),
    ):
        heard = _play(gun, clip=clip, seconds=length + 0.5, press=True)
        want = [share * length for share in _shares(gun, phase)]
        assert want
        assert [t for t, _ in heard] == pytest.approx(want, abs=2 * TICK), phase
        # A rifle's magazine is heard about 130 units away.
        assert 50.0 < float(stepperception.step_range(min(v for _, v in heard))) < 300.0


def test_a_reload_with_another_time_moves_its_sounds_with_it() -> None:
    gun = _gun("weapon_ak74")
    assert gun.tactical is not None
    slow = replace(gun, tactical=2 * gun.tactical, reload_fire_gap=2 * (gun.reload_fire_gap or 0.0))
    fast = _play(gun, clip=1, seconds=8.0, press=True)
    heard = _play(slow, clip=1, seconds=8.0, press=True)
    assert [t for t, _ in heard] == pytest.approx([2 * t for t, _ in fast], abs=3 * TICK)


def test_a_dry_gun_clicks_once_while_the_trigger_is_held() -> None:
    gun = _gun("weapon_ak74")
    heard = _play(gun, clip=0, seconds=1.0, fire=1.0)
    assert [v for _, v in heard] == [pytest.approx(gun.dry_noise)]
    assert gun.dry_noise > 0.0


def test_a_bolt_is_worked_after_a_shot_and_a_semi_automatic_gun_has_none() -> None:
    bolt = _gun("weapon_mosin")
    assert _shares(bolt, "attack_end")
    cycle = bolt.played_cycle
    assert cycle is not None
    heard = _play(bolt, clip=3, seconds=cycle - TICK, fire=TICK)
    want = [share * cycle for share in _shares(bolt, "attack_end")]
    assert [t for t, _ in heard] == pytest.approx(want, abs=2 * TICK)
    assert not _shares(_gun("weapon_m1014"), "attack_end")


def test_a_gun_without_third_person_sounds_reloads_in_silence_and_still_clicks() -> None:
    silent = next(g for name in sorted(guns.GUNS) if not (g := _gun(name)).noises and g.dry_noise > 0.0 and g.tactical)
    assert _play(silent, clip=1, seconds=8.0, press=True) == []


def test_the_clock_of_a_reload_stops_with_the_reload() -> None:
    gun = _gun("weapon_ak74")
    tables = gun_tables([gun])
    held = {k: jnp.asarray(v[0]) for k, v in gun_state([gun], tables, 1).items()}
    held |= {"kind": jnp.asarray([1]), "reload": jnp.asarray([2.0], jnp.float32)}
    broken = held | {"kind": jnp.asarray([0]), "reload": jnp.asarray([0.0], jnp.float32)}
    clock = {k: jnp.asarray(v) for k, v in noise_state((1,)).items()} | {"phase": jnp.asarray([1])}
    yes = jnp.ones(1, bool)
    _, after = gun_noise(tables, held, broken, clock, alive=yes, fresh=~yes, aiming=~yes)
    assert int(after["phase"][0]) == 0


def test_a_sound_that_the_item_sets_is_heard_at_its_own_loudness() -> None:
    before = {name: jnp.full(2, value) for name, value in soundevents.STATES.items()}
    core = {"gun_noise": jnp.asarray([0.01, 0.0]), "melee_noise": jnp.asarray([0.0, 0.02])}
    loudest, sound, _ = soundevents.made(core, before, jnp.ones(2, bool))
    np.testing.assert_allclose(loudest, [0.01, 0.02], rtol=1e-5)
    assert [stepperception.SOUND_CLASSES[int(s)] for s in sound] == ["gun", "melee"]


def test_each_knife_has_the_sound_of_a_hit() -> None:
    for name in ("weapon_kabar", "weapon_gurkha"):
        knife = guns.table_row(weapon_stats.load(), name)
        assert float(stepperception.step_range(knife.hit_noise)) > 100.0, name


def test_the_engagement_publishes_what_others_hear() -> None:
    """The first tick of an empty reload: the bolt is pulled back as it begins."""
    env = Level1Env(_region_map(), _config(1, footsteps=True), 3, explosive_tables=_tables())
    engagement = env._engagement
    index = env.batch.hooks.index(engagement)
    own = {k: jnp.asarray(v)[0] for k, v in env.batch.hook_state[index].items()}
    core = {k: jnp.asarray(v)[0] for k, v in env.batch.state.items()}
    count = own["gun_clip"].shape[0]
    own |= {"gun_clip": jnp.zeros(count, jnp.int32), "gun_wait": jnp.zeros(count, jnp.float32)}
    core |= {"reload_request": jnp.ones(count, bool)}
    out, after = engagement.tick(
        env.batch,
        core,
        own,
        sight=jnp.zeros((count, count), bool),
        key=jax.random.key(0),
        tick=jnp.int32(1),
    )
    assert (np.asarray(after["noise.phase"]) == NOISE_PHASES.index("reload_empty")).any()
    assert float(out["gun_noise"].max()) > 0.0


def test_a_fall_that_hurts_is_a_sound_of_the_one_who_fell() -> None:
    env = Level1Env(_region_map(), _config(1, footsteps=True), 3, explosive_tables=_tables())
    motor = env._motor_hook
    core = {k: jnp.asarray(v)[0] for k, v in env.batch.state.items()}
    count = motor._players.shape[0]
    landed = jnp.zeros(count, jnp.float32).at[0].set(900.0)
    out = motor._land(core, landed, jnp.ones(count, bool))
    who = int(motor._players[0])
    assert np.flatnonzero(np.asarray(out["pain_fall"])).tolist() == [who]
