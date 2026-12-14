"""Fire in the simulator: a burning area with a lifetime, a spread and damage per second, behind a switch."""

from __future__ import annotations

from dataclasses import fields, replace
from typing import Any

import numpy as np
import pytest

from mapgen.sim import explosives
from mapgen.sim.core import TICK, SimCoreError
from mapgen.sim.explosive_use import NEAREST_ENEMY, ExplosiveCommand, ExplosiveFeatures
from mapgen.sim.fire import AREA_DAMAGE_KEYS, SOURCES, FireValues, area_damage_facts, fire_values
from tests.sim.jax_support import corridor_map
from tests.sim.test_explosive_use import ALL_ON, FRAG_FUSE, _batch

FIRE_ON = ExplosiveFeatures(frag=True, smoke=True, launcher=True, fire=True)
# A tick of 3 health every 0.1 s (one simulation tick); the fire is 240 units wide from the start, so only the
# lifetime and the position decide what it burns. An agent at the centre takes the whole 3.
VALUES = FireValues(radius=240.0, start_radius=240.0, spread_seconds=0.1, lifetime=1.0, tick_seconds=0.1, damage=3.0)


def _fire(places: tuple[int, int], values: FireValues = VALUES, target: int = 6) -> tuple[Any, Any]:
    command = ExplosiveCommand(0, 1, 0, "fire", target)
    return _batch("jax", corridor_map(), places, [{"fire": 1}, {}], [command], features=FIRE_ON, fire_values=values)


def _health(batch: Any) -> list[float]:
    return [float(v) for v in np.asarray(batch.state["health"])[0]]


def test_an_agent_inside_the_fire_loses_the_damage_per_second_each_tick() -> None:
    batch, _ = _fire((1, 6))
    batch.step()
    assert _health(batch) == [100.0, pytest.approx(97.0)]
    batch.step()
    batch.step()
    assert _health(batch)[1] == pytest.approx(91.0)


def test_an_agent_outside_the_radius_is_not_burnt() -> None:
    # Area 10 is 400 units from the fire in area 6; the radius is 240.
    batch, _ = _fire((1, 10))
    for _ in range(5):
        batch.step()
    assert _health(batch) == [100.0, 100.0]


def test_an_agent_beyond_the_fires_height_is_not_burnt() -> None:
    # No agent is within a negative height of the fire's floor.
    batch, _ = _fire((1, 6), replace(VALUES, height=-1.0))
    for _ in range(3):
        batch.step()
    assert _health(batch) == [100.0, 100.0]


def test_the_fire_goes_out_after_its_lifetime() -> None:
    batch, _ = _fire((1, 6))
    for _ in range(30):
        batch.step()
    # Ten ticks of burning at 3 a tick; nothing after the lifetime of 1 s.
    assert _health(batch)[1] == pytest.approx(70.0)


def test_the_fire_spreads_from_its_start_radius_to_its_radius() -> None:
    values = FireValues(radius=240.0, start_radius=40.0, spread_seconds=2.0, lifetime=5.0, tick_seconds=0.1, damage=3.0)
    batch, _ = _fire((1, 8), values)  # 200 units from the fire in area 6
    batch.step()
    assert _health(batch)[1] == 100.0, "the young fire has not reached it"
    for _ in range(25):
        batch.step()
    assert _health(batch)[1] < 100.0, "the grown fire has"


def test_a_burnt_agent_dies_and_the_kill_is_credited_to_the_thrower() -> None:
    values = FireValues(
        radius=240.0, start_radius=240.0, spread_seconds=0.1, lifetime=1.0, tick_seconds=0.1, damage=1000.0
    )
    batch, hook = _fire((1, 6), values)
    batch.step()
    assert [bool(v) for v in np.asarray(batch.alive)[0]] == [True, False]
    own = batch.hook_state[batch.hooks.index(hook)]
    assert int(np.asarray(own["blast_kills"])[0]) == 1


def test_fire_does_no_blast_damage_at_the_grenade() -> None:
    values = FireValues(
        radius=240.0, start_radius=240.0, spread_seconds=0.1, lifetime=1.0, tick_seconds=0.1, damage=0.0
    )
    batch, _ = _fire((1, 6), values)
    for _ in range(3):
        batch.step()
    assert _health(batch) == [100.0, 100.0]


def test_a_fire_command_does_nothing_with_the_switch_off() -> None:
    command = ExplosiveCommand(0, 1, 0, "frag", 6)
    with pytest.raises(SimCoreError):
        _batch(
            "jax", corridor_map(), (1, 6), [{"fire": 1}, {}], [ExplosiveCommand(0, 1, 0, "fire", 6)], features=ALL_ON
        )
    batch, hook = _batch("jax", corridor_map(), (1, 6), [{"frag": 1}, {}], [command], features=ALL_ON)
    assert "fire_start" not in batch.state
    assert np.asarray(batch.hook_state[batch.hooks.index(hook)]["count"]).shape[-1] == 4


def test_the_switch_changes_nothing_for_a_round_that_throws_no_fire() -> None:
    command = ExplosiveCommand(0, 1, 0, "frag", 6)

    def run(features: ExplosiveFeatures) -> dict[str, bytes]:
        batch, _ = _batch("jax", corridor_map(), (1, 6), [{"frag": 1}, {}], [command], features=features)
        for _ in range(FRAG_FUSE + 3):
            batch.step()
        return {k: np.asarray(batch.state[k]).tobytes() for k in ("alive", "health", "positions")}

    assert run(ALL_ON) == run(FIRE_ON)


def test_a_round_with_fire_is_the_same_bytes_twice() -> None:
    def run() -> bytes:
        batch, _ = _fire((1, 6))
        for _ in range(15):
            batch.step()
        return np.asarray(batch.state["health"]).tobytes()

    assert run() == run()


def test_the_numpy_core_refuses_fire() -> None:
    batch, _ = _batch("numpy", corridor_map(), (1, 6), [{"fire": 1}, {}], [], features=FIRE_ON)
    with pytest.raises(SimCoreError):
        batch.step()


# The operator's read of the server theater: lifetime, damage a tick, seconds between ticks, radius at the start,
# radius at full size, seconds to full size.
EXPECTED = {
    "grenade_molotov": (15.0, 18.0, 0.44, 240.0, 260.0, 9.0),
    "grenade_anm14": (15.0, 76.0, 0.38, 120.0, 160.0, 20.0),
}


def _read(definition: str) -> FireValues:
    return fire_values(area_damage_facts()[definition])


@pytest.mark.parametrize("definition", sorted(EXPECTED))
def test_the_fire_values_are_the_theaters_area_damage_values(definition: str) -> None:
    values = _read(definition)
    lifetime, damage, every, low, high, grow = EXPECTED[definition]
    assert (values.lifetime, values.damage, values.tick_seconds) == (lifetime, damage, every)
    assert (values.start_radius, values.radius, values.spread_seconds) == (low, high, grow)


def test_every_fire_value_names_its_source_and_each_theater_value_its_file_and_key() -> None:
    assert {f.name for f in fields(FireValues)} == set(SOURCES)
    assert all(SOURCES.values())
    facts = area_damage_facts()
    assert set(facts) == {"grenade_anm14", "grenade_m203_incid", "grenade_m79_napalm", "grenade_molotov"}
    molotov = facts["grenade_molotov"]
    assert {name: (f.file, f.key) for name, f in molotov.items()} == {
        name: ("theater_tug_39_default_weapon.theater", f"explosives/grenade_molotov/{key}")
        for name, key in AREA_DAMAGE_KEYS.items()
    }


def test_the_radius_grows_in_a_straight_line_from_the_start_radius_over_the_grow_seconds() -> None:
    values = _read("grenade_molotov")
    assert values.radius_at(0.0) == 240.0
    assert values.radius_at(4.5) == pytest.approx(250.0)
    assert values.radius_at(9.0) == 260.0
    assert values.radius_at(30.0) == 260.0


def test_a_tick_deals_the_amount_less_the_share_of_the_radius_the_victim_is_away() -> None:
    values = _read("grenade_molotov")
    # Full size from 9 s on, radius 260.
    assert values.tick_damage(0.0, 9.0) == pytest.approx(18.0)
    assert values.tick_damage(130.0, 9.0) == pytest.approx(9.0)
    assert values.tick_damage(260.0, 9.0) == 0.0
    assert values.tick_damage(300.0, 9.0) == 0.0
    # At ignition the radius is 240, so 120 units away is half way out.
    assert values.tick_damage(120.0, 0.0) == pytest.approx(9.0)


def test_the_core_burns_by_the_distance_from_the_centre_in_ticks_of_the_theater_spacing() -> None:
    values = FireValues(
        radius=200.0, start_radius=200.0, spread_seconds=1.0, lifetime=2.0, tick_seconds=0.5, damage=20.0
    )
    batch, _ = _fire((1, 6), values)
    health = []
    for _ in range(10):
        batch.step()
        health.append(_health(batch)[1])
    # Ticks at 0.5, 1.0, 1.5 and 2.0 s: the victim stands at the centre of area 6, where the fire is lit.
    drops = [round(100.0 - h, 3) for h in health]
    assert drops == [0.0] * 4 + [20.0] * 5 + [40.0]


def test_the_core_halves_a_tick_for_a_victim_half_the_radius_from_the_centre() -> None:
    # Area 8 is 200 units from area 6, where the fire is lit: half of a 400 unit radius.
    values = FireValues(
        radius=400.0, start_radius=400.0, spread_seconds=1.0, lifetime=1.0, tick_seconds=0.5, damage=20.0
    )
    batch, _ = _fire((1, 8), values)
    for _ in range(5):
        batch.step()
    assert _health(batch)[1] == pytest.approx(90.0)


def test_two_fires_from_one_throw_slot_burn_at_once() -> None:
    from mapgen.sim.explosive_use import FIRE  # noqa: PLC0415

    values = FireValues(
        radius=240.0, start_radius=240.0, spread_seconds=0.1, lifetime=2.0, tick_seconds=0.1, damage=3.0
    )
    batch, hook = _fire((1, 6), values)
    hook_state = batch.hook_state[batch.hooks.index(hook)]
    assert hook_state is not None
    state = batch.state
    # Light two fires by hand in the one slot of the command: the second must not put out the first.
    import jax.numpy as jnp  # noqa: PLC0415

    start = np.asarray(state["fire_start"]).copy()
    start[0, 0, :2] = 0
    state["fire_start"] = jnp.asarray(start)
    area = np.asarray(state["fire_area"]).copy()
    area[0, 0, :2] = np.asarray(state["area_index"])[0, 1]
    state["fire_area"] = jnp.asarray(area)
    state["fire_kind"] = jnp.full_like(state["fire_kind"], FIRE)
    centre = np.asarray(state["fire_center"]).copy()
    centre[0, 0, :2] = np.asarray(state["positions"])[0, 1]
    state["fire_center"] = jnp.asarray(centre)
    batch.step()
    assert _health(batch)[1] == pytest.approx(100.0 - 2 * 3.0), "two fires, so twice the damage a tick"


def test_burn_damage_sets_the_direction_the_victim_was_hit_from() -> None:
    batch, _ = _fire((1, 6))
    batch.step()
    assert int(np.asarray(batch.state["blast_hit_tick"])[0, 1]) >= 0
    assert int(np.asarray(batch.state["blast_hit_tick"])[0, 0]) < 0


def test_an_incendiary_burns_only_after_its_fuse() -> None:
    command = ExplosiveCommand(0, 1, 0, "incendiary", 6)
    batch, _ = _batch(
        "jax", corridor_map(), (1, 6), [{"incendiary": 1}, {}], [command], features=FIRE_ON, fire_values=VALUES
    )
    fuse_ticks = round(explosives.explosive_facts()["grenade_anm14"]["fuse"].value / TICK)
    assert fuse_ticks > 3
    for _ in range(fuse_ticks - 1):
        batch.step()
    assert _health(batch)[1] == 100.0, "still in the fuse"
    for _ in range(3):
        batch.step()
    assert _health(batch)[1] < 100.0


def test_a_throw_at_the_nearest_enemy_lights_the_fire_in_its_area() -> None:
    command = ExplosiveCommand(0, 1, 0, "fire", NEAREST_ENEMY)
    batch, _ = _batch("jax", corridor_map(), (1, 6), [{"fire": 1}, {}], [command], features=FIRE_ON, fire_values=VALUES)
    batch.step()
    batch.step()
    assert _health(batch)[1] < 100.0, "the enemy in area 6 burns"
    assert int(np.asarray(batch.state["fire_area"])[0, 0, 0]) == int(np.asarray(batch.state["area_index"])[0, 1])


def _light(batch: Any, place: int, centre: Any) -> None:
    """Start a fire at `place` of the command slot's ring, on the floor of the defender, now."""
    import jax.numpy as jnp  # noqa: PLC0415

    from mapgen.sim.explosive_use import FIRE  # noqa: PLC0415

    state = batch.state
    start, area, centre_all = (np.asarray(state[k]).copy() for k in ("fire_start", "fire_area", "fire_center"))
    start[0, 0, place] = 0
    area[0, 0, place] = np.asarray(state["area_index"])[0, 1]
    centre_all[0, 0, place] = centre
    state["fire_start"], state["fire_area"], state["fire_center"] = (
        jnp.asarray(start),
        jnp.asarray(area),
        jnp.asarray(centre_all),
    )
    kind = np.asarray(state["fire_kind"]).copy()
    kind[0, 0, place] = FIRE
    state["fire_kind"] = jnp.asarray(kind)


def test_a_victim_burning_only_in_the_second_fire_of_a_slot_is_hit_from_that_fire() -> None:
    values = FireValues(
        radius=240.0, start_radius=240.0, spread_seconds=0.1, lifetime=2.0, tick_seconds=0.1, damage=3.0
    )
    # An incendiary is still in its fuse, so the only fires are the two lit by hand.
    command = ExplosiveCommand(0, 1, 0, "incendiary", 6)
    batch, _ = _batch(
        "jax", corridor_map(), (1, 6), [{"incendiary": 1}, {}], [command], features=FIRE_ON, fire_values=values
    )
    victim = np.asarray(batch.state["positions"])[0, 1]
    _light(batch, 0, np.asarray(batch.state["positions"])[0, 0])
    second = victim + np.array([20.0, 0.0, 0.0], np.float32)
    _light(batch, 1, second)
    batch.step()
    assert _health(batch)[1] < 100.0
    assert np.asarray(batch.state["blast_from"])[0, 1].tolist() == pytest.approx(second.tolist())


def test_an_incendiary_thrown_at_the_nearest_enemy_does_not_follow_another_during_the_fuse() -> None:
    import jax.numpy as jnp  # noqa: PLC0415

    from mapgen.sim.core import AgentSpec  # noqa: PLC0415
    from mapgen.sim.jaxexplosives import JaxExplosives  # noqa: PLC0415
    from tests.sim.jax_support import ATTACK, DEFEND  # noqa: PLC0415
    from tests.sim.support import new_batch  # noqa: PLC0415
    from tests.sim.test_explosive_use import _tables  # noqa: PLC0415

    sim = corridor_map()
    command = ExplosiveCommand(0, 1, 0, "incendiary", NEAREST_ENEMY)
    hook = JaxExplosives(_tables(sim), [{"incendiary": 1}, {}, {}], [command], features=FIRE_ON, fire_values=VALUES)
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((4,),)), AgentSpec(DEFEND, ((10,),))]
    batch = new_batch("jax", sim, agents, seed=1, rounds=1, time_limit=30.0, hooks=(hook,), ends_on_arrival=False)
    near_area = int(np.asarray(batch.state["area_index"])[0, 1])
    far = np.asarray(batch.state["positions"])[0, 2].copy()
    batch.step()
    batch.step()
    # The nearest enemy dies in the fuse, which leaves the far one the nearest: the throw still goes to the first.
    alive = np.asarray(batch.state["alive"]).copy()
    alive[0, 1] = False
    batch.state["alive"] = jnp.asarray(alive)
    fuse_ticks = round(explosives.explosive_facts()["grenade_anm14"]["fuse"].value / TICK)
    for _ in range(fuse_ticks + 3):
        batch.step()
    assert int(np.asarray(batch.state["fire_area"])[0, 0, 0]) == near_area
    assert np.linalg.norm(np.asarray(batch.state["fire_center"])[0, 0, 0] - far) > 240.0
    assert float(np.asarray(batch.state["health"])[0, 2]) == 100.0, "the far enemy takes no burn"


def test_a_throw_at_the_nearest_enemy_needs_the_fire_switch() -> None:
    command = ExplosiveCommand(0, 1, 0, "frag", NEAREST_ENEMY)
    with pytest.raises(SimCoreError):
        _batch("jax", corridor_map(), (1, 6), [{"frag": 1}, {}], [command], features=ExplosiveFeatures(frag=True))


def test_a_throw_at_the_nearest_enemy_is_not_made_with_no_enemy_alive() -> None:
    import jax.numpy as jnp  # noqa: PLC0415

    command = ExplosiveCommand(0, 1, 1, "fire", NEAREST_ENEMY)
    batch, _ = _batch("jax", corridor_map(), (1, 6), [{}, {"fire": 1}], [command], features=FIRE_ON, fire_values=VALUES)
    alive = np.asarray(batch.state["alive"]).copy()
    alive[0, 0] = False
    batch.state["alive"] = jnp.asarray(alive)
    before = np.asarray(batch.state["explosive_count"]).copy()
    for _ in range(3):
        batch.step()
    assert (np.asarray(batch.state["fire_start"]) < 0).all(), "no fire was lit"
    assert np.asarray(batch.state["explosive_count"]).tolist() == before.tolist(), "the grenade was not spent"
