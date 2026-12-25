"""The server's values of the damage rules (`mapgen.sim.settings.PlayValues`): each reaches its rule, and the game's
values give the play of before."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import pytest

from mapgen.sim import breakage, jumping, server_settings, settings, speedfactors, viewpunch
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.bullet_damage import HIT_GROUPS
from mapgen.sim.jaxbatch import JaxBatch, clear_loop_cache, loop_traces
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from tests.sim.jax_support import ATTACK
from tests.sim.support import with_rays_like_nav

GAME = settings.GAME_VALUES
DAMAGE = tuple(name for name in settings.PlayValues._fields if "break" in name or "fall" in name)
DAMAGE = (*DAMAGE, "cache_health", "slow_on_hit")


def test_a_servers_values_become_the_values_of_a_play() -> None:
    server = server_settings.load()
    cvars = [name for name, field in server_settings.GAME_FIELDS.items() if field in DAMAGE]
    changed = replace(server, settings={**server.settings, **dict.fromkeys(cvars, "3")})
    values = settings.play_values(replace(settings.ROUND_SERVER, **changed.game_fields()))
    assert [getattr(values, name) for name in DAMAGE] == [3.0] * len(DAMAGE)


def test_a_fall_costs_by_the_servers_speeds() -> None:
    speed, drop = jnp.float32(640.0), jnp.float32(250.0)
    assert float(jumping.fall_damage(speed)) == pytest.approx(50.0)
    of_the_drop = float(jumping.drop_damage(drop))
    assert jnp.isnan(viewpunch.landing_pitch(jnp.float32(570.0)))
    faster = GAME._replace(fall_speed_safe=600.0, fall_speed_fatal=800.0)
    assert float(jumping.fall_damage(speed, faster)) == pytest.approx(20.0)
    assert float(jumping.drop_damage(drop, faster)) < of_the_drop
    # Under the safe speed the whole speed counts for the jolt, just above it only the little that is over.
    assert float(viewpunch.landing_pitch(jnp.float32(570.0), faster)) == pytest.approx(-viewpunch.LAND_DIP)
    assert float(jumping.fall_damage(speed, GAME._replace(fall_damage_threshold=60.0))) == 0.0


def test_breakables_and_hits_take_the_servers_values() -> None:
    assert breakage.factors(GAME) == {"bullet": 0.5, "club": 1.5, "blast": 1.0, "slide": 1.0}
    changed = GAME._replace(breakdmg_bullet=1.0, breakdmg_club=3.0, breakdmg_explosive=2.5)
    assert breakage.factors(changed) == {"bullet": 1.0, "club": 3.0, "blast": 2.0, "slide": 1.0}
    legs = HIT_GROUPS.index("leftleg")
    assert float(speedfactors.after_hit(1.0, legs)) < 1.0
    assert float(speedfactors.after_hit(1.0, legs, GAME._replace(slow_on_hit=0.0))) == 1.0


def _drop_map(height: float = 250.0) -> SimMap:
    """Two areas, the first `height` units above the second, and the drop from the first to the second."""

    def area(i: int, x: float, z: float) -> SimArea:
        corners = ((x - 50.0, 0.0, z), (x + 50.0, 0.0, z), (x + 50.0, 100.0, z), (x - 50.0, 100.0, z))
        return SimArea(i, (x, 50.0, z), 0, corners, None)

    areas = (area(1, 50.0, height), area(2, 150.0, 0.0))
    edges = (SimEdge(1, 2, 100.0, 0.5, "drop"),)
    sim = SimMap("drop_map", ATTACK, areas, edges, visibility_matrix([1, 2], {1: [2], 2: [1]}), ())
    return with_rays_like_nav(sim)


def test_batches_of_servers_with_other_fall_speeds_share_one_compiled_loop() -> None:
    def health_after_the_drop(server: settings.GameSettings) -> float:
        batch = JaxBatch(
            _drop_map(),
            [AgentSpec(ATTACK, ((1, 2),))],
            seed=1,
            rounds=1,
            time_limit=3.0,
            ends_on_arrival=False,
            play_settings=server,
        )
        batch.run()
        return float(batch.state["health"][0, 0])

    clear_loop_cache()
    before = loop_traces()
    game = health_after_the_drop(settings.ROUND_SERVER)
    soft = health_after_the_drop(replace(settings.ROUND_SERVER, fall_speed_safe=600.0, fall_speed_fatal=800.0))
    assert loop_traces() - before == 1
    drop = jnp.float32(250.0)
    assert game == pytest.approx(100.0 - float(jumping.drop_damage(drop)), abs=1e-3)
    assert soft == pytest.approx(100.0 - 100.0 * (float(jnp.sqrt(2.0 * 800.0 * drop)) - 600.0) / 200.0, abs=1e-3)
    assert soft > game
