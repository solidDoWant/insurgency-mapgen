"""The server's values of the damage rules (`mapgen.sim.settings.DamageRules`): each reaches its rule, and the game's
values give the play of before."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import pytest

from mapgen.sim import breakage, jumping, server_settings, settings, speedfactors, viewpunch

GAME = settings.DamageRules()


def test_a_servers_values_become_the_damage_rules() -> None:
    server = server_settings.load()
    changed = replace(server, settings={**server.settings, **dict.fromkeys(server_settings.DAMAGE_FIELDS, "3")})
    assert settings.damage_rules(changed) == settings.DamageRules(*[3.0] * len(server_settings.DAMAGE_FIELDS))
    assert settings.damage_rules(replace(server, settings={})) == GAME
    assert settings.DAMAGE == GAME


def test_a_fall_costs_by_the_servers_speeds(monkeypatch: pytest.MonkeyPatch) -> None:
    speed, drop = jnp.float32(640.0), jnp.float32(250.0)
    assert float(jumping.fall_damage(speed)) == pytest.approx(50.0)
    of_the_drop = float(jumping.drop_damage(drop))
    assert jnp.isnan(viewpunch.landing_pitch(jnp.float32(570.0)))
    monkeypatch.setattr(settings, "DAMAGE", replace(GAME, fall_speed_safe=600.0, fall_speed_fatal=800.0))
    assert float(jumping.fall_damage(speed)) == pytest.approx(20.0)
    assert float(jumping.drop_damage(drop)) < of_the_drop
    # Under the safe speed the whole speed counts for the jolt, just above it only the little that is over.
    assert float(viewpunch.landing_pitch(jnp.float32(570.0))) == pytest.approx(-viewpunch.LAND_DIP)
    monkeypatch.setattr(settings, "DAMAGE", replace(GAME, fall_damage_threshold=60.0))
    assert float(jumping.fall_damage(speed)) == 0.0


def test_breakables_and_hits_take_the_servers_values() -> None:
    assert breakage.factors(GAME) == {"bullet": 0.5, "club": 1.5, "blast": 1.0}
    changed = replace(GAME, breakdmg_bullet=1.0, breakdmg_club=3.0, breakdmg_explosive=2.5)
    assert breakage.factors(changed) == {"bullet": 1.0, "club": 3.0, "blast": 2.0}
    assert min(speedfactors.hit_factors(GAME)) < 1.0
    assert set(speedfactors.hit_factors(replace(GAME, slow_on_hit=0.0))) == {1.0}
