"""The level-0 weapon draw: shares, held-out set, determinism and the factor form."""

from __future__ import annotations

import jax
import numpy as np
import pytest

from mapgen.sim import level0draw as d
from mapgen.sim import weapon_stats as ws

DOC = ws.load()
N = 20000


@pytest.fixture(scope="module")
def drawn() -> d.Pool:
    return d.pool(DOC)


@pytest.fixture(scope="module")
def many(drawn: d.Pool) -> tuple[np.ndarray, np.ndarray]:
    keys = jax.random.split(jax.random.key(7), N)
    index, factors = jax.jit(jax.vmap(lambda k: d.draw(k, drawn)))(keys)
    return np.asarray(index), np.asarray(factors)


def test_class_shares_match_over_many_draws(drawn: d.Pool, many: tuple[np.ndarray, np.ndarray]) -> None:
    index, _ = many
    classes = np.array([DOC["weapons"][drawn.weapons[i]]["class"] for i in index])
    rifle = np.isin(classes, d.RIFLE_CLASSES).mean()
    # 3 standard deviations of a share at 20000 draws is below 0.011.
    assert rifle == pytest.approx(0.55, abs=0.015)
    assert (classes == "smg").mean() == pytest.approx(0.30, abs=0.015)
    assert (classes == "lmg").mean() == pytest.approx(0.15, abs=0.015)


def test_weapons_of_a_class_are_equally_likely(drawn: d.Pool) -> None:
    lmgs = [c for w, c in zip(drawn.weapons, drawn.chances, strict=True) if DOC["weapons"][w]["class"] == "lmg"]
    assert len(lmgs) == 6
    assert lmgs == pytest.approx([0.15 / 6] * 6)
    assert sum(drawn.chances) == pytest.approx(1.0)


def test_held_out_and_excluded_weapons_are_never_drawn(drawn: d.Pool, many: tuple[np.ndarray, np.ndarray]) -> None:
    seen = {drawn.weapons[i] for i in many[0]}
    for weapon in ("weapon_l85a2", "weapon_sr25", "weapon_mk46", "weapon_p90"):
        assert weapon not in drawn.weapons
        assert weapon not in seen
    for out in ("weapon_beretta93r", "weapon_glock17", "weapon_m590", "weapon_kar98", "weapon_rpg7"):
        assert out not in drawn.weapons
    # Semi-only rifles are in at the theater rate.
    assert {"weapon_sks", "weapon_m1garand"} <= set(drawn.weapons)
    # Every drawable weapon but the held-out ones shows up.
    assert seen == set(drawn.weapons)


def test_held_out_set_comes_from_the_config() -> None:
    custom = d.pool(DOC, d.DrawConfig(held_out=("weapon_m4a1",)))
    assert "weapon_m4a1" not in custom.weapons
    assert "weapon_l85a2" in custom.weapons
    with pytest.raises(ValueError, match="not in the table"):
        d.pool(DOC, d.DrawConfig(held_out=("weapon_nope",)))
    with pytest.raises(ValueError, match="sum to"):
        d.pool(DOC, d.DrawConfig(rifle=0.5))


def test_same_key_gives_the_same_weapon_and_factors(drawn: d.Pool) -> None:
    a = d.draw(jax.random.key(3), drawn)
    b = d.draw(jax.random.key(3), drawn)
    assert int(a[0]) == int(b[0])
    assert np.asarray(a[1]).tobytes() == np.asarray(b[1]).tobytes()
    other = d.draw(jax.random.key(4), drawn)
    assert np.asarray(other[1]).tobytes() != np.asarray(a[1]).tobytes()


def test_factors_are_uniform_in_the_perturbation_range(many: tuple[np.ndarray, np.ndarray]) -> None:
    factors = many[1]
    assert factors.shape == (N, len(d.FACTOR_NAMES))
    assert factors.min() >= 0.9
    assert factors.max() < 1.1
    assert factors.mean(axis=0) == pytest.approx(np.full(factors.shape[1], 1.0), abs=0.005)
    # Uniform on (0.9, 1.1) has a standard deviation of 0.2 / sqrt(12).
    assert factors.std(axis=0) == pytest.approx(np.full(factors.shape[1], 0.2 / 12**0.5), abs=0.003)


def test_target_draw_uses_its_own_key_stream(drawn: d.Pool) -> None:
    keys = jax.random.split(jax.random.key(1), 400)
    (own_i, own_f), (target_i, target_f) = jax.vmap(lambda k: d.draw_pair(k, drawn))(keys)
    assert np.asarray(own_f).tobytes() != np.asarray(target_f).tobytes()
    assert (np.asarray(own_i) == np.asarray(target_i)).mean() < 0.2
    # Deterministic per key.
    again = d.draw_pair(keys[0], drawn)
    assert int(again[1][0]) == int(target_i[0])


def test_factors_apply_to_raw_values_by_name() -> None:
    raw = ws.raw_values(DOC, ws.configure(DOC, "weapon_m4a1"))
    factors = np.linspace(0.9, 1.1, len(d.FACTOR_NAMES))
    out = d.apply_factors(raw, factors)
    assert list(out) == [name for name, _ in ws.CONTINUOUS]
    assert out["magazine"] == pytest.approx(
        raw["magazine"] * factors[1 + [n for n, _ in ws.CONTINUOUS].index("magazine")]
    )
    assert d.FACTOR_NAMES[0] == "damage"
