"""The level-0 weapon draw: shares, held-out set, determinism and the factor form."""

from __future__ import annotations

from dataclasses import replace

import jax
import numpy as np
import pytest

from mapgen.sim import level0draw as d
from mapgen.sim import level0weapons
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
    classes = np.array([DOC["weapons"][drawn.weapon_at(int(i))]["class"] for i in index])
    rifle = np.isin(classes, d.RIFLE_CLASSES).mean()
    # 3 standard deviations of a share at 20000 draws is below 0.011.
    # Every group has the same share, whatever its size in the table.
    assert rifle == pytest.approx(0.2, abs=0.015)
    assert (classes == "sniper_rifle").mean() == pytest.approx(0.2, abs=0.015)
    assert (classes == "shotgun").mean() == pytest.approx(0.2, abs=0.015)
    assert (classes == "smg").mean() == pytest.approx(0.2, abs=0.015)
    assert (classes == "lmg").mean() == pytest.approx(0.2, abs=0.015)


def test_every_rifle_and_smg_has_an_equal_part_of_its_share(drawn: d.Pool) -> None:
    chance = dict(zip(drawn.weapons, drawn.chances, strict=True))
    rifles = [w for w in chance if DOC["weapons"][w]["class"] in d.RIFLE_CLASSES]
    smgs = [w for w in chance if DOC["weapons"][w]["class"] == "smg"]
    assert (len(rifles), len(smgs)) == (39, 18)
    assert [chance[w] for w in rifles] == pytest.approx([0.2 / 39] * 39)
    assert [chance[w] for w in smgs] == pytest.approx([0.2 / 18] * 18)


def test_the_bolt_rifles_share_their_part_and_the_launchers_stay_out(drawn: d.Pool) -> None:
    bolts = [w for w in drawn.weapons if DOC["weapons"][w]["class"] == "sniper_rifle"]
    assert bolts == ["weapon_enfield", "weapon_gol", "weapon_m40a1", "weapon_mosin", "weapon_remingtonmsr"]
    chance = dict(zip(drawn.weapons, drawn.chances, strict=True))
    assert [chance[w] for w in bolts] == pytest.approx([0.2 / 5] * 5)
    assert "weapon_m79" not in drawn.weapons


def test_the_burst_only_weapon_is_in_the_draw(drawn: d.Pool) -> None:
    assert "weapon_beretta93r" in drawn.weapons


def test_weapons_of_a_class_are_equally_likely(drawn: d.Pool) -> None:
    lmgs = [c for w, c in zip(drawn.weapons, drawn.chances, strict=True) if DOC["weapons"][w]["class"] == "lmg"]
    assert len(lmgs) == 6
    assert lmgs == pytest.approx([0.2 / 6] * 6)
    assert sum(drawn.chances) == pytest.approx(1.0)


def test_held_out_and_excluded_weapons_are_never_drawn(drawn: d.Pool, many: tuple[np.ndarray, np.ndarray]) -> None:
    seen = {drawn.weapon_at(int(i)) for i in many[0]}
    for weapon in ("weapon_l85a2", "weapon_sr25", "weapon_mk46", "weapon_p90", "weapon_kar98", "weapon_m590"):
        assert weapon not in drawn.weapons
        assert weapon not in seen
    for out in ("weapon_glock17", "weapon_rpg7"):
        assert out not in drawn.weapons
    # Semi-only rifles are in at the theater rate.
    assert {"weapon_sks", "weapon_m1garand"} <= set(drawn.weapons)
    # Every drawable weapon but the held-out ones shows up.
    assert seen == set(drawn.weapons)


def test_every_semi_only_sniper_and_marksman_rifle_is_drawn_with_the_rifles(drawn: d.Pool) -> None:
    semi_only = [
        w for w, entry in DOC["weapons"].items() if entry["fire_modes"] == ["semi"] and entry["class"] != "pistol"
    ]
    rifles = [w for w in semi_only if DOC["weapons"][w]["class"] != "shotgun"]
    # The marksman and anti-materiel rifles the theater holds; none is in the sniper-rifle class, which holds only the
    # bolt rifles and the grenade launchers.
    assert {"weapon_svd", "weapon_dragunovsvu", "weapon_m107", "weapon_sandstorm_m110", "weapon_m1a1"} <= set(rifles)
    for weapon in rifles:
        assert DOC["weapons"][weapon]["class"] in d.RIFLE_CLASSES
        assert weapon in drawn.weapons or weapon in d.DrawConfig().held_out
        assert d.group_of(DOC["weapons"][weapon]["class"]) == "rifle"
    # The semi-only marksman rifle of the held-out set is examined, the others are drawn.
    assert "weapon_sr25" in rifles
    assert "weapon_sr25" in d.DrawConfig().held_out
    snipers = [w for w, entry in DOC["weapons"].items() if entry["class"] == d.BOLT_CLASS]
    assert all("bolt" in DOC["weapons"][w]["fire_modes"] or not DOC["weapons"][w]["fire_modes"] for w in snipers)


def test_the_default_shares_are_equal_for_every_group() -> None:
    shares = d.DrawConfig().shares()
    assert tuple(shares) == d.GROUPS
    assert list(shares.values()) == pytest.approx([1 / len(d.GROUPS)] * len(d.GROUPS))


def test_a_lagging_class_gets_a_larger_share_within_the_bounds() -> None:
    base = d.DrawConfig().shares()
    even = dict.fromkeys(d.GROUPS, 0.3)
    assert d.adapted_shares(base, even) == pytest.approx(base)
    assert d.adapted_shares(base, dict.fromkeys(d.GROUPS)) == pytest.approx(base)
    # The shotgun lags the others: it weighs twice its share, the rest keep theirs, and the shares sum to 1.
    lagging = d.adapted_shares(base, {**even, "shotgun": -0.4})
    assert lagging["shotgun"] == pytest.approx(2 / 6)
    assert [lagging[g] for g in d.GROUPS if g != "shotgun"] == pytest.approx([1 / 6] * 4)
    # A class the exam could not score counts as lagging.
    unscored = d.adapted_shares(base, {**even, "lmg": None})
    assert unscored["lmg"] > base["lmg"]
    # However the margins fall, every share stays within half and twice its base share.
    for margins in ({**even, "rifle": 1.0}, {"rifle": -1.0, "bolt": -1.0, "shotgun": -1.0, "smg": -1.0, "lmg": 2.0}):
        shares = d.adapted_shares(base, margins)
        assert sum(shares.values()) == pytest.approx(1.0)
        for group in d.GROUPS:
            assert base[group] / d.ADAPT_FACTOR - 1e-12 <= shares[group] <= base[group] * d.ADAPT_FACTOR + 1e-12
        assert min(shares, key=lambda g: shares[g]) == ("lmg" if margins["lmg"] == 2.0 else "rifle")


def test_shares_passed_to_the_draw_replace_the_pools_own(drawn: d.Pool) -> None:
    shares = jax.numpy.asarray([0.1, 0.1, 0.6, 0.1, 0.1], jax.numpy.float32)
    keys = jax.random.split(jax.random.key(8), N)
    index, factors = jax.jit(jax.vmap(lambda k: d.draw(k, drawn, shares)))(keys)
    groups = np.array([d.group_of(DOC["weapons"][drawn.weapon_at(int(i))]["class"]) for i in np.asarray(index)])
    assert (groups == "shotgun").mean() == pytest.approx(0.6, abs=0.015)
    assert (groups == "rifle").mean() == pytest.approx(0.1, abs=0.015)
    # The pool's own shares as an argument give the pool's own chances, and the factors do not move.
    base = jax.numpy.asarray(list(d.DrawConfig().shares().values()), jax.numpy.float32)
    assert np.exp(np.asarray(drawn.logits_for(base))) == pytest.approx(np.asarray(drawn.chances), rel=1e-5)
    plain = jax.jit(jax.vmap(lambda k: d.draw(k, drawn)))(keys)[1]
    assert np.asarray(factors).tobytes() == np.asarray(plain).tobytes()


def test_held_out_set_comes_from_the_config() -> None:
    custom = d.pool(DOC, d.DrawConfig(held_out=("weapon_m4a1",)))
    assert "weapon_m4a1" not in custom.weapons
    assert "weapon_l85a2" in custom.weapons
    with pytest.raises(ValueError, match="not in the table"):
        d.pool(DOC, d.DrawConfig(held_out=("weapon_nope",)))
    with pytest.raises(ValueError, match="sum to"):
        d.pool(DOC, d.DrawConfig(rifle=0.4))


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
    at = d.FACTOR_NAMES.index("fire_cycle")
    assert out["fire_cycle"] == pytest.approx(raw["fire_cycle"] * factors[at])
    assert d.FACTOR_NAMES[0] == "damage"


def test_counts_stay_whole_numbers_after_perturbation() -> None:
    raw = ws.raw_values(DOC, ws.configure(DOC, "weapon_m4a1"))
    # The theater's 4 and the 8 extra magazines of the security kits' vest.
    assert raw["spare_magazines"] == 12
    low = d.apply_factors(raw, np.full(len(d.FACTOR_NAMES), 0.9))
    high = d.apply_factors(raw, np.full(len(d.FACTOR_NAMES), 1.1))
    assert (low["spare_magazines"], high["spare_magazines"]) == (11, 13)
    assert (low["magazine"], high["magazine"]) == (27, 33)
    big = d.apply_factors({**raw, "spare_magazines": 10.0}, np.full(len(d.FACTOR_NAMES), 1.1))
    assert big["spare_magazines"] == 11
    assert d.apply_factors({"magazine": 1.0}, np.full(len(d.FACTOR_NAMES), 0.9))["magazine"] == 1


def test_recoil_range_ends_share_one_factor() -> None:
    raw = {"recoil_vertical_lo": 1.0, "recoil_vertical_hi": 2.0, "recoil_lateral_lo": -1.0, "recoil_lateral_hi": 1.0}
    factors = np.full(len(d.FACTOR_NAMES), 1.0)
    factors[d.FACTOR_NAMES.index("recoil_vertical")] = 1.1
    out = d.apply_factors(raw, factors)
    assert out["recoil_vertical_lo"] == pytest.approx(1.1)
    assert out["recoil_vertical_hi"] == pytest.approx(2.2)
    assert out["recoil_lateral_lo"] == pytest.approx(-1.0)
    assert "recoil_vertical_lo" not in d.FACTOR_NAMES


def test_damage_factor_scales_before_the_full_health_cap() -> None:
    assert float(d.scale_damage(40.0, 1.1)) == pytest.approx(44.0)
    assert float(d.scale_damage(95.0, 1.1)) == 100.0
    assert float(d.scale_damage(95.0, 0.9)) == pytest.approx(85.5)


def test_held_out_set_has_a_weapon_of_every_drawn_class() -> None:
    held = d.DrawConfig().held_out
    classes = {DOC["weapons"][w]["class"] for w in held}
    assert set(d.DRAWN_CLASSES) <= classes
    assert any(DOC["weapons"][w]["fire_modes"] == ["semi"] and DOC["weapons"][w]["class"] != "shotgun" for w in held)
    assert any(DOC["weapons"][w]["class"] == "shotgun" for w in held)


def test_upgraded_draws_play_the_values_of_the_upgrade(drawn: d.Pool) -> None:

    assert drawn.variants
    rows = level0weapons.catalogue()
    names = level0weapons.catalogue_weapons()
    ups = level0weapons.catalogue_upgrades()
    kinds = set()
    for j, (weapon, upgrade) in enumerate(drawn.variants):
        row = drawn.offset + j
        assert (names[row], ups[row]) == (weapon, (upgrade,))
        expected = ws.raw_values(DOC, ws.configure(DOC, weapon, [upgrade]))
        bare = ws.raw_values(DOC, ws.configure(DOC, weapon))
        got = dict(zip((n for n, _ in ws.CONTINUOUS), np.asarray(rows.raw[row]), strict=True))
        for name, value in expected.items():
            assert got[name] == pytest.approx(value, rel=1e-6)
        changed = {n for n in expected if expected[n] != bare[n]}
        assert changed
        kinds |= changed
    assert {"magazine", "aimed_zoom"} <= kinds
    assert any(n.startswith("reload") for n in kinds)


def test_upgraded_draws_appear_at_the_upgrade_share_and_keep_class_shares(
    drawn: d.Pool, many: tuple[np.ndarray, np.ndarray]
) -> None:
    index, _ = many
    upgraded = index >= drawn.offset
    assert upgraded.mean() == pytest.approx(0.5, abs=0.02)
    classes = np.array([DOC["weapons"][drawn.weapon_at(int(i))]["class"] for i in index])
    assert (classes == "smg").mean() == pytest.approx(0.2, abs=0.015)


def test_every_variant_row_is_never_a_held_out_row(drawn: d.Pool, many: tuple[np.ndarray, np.ndarray]) -> None:
    index, _ = many
    assert not np.any((index >= len(drawn.weapons)) & (index < drawn.offset))


def test_the_upgrade_draw_is_deterministic_for_a_seed(drawn: d.Pool) -> None:
    keys = jax.random.split(jax.random.key(11), 500)
    run = jax.jit(jax.vmap(lambda k: d.draw(k, drawn)))
    a, b = run(keys), run(keys)
    assert np.asarray(a[0]).tobytes() == np.asarray(b[0]).tobytes()
    assert np.asarray(a[1]).tobytes() == np.asarray(b[1]).tobytes()


def test_no_upgrade_is_drawn_without_an_upgrade_share() -> None:

    plain = d.pool(DOC, replace(d.DrawConfig(), upgrade_share=0.0))
    index, _ = jax.vmap(lambda k: d.draw(k, plain))(jax.random.split(jax.random.key(3), 2000))
    assert int(np.asarray(index).max()) < len(plain.weapons)


def test_ammo_swaps_and_underbarrel_upgrades_are_not_drawn(drawn: d.Pool) -> None:
    for _, upgrade in drawn.variants:
        assert not DOC["upgrades"][upgrade]["ammo_type_override"]
        assert not DOC["upgrades"][upgrade]["attach_weapon"]
