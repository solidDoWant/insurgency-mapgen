"""Each level-0 episode draws the shooter's ammo and the target's armour; the learner reads the armour by glance."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0loadout
from mapgen.sim.guns import Gun
from mapgen.sim.jaxmotor import hit_model, landing_damage
from mapgen.sim.level0env import Level0Config, Level0EnvError, reset, scripted_policy, step

NO_ERROR = {
    "reaction_time": (0.0, 0.0),
    "aim_spread": (0.0, 0.0),
    "tracking_lag": (0.0, 0.0),
    "decision_noise": (0.0, 0.0),
}
GUN = Gun(cycle=0.1, magazine=30, spares=2, chamber=False, tactical=1.0, empty=1.0)
BATCH = 64


def _own_block(inputs: Any) -> np.ndarray:
    """The own weapon's and the armour's part of the network input: just before the lookahead and the order."""
    from mapgen.sim import trainer  # noqa: PLC0415

    end = inputs.shape[-1] - trainer.LOOKAHEAD_FEATURES - trainer.ORDER_FEATURES
    return np.asarray(inputs)[:, trainer.FEATURES - trainer.LOOKAHEAD_FEATURES - trainer.ORDER_FEATURES : end]


def _config(loadout: bool = True, health: bool = True, armour: bool = True) -> Level0Config:
    return Level0Config(
        batch=BATCH,
        episode_seconds=2.0,
        knob_ranges=NO_ERROR,
        guns="full",
        gun=GUN,
        map_seeds=1,
        target_health=health,
        episode_loadout=loadout,
        armour_seen=loadout and armour,
        orders=True,
    )


def test_the_loadout_needs_target_health() -> None:
    with pytest.raises(Level0EnvError):
        _config(loadout=True, health=False)


def test_the_same_key_draws_the_same_loadouts_and_other_keys_differ() -> None:
    a, _ = reset(jax.random.key(5), _config())
    b, _ = reset(jax.random.key(5), _config())
    c, _ = reset(jax.random.key(6), _config())
    assert np.asarray(a.loadout_ammo).tobytes() == np.asarray(b.loadout_ammo).tobytes()
    assert np.asarray(a.loadout_armour).tobytes() == np.asarray(b.loadout_armour).tobytes()
    assert np.asarray(a.loadout_ammo).tobytes() != np.asarray(c.loadout_ammo).tobytes()
    assert set(np.asarray(a.loadout_armour).tolist()) == set(range(len(level0loadout.ARMOUR_CLASSES)))
    assert len(set(np.asarray(a.loadout_ammo).tolist())) > 1


def _stats_table() -> dict[str, Any]:
    from mapgen.sim import weapon_stats  # noqa: PLC0415

    return weapon_stats.load()


def _column(name: str) -> int:
    from mapgen.sim import weapon_stats  # noqa: PLC0415

    return list(weapon_stats.LAYOUT).index(name)


def _expected_scaled(name: str, value: float) -> float:
    """`value` on the table's committed scale of `name`: affine on its range, or on the range of log(1 + x)."""
    scale = _stats_table()["scales"][name]
    lo, hi, x = float(scale["lo"]), float(scale["hi"]), value
    if scale["kind"] == "log1p":
        lo, hi, x = np.log1p(lo), np.log1p(hi), np.log1p(x)
    return float(2 * (x - lo) / (hi - lo) - 1)


GUN_COLUMNS = ("fire_cycle", "magazine", "spare_magazines", "reload_empty", "reload_tactical")


@pytest.mark.parametrize("weapon", ["weapon_m4a1", "weapon_m249"])
def test_the_gun_columns_are_the_played_guns_whatever_the_draw(weapon: str) -> None:
    from mapgen.sim.guns import GUNS  # noqa: PLC0415

    config = replace(_config(), weapon=weapon, gun=None if weapon != "weapon_m4a1" else GUN)
    state, obs = reset(jax.random.key(1), config)
    played = GUN if config.gun is not None else GUNS[weapon]
    raw = {"fire_cycle": played.cycle, "magazine": played.magazine, "reload_empty": played.empty}
    raw["reload_tactical"], raw["spare_magazines"] = played.tactical, played.spares
    assert len(set(np.asarray(state.loadout_ammo).tolist())) > 1
    own = np.asarray(obs.own_weapon)
    for name in GUN_COLUMNS:
        value = raw[name]
        assert value is not None, name
        expected = _expected_scaled(name, float(value))
        np.testing.assert_allclose(own[:, _column(name)], expected, rtol=0, atol=1e-6, err_msg=name)


def test_the_draw_leaves_out_shotguns_and_bolt_rifles() -> None:
    weapons = level0loadout.ammo_types()
    assert not {"weapon_m590", "weapon_toz", "weapon_m40a1", "weapon_mosin"} & set(weapons)
    assert {"weapon_akm", "weapon_m4a1", "weapon_m249", "weapon_mp5", "weapon_ump45"} <= set(weapons)


def test_the_damage_columns_are_the_damage_the_hit_model_lands_for_each_drawn_weapon() -> None:
    from mapgen.sim import weapon_stats  # noqa: PLC0415

    state, obs = reset(jax.random.key(1), _config())
    weapons = level0loadout.ammo_types()
    rows = {int(i): np.asarray(obs.own_weapon)[e] for e, i in enumerate(np.asarray(state.loadout_ammo))}
    assert len(rows) == len(weapons)  # every drawn weapon is checked
    for i, weapon in enumerate(weapons):
        for c, (name, _) in enumerate(weapon_stats.ARMOUR_ITEMS):
            model = hit_model(weapon, aim_group="chest", armour=level0loadout.ARMOUR_ITEMS[c])
            for distance in weapon_stats.DAMAGE_RANGES:
                lost = min(float(landing_damage(model, 0.0, 0.0, float(distance))[1]), 100.0)
                got = float(rows[i][_column(f"damage_chest_{name}_{distance}")])
                assert got == pytest.approx(lost / 50 - 1, abs=1e-5), (weapon, name, distance)
        head = hit_model(weapon, aim_group="head")
        for distance in weapon_stats.HEAD_RANGES:
            lost = min(float(landing_damage(head, 0.0, 0.0, float(distance))[1]), 100.0)
            assert float(rows[i][_column(f"damage_head_{distance}")]) == pytest.approx(lost / 50 - 1, abs=1e-5)


def test_the_observation_has_no_target_ammo() -> None:
    _, obs = reset(jax.random.key(1), _config())
    ammo_fields = [f for f in obs._fields if "ammo" in f]
    assert sorted(ammo_fields) == ["ammo_estimate"]
    assert not any(f for f in obs._fields if "target" in f and "ammo" in f)


def test_the_loadout_fields_are_stat_vectors_with_no_weapon_name_or_index() -> None:
    from mapgen.sim import weapon_stats  # noqa: PLC0415

    _, on = reset(jax.random.key(1), _config())
    _, off = reset(jax.random.key(1), _config(loadout=False))
    added = sorted(f for f in on._fields if getattr(off, f) is None and getattr(on, f) is not None)
    assert added == ["armour_seen", "own_weapon"]
    widths = {"own_weapon": len(weapon_stats.LAYOUT), "armour_seen": len(weapon_stats.ARMOUR_LAYOUT)}
    for name in added:
        value = np.asarray(getattr(on, name))
        assert value.dtype == np.float32, name
        assert value.shape == (BATCH, widths[name]), name
    # Nothing in the observation is a weapon or armour name or index.
    assert not any(word in f for f in on._fields for word in ("own_ammo", "armour_read", "weapon_index", "name"))


def test_two_guns_with_different_stats_give_different_inputs() -> None:
    from mapgen.sim import trainer, weapon_stats  # noqa: PLC0415
    from mapgen.sim.level0env import _observe as observe_one  # noqa: PLC0415
    from mapgen.sim.level0env import map_episodes  # noqa: PLC0415

    weapons = level0loadout.ammo_types()
    state, _ = reset(jax.random.key(2), _config())
    drawn = np.asarray(state.loadout_ammo).tolist()
    rifle_at, smg_at = drawn.index(weapons.index("weapon_akm")), drawn.index(weapons.index("weapon_mp5"))
    block = _own_block(trainer.features(map_episodes(observe_one, state)))
    rifle, smg = block[rifle_at], block[smg_at]
    assert rifle.shape == (trainer.LOADOUT_FEATURES + trainer.ARMOUR_FEATURES,)
    weapon_width = len(weapon_stats.LAYOUT)  # the armour vector of the class read follows the weapon block
    differ = {int(k) for k in np.flatnonzero(rifle[:weapon_width] != smg[:weapon_width])}
    # The smg's round takes less health than the rifle's at range, and only the damage follows the draw.
    assert _column("damage_chest_none_8000") in differ
    damage = {k for k in range(len(rifle)) if k < _column("fire_cycle") and k >= _column("damage_chest_none_10")}
    assert differ <= damage


def test_the_armour_input_is_the_armour_vector_of_the_class_read_and_zero_out_of_sight() -> None:
    from mapgen.sim import weapon_stats  # noqa: PLC0415

    doc = _stats_table()
    expected = [
        weapon_stats.armour_vector(doc, None if item == "none" else item).tolist()
        for item in level0loadout.ARMOUR_ITEMS
    ]
    reads = jnp.asarray([0, 1, 2, level0loadout.NOT_SEEN], jnp.int32)
    got = np.asarray(level0loadout.armour_seen(reads)).tolist()
    assert got == [*expected, [0.0] * len(weapon_stats.ARMOUR_LAYOUT)]
    assert len({tuple(v) for v in expected}) == len(expected)


def test_the_rest_of_the_input_does_not_change_with_the_loadout() -> None:
    from mapgen.sim import trainer  # noqa: PLC0415
    from mapgen.sim.level0env import _observe as observe_one  # noqa: PLC0415
    from mapgen.sim.level0env import map_episodes  # noqa: PLC0415

    on, _ = reset(jax.random.key(2), _config())
    off, _ = reset(jax.random.key(2), _config(loadout=False))
    with_loadout = np.asarray(trainer.features(map_episodes(observe_one, on)))
    without = np.asarray(trainer.features(map_episodes(observe_one, off)))
    assert with_loadout.shape[-1] == without.shape[-1] + trainer.LOADOUT_FEATURES + trainer.ARMOUR_FEATURES
    own, rest = _own_block(with_loadout).shape[-1], trainer.LOOKAHEAD_FEATURES + trainer.ORDER_FEATURES
    apart = np.concatenate([with_loadout[:, : -rest - own], with_loadout[:, -rest:]], axis=-1)
    assert apart.tobytes() == without.tobytes()


def test_the_observation_does_not_change_with_the_loadout_off() -> None:
    state, obs = reset(jax.random.key(1), _config(loadout=False))
    assert obs.own_weapon is None
    assert obs.armour_seen is None
    assert state.loadout_ammo is None
    assert state.loadout_armour is None


def test_each_episode_takes_the_damage_of_its_own_ammo_and_armour() -> None:
    config = _config()
    state, obs = reset(jax.random.key(3), config)
    losses: dict[tuple[int, int], set[float]] = {}
    for k in range(20):
        result = step(state, scripted_policy(obs, jax.random.key(k)))
        taken = np.asarray(state.target_health - result.state.target_health)
        for i in range(BATCH):
            if taken[i] > 0 and float(result.state.target_health[i]) > 0:
                key = (int(state.loadout_ammo[i]), int(state.loadout_armour[i]))
                losses.setdefault(key, set()).add(float(taken[i]))
        state, obs = result.state, result.observation
    assert len(losses) > 1
    assert len({v for vals in losses.values() for v in vals}) > 1


@pytest.mark.parametrize("armour", range(len(level0loadout.ARMOUR_CLASSES)))
@pytest.mark.parametrize("ammo", [0, 6, 13])
def test_a_picked_ammo_and_armour_land_the_damage_of_the_model_built_for_them(ammo: int, armour: int) -> None:
    weapons = level0loadout.ammo_types()
    many = hit_model("weapon_akm", weapons=weapons, armours=level0loadout.ARMOUR_ITEMS)
    picked = many._replace(shooter=jnp.int32(ammo), armour=many.armours[armour])
    single = hit_model(weapons[ammo], armour=level0loadout.ARMOUR_ITEMS[armour])
    for distance in (300.0, 900.0):
        got = landing_damage(picked, 0.0, 0.0, distance)
        assert np.asarray(got).tolist() == np.asarray(landing_damage(single, 0.0, 0.0, distance)).tolist()


def test_a_shotgun_round_takes_less_than_a_rifle_round_at_the_same_range() -> None:
    weapons = ["weapon_akm", "weapon_m590"]
    many = hit_model("weapon_akm", weapons=weapons, armours=level0loadout.ARMOUR_ITEMS)
    rifle, shotgun = (
        float(landing_damage(many._replace(shooter=jnp.int32(weapons.index(w))), 0.0, 0.0, 300.0)[1])
        for w in ("weapon_akm", "weapon_m590")
    )
    assert shotgun < rifle


def test_heavy_armour_takes_less_than_none_from_the_same_ammo() -> None:
    weapons = level0loadout.ammo_types()
    many = hit_model("weapon_akm", weapons=weapons, armours=level0loadout.ARMOUR_ITEMS)
    lost = [
        float(landing_damage(many._replace(shooter=jnp.int32(0), armour=many.armours[c]), 0.0, 0.0, 400.0)[1])
        for c in range(len(level0loadout.ARMOUR_CLASSES))
    ]
    assert lost[2] < lost[0]


def _misread_rate(distance: float) -> float:
    keys = jax.random.split(jax.random.key(0), 4000)
    reads = jax.vmap(lambda k: level0loadout.glance(k, jnp.int32(2), jnp.float32(distance), jnp.bool_(True)))(keys)
    return float(np.mean(np.asarray(reads) != 2))


def test_the_misreading_rate_grows_with_range() -> None:
    rates = [_misread_rate(d) for d in (200.0, 700.0, 1200.0, 2400.0)]
    assert rates[0] == 0.0
    assert rates[0] < rates[1] < rates[2] < rates[3]
    assert rates[3] > 0.4


def test_a_target_out_of_sight_reads_as_not_seen() -> None:
    read: Any = level0loadout.glance(jax.random.key(0), jnp.int32(1), jnp.float32(100.0), jnp.bool_(False))
    assert int(read) == level0loadout.NOT_SEEN


def test_the_network_input_grows_by_the_loadout_features_only_with_the_switch_on() -> None:
    from mapgen.sim import trainer  # noqa: PLC0415
    from mapgen.sim.level0env import _observe as observe_one  # noqa: PLC0415
    from mapgen.sim.level0env import map_episodes  # noqa: PLC0415

    state, _ = reset(jax.random.key(2), _config())
    obs = map_episodes(observe_one, state)
    assert trainer.features(obs).shape[-1] == trainer.feature_count(episode_loadout=True, armour_seen=True)
    assert trainer.feature_count(episode_loadout=True) == trainer.FEATURES + trainer.LOADOUT_FEATURES
    plain, _ = reset(jax.random.key(2), _config(loadout=False))
    off = map_episodes(observe_one, plain)
    assert trainer.features(off).shape[-1] == trainer.feature_count()
    own = _own_block(trainer.features(obs))
    assert np.asarray(own).tolist() == np.concatenate([obs.own_weapon, obs.armour_seen], axis=-1).tolist()


def test_without_the_armour_switch_the_loadout_input_is_the_own_weapon_vector_alone() -> None:
    from mapgen.sim import trainer, weapon_stats  # noqa: PLC0415
    from mapgen.sim.level0env import _observe as observe_one  # noqa: PLC0415
    from mapgen.sim.level0env import map_episodes  # noqa: PLC0415

    state, obs = reset(jax.random.key(2), replace(_config(armour=False), batch=2))
    assert obs.armour_seen is None
    assert state.armour_read is None
    batch = map_episodes(observe_one, state)
    assert len(weapon_stats.LAYOUT) == trainer.LOADOUT_FEATURES
    assert trainer.features(batch).shape[-1] == trainer.FEATURES + len(weapon_stats.LAYOUT)
    own = _own_block(trainer.features(batch))
    assert np.asarray(own).tolist() == np.asarray(batch.own_weapon).tolist()


def test_the_armour_switch_needs_the_loadout() -> None:
    with pytest.raises(Level0EnvError, match="armour_seen"):
        replace(_config(loadout=False), armour_seen=True)


def _open_corridor_config() -> Level0Config:
    from tests.sim.test_sight_episodes import _region  # noqa: PLC0415

    return replace(_config(), batch=32, fixed_maps=(_region("open", True),))


def _remembered(state: Any) -> Any:
    from mapgen.sim.level0env import _remember, map_episodes  # noqa: PLC0415

    return map_episodes(lambda s: _remember(s, None, None).armour_read, state)


def _with_wall(state: Any, wall: bool) -> Any:
    """`state` over a hull field of the corridor: open ground, and with `wall` a wall across it at x = 100."""
    from mapgen.sim.hullfield import CELL, pack_fields  # noqa: PLC0415

    nx, ny = 130, 12
    floors = np.full((1, nx, ny, 4), -np.inf, np.float32)
    floors[..., 0] = 0.0
    free = np.zeros_like(floors)
    free[..., 0] = 1e4
    if wall:
        free[0, int((100 + 40) / CELL), :, 0] = 10.0
    heights, corners = pack_fields(floors, free, np.array([[-40.0, -40.0]], np.float32))
    solid = np.zeros((1, nx, ny, 8), np.uint32)
    if wall:
        solid[0, int((100 + 40) / CELL)] = 0xFFFFFFFF
    batch = state.time.shape[0]
    return state._replace(
        sight_solid=jnp.asarray(solid),
        sight_origin=jnp.tile(jnp.array([-40.0, -40.0, -64.0, CELL]), (batch, 1)),
        hull_heights=jnp.asarray(heights),
        hull_origin=jnp.tile(jnp.asarray(corners[0]), (batch, 1)),
        has_hull=jnp.ones(batch, jnp.bool_),
    )


def test_the_armour_is_not_read_through_a_hull_wall_that_the_area_table_misses() -> None:
    state, _ = reset(jax.random.key(4), _open_corridor_config())
    # Put the bot and the target on either side of the wall, in areas that see each other.
    motors = state.motors
    position = motors.position.at[:, 0, :].set(jnp.array([0.0, 0.0, 0.0])).at[:, 1, :].set(jnp.array([300.0, 0.0, 0.0]))
    state = state._replace(motors=motors._replace(position=position), has_target=jnp.ones_like(state.has_target))
    clear = np.asarray(_remembered(_with_wall(state, False)))
    walled = np.asarray(_remembered(_with_wall(state, True)))
    assert (clear != level0loadout.NOT_SEEN).all()
    assert (walled == level0loadout.NOT_SEEN).all()


def test_the_armour_read_does_not_change_over_one_sighting() -> None:
    state, _ = reset(jax.random.key(4), _open_corridor_config())
    # Far apart, where a glance misreads often, so a fresh draw each step would soon differ.
    motors = state.motors
    position = motors.position.at[:, 0, :].set(jnp.array([0.0, 0.0, 0.0])).at[:, 1, :].set(jnp.array([880.0, 0.0, 0.0]))
    state = state._replace(motors=motors._replace(position=position), has_target=jnp.ones_like(state.has_target))
    reads = []
    for _ in range(40):
        state = state._replace(step=state.step + 1)
        state = state._replace(armour_read=_remembered(state))
        reads.append(np.asarray(state.armour_read))
    reads_array = np.stack(reads)
    assert (reads_array != level0loadout.NOT_SEEN).all()
    assert (reads_array == reads_array[0]).all()
    # A new sighting after a gap is drawn anew: out of sight reads nothing.
    gone = state._replace(has_target=jnp.zeros_like(state.has_target))
    assert (np.asarray(_remembered(gone)) == level0loadout.NOT_SEEN).all()


# The columns each gun mode plays, by name, on top of the damage columns.
AIM_PLAYED = (
    {"fire_cycle", "spread"}
    | {
        f"recoil_{n}"
        for n in ("vertical_lo", "vertical_hi", "lateral_lo", "lateral_hi", "aim_punch_lo", "aim_punch_hi")
    }
    | {
        "recoil_additive_factor",
        "recoil_crouch_at_200",
        "recoil_crouch_at_400",
        "recoil_crouch_at_640",
        "recoil_rest_rate",
        "recoil_rest_per_shot",
        "recoil_rest_delay",
        "recoil_reset_time",
    }
)
FULL_PLAYED = AIM_PLAYED | {
    "magazine",
    "spare_magazines",
    "reload_empty",
    "reload_tactical",
    "chamber",
    "drop_partial",
}


@pytest.mark.parametrize(("guns", "played"), [("off", set()), ("aim", AIM_PLAYED), ("full", FULL_PLAYED)])
def test_the_columns_the_gun_mode_does_not_play_read_zero(guns: str, played: set[str]) -> None:
    from mapgen.sim import kit_values, weapon_stats  # noqa: PLC0415

    config = replace(_config(), guns=guns, gun=GUN if guns != "off" else None)
    _, obs = reset(jax.random.key(1), config)
    own = np.asarray(obs.own_weapon)
    layout = list(weapon_stats.LAYOUT)
    damage = {n for n in layout if n.startswith("damage_")}
    assert len(damage) == 20
    for name in layout:
        column = own[:, layout.index(name)]
        if name not in damage | played:
            assert not column.any(), name
    if guns == "off":
        return
    np.testing.assert_allclose(own[:, _column("fire_cycle")], _expected_scaled("fire_cycle", 0.1), atol=1e-6)
    kit = kit_values.load()["weapons"]
    assert isinstance(kit, dict)
    whole = weapon_stats.gun_vector(_stats_table(), config.weapon, GUN, kit[config.weapon])
    for name in sorted(played):
        np.testing.assert_allclose(own[:, _column(name)], whole[_column(name)], atol=1e-6, err_msg=name)
    if guns == "full":
        np.testing.assert_allclose(own[:, _column("magazine")], _expected_scaled("magazine", 30.0), atol=1e-6)
        assert (own[:, _column("chamber")] == -1.0).all()  # GUN has no chambered round
