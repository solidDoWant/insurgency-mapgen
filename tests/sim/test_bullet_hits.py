"""Per-round bullet hits: the hit-group map, the health a round takes, and the NumPy and JAX versions."""

import functools
import json
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bullet_damage as bd
from mapgen.sim import bullet_hits as bh
from mapgen.sim import theater_values as tv
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.guns import GUNS, TUG_TIMES
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, clear_loop_cache
from mapgen.sim.jaxbullets import BulletHits
from mapgen.sim.jaxmotor import hit_model, landing_damage
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map


@pytest.mark.parametrize("theater", ["stock", "tug"])
@pytest.mark.parametrize("stance", bh.STANCES)
@pytest.mark.parametrize("view", bh.VIEWS)
def test_the_map_covers_the_measured_area_of_each_hit_group(theater: str, stance: str, view: str) -> None:
    document = json.loads((bh.MAP_DIR / bh.THEATER_MAPS[theater]).read_text())
    measured = document["stances"][stance][view]
    hit_map = bh.committed_map(theater)
    cells = hit_map.cells[hit_map.shape_index(stance, view)]
    for i, group in enumerate(bd.HIT_GROUPS):
        assert (cells == i).sum() * hit_map.step**2 == measured["area"].get(group, 0.0)


def _cell(hit_map: bh.HitGroupMap, stance: str, group: str) -> tuple[float, float]:
    """The (across, up) position of one cell of `group`."""
    rows, cols = np.nonzero(hit_map.cells[hit_map.stance_index(stance)] == bd.HIT_GROUPS.index(group))
    k = len(rows) // 2
    return hit_map.left + hit_map.step * cols[k], hit_map.bottom + hit_map.step * rows[k]


def _one_round(weapon: str, stance: str, across: float, up: float, distance: float) -> tuple[int, float]:
    hit_map = bh.committed_map("stock")
    table = bh.damage_table([weapon], "stock")
    group, lost = bh.round_damage(
        hit_map,
        table,
        shooter=np.array([0]),
        stance=np.array([hit_map.stance_index(stance)]),
        distance=np.array([distance]),
        aim_height=np.array([up]),
        yaw_error=np.array([np.arctan2(across, distance)]),
        pitch_error=np.array([0.0]),
    )
    return int(group[0]), float(lost[0])


@pytest.mark.parametrize("group", bd.HIT_GROUPS)
@pytest.mark.parametrize("stance", ["stand", "crouch"])
def test_a_round_on_a_hit_group_takes_the_read_damage_of_that_group(group: str, stance: str) -> None:
    hit_map = bh.committed_map("stock")
    if not (hit_map.cells[hit_map.stance_index(stance)] == bd.HIT_GROUPS.index(group)).any():
        pytest.skip(f"no {group} cells in the {stance} front view")
    across, up = _cell(hit_map, stance, group)
    found, lost = _one_round("weapon_m16a4", stance, across, up, 2000.0)
    assert bd.HIT_GROUPS[found] == group
    assert lost == bd.health_lost(tv.load(), "weapon_m16a4", group, 2000.0)


def test_a_leg_hit_takes_the_health_the_engine_measured() -> None:
    # The engine measured 63 lost for an M4A1 round in the left leg at 300 units (stock theater).
    hit_map = bh.committed_map("stock")
    across, up = _cell(hit_map, "stand", "leftleg")
    assert _one_round("weapon_m4a1", "stand", across, up, 300.0) == (bd.HIT_GROUPS.index("leftleg"), 63.0)


def test_a_round_above_the_head_misses_and_takes_nothing() -> None:
    hit_map = bh.committed_map("stock")
    top = hit_map.bottom + hit_map.step * (hit_map.cells.shape[1] + 2)
    assert _one_round("weapon_m4a1", "stand", 0.0, top, 300.0) == (bh.MISS, 0.0)


def test_the_curve_of_a_round_reads_as_jnp_interp_does_without_a_loop() -> None:
    # The last point twice, as the padded tables have it, and a step.
    curves = [([0.0, 787.4, 2000.0, 2000.0], [73.0, 51.0, 12.5, 12.5]), ([0.0, 1.0, 1.0, 3.0], [1.0, 0.5, 0.2, 0.1])]
    curves.append(([0.0], [1.0]))
    for xs, ys in curves:
        at = np.concatenate([np.linspace(-1.0, 1.1 * xs[-1] + 1.0, 301), xs, [np.inf]]).astype(np.float32)
        x, y = jnp.asarray(xs, jnp.float32), jnp.asarray(ys, jnp.float32)
        ours, theirs = jax.jit(jax.vmap(bh.interp, (0, None, None)))(at, x, y), jnp.interp(at, x, y)
        # The compiler may round the last product and sum in one step or in two.
        np.testing.assert_allclose(ours, theirs, rtol=0.0, atol=2.0 * np.finfo(np.float32).eps * max(ys))
    assert "while" not in jax.jit(bh.interp).lower(at[0], x, y).as_text()
    assert "while" in jax.jit(jnp.interp).lower(at[0], x, y).as_text()


def test_a_weapon_without_a_damage_curve_is_refused() -> None:
    with pytest.raises(ValueError, match="no damage curve"):
        bh.damage_table(["weapon_not_in_the_theater"])


@pytest.mark.parametrize("seen", [False, True])
def test_numpy_and_jax_give_the_same_groups_and_damage(seen: bool) -> None:
    hit_map = bh.committed_map("stock")
    weapons = ["weapon_m4a1", "weapon_akm", "weapon_mp5", "weapon_m16a4"]
    table = bh.damage_table(weapons, "stock")
    rng = np.random.default_rng(7)
    n = 4000
    args: dict[str, Any] = {
        "shooter": rng.integers(0, len(weapons), n).astype(np.int32),
        "stance": rng.integers(0, len(bh.STANCES), n).astype(np.int32),
        # Odd distances and offsets keep the points off the cell borders, where float32 and float64 could
        # round to different cells.
        "distance": rng.uniform(50.0, 12000.0, n),
        "aim_height": rng.integers(0, 36, n) * 2.0 + 0.3,
        "yaw_error": rng.normal(0.0, 0.004, n),
        "pitch_error": np.zeros(n),
    }
    if seen:
        args["seen_from"] = rng.uniform(-np.pi, np.pi, n)
    group, lost = bh.round_damage(hit_map, table, **args)
    f = jnp.float32
    jgroup, jlost = bh.jax_round_damage(
        jnp.asarray(hit_map.cells),
        left=hit_map.left,
        bottom=hit_map.bottom,
        step=hit_map.step,
        distances=jnp.asarray(table.distances, f),
        damages=jnp.asarray(table.damages, f),
        factors=jnp.asarray(table.factors, f),
        max_ranges=jnp.asarray(table.max_ranges, f),
        **{k: jnp.asarray(v, f if v.dtype.kind == "f" else jnp.int32) for k, v in args.items()},
    )
    assert (group != bh.MISS).sum() > n // 10
    np.testing.assert_array_equal(np.asarray(jgroup), group)
    assert np.abs(np.asarray(jlost) - lost).max() <= 1.0
    assert (np.asarray(jlost) == lost).mean() > 0.99


WEAPON = "weapon_m4a1"
DISTANCE = 2000.0
CHEST = bd.HIT_GROUPS.index("chest")


def _counted(theater: str, stance: str, view: str) -> int:
    """The cells that a hit group covers in the map file, counted from its text."""
    document = json.loads((bh.MAP_DIR / f"{theater}.json").read_text())
    rows = document["stances"][stance][view]["rows"]
    return sum(char != document["miss"] for row in rows for char in row["cells"])


def _pattern() -> tuple[Any, Any]:
    """The yaw and pitch errors (radians) of an even pattern around the whole body: one round every 2 units, as dense
    as the cells of the map files, wider and higher than any body."""
    across, height = np.meshgrid(np.arange(-70.0, 71.0, 2.0), np.arange(-80.0, 81.0, 2.0))
    return np.arctan2(across.ravel(), DISTANCE), np.arctan2(height.ravel(), DISTANCE)


@functools.cache
def _level0_hits(theater: str, stance: str) -> Any:
    model = hit_model(WEAPON, theater=theater, stance=stance)

    def one(yaw: Any, pitch: Any, facing: Any) -> Any:
        turned = model._replace(facing=jnp.degrees(facing))
        return landing_damage(turned, jnp.degrees(yaw), jnp.degrees(pitch), DISTANCE, 0.0)[0] >= 0

    return jax.jit(jax.vmap(one, in_axes=(0, 0, None)))


@functools.cache
def _bullets_hits(theater: str, stance: str) -> Any:
    bullets = BulletHits([WEAPON] * 2, [0.1] * 2, theater=theater, aim_spread=[0.0] * 2)

    def one(yaw: Any, pitch: Any, facing: Any) -> Any:
        _, landed, *_ = bullets.tick(
            key=jax.random.key(0),
            shots=jnp.asarray([1, 0], jnp.int32),
            target=jnp.asarray([1, 0], jnp.int32),
            distance=jnp.full(2, DISTANCE, jnp.float32),
            stance=jnp.full(2, bh.STANCES.index(stance), jnp.int32),
            aim_group=jnp.full(2, CHEST, jnp.int32),
            spread_tan=jnp.zeros(2, jnp.float32),
            view_error=jnp.stack([jnp.stack([yaw, pitch]), jnp.zeros(2)]),
            positions=jnp.asarray([[0.0, 0.0, 0.0], [DISTANCE, 0.0, 0.0]], jnp.float32),
            bodies=jnp.asarray([[False, True], [True, False]]),
            facing=jnp.stack([jnp.zeros_like(facing), facing]),
        )
        return landed[0] > 0

    return jax.jit(jax.vmap(one, in_axes=(0, 0, None)))


LEVELS = {"level0": _level0_hits, "levels1and2": _bullets_hits}


def _hits(level: str, theater: str, stance: str, turned: float) -> int:
    """The rounds of the pattern that hit a target whose body is `turned` degrees from facing the shooter, who looks
    along +x."""
    yaw, pitch = _pattern()
    facing = jnp.float32(np.radians(180.0 + turned))
    hit = LEVELS[level](theater, stance)(jnp.asarray(yaw, jnp.float32), jnp.asarray(pitch, jnp.float32), facing)
    return int(np.asarray(hit).sum())


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("theater", ["stock", "tug"])
def test_a_prone_target_turned_by_90_degrees_is_hit_more_often_by_the_ratio_of_its_areas(
    level: str, theater: str
) -> None:
    front, side = (_hits(level, theater, "prone", turned) for turned in (0.0, 90.0))
    ratio = _counted(theater, "prone", "side") / _counted(theater, "prone", "front")
    assert ratio > 1.6
    assert front == pytest.approx(_counted(theater, "prone", "front"), rel=0.03)
    assert side / front == pytest.approx(ratio, rel=0.04)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("theater", ["stock", "tug"])
def test_a_standing_target_turned_by_90_degrees_changes_by_less_than_a_tenth(level: str, theater: str) -> None:
    front, side = (_hits(level, theater, "stand", turned) for turned in (0.0, 90.0))
    ratio = _counted(theater, "stand", "side") / _counted(theater, "stand", "front")
    assert side / front == pytest.approx(ratio, rel=0.03)
    assert side != front
    assert abs(side / front - 1.0) < 0.1


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize(
    ("turned", "view"),
    [(44.0, "front"), (46.0, "side"), (134.0, "side"), (136.0, "front"), (-44.0, "front"), (-46.0, "side")],
)
def test_the_front_map_holds_within_45_degrees_of_the_front_and_the_back(level: str, turned: float, view: str) -> None:
    assert _hits(level, "tug", "prone", turned) == pytest.approx(_counted("tug", "prone", view), rel=0.04)


def _group_at(stance: str, seen_from: float, across: float, up: float) -> int:
    """The hit group of a round `across` units to the shooter's left of the target's origin and `up` above it."""
    group, _ = bh.round_damage(
        bh.committed_map("tug"),
        bh.damage_table([WEAPON], "tug"),
        shooter=np.array([0]),
        stance=np.array([bh.STANCES.index(stance)]),
        distance=np.array([DISTANCE]),
        aim_height=np.array([up]),
        yaw_error=np.array([np.arctan2(across, DISTANCE)]),
        pitch_error=np.array([0.0]),
        seen_from=np.array([np.radians(seen_from)]),
    )
    return int(group[0])


def test_the_legs_of_a_prone_target_lie_behind_it_on_either_side() -> None:
    # A shooter on the target's left (90) looks at its left side: the target faces to the shooter's left, so its legs
    # are on the shooter's right. From the other side they are on the shooter's left.
    legs = {bd.HIT_GROUPS.index("leftleg"), bd.HIT_GROUPS.index("rightleg")}
    assert _group_at("prone", 90.0, -44.0, 2.0) in legs
    assert _group_at("prone", 90.0, 44.0, 2.0) == bh.MISS
    assert _group_at("prone", -90.0, 44.0, 2.0) in legs
    assert _group_at("prone", -90.0, -44.0, 2.0) == bh.MISS


def test_a_shooter_in_front_sees_the_left_arm_on_the_right() -> None:
    left, right = bd.HIT_GROUPS.index("leftarm"), bd.HIT_GROUPS.index("rightarm")
    assert (_group_at("stand", 0.0, -10.0, 50.0), _group_at("stand", 0.0, 10.0, 50.0)) == (left, right)
    assert (_group_at("stand", 180.0, 10.0, 50.0), _group_at("stand", 180.0, -10.0, 50.0)) == (left, right)


@pytest.mark.parametrize("turned", [90.0, -90.0])
def test_a_perfect_aim_at_the_chest_of_a_prone_target_from_its_side_hits_the_chest(turned: float) -> None:
    model = hit_model(WEAPON, theater="tug", stance="prone")._replace(facing=jnp.float32(180.0 + turned))
    assert int(landing_damage(model, 0.0, 0.0, 400.0, 0.0)[0]) == CHEST


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("turned", [90.0, -90.0])
def test_a_perfect_aim_reaches_a_prone_body_that_lies_beside_its_origin(level: str, turned: float) -> None:
    # Straight over the origin there is no body at the height of the chest, so the aim has to turn to it.
    chest = bh.committed_map("tug").aim_point("prone", "chest", "side")[1]
    assert _group_at("prone", turned, 0.0, chest) == bh.MISS
    zero = jnp.zeros(1, jnp.float32)
    landed = LEVELS[level]("tug", "prone")(zero, zero, jnp.float32(np.radians(180.0 + turned)))
    assert np.asarray(landed).tolist() == [True]


def test_a_round_at_the_leg_of_a_prone_target_seen_from_its_side_takes_what_the_engine_measured() -> None:
    # Measured on the game server: a prone player turned by 90 degrees, an AK-74 at 200 units, no armour. All 10
    # rounds at its lower left leg hit it and took 57 health. From the front that point is beside the body.
    aimed = hit_model("weapon_ak74", stance="prone", aim_group="leftleg")._replace(facing=jnp.float32(270.0))
    group, lost = landing_damage(aimed, 0.0, 0.0, 200.0, 0.0)
    assert bd.HIT_GROUPS[int(group)] == "leftleg"
    assert float(lost) == 57.0
    across, up = bh.committed_map("tug").aim_point("prone", "leftleg", "side")
    assert _group_at("prone", 0.0, across, up) == bh.MISS


@pytest.mark.parametrize("level", LEVELS)
def test_the_aim_height_is_the_one_of_the_view(level: str) -> None:
    # The chest is about 1 unit lower in the side view, so the round that just clears the body tells the two apart.
    hit_map = bh.committed_map("tug")
    across, up = hit_map.aim_point("prone", "chest", "side")
    assert hit_map.middle("prone", "chest") - up > 1.0
    column = hit_map.cells[hit_map.shape_index("prone", "side"), :, round((across - hit_map.left) / hit_map.step)]
    top = hit_map.bottom + hit_map.step * (np.flatnonzero(column != bh.MISS).max() + 0.5)
    pitch = jnp.asarray(np.arctan2(np.array([top - 0.3 - up, top + 0.3 - up]), DISTANCE), jnp.float32)
    landed = LEVELS[level]("tug", "prone")(jnp.zeros(2, jnp.float32), pitch, jnp.float32(np.radians(270.0)))
    assert np.asarray(landed).tolist() == [True, False]


def _bullet_duel(seed: int = 3, aim: str = "leftleg") -> list[tuple[bytes, bytes]]:
    """Two M4A1s at the ends of a corridor with the bullet-damage switch on and the kill rate at 0: every
    death is from read bullet damage. Both aim at `aim`. Gives (health, alive) bytes of each tick of round 0."""

    gun = GUNS["weapon_m4a1"]
    engagement = JaxEngagement(
        ["rifle", "rifle"],
        reactions=[0.1, 0.1],
        rate_scales=[0.0, 0.0],
        guns=[gun, gun],
        bullet_weapons=["weapon_m4a1", "weapon_m4a1"],
    )
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    batch = JaxBatch(
        corridor_map(), agents, seed=seed, rounds=2, time_limit=20.0, hooks=(engagement,), ends_on_arrival=False
    )
    batch.hook_state[0]["aim_group"] = np.full((2, 2), bd.HIT_GROUPS.index(aim), np.int32)
    seen = []
    for _ in range(60):
        batch.step()
        seen.append((np.asarray(batch.health)[0].tobytes(), np.asarray(batch.alive)[0].tobytes()))
    return seen


def test_with_the_switch_on_rounds_lower_health_and_a_target_dies_at_zero() -> None:
    seen = _bullet_duel()
    healths = [np.frombuffer(h, np.float32) for h, _ in seen]
    alive = [np.frombuffer(a, np.bool_) for _, a in seen]
    partial = [h for h in healths if ((h > 0) & (h < 100)).any()]
    assert partial, "some hit leaves health between 0 and 100"
    assert any(not a.all() for a in alive), "someone dies from bullet damage with the kill rate at 0"
    for h, a in zip(healths, alive, strict=True):
        assert np.array_equal(a, h > 0)
        assert ((h >= 0) & (h <= 100)).all()


def test_a_bot_without_a_motor_faces_the_enemy_it_sees_else_the_way_it_moved() -> None:
    positions = jnp.asarray([[0.0, 0.0, 0.0], [0.0, 100.0, 0.0], [50.0, 0.0, 0.0]], jnp.float32)
    own = {
        "facing": jnp.zeros(3, jnp.float32),
        "facing_from": positions + jnp.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
    }
    sight = jnp.asarray([[False, True, False], [False, False, False], [False, False, False]])
    facing = np.asarray(JaxEngagement._facing({"positions": positions}, own, sight))
    np.testing.assert_allclose(np.cos(facing - np.asarray([np.pi / 2, 0.0, np.pi])), 1.0, atol=1e-6)
    # A motor's own yaw (degrees) comes first.
    driven = {"positions": positions, "body_yaw": jnp.asarray([30.0, np.nan, np.nan], jnp.float32)}
    given = np.asarray(JaxEngagement._facing(driven, own, sight))
    np.testing.assert_allclose(given, [np.radians(30.0), facing[1], facing[2]], rtol=1e-6)


def test_the_rounds_of_a_batch_read_the_way_each_bot_faces(monkeypatch: pytest.MonkeyPatch) -> None:
    given = []
    real = BulletHits.tick

    def spy(self: Any, **kwargs: Any) -> Any:
        given.append(kwargs["facing"])
        return real(self, **kwargs)

    monkeypatch.setattr(BulletHits, "tick", spy)
    # A step that another test compiled would not call the spy.
    clear_loop_cache()
    _bullet_duel()
    assert given
    assert all(facing is not None for facing in given)


def test_with_the_switch_on_the_same_seed_gives_the_same_bytes() -> None:
    assert _bullet_duel(5) == _bullet_duel(5)


_TUG_ONLY_BOLT_AND_PUMP = (
    "weapon_doi2ins_m1897",
    "weapon_enfield",
    "weapon_gol",
    "weapon_kar98",
    "weapon_ksg",
    "weapon_m1014",
    "weapon_m500",
    "weapon_nova",
    "weapon_remingtonmsr",
    "weapon_spas12",
)


@pytest.mark.parametrize("theater", ["stock", "tug"])
def test_every_weapon_of_the_gun_table_has_a_damage_curve_and_hit_group_factors(theater: str) -> None:
    weapons = sorted(GUNS)
    if theater == "stock":
        # The stock theater has no definition of the TUG-only weapons.
        values = tv.load()
        held_out = [w for w in weapons if not bd.ammo_curve(values, w, "stock")]
        # The 45 weapons with TUG times and the bolt and pump weapons of the tuple exist only in the TUG theater.
        assert set(_TUG_ONLY_BOLT_AND_PUMP) <= set(held_out)
        assert len(held_out) == 45 + len(_TUG_ONLY_BOLT_AND_PUMP)
        weapons = [w for w in weapons if w not in held_out]
    table = bh.damage_table(weapons, theater)
    assert (table.damages > 0).all()
    assert (table.factors > 0).all()


@pytest.mark.parametrize("theater", ["stock", "tug"])
def test_every_weapon_with_tug_times_has_a_damage_curve_in_the_theater_values(theater: str) -> None:
    values = tv.load()
    missing = [w for w in sorted(TUG_TIMES) if not bd.ammo_curve(values, w, theater)]
    # The stock theater lacks the TUG-only weapons and nothing else.
    assert len(missing) == (45 if theater == "stock" else 0)
    assert set(TUG_TIMES) <= set(tv.GUN_WEAPONS)


@pytest.mark.parametrize("weapon", ["weapon_m9", "weapon_makarov"])
def test_class_kit_pistols_have_stock_damage_rows(weapon: str) -> None:
    values = tv.load()
    assert bd.ammo_curve(values, weapon, "stock") == [(1.0, 60.0), (100.0, 60.0), (5000.0, 32.0)]
    assert bd.hit(values, weapon, "head", 50.0).ammo_factor == 1.0
    assert bd.hit(values, weapon, "chest", 50.0).ammo_factor == 0.6
    assert bd.hit(values, weapon, "leftleg", 50.0).ammo_factor == 1.3
