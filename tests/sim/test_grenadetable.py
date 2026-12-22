"""The landing table of scripted grenade throws agrees with the throw environment's flight."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import explosives, grenadeenv, grenadetable
from mapgen.sim.constants import TICK
from mapgen.sim.explosives import LAND_HEIGHT
from mapgen.sim.grenadeenv import OPEN, OVER
from mapgen.sim.level0env import Level0Config
from tests.sim.test_grenadeexam import CENTERS, FLOOR, FRAG, WALL, _box, _config, _mesh
from tests.sim.test_grenadeexam import _episode as _episode_at

GOLDEN_FILE = Path(__file__).parents[1] / "fixtures" / "engine_golden.json"


def _episode(config: Level0Config, geometry: int, here: int, there: int, grenade: int) -> grenadeenv.Episode:
    """The throw of the table's pair, with the eye and target heights the throw environment samples."""
    ep = _episode_at(config, geometry, here, there, grenade)
    origin = CENTERS[here].astype(np.float64) + np.array([0.0, 0.0, EYE_HEIGHT])
    target = CENTERS[there].astype(np.float64) + np.array([0.0, 0.0, LAND_HEIGHT])
    return ep._replace(origin=origin[None], target=target[None], rise=np.array([target[2] - origin[2]]))


def _table() -> tuple[Level0Config, grenadetable.LandingTable]:
    config = _config(FLOOR, WALL)
    assert config.region_sources is not None
    mesh = config.region_sources["m_coop"].mesh
    assert mesh is not None
    return config, grenadetable.build(CENTERS, mesh)


def test_landing_point_equals_the_throw_environments_for_every_valid_entry() -> None:
    config, table = _table()
    seen = 0
    for here, there, kind in zip(*np.nonzero(table.valid), strict=True):
        ep = _episode(config, int(table.geometry[here, there, kind]), int(here), int(there), int(kind))
        action = grenadeenv.scripted_policy(ep, 0)
        flown = grenadeenv.fly(ep, action, grenadeenv._meshes(config))
        # Batch size changes the last bits of sin and cos, so compare to far below a unit.
        # The table holds single precision: 1e-4 units at these coordinates, 1e-6 s.
        np.testing.assert_allclose(table.landing[here, there, kind], flown.blast[0], rtol=0, atol=1e-4)
        assert table.cook[here, there, kind] == np.float32(action.cook[0])
        np.testing.assert_allclose(table.flight[here, there, kind], flown.flight[0], rtol=0, atol=1e-6)
        assert table.fuse[here, there, kind] == np.float32(grenadeenv.ALL_FUSES[kind])
        # A throw is played in ticks, and they are those of the full numbers.
        numbers = ((table.cook[here, there, kind], table.flight[here, there, kind]), (action.cook[0], flown.flight[0]))
        presses = [float(grenadeenv.press_seconds(int(kind), 0, cook)) for cook, _ in numbers]
        single, full = (
            (round(press / TICK), round((press + float(flight)) / TICK))
            for press, (_, flight) in zip(presses, numbers, strict=True)
        )
        assert single == full
        seen += 1
    # All nine pairs of the three areas, their own area included, for each grenade; a charge reaches only its own area.
    assert table.grenades().all()
    # The slower bundle does not get over the 1000 units between the first and the last.
    assert np.argwhere(~table.valid[..., grenadeenv.BUNDLE]).tolist() == [[0, 2], [2, 0]]
    assert np.array_equal(table.valid[..., grenadeenv.CHARGE], np.eye(3, dtype=bool))
    assert seen == 9 * grenadeenv.CHARGE - 2 + 3


def test_geometry_follows_the_cover_between_areas() -> None:
    _, table = _table()
    assert table.geometry[0, 1, FRAG] == OPEN
    assert table.geometry[1, 2, FRAG] == OVER
    assert table.geometry[0, 2, FRAG] == OVER


def test_only_a_wall_or_the_range_leaves_a_pair_without_an_entry() -> None:
    centers = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [300.0, 0.0, 0.0], [1450.0, 0.0, 0.0], [1700.0, 0.0, 0.0]])
    wall = _box((190.0, -900.0, 0.0), (210.0, 900.0, 3000.0))
    floor = _mesh(FLOOR)
    table = grenadetable.build(centers, floor)
    standing = table.grenades().all(axis=-1)
    assert standing[0].tolist() == [True, True, True, True, False], "1450 units is in range and 1700 is not"
    # The bundle leaves the hand at 750 units per second and not at 1000.
    assert table.valid[0, :, grenadeenv.BUNDLE].tolist() == [True, True, True, False, False]
    lying = grenadetable.build(centers, floor, prone=True).grenades().all(axis=-1)
    assert lying[0].tolist() == [True, True, True, False, False]
    behind = grenadetable.build(centers, _mesh(FLOOR, wall))
    assert behind.grenades().all(axis=-1)[0].tolist() == [True, True, False, False, False]
    assert (behind.geometry[~behind.valid] == -1).all()


@pytest.mark.parametrize("prone", [False, True])
def test_the_throw_matrix_is_the_same_with_the_slower_bundle_in_the_table(prone: bool) -> None:
    centers = np.stack([np.arange(0.0, 2000.0, 100.0), np.zeros(20), np.zeros(20)], axis=-1)
    now = grenadetable.build(centers, _mesh(FLOOR), prone=prone)
    # The table as it was before the bundle: the other kinds alone, with the charge at the end.
    before = np.delete(now.valid, grenadeenv.BUNDLE, axis=-1)[..., :-1].all(axis=-1)
    matrix = np.unpackbits(explosives._throw_matrix(now, None), axis=1, count=20).astype(bool)
    assert np.array_equal(matrix, before)
    if not prone:
        # A frag gets 1500 units far, and a bundle less than 1000.
        assert matrix[0].sum() == 16
        assert now.valid[0, :, grenadeenv.BUNDLE].sum() < 11


@pytest.mark.parametrize("prone", [False, True])
def test_a_near_throw_first_touches_the_ground_at_its_target(prone: bool) -> None:
    centers = np.array([[0.0, 0.0, 0.0], [40.0, 0.0, 0.0], [100.0, 0.0, 0.0], [240.0, 0.0, 0.0]])
    table = grenadetable.build(centers, _mesh(FLOOR), prone=prone)
    molotov = list(grenadeenv.ENTITIES).index("molotov")
    # The aim point is 8 units above the floor, so a flat throw touches a little behind it.
    behind = table.landing[0, :, molotov, 0] - centers[:, 0]
    assert ((behind >= -1.0) & (behind < (120.0 if prone else 40.0))).all(), behind


def test_a_charge_reaches_less_far_than_a_grenade_and_lies_from_its_landing() -> None:
    centers = np.array([[0.0, 0.0, 0.0], [200.0, 0.0, 0.0], [400.0, 0.0, 0.0]])
    table = grenadetable.build(centers, _mesh(FLOOR))
    charge = grenadeenv.CHARGE
    # At 400 units per second and a fall of 680 the flat range is 235 units, and the hand is 64 units up.
    assert table.valid[0, :, charge].tolist() == [True, True, False]
    assert table.grenades()[0].all()
    assert table.flight[0, 1, charge] == table.air[0, 1, charge] < 1.5
    assert table.cook[0, 1, charge] == 0.0


def test_each_kind_goes_off_at_its_own_time_from_the_press() -> None:
    """The measured seconds from the press to the explosion, for a throw that is not cooked."""
    golden = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))["values"]
    measured = {row["name"]: row for row in golden}
    names = {"frag": "m67", "smoke": "m18", "flash": "m84", "incendiary": "anm14"}
    _, table = _table()
    for kind, weapon in names.items():
        row = measured[f"grenade_fuse.weapon_{weapon}.overhand.fuse_seconds"]
        entry = (0, 1, list(grenadeenv.ENTITIES).index(kind))
        press = grenadeenv.press_seconds(entry[2], 0, table.cook[entry])
        # The start of the fuse is known to 0.01 s, and a tick of the engine is 1/64 s.
        assert abs(float(press + table.flight[entry]) - row["expected"]) <= row["tolerance"] + 0.01, kind
    molotov = (0, 1, list(grenadeenv.ENTITIES).index("molotov"))
    assert table.cook[molotov] <= grenadeenv.MOLOTOV_RELEASE
    assert table.flight[molotov] == table.air[molotov] < 0.6


def test_the_environments_error_is_at_least_the_distance_of_the_landing_to_the_target() -> None:
    config, table = _table()
    ep = _episode(config, int(table.geometry[0, 1, FRAG]), 0, 1, FRAG)
    action = grenadeenv.scripted_policy(ep, 0)
    outcome = grenadeenv.throw(ep, action, config)
    error = np.linalg.norm(table.landing[0, 1, FRAG] - ep.target[0])
    assert outcome.error[0] >= error - 1e-6


def test_the_same_inputs_give_the_same_bytes() -> None:
    _, first = _table()
    _, second = _table()
    assert first.to_bytes() == second.to_bytes()
    assert first.digest() == second.digest()
