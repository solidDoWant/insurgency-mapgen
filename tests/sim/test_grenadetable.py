"""The landing table of scripted grenade throws agrees with the throw environment's flight."""

from __future__ import annotations

import numpy as np

from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import grenadeenv, grenadetable
from mapgen.sim.explosives import LAND_HEIGHT
from mapgen.sim.grenadeenv import OPEN, OVER
from mapgen.sim.level0env import Level0Config
from tests.sim.test_grenadeexam import CENTERS, FLOOR, FRAG, WALL, _config
from tests.sim.test_grenadeexam import _episode as _episode_at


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
        np.testing.assert_allclose(table.landing[here, there, kind], flown.blast[0], rtol=0, atol=1e-6)
        assert table.cook[here, there, kind] == action.cook[0]
        assert (
            table.flight[here, there, kind] == grenadeenv.flight_seconds(ep.grenade, action.underhand, action.cook)[0]
        )
        assert table.fuse[here, there, kind] == grenadeenv.FUSES[kind]
        seen += 1
    assert seen == 12  # six ordered pairs of areas in range, two kinds


def test_geometry_follows_the_cover_between_areas() -> None:
    _, table = _table()
    assert table.geometry[0, 1, FRAG] == OPEN
    assert table.geometry[1, 2, FRAG] == OVER
    assert table.geometry[0, 2, FRAG] == OVER


def test_pairs_out_of_range_or_the_same_area_have_no_entry() -> None:
    _, table = _table()
    assert not table.valid[0, 0].any()
    assert (table.geometry[~table.valid] == -1).all()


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
