"""An explosive with no fuse in the theater goes off where it first touches; one with a fuse goes off at its fuse."""

from __future__ import annotations

import numpy as np

from mapgen.sim import grenadeenv
from mapgen.sim.explosives import explosive_facts
from mapgen.sim.grenadeenv import OPEN
from tests.sim.test_grenadeexam import FLOOR, WALL, _action, _config, _episode

FRAG = grenadeenv.GRENADES.index("frag")
MOLOTOV = list(grenadeenv.ENTITIES).index("molotov")
# A flat throw at the wall (580 units away, 260 high) from the hand at 64 units.
FLAT = 0.05


def test_the_impact_kinds_are_the_ones_the_theater_gives_no_fuse() -> None:
    facts = explosive_facts()
    expected = [facts[entity]["fuse"].value == 0.0 for entity in grenadeenv.ENTITIES.values()]
    assert list(grenadeenv.IMPACT) == expected
    assert grenadeenv.IMPACT[MOLOTOV]
    assert not grenadeenv.IMPACT[FRAG]


def test_a_molotov_thrown_at_a_wall_goes_off_where_it_hits() -> None:
    config = _config(FLOOR, WALL)
    ep = _episode(config, OPEN, 0, 2, grenade=MOLOTOV)
    out = grenadeenv.throw(ep, _action(FLAT), config)
    # The wall face is at x = 580: the flight to it takes about 0.58 s at the throw speed, far short of any fuse.
    assert 0.3 < float(out.blast_time[0]) < 1.0
    assert float(out.dwell[0]) == 0.0
    assert float(out.error[0]) > 300.0  # the blast is at the wall (target is at x = 1000), not past it


def test_a_frag_thrown_the_same_way_goes_off_at_its_fuse() -> None:
    config = _config(FLOOR, WALL)
    ep = _episode(config, OPEN, 0, 2, grenade=FRAG)
    out = grenadeenv.throw(ep, _action(FLAT), config)
    fuse = grenadeenv.ALL_FUSES[FRAG]
    expected = grenadeenv.FUSE_START[0] + fuse - grenadeenv.RELEASE[0]
    assert np.isclose(float(out.blast_time[0]), expected)
    assert float(out.dwell[0]) > 2.0


def test_the_molotov_goes_off_well_before_the_frag_thrown_the_same_way() -> None:
    config = _config(FLOOR, WALL)
    molotov = grenadeenv.throw(_episode(config, OPEN, 0, 2, grenade=MOLOTOV), _action(FLAT), config)
    frag = grenadeenv.throw(_episode(config, OPEN, 0, 2, grenade=FRAG), _action(FLAT), config)
    assert float(molotov.blast_time[0]) < float(frag.blast_time[0]) - 2.0
