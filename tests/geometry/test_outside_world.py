"""Which points lie outside the playable world, from a BSP tree built in code, and where trigger volumes stand."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from srctools import VMF, Vec
from srctools.bsp import Plane, VisLeaf, VisLeafFlags, VisTree
from srctools.const import BSPContents
from srctools.vmf import Entity

from mapgen.geometry.collision import OutsideWorld, hurt_volumes


def _leaf(cluster: int, contents: BSPContents, low: float, high: float) -> VisLeaf:
    return VisLeaf(contents, cluster, 1, VisLeafFlags(0), Vec(low, -100, -100), Vec(high, 100, 100), [], [], -1)


def _tree(front: VisLeaf, back: VisLeaf) -> VisTree:
    tree = VisTree(Plane(Vec(1, 0, 0), 0), Vec(-100, -100, -100), Vec(100, 100, 100), [], 1)
    # srctools sends a point in front of the plane (beyond its distance along the normal) to `child_neg`.
    tree.child_pos, tree.child_neg = back, front
    return tree


def test_points_in_an_empty_clustered_leaf_are_inside_and_the_rest_are_outside() -> None:
    inside = _leaf(3, BSPContents.EMPTY, 0, 100)
    outside = OutsideWorld(_tree(inside, _leaf(-1, BSPContents.EMPTY, -100, 0)))
    assert outside([(50, 0, 0), (-50, 0, 0), (500, 0, 0)]).tolist() == [False, True, True]


def test_points_in_a_solid_leaf_are_outside() -> None:
    world = OutsideWorld(_tree(_leaf(3, BSPContents.EMPTY, 0, 100), _leaf(2, BSPContents.SOLID, -100, 0)))
    assert world([(-50, 0, 0), (50, 0, 0)]).tolist() == [True, False]


def _bsp(**keys: str) -> SimpleNamespace:
    entity = Entity(VMF(), {"classname": "trigger_hurt", "damage": "1000", **keys})
    return SimpleNamespace(bmodels={entity: SimpleNamespace(mins=Vec(-10, -20, -5), maxes=Vec(10, 20, 5))})


def test_hurt_volume_is_placed_by_the_entity_origin() -> None:
    assert hurt_volumes(_bsp(origin="100 200 300")) == [((90.0, 180.0, 295.0), (110.0, 220.0, 305.0))]  # type: ignore[arg-type]


def test_hurt_volume_is_turned_by_the_entity_angles() -> None:
    ((low, high),) = hurt_volumes(_bsp(angles="0 90 0"))  # type: ignore[arg-type]
    assert low == pytest.approx((-20.0, -10.0, -5.0), abs=1e-3)
    assert high == pytest.approx((20.0, 10.0, 5.0), abs=1e-3)


@pytest.mark.parametrize(
    ("keys", "kept"),
    [({"damage": "99"}, False), ({"damage": "100"}, True), ({"startdisabled": "1"}, False), ({"damage": "x"}, False)],
)
def test_only_lethal_enabled_hurt_volumes_are_listed(keys: dict[str, str], kept: bool) -> None:
    assert bool(hurt_volumes(_bsp(**keys))) is kept  # type: ignore[arg-type]
