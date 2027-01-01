"""A route does not lead up a ledge at the border of two areas, whatever the stored hull links say."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import borderledges, hullfield
from mapgen.sim.borderledges import border_ledges_path, without_border_ledges
from mapgen.sim.countedareas import counted_in
from mapgen.sim.hullroutes import with_hull_links
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from tests.sim.test_hull_clip import _box_mesh

UP, DOWN = (0, 1), (1, 0)
type Box = tuple[float, ...]
STAIR: tuple[Box, ...] = ((150.0, -300.0, 0.0, 222.0, 300.0, 12.0), (186.0, -300.0, 12.0, 222.0, 300.0, 24.0))


def _area(key: int, low: float, high: float, z: float, y: float = 0.0) -> SimArea:
    corners = ((low, y - 60.0, z), (high, y - 60.0, z), (high, y + 60.0, z), (low, y + 60.0, z))
    return SimArea(key, ((low + high) / 2, y, z), 0, corners, None)


def _border(height: float, *steps: Box) -> tuple[SimMap, CollisionMesh]:
    """A floor and beside it one `height` higher, 22 units of the lower floor between their areas, as at the ledge of
    embassy where the attackers stood; both links are called a jump, as the map build does with every rise."""
    areas = (_area(0, -50.0, 200.0, 0.0), _area(1, 222.0, 278.0, height))
    edges = tuple(SimEdge(a, b, 175.0, 1.0, "jump") for a, b in (UP, DOWN))
    sim = SimMap("ledge_coop", 2, areas, edges, visibility_matrix([0, 1], {0: [0, 1], 1: [0, 1]}), ())
    boxes: list[Box] = [(-300.0, -300.0, -20.0, 600.0, 300.0, 0.0), *steps]
    if height:
        boxes.append((222.0, -300.0, 0.0, 600.0, 300.0, height))
    return sim, _box_mesh(boxes)


def test_a_ledge_is_closed_upward_and_open_downward() -> None:
    sim, mesh = _border(36.0)
    assert without_border_ledges(with_hull_links(sim, mesh), mesh).blocked_links == {UP}
    # A stored list that names no link, as an export made before this rule has it.
    assert without_border_ledges(sim, mesh).blocked_links == {UP}


@pytest.mark.parametrize(
    ("height", "steps"),
    [
        pytest.param(0.0, (), id="level"),
        pytest.param(16.0, (), id="step"),
        pytest.param(
            36.0, ((150.0, -300.0, 0.0, 222.0, 300.0, 12.0), (186.0, -300.0, 12.0, 222.0, 300.0, 24.0)), id="stair"
        ),
    ],
)
def test_a_link_called_a_jump_that_a_hull_walks_stays_open(height: float, steps: tuple[Box, ...]) -> None:
    sim, mesh = _border(height, *steps)
    assert without_border_ledges(with_hull_links(sim, mesh), mesh).blocked_links == frozenset()


def test_a_link_walked_only_round_a_post_stays_open_over_a_step_and_not_over_a_ledge() -> None:
    post: Box = (190.0, -14.0, 0.0, 200.0, 14.0, 160.0)
    for height, shut in ((16.0, frozenset()), (36.0, {UP})):
        sim, mesh = _border(height, post)
        assert without_border_ledges(replace(sim, blocked_links=frozenset()), mesh).blocked_links == shut


@pytest.mark.parametrize("under", [pytest.param(False, id="open"), pytest.param(True, id="under-another-area")])
def test_the_route_takes_the_long_way_that_a_hull_walks(under: bool) -> None:
    sim, mesh = _border(36.0)
    areas = [*sim.areas, _area(2, -50.0, 200.0, 0.0, y=200.0)]
    if under:
        # An area over the centre of the stairs, as on real maps: a bot there counts as standing in this one.
        areas.append(_area(3, 50.0, 100.0, 10.0, y=200.0))
    ids = [a.id for a in areas]
    ways = [SimEdge(0, 2, 200.0, 5.0, "walk"), SimEdge(2, 1, 300.0, 5.0, "ladder")]
    seen = visibility_matrix(ids, dict.fromkeys(ids, ids))
    whole = replace(sim, areas=tuple(areas), edges=(*sim.edges, *ways), visibility=seen)
    assert counted_in(whole)[2] == (3 if under else 2)
    first, _ = whole.next_hops([1])
    assert whole.edges[int(np.asarray(first)[0, 0])].target == 1, "the ledge is the short way"
    closed = without_border_ledges(whole, mesh)
    first, _ = closed.next_hops([1])
    # The links a bot follows from area 0, read each time in the area it then counts as standing in.
    at, followed = 0, []
    while at != 1 and len(followed) < len(ids):
        edge = closed.edges[int(np.asarray(first)[0, at])]
        followed.append((edge.source, edge.target))
        at = int(counted_in(closed)[ids.index(edge.target)])
    assert followed == [(0, 2), (2, 1)]


def test_the_closed_links_are_kept_beside_the_map_until_the_map_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim, mesh = _border(36.0)
    assert without_border_ledges(sim, mesh, tmp_path).blocked_links == {UP}
    assert border_ledges_path(tmp_path, sim.map_name).is_file()
    walks = []
    monkeypatch.setattr(borderledges, "_ledges", lambda *_: walks.append(1) or frozenset())
    assert without_border_ledges(sim, mesh, tmp_path).blocked_links == {UP}
    assert not walks
    without_border_ledges(*_border(40.0), tmp_path)
    assert walks


def test_a_finished_export_that_nobody_may_write_to_keeps_them_in_the_simulators_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim, mesh = _border(36.0)
    own = tmp_path / "own"
    monkeypatch.setattr(borderledges, "sim_cache_dir", lambda: own)
    sealed = tmp_path / "a file, not a folder"
    sealed.write_text("")
    assert without_border_ledges(sim, mesh, sealed).blocked_links == {UP}
    assert [path.name for path in own.iterdir()] == ["ledge_coop.borderledges.json"]


def test_settled_flat_variable_batch_sizes_match_3d_reference() -> None:
    """`_settled` on flat-indexed grids handles both small (`<= 64`) and large (`> 64`) batches with exact parity."""
    _, mesh = _border(16.0)
    box = np.array([-100.0, -100.0, 320.0, 100.0], dtype=np.float64)
    field = hullfield.fields_from_hits([hullfield.field_hits(hullfield.mesh_triangles(mesh), box, (-32.0, 160.0))])[0]
    nx, ny = field.floors.shape[:2]
    flat_fl = jnp.asarray(field.floors.reshape(-1, hullfield.LAYERS))
    flat_fr = jnp.asarray(field.free.reshape(-1, hullfield.LAYERS))
    flat_grid = (flat_fl, flat_fr, field.origin, 0, nx, ny)
    grid_3d = (field.floors, field.free, field.origin)

    base_feet = np.array([[[0.0, 0.0, 0.0], [210.0, 0.0, 0.0], [250.0, 0.0, 16.0]]], np.float32)
    ref = borderledges._settled([grid_3d] * 3, np.repeat(base_feet, 3, axis=0))
    got_small = borderledges._settled([flat_grid] * 3, np.repeat(base_feet, 3, axis=0))
    np.testing.assert_array_equal(got_small, ref)

    # Larger than `_TOGETHER` (64) to exercise the 256-slot power-of-4 flat batch cap.
    got_large = borderledges._settled([flat_grid] * 70, np.repeat(base_feet, 70, axis=0))
    np.testing.assert_array_equal(got_large[:3], ref)
    np.testing.assert_array_equal(got_large[-1], ref[0])


def test_climbed_flat_fused_matches_3d_reference_with_single_sync_per_shift(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fused flat `borderledges._climbed` matches 3D reference bit-for-bit across ledges, steps, stairs, and
    posts while issuing only one `jax.device_get` per shift batch."""
    import jax  # noqa: PLC0415

    from mapgen.sim import hullroutes  # noqa: PLC0415

    post: Box = (190.0, -14.0, 0.0, 200.0, 14.0, 160.0)
    cases = [
        _border(36.0),
        _border(16.0),
        _border(36.0, *STAIR),
        _border(16.0, post),
        _border(36.0, post),
    ]
    orig_device_get = jax.device_get

    def _as_flat_grids(
        tris: hullfield.MeshTriangles, requests: Any, cell: float = hullfield.CELL
    ) -> list[tuple[Any, ...]]:
        with monkeypatch.context() as cpu_ctx:
            cpu_ctx.setattr(jax, "default_backend", lambda: "cpu")
            fields = hullfield.fields_from_hits([hullfield.field_hits(tris, box, span, cell) for box, span in requests])
        flat_fl = jnp.asarray(np.concatenate([f.floors.reshape(-1, hullfield.LAYERS) for f in fields]))
        flat_fr = jnp.asarray(np.concatenate([f.free.reshape(-1, hullfield.LAYERS) for f in fields]))
        out: list[tuple[Any, ...]] = []
        off = 0
        for f in fields:
            nx, ny = f.floors.shape[:2]
            out.append((flat_fl, flat_fr, f.origin, off, nx, ny))
            off += nx * ny
        return out

    for sim, mesh in cases:
        areas = {a.id: a for a in sim.areas}
        triangles = hullfield.mesh_triangles(mesh)
        ref = borderledges._climbed(triangles, areas, [UP, DOWN])

        device_get_calls = 0

        def _spy_device_get(x: object) -> object:
            nonlocal device_get_calls
            device_get_calls += 1
            return orig_device_get(x)

        with monkeypatch.context() as patch:
            patch.setattr(hullroutes, "_grids_for_requests", _as_flat_grids)
            patch.setattr(jax, "default_backend", lambda: "gpu")
            patch.setattr(jax, "device_get", _spy_device_get)
            got = borderledges._climbed(triangles, areas, [UP, DOWN])

        np.testing.assert_array_equal(got, ref)
        # At most 1 sync per shift (`len(_SHIFTS) == 4`), never 3 per shift.
        assert 1 <= device_get_calls <= len(borderledges._SHIFTS)
