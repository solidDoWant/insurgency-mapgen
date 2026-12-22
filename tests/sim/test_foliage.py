"""Plants and view brushes: the game's own bots lose a target behind a plant from 250 units on, behind a view brush
at every range, and our bots see into a plant by its depth."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import BrushPlanes
from mapgen.geometry.phy import ConvexPiece
from mapgen.sim import foliage
from mapgen.sim import sight as sightrule
from mapgen.sim.hullfield import PAD, HullField
from mapgen.sim.jaxbatch import JaxBatch
from mapgen.sim.settings import Concealment
from tests.sim.test_hull_clip import _box_mesh
from tests.sim.test_one_sight import AREAS, FLOOR, SPACING, TARGET_X, _batch, _field, _seen, _strip

BUSH = (TARGET_X - 110.0, -40.0, 0.0, TARGET_X - 60.0, 40.0, 120.0)
BOX = (-100.0 - PAD, -100.0 - PAD, AREAS * SPACING + PAD, 100.0 + PAD)
NEAR, FAR = TARGET_X - 200.0, TARGET_X - 300.0
_GOLDEN = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))
READS = {r["name"]: r["expected"] for r in _GOLDEN["static_reads"]}


def _plant() -> np.ndarray:
    """The balls of a plant that fills the box `BUSH`."""
    solid = _box_mesh([BUSH])
    return foliage.fitted_balls(foliage.shape_of([ConvexPiece(solid.vertices, solid.faces)]))


def test_a_wide_flat_plant_is_a_row_of_balls_and_a_round_one_is_one_ball() -> None:
    def balls(box: tuple[float, ...]) -> np.ndarray:
        solid = _box_mesh([box])
        return foliage.fitted_balls(foliage.shape_of([ConvexPiece(solid.vertices, solid.faces)]))

    assert len(balls((0.0, 0.0, 0.0, 100.0, 100.0, 80.0))) == 1
    flat = balls((0.0, 0.0, 0.0, 100.0, 480.0, 120.0))
    assert len(flat) == 4
    assert flat[:, 1].min() - flat[:, 3].max() < 60.0  # a line near its end meets a ball


def test_a_plant_of_thin_leaves_is_a_ball_as_large_as_its_side_view() -> None:
    """Two thin crossed leaves of 100 by 140 units, one end of the first cut off: they hold next to no volume."""
    leaves = [_box_mesh([(-0.5, -30.0, 0.0, 0.5, 70.0, 140.0)]), _box_mesh([(-50.0, -0.5, 0.0, 50.0, 0.5, 140.0)])]
    ball = foliage.fitted_balls(foliage.shape_of([ConvexPiece(m.vertices, m.faces) for m in leaves]))
    assert ball.shape == (1, 5)
    assert np.pi * ball[0, 3] ** 2 == pytest.approx(100.0 * 140.0, rel=0.03)
    np.testing.assert_allclose(ball[0, :3], [0.0, 20.0, 70.0], atol=2.0)


def _view_brush() -> BrushPlanes:
    normals = np.concatenate([np.eye(3), -np.eye(3)])
    dists = np.array([*BUSH[3:], *(-c for c in BUSH[:3])])
    return BrushPlanes(normals, dists, np.zeros(6, np.bool_))


def _planted_field(found: foliage.Foliage) -> HullField:
    mesh = _box_mesh([FLOOR])
    foliage.attach(mesh, found)
    return foliage.in_field(_field([]), mesh, BOX)


def _veils(field: HullField) -> foliage.Veils | None:
    assert field.sight is not None
    veils: foliage.Veils | None = field.sight.veils
    return veils


def _world(found: foliage.Foliage, *, stock: bool) -> JaxBatch:
    batch = _batch(_strip(), _planted_field(found))
    batch._stock_viewers = jnp.full(len(batch.agents), stock)
    return batch


def test_a_plant_hides_a_player_from_a_stock_bot_at_300_units_and_not_at_200() -> None:
    batch = _world(foliage.foliage_of(_plant()), stock=True)
    assert _seen(batch, viewer_x=NEAR)
    assert not _seen(batch, viewer_x=FAR)
    assert _seen(_world(foliage.foliage_of(), stock=True), viewer_x=FAR)


def test_a_view_brush_hides_a_player_from_a_stock_bot_at_every_range_and_from_nobody_else() -> None:
    found = foliage.foliage_of(brushes=[_view_brush()])
    batch = _world(found, stock=True)
    assert not _seen(batch, viewer_x=NEAR)
    assert not _seen(batch, viewer_x=FAR)
    ours = _world(found, stock=False)
    assert _seen(ours, viewer_x=NEAR)
    assert _seen(ours, viewer_x=FAR)


def _stock_bot_sees(found: foliage.Foliage, away: float) -> bool:
    """Whether a stock bot sees a player whose eye, 70 units up, is `away` units from the bot's feet."""
    feet = jnp.array([[TARGET_X - math.sqrt(away**2 - 70.0**2), 0.0, 0.0], [TARGET_X, 0.0, 0.0]])
    viewers = sightrule.Viewers(stock=True, veils=foliage.veils_of(_planted_field(found)))
    obscurants = sightrule.Obscurants(viewers=viewers)
    return bool(sightrule.clear_of(feet, feet, 1, obscurants, feet + jnp.array([0.0, 0.0, 70.0]))[0, 1])


def test_a_plant_hides_from_a_stock_bot_from_exactly_the_read_range_on() -> None:
    hides_from = READS["stock_bot.sight.plant_hides_from"]
    plant = foliage.foliage_of(_plant())
    assert _stock_bot_sees(plant, hides_from - 0.1)
    assert not _stock_bot_sees(plant, hides_from)
    assert _stock_bot_sees(foliage.foliage_of(), hides_from)


def test_a_view_brush_stops_both_looks_of_a_stock_bot_that_were_read() -> None:
    read = READS["stock_bot.sight.view_brush"]
    contents = foliage.VIEW_CONTENTS.value
    assert read["contents"] == contents
    brush = foliage.foliage_of(brushes=[_view_brush()])
    threshold = READS["stock_bot.sight.plant_hides_from"]
    for mask, away in ((read["mask_near"], threshold - 50.0), (read["mask_far"], threshold + 50.0)):
        assert _stock_bot_sees(brush, away) == (not mask & contents)


@pytest.mark.parametrize("viewer_x", [NEAR, FAR])
def test_our_bots_see_into_a_plant_by_its_depth_at_every_range(viewer_x: float) -> None:
    veils = foliage.veils_of(_planted_field(foliage.foliage_of(_plant())))
    assert veils is not None
    feet = jnp.array([[viewer_x, 0.0, 0.0], [TARGET_X, 0.0, 0.0]])
    eyes = feet + jnp.array([0.0, 0.0, 64.0])
    depth = float(foliage.depth_in(veils, eyes, eyes)[0, 1])
    assert 25.0 < depth < 100.0  # the box is 50 units deep, its ball is deeper in the middle
    cover = Concealment(miss_per_depth=0.02)

    def look(key: jax.Array) -> jax.Array:
        obscurants = sightrule.Obscurants(viewers=sightrule.Viewers(key=key, cover=cover, veils=veils))
        return sightrule.clear_of(feet, feet, 1, obscurants, eyes)[0, 1]

    seen = float(jax.vmap(look)(jax.random.split(jax.random.PRNGKey(0), 4000)).mean())
    assert seen == pytest.approx(math.exp(-0.02 * depth), abs=0.03)


def test_the_file_beside_an_export_brings_back_the_plants_and_refuses_another_map(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    found = foliage.foliage_of(_plant(), [_view_brush()])
    foliage.write_foliage(found, "a" * 64, tmp_path / f"m{foliage.SUFFIX}")
    (tmp_path / "m.simmap.simsrc.json").write_text(json.dumps({"bsp_sha256": "a" * 64}))
    mesh, bare = _box_mesh([FLOOR]), _box_mesh([FLOOR])
    with caplog.at_level(logging.WARNING):
        foliage.attach_exported({"m": mesh, "without": bare}, tmp_path)
    assert [r.getMessage().count("without") for r in caplog.records] == [1]
    read = _veils(foliage.in_field(_field([]), mesh, BOX))
    assert read is not None
    np.testing.assert_allclose(read.balls[: len(found.balls)], found.balls, atol=1e-2)
    np.testing.assert_allclose(read.dists[0, :6], found.dists[0])
    assert _veils(foliage.in_field(_field([]), bare, BOX)) is None
    with pytest.raises(foliage.FoliageError):
        foliage.load_foliage(tmp_path / f"m{foliage.SUFFIX}", "b" * 64)


@pytest.mark.corpus
def test_heights_holds_the_plants_and_view_brushes_that_were_counted(corpus_dir: Path) -> None:
    found, missing = foliage.read_foliage(corpus_dir / "heights_coop" / "heights_coop.bsp", corpus_dir)
    # No plant of heights is wide enough for a second ball, so the balls count the plants.
    assert len(found.balls) + sum(missing.values()) == 152
    assert len(found.dists) == 19
