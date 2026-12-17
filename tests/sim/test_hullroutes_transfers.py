"""The hull build moves data to and from the device in batches, not once per tile."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import pytest

from mapgen.sim import hullroutes
from mapgen.sim.hullroutes import hull_links_path, with_hull_links
from tests.sim.test_hull_clip import _yard

FIXTURES = Path(__file__).parents[1] / "fixtures" / "hull_links"


def _count_transfers(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    counts = [0]
    put, get = jax.device_put, jax.device_get

    def counting_put(*args: Any, **kwargs: Any) -> Any:
        counts[0] += 1
        return put(*args, **kwargs)

    def counting_get(*args: Any, **kwargs: Any) -> Any:
        counts[0] += 1
        return get(*args, **kwargs)

    monkeypatch.setattr(jax, "device_put", counting_put)
    monkeypatch.setattr(jax, "device_get", counting_get)
    return counts


def _transfers(monkeypatch: pytest.MonkeyPatch, tile: float) -> int:
    source = _yard("yard_coop")
    assert source.mesh is not None
    monkeypatch.setattr(hullroutes, "TILE", tile)
    monkeypatch.setattr(hullroutes, "_stack_bytes", lambda: 1 << 40)
    monkeypatch.setattr(hullroutes, "_fill_hits", lambda: 1 << 40)
    counts = _count_transfers(monkeypatch)
    with_hull_links(source.sim, source.mesh)
    return counts[0]


def test_transfers_do_not_grow_with_the_number_of_tiles(monkeypatch: pytest.MonkeyPatch) -> None:
    # 64-unit tiles split the yard into many tiles; 4096-unit tiles hold it whole.
    many = _transfers(monkeypatch, 64.0)
    one = _transfers(monkeypatch, 4096.0)
    # About 25 tiles against one: a transfer per tile would cost far more than this.
    assert many <= one + 12


def test_hull_links_of_the_yard_are_the_stored_ones_byte_for_byte(tmp_path: Path) -> None:
    source = _yard("yard_coop")
    assert source.mesh is not None
    with_hull_links(source.sim, source.mesh, tmp_path)
    built = hull_links_path(tmp_path, "yard_coop").read_bytes()
    assert built == (FIXTURES / "yard_coop.simhull.json").read_bytes()
