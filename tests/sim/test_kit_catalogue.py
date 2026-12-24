"""The gun catalogue of `mapgen.sim.kit_catalogue`: the split of a gun into upgrade slots is exact.

This file checks a few thousand sets drawn from all of them; `test_kit_catalogue_all.py` checks every one.
"""

import pickle
import random
from pathlib import Path

import pytest

from mapgen.sim import kit_catalogue, kit_items
from mapgen.sim.map import SIM_CACHE_ENV

SAMPLE = 3000


def test_a_sample_of_the_sets_splits() -> None:
    proof = kit_catalogue.Proof(kit_items.live())
    every = list(proof.every())
    wrong = [
        (proof.guns.names[g], s, found)
        for g, s in random.Random(0).sample(every, SAMPLE)
        if (found := proof.differences(g, s))
    ]
    assert not wrong, wrong[:5]


def test_the_catalogue_has_a_row_for_each_set() -> None:
    shop = kit_items.live()
    catalogue, guns = kit_catalogue.live(), kit_catalogue.Guns(shop)
    for g, name in enumerate(guns.names):
        for s in guns.sets(g, kit_catalogue.ROW_SLOTS):
            for extra in guns.extras(g):
                _, _, drawn = catalogue.rows[catalogue.at[name, guns.row_part(g, s), extra]]
                assert drawn.weapon == name
    assert catalogue.theater == kit_catalogue.theater_hash(shop.pool)


def test_a_slot_left_out_of_the_row_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """Planted fault: without the barrel in the row, a set with a barrel no longer splits."""
    monkeypatch.setattr(
        kit_catalogue, "ROW_SLOTS", ("aesthetic", "stock", "underbarrel", "magazine", "ammo", "siderail")
    )
    proof = kit_catalogue.Proof(kit_items.live())
    barrels = [(g, s) for g, s in proof.every() if any(proof.guns.slot[u] == "barrel" for u in s)]
    assert any("played" in proof.differences(g, s) for g, s in random.Random(0).sample(barrels, 300))


def test_a_kept_catalogue_is_read_again_and_another_theater_s_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(SIM_CACHE_ENV, str(tmp_path))
    shop = kit_items.live()
    made = kit_catalogue.Catalogue(kit_catalogue.theater_hash(shop.pool), (), {})
    monkeypatch.setattr(kit_catalogue, "build", lambda _: made)
    # `stored_at` reads the source of `build`.
    path = tmp_path / "kit-catalogue-test.pickle"
    monkeypatch.setattr(kit_catalogue, "stored_at", lambda _: path)
    assert kit_catalogue.load_or_build(shop) == made
    monkeypatch.setattr(kit_catalogue, "build", None)
    assert kit_catalogue.load_or_build(shop) == made
    path.write_bytes(pickle.dumps(kit_catalogue.Catalogue("another", (), {})))
    with pytest.raises(ValueError, match="another theater"):
        kit_catalogue.load_or_build(shop)
