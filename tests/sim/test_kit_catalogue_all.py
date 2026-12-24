"""Every legal upgrade set of every gun splits as `mapgen.sim.kit_catalogue` says, by bytes. Slow: daily runs only."""

import pytest

from mapgen.sim import kit_catalogue, kit_items

# The guns are dealt out to the cases, so that each case ends well within the time limit of a test. The sets of a gun
# share their worked-out parts, so a gun stays in one case.
PARTS = 8


@pytest.mark.parametrize("part", range(PARTS))
def test_every_set_splits(part: int) -> None:
    proof = kit_catalogue.Proof(kit_items.live())
    wrong, count = [], 0
    for g in range(part, len(proof.guns.names), PARTS):
        for s in proof.guns.sets(g):
            count += 1
            if found := proof.differences(g, s):
                wrong.append((proof.guns.names[g], tuple(proof.guns.shop.upgrades[u] for u in s), found))
    assert count
    assert not wrong, (len(wrong), count, wrong[:5])
