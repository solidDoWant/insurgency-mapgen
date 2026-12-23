"""Every legal upgrade set of every gun splits as `mapgen.sim.kit_catalogue` says, by bytes. Slow: daily runs only."""

from mapgen.sim import kit_catalogue, kit_items


def test_every_set_splits() -> None:
    proof = kit_catalogue.Proof(kit_items.live())
    wrong, count = [], 0
    for g, s in proof.every():
        count += 1
        if found := proof.differences(g, s):
            wrong.append((proof.guns.names[g], tuple(proof.guns.shop.upgrades[u] for u in s), found))
    assert not wrong, (len(wrong), count, wrong[:5])
