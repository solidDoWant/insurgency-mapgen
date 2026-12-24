"""A row of the gun catalogue has the upgrades of `kit_catalogue.ROW_SLOTS`, so no other one may change the gun that
is played. `test_kit_catalogue_all.py` checks every set, in the daily run; this checks every upgrade of every weapon."""

from mapgen.sim import kit_catalogue, kit_items, kit_table
from mapgen.sim.kit_draw import DrawnGun


def test_only_an_upgrade_of_a_row_slot_changes_the_played_gun() -> None:
    shop = kit_items.live()
    guns, pool = kit_catalogue.Guns(shop), shop.pool
    wrong: list[tuple[str, tuple[str, ...], str]] = []
    checked = 0
    for g, name in enumerate(guns.names):
        usable = sorted({u for c in guns.candidates[g] for u in c})
        outside = [u for u in usable if guns.slot[u] not in kit_catalogue.ROW_SLOTS]
        # Bare, and with each magazine: a magazine and another upgrade can name one reload sequence together.
        for base in [(), *((u,) for u in usable if guns.slot[u] == "magazine")]:
            without = repr(kit_table._played(pool, DrawnGun(name, tuple(shop.upgrades[u] for u in base)), 0))
            for u in outside:
                if any(guns.clash[u, v] for v in base):
                    continue
                fitted = tuple(shop.upgrades[v] for v in sorted((*base, u)))
                checked += 1
                if repr(kit_table._played(pool, DrawnGun(name, fitted), 0)) != without:
                    wrong.append((name, fitted, guns.slot[u]))
        # Every upgrade of a row slot: the row of its set plays what the set plays.
        for u in (u for u in usable if guns.slot[u] in kit_catalogue.ROW_SLOTS):
            for base in [(), *((m,) for m in usable if guns.slot[m] == "magazine" and not guns.clash[u, m])]:
                chosen = tuple(sorted({*base, u}))
                full = tuple(shop.upgrades[v] for v in chosen)
                checked += 1
                if repr(kit_table._played(pool, DrawnGun(name, full), 0)) != repr(
                    kit_table._played(pool, DrawnGun(name, guns.row_part(g, chosen)), 0)
                ):
                    wrong.append((name, full, "row"))
    assert checked
    assert not wrong, f"{len(wrong)} of {checked}, the first: {wrong[:5]}"
