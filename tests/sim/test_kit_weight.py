"""The carried weight of a stock class kit, from the weights of its buy order."""

from __future__ import annotations

import pytest

from mapgen.sim import kit_table, kit_values, live_classes, theater_reads
from mapgen.sim.kit_draw import DrawnGun, DrawnKit


def _report() -> dict[str, object]:
    def row(value: object) -> dict[str, object]:
        return {"file": "t.theater", "key": "k", "value": value}

    def buy(kind: str, name: str) -> dict[str, object]:
        return row(f"{kind}:{name}")

    return {
        "schema_version": 7,
        "theater": {"sha256": "0" * 64},
        "records": {
            "player_templates": [
                {
                    "name": "template_a",
                    "values": {"team": row("security")},
                    "lists": {
                        "buy_order": [
                            buy("gear", "vest"),
                            buy("weapon", "weapon_rifle"),
                            buy("weapon_upgrade", "optic"),
                            buy("weapon", "weapon_m9"),
                            buy("gear", "light_gear"),
                        ]
                    },
                },
                {
                    "name": "template_b",
                    "values": {"team": row("insurgents")},
                    "lists": {"buy_order": [buy("weapon", "weapon_rifle")]},
                },
            ],
            "weapons": [
                {"name": "weapon_rifle", "values": {"weapon_slot": row("primary"), "weapon_weight": row(130)}},
                {"name": "weapon_m9", "values": {"weapon_slot": row("secondary"), "weapon_weight": row(64)}},
            ],
            "player_gear": [
                {"name": "vest", "values": {"gear_weight": row(128)}},
                {"name": "light_gear", "values": {}},
            ],
            "ammo": [],
        },
    }


def test_a_kit_weighs_the_sum_of_its_weapons_and_gear() -> None:
    doc = kit_values.document(_report())
    assert kit_values.kit_weight(doc, "template_a") == 130 + 64 + 128
    assert kit_values.kit_weight(doc, "template_b") == 130


def test_a_weapon_takes_the_kit_weight_of_the_first_class_that_carries_it() -> None:
    doc = kit_values.document(_report())
    assert kit_values.weapon_kit_weight(doc, "weapon_rifle") == 130 + 64 + 128
    with pytest.raises(kit_values.KitValuesError):
        kit_values.weapon_kit_weight(doc, "weapon_m9")


def test_the_committed_kits_carry_the_weights_of_the_checkpoint_theater() -> None:
    values, reads = kit_values.load(), theater_reads.load()
    weights = values["item_weights"]
    assert isinstance(weights, dict)
    assert {n: w["value"] for n, w in weights.items() if n in reads["gear_weights"]} == {
        n: reads["gear_weights"][n]["value"] for n in weights if n in reads["gear_weights"]
    }
    assert weights["weapon_m4a1"]["value"] == reads["weapons"]["weapon_m4a1"]["weapon_weight"]["value"]
    # The checkpoint theater gives the m4a1 kit's weapons and gear no weight.
    assert kit_values.weapon_kit_weight(values, "weapon_m4a1") == 0


def test_each_weighted_upgrade_adds_its_weight_to_the_kit() -> None:
    values = kit_values.load()
    upgrades = theater_reads.load()["upgrade_weights"]
    assert len(upgrades) == 3
    entries = [{"kind": "weapon_upgrade", "name": name} for name in sorted(upgrades)]
    values["classes"] = {"template_a": {"primary": "weapon_m4a1", "buy_order": entries}}
    assert kit_values.kit_weight(values, "template_a") == sum(u["value"] for u in upgrades.values()) == 6


def test_a_weapon_no_stock_class_carries_weighs_itself() -> None:
    doc = kit_values.document(_report())
    assert kit_values.carried_weight(doc, "weapon_rifle") == 130 + 64 + 128
    # The server's theater decides, not the stock report: it gives the m9 a 0 of its own, and the m1911 64. The game
    # counts the weight of a weapon twice.
    reads = theater_reads.load()["weapons"]
    assert reads["weapon_m9"]["weapon_weight"]["value"] == 0
    assert kit_values.carried_weight(doc, "weapon_m9") == 0
    assert reads["weapon_m1911seriespistol"]["weapon_weight"]["value"] == 64
    assert kit_values.carried_weight(doc, "weapon_m1911seriespistol") == 2 * 64


def test_a_weapon_without_a_weight_is_an_error_and_not_weightless() -> None:
    with pytest.raises(kit_values.KitValuesError, match="weapon_unknown"):
        kit_values.carried_weight(kit_values.document(_report()), "weapon_unknown")
    with pytest.raises(kit_values.KitValuesError, match="weapon_unknown"):
        kit_table.kit_weight(DrawnKit("template_a", "security", guns=(DrawnGun("weapon_unknown"),)))


def test_the_empty_hand_weighs_nothing() -> None:
    assert kit_values.carried_weight(kit_values.load(), kit_values.NO_WEAPON) == 0


def test_every_weapon_that_a_kit_can_hold_has_a_weight_in_the_theater() -> None:
    sold = live_classes.load()["items"]["weapon"]
    assert len(sold) > 100
    # The theater writes `weapon_M107`, the classes `weapon_m107`: the engine compares names without case.
    assert "weapon_m107" in sold
    assert "weapon_m107" not in theater_reads.load()["weapons"]
    assert {n for n in sold if kit_values.weapon_weight(n) > 0} == {
        "weapon_m1014",
        "weapon_m1911seriespistol",
        "weapon_rifle_grenade",
    }


def test_the_primary_and_secondary_of_a_kit_follow_the_slots_of_the_theater() -> None:
    report = _report()
    assert kit_values.document(report)["classes"]["template_a"]["primary"] == "weapon_rifle"  # ty: ignore[not-subscriptable]
    weapons = {w["name"]: w["values"] for w in report["records"]["weapons"]}  # ty: ignore[not-subscriptable]
    weapons["weapon_rifle"]["weapon_slot"]["value"] = "secondary"
    weapons["weapon_m9"]["weapon_slot"]["value"] = "primary"
    templates = report["records"]["player_templates"]  # ty: ignore[not-subscriptable]
    del templates[1]
    kit = kit_values.document(report)["classes"]["template_a"]  # ty: ignore[not-subscriptable]
    assert (kit["primary"], kit["secondary"], kit["explosives"]) == ("weapon_m9", "weapon_rifle", [])


def test_a_report_without_weapon_slots_is_refused() -> None:
    report = _report()
    with pytest.raises(kit_values.KitValuesError, match="schema 7"):
        kit_values.document({**report, "schema_version": 6})
    del report["records"]["weapons"][1]["values"]["weapon_slot"]  # ty: ignore[not-subscriptable]
    with pytest.raises(kit_values.KitValuesError, match="weapon_m9 no weapon_slot"):
        kit_values.document(report)
