"""The carried weight of a stock class kit, from the weights of its buy order."""

from __future__ import annotations

import pytest

from mapgen.sim import kit_values


def _report() -> dict[str, object]:
    def row(value: object) -> dict[str, object]:
        return {"file": "t.theater", "key": "k", "value": value}

    def buy(kind: str, name: str) -> dict[str, object]:
        return row(f"{kind}:{name}")

    return {
        "schema_version": 6,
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
                {"name": "weapon_rifle", "values": {"weapon_weight": row(130)}},
                {"name": "weapon_m9", "values": {"weapon_weight": row(64)}},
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


def test_the_stock_m4a1_kit_weighs_its_buy_order() -> None:
    # Demolitions: light armour 64, chest carrier 128, knife 1, M9 64, m4a1 130.
    assert kit_values.weapon_kit_weight(kit_values.load(), "weapon_m4a1") == 387
