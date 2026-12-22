"""The weapon slots, capacities and extra ammunition follow the theater that is loaded, whatever it says."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from mapgen.analyze.output import dumps
from mapgen.build import theater as th
from mapgen.sim import weapon_slots as slots
from mapgen.sim import weapon_stats

# The operator's report of the stock theater. It is game data, so it is not in git, and the stock cases skip without it.
STOCK_REPORT = Path(os.environ.get("MAPGEN_STOCK_THEATER", "/workspace/ops-logs/theater-stock-v7/theater_records.json"))

# Pistols in the primary slot, rifles in the secondary slot, and gear that takes the primary slot away.
MADE_UP = """
"theater"
{
    "weapons"
    {
        "gun_base" { "IsBase" "1" "weapon_type" "ballistic" }
        "weapon_pistol" { "import" "gun_base" "weapon_class" "pistol" "weapon_slot" "primary" }
        "weapon_pistol_b" { "import" "gun_base" "weapon_class" "pistol" "weapon_slot" "primary" }
        "weapon_rifle" { "import" "gun_base" "weapon_class" "rifle_automatic_fire" "weapon_slot" "secondary" }
        "weapon_rifle_b" { "import" "gun_base" "weapon_class" "rifle_automatic_fire" "weapon_slot" "Secondary" }
        "weapon_first" { "import" "gun_base" "weapon_slot" "secondary" "weapon_max_subslot" "0" }
        "weapon_first_b" { "import" "gun_base" "weapon_slot" "secondary" "weapon_max_subslot" "0" }
        "weapon_late" { "import" "gun_base" "weapon_slot" "secondary" "weapon_min_subslot" "1" }
        "weapon_frag" { "weapon_type" "grenade" "weapon_slot" "explosive" }
        "weapon_knife" { "weapon_type" "melee" "weapon_slot" "melee" }
    }
    "player_gear"
    {
        "vest"
        {
            "gear_slot" "vest"
            "weapon_slots" { "explosive" "2" }
            "extra_ammo" { "primary" "2" "secondary" "3" "explosive" { "1" "5" } }
        }
        "belt" { "gear_slot" "belt" "weapon_slots" { "explosive" "1" } "extra_ammo" { "primary" "9" } }
        "heavy_sling" { "gear_slot" "back" "weapon_slots" { "primary" "-1" "secondary" "2" } }
        "light_sling" { "gear_slot" "back" "weapon_slots" { "secondary" "1" } }
        "weight" { "gear_slot" "leg" "weapon_slots" { "primary" "-1" } }
        "helmet" { "gear_slot" "head" }
    }
}
"""


def _loaded(text: str) -> th.Theater:
    """The theater of `text`, with each key on a line of its own, as the parser needs."""
    lines = re.sub(r'([{}]|"[^"]*" "[^"]*"|"[^"]*"(?= *[{\n]))', r"\n\1\n", text)
    return th.load({"t.theater": lines.encode()}.get, "t.theater")


def _made_up(text: str = MADE_UP) -> dict[str, Any]:
    return slots.of_theater(_loaded(text))


def _live() -> dict[str, Any]:
    return dict(weapon_stats.load()[weapon_stats.SLOTS_KEY])


def _stock() -> dict[str, Any]:
    if not STOCK_REPORT.is_file():
        pytest.skip(f"no stock theater report at {STOCK_REPORT}; the operator makes it with `mapgen theater-records`")
    return slots.document(json.loads(STOCK_REPORT.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class Case:
    """Two weapons of the primary slot and two of the secondary slot of a theater, read from its files by hand."""

    primary: tuple[str, str]
    secondary: tuple[str, str]
    vest: str


CASES = {
    "stock": (_stock, Case(("weapon_m4a1", "weapon_akm"), ("weapon_m9", "weapon_makarov"), "sec_chest_rig")),
    "live": (_live, Case(("weapon_m4a1", "weapon_akm"), ("weapon_mp5", "weapon_m590"), "sec_chest_rig")),
    "made_up": (_made_up, Case(("weapon_pistol", "weapon_pistol_b"), ("weapon_rifle", "weapon_rifle_b"), "vest")),
}


@pytest.fixture(params=sorted(CASES))
def theater_case(request: pytest.FixtureRequest) -> tuple[dict[str, Any], Case]:
    read, case = CASES[request.param]
    return read(), case


def test_a_kit_is_legal_by_the_slots_of_the_theater(theater_case: tuple[dict[str, Any], Case]) -> None:
    doc, case = theater_case
    (first, first_b), (second, second_b) = case.primary, case.secondary
    assert slots.kit_problems(doc, [first, second]) == []
    # The primary slot may stay empty.
    assert slots.kit_problems(doc, [second]) == []
    assert slots.kit_problems(doc, []) == []
    # A slot without gear holds one weapon, of whatever class.
    for pair, slot in (((first, first_b), "primary"), ((second, second_b), "secondary")):
        assert slots.kit_problems(doc, pair) == [
            f"2 weapons take the {slot} slot, which has a place for 1 (capacity 1)"
        ]


def test_a_vest_raises_only_the_explosive_slot(theater_case: tuple[dict[str, Any], Case]) -> None:
    doc, case = theater_case
    bare, worn = slots.capacities(doc), slots.capacities(doc, [case.vest])
    assert bare == {"primary": 1, "secondary": 1, "melee": 1, "explosive": 1}
    assert worn["explosive"] > 1
    assert {**worn, "explosive": 1} == bare


def test_no_loaded_theater_lets_a_player_carry_more_than_the_gun_list(
    theater_case: tuple[dict[str, Any], Case],
) -> None:
    count, _ = slots.most_guns(theater_case[0])
    assert 2 <= count <= slots.MAX_GUNS == 3


def test_the_gun_list_is_as_long_as_the_live_theater_needs() -> None:
    assert slots.most_guns(_live())[0] == slots.MAX_GUNS


def test_gear_takes_a_slot_away_and_adds_places_to_another() -> None:
    doc = _made_up()
    room = slots.capacities(doc, ["heavy_sling"])
    assert (room["primary"], room["secondary"]) == (0, 3)
    rifles = ["weapon_rifle", "weapon_rifle_b", "weapon_late"]
    assert slots.kit_problems(doc, rifles, ["heavy_sling"]) == []
    assert slots.kit_problems(doc, [*rifles, "weapon_rifle"], ["heavy_sling"]) == [
        "4 weapons take the secondary slot, which has a place for 3 (capacity 3)"
    ]
    assert slots.kit_problems(doc, ["weapon_pistol"], ["heavy_sling"]) == [
        "1 weapons take the primary slot, which has a place for 0 (capacity 0)"
    ]


def test_two_items_that_change_one_slot_both_count_also_below_zero() -> None:
    doc = _made_up()
    assert slots.capacities(doc, ["vest", "belt"])["explosive"] == 1 + 2 + 1
    assert slots.capacities(doc, ["heavy_sling", "weight"])["primary"] == -1
    assert slots.kit_problems(doc, ["weapon_frag"] * 4, ["vest", "belt"]) == []
    assert len(slots.kit_problems(doc, ["weapon_frag"] * 5, ["vest", "belt"])) == 1
    assert len(slots.kit_problems(doc, ["weapon_pistol"], ["heavy_sling", "weight"])) == 1


def test_the_live_slings_change_the_capacities_up_and_down() -> None:
    doc = _live()
    assert slots.capacities(doc, ["secondary2_sling"]) == {"primary": 0, "secondary": 3, "melee": 1, "explosive": 1}
    three = ["weapon_mk18_m0", "weapon_p90", "weapon_m9"]
    assert slots.kit_problems(doc, three, ["secondary2_sling"]) == []
    assert slots.kit_problems(doc, ["weapon_m4a1", *three[1:]], ["secondary_sling"]) == []
    assert len(slots.kit_problems(doc, ["weapon_m4a1", *three[1:]], ["secondary2_sling"])) == 1


def test_two_gear_items_do_not_share_a_gear_slot() -> None:
    assert slots.kit_problems(_made_up(), [], ["heavy_sling", "light_sling"]) == [
        "2 gear items take the gear slot back"
    ]


def test_the_position_limits_of_a_weapon_bound_the_kit() -> None:
    doc = _made_up()
    # Two places, but both weapons fit only the first one.
    assert slots.capacities(doc, ["light_sling"])["secondary"] == 2
    assert slots.kit_problems(doc, ["weapon_first", "weapon_first_b"], ["light_sling"]) == [
        "2 weapons take the secondary slot, which has a place for 1 (capacity 2)"
    ]
    assert slots.kit_problems(doc, ["weapon_rifle", "weapon_first"], ["light_sling"]) == []
    # A weapon that starts at the second position does not fit a slot with one place.
    assert len(slots.kit_problems(doc, ["weapon_late"])) == 1
    assert slots.kit_problems(doc, ["weapon_late"], ["light_sling"]) == []


def test_a_live_player_with_the_primary_sling_carries_one_machine_gun_not_two() -> None:
    doc = _live()
    assert slots.kit_problems(doc, ["weapon_m249", "weapon_m4a1"], ["primary_sling"]) == []
    assert len(slots.kit_problems(doc, ["weapon_m249", "weapon_m240"], ["primary_sling"])) == 1


def test_the_extra_ammunition_follows_the_slot_and_the_position() -> None:
    doc = _made_up()
    assert slots.extra_ammo(doc, ["vest"], "weapon_pistol") == 2
    assert slots.extra_ammo(doc, ["vest"], "weapon_rifle", 1) == 3
    # The explosive count is for the second position only.
    assert [slots.extra_ammo(doc, ["vest"], "weapon_frag", p) for p in range(3)] == [0, 5, 0]
    # Only the item in the vest slot counts, in any order.
    assert slots.extra_ammo(doc, ["belt"], "weapon_pistol") == 0
    assert slots.extra_ammo(doc, ["belt", "vest"], "weapon_pistol") == 2


def test_a_live_vest_gives_an_smg_the_ammunition_of_the_secondary_slot() -> None:
    doc = _live()
    assert slots.extra_ammo(doc, ["ins_chest_carrier"], "weapon_mp5") == 4
    assert slots.extra_ammo(doc, ["ins_chest_carrier"], "weapon_akm") == 3


def test_a_theater_that_needs_a_longer_gun_list_is_refused() -> None:
    more = MADE_UP.replace(
        '"gear_slot" "belt" "weapon_slots" { "explosive" "1" }', '"gear_slot" "belt" "weapon_slots" { "secondary" "1" }'
    )
    assert more != MADE_UP
    with pytest.raises(slots.WeaponSlotsError, match=r"carry 4 guns \(gear: .*belt.*\); a gun list holds 3"):
        _made_up(more)
    # Places that no gun may take do not count: the only gun of the slot fits the first position.
    text = MADE_UP.replace('"heavy_sling" { "gear_slot" "back" "weapon_slots" { "primary" "-1" "secondary" "2" } }', "")
    assert slots.most_guns(_made_up(text))[0] == 3
    guns = ("weapon_rifle", "weapon_rifle_b", "weapon_late")
    only_first = "\n".join(line for line in text.split("\n") if not any(f'"{g}"' in line for g in guns))
    assert slots.most_guns(_made_up(only_first))[0] == 2


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('"weapon_slot" "melee"', '"weapon_slot" "pocket"', "names the weapon slot 'pocket'"),
        ('{ "explosive" "1" }', '{ "pocket" "1" }', "names the weapon slot 'pocket'"),
        ('{ "explosive" "1" }', '{ "explosive" "65" }', "changes the explosive slot by 65"),
        ('{ "1" "5" }', '{ "one" "5" }', "position 'one' is not a number"),
        ('"gear_slot" "belt"', "", "has no gear_slot"),
    ],
)
def test_a_theater_that_breaks_the_slot_rules_is_refused(old: str, new: str, message: str) -> None:
    assert old in MADE_UP
    with pytest.raises(slots.WeaponSlotsError, match=message):
        _made_up(MADE_UP.replace(old, new))


def test_the_largest_allowed_change_of_a_slot_is_read() -> None:
    doc = _made_up(MADE_UP.replace('{ "explosive" "1" }', '{ "explosive" "64" }'))
    assert slots.capacities(doc, ["belt"])["explosive"] == 65


def test_an_unknown_weapon_or_gear_item_is_refused() -> None:
    with pytest.raises(slots.WeaponSlotsError, match="weapon_none"):
        slots.kit_problems(_made_up(), ["weapon_none"])
    with pytest.raises(slots.WeaponSlotsError, match="no_vest"):
        slots.capacities(_made_up(), ["no_vest"])


def test_an_older_report_without_slots_is_refused() -> None:
    report = th.report(_loaded(MADE_UP))
    with pytest.raises(slots.WeaponSlotsError, match="schema 7"):
        slots.document({**report, "schema_version": 6})


def test_the_same_theater_gives_the_same_bytes() -> None:
    assert dumps(_made_up()) == dumps(_made_up())
    assert slots.SLOTS_FILE.read_bytes() == dumps(slots.load())
