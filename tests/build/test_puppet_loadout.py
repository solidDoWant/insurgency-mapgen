"""The ``puppet_loadout`` of a request: its limits, the file the plugin reads and what it logs back."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.build import playtest as pt
from mapgen.build import puppet_loadout as pl
from mapgen.build import theater as th
from mapgen.build.gateway import UploadError, read_baseline_request
from mapgen.build.models import LoadoutRefusal, SlotLoadout

SOURCEMOD = Path(__file__).resolve().parents[2] / "images" / "builder" / "sourcemod"

SLOT = {"gear": ["vest_a"], "weapons": ["rifle_a"], "explosives": {"bang_a": 2}}


def body(**options: object) -> bytes:
    return json.dumps({"map": "ministry", "puppets": 8, **options}).encode()


def test_a_request_carries_the_loadout_of_a_slot() -> None:
    request = read_baseline_request(body(puppet_loadout={"2": SLOT}))
    assert pl.loadout_input(request.puppet_loadout) == {"2": SlotLoadout(["vest_a"], ["rifle_a"], {"bang_a": 2})}
    assert read_baseline_request(body()).puppet_loadout is None


@pytest.mark.parametrize(
    ("loadout", "message"),
    [
        ({"8": SLOT}, "squad slots"),
        ({}, "squad slots"),
        ({"0": {}}, "at least one item"),
        ({"0": {"weapons": ["Rifle A"]}}, "not a theater name"),
        ({"0": {"weapons": ["a", "a"]}}, "named twice"),
        ({"0": {"weapons": ["a"], "explosives": {"a": 1}}}, "named twice"),
        ({"0": {"explosives": {"bang_a": 0}}}, "count must be 1 to 8"),
        ({"0": {"explosives": {"bang_a": 9}}}, "count must be 1 to 8"),
        ({"0": {"grenades": ["a"]}}, "grenades"),
    ],
)
def test_a_wrong_loadout_is_refused_with_the_reason(loadout: object, message: str) -> None:
    with pytest.raises(UploadError, match=message):
        read_baseline_request(body(puppet_loadout=loadout))


def test_a_loadout_needs_security_puppets() -> None:
    with pytest.raises(UploadError, match="needs puppets_security"):
        read_baseline_request(json.dumps({"map": "ministry", "puppet_loadout": {"0": SLOT}}).encode())


def test_the_server_config_holds_the_loadout_only_when_asked(tmp_path: Path) -> None:
    loadout = {"2": SlotLoadout(["vest_a"], ["rifle_a"], {"bang_a": 2})}
    pt.write_puppet_config(tmp_path, 8, "http://127.0.0.1:1/step", loadout=loadout)
    file = tmp_path / pt.GAME / pl.LOADOUT_FILE
    assert file.read_text() == "2 gear vest_a 1 1\n2 weapon rifle_a 1 1\n2 weapon bang_a 2 2\n"
    config = tmp_path / pt.GAME / pt.PUPPET_CONFIG
    assert "mapgen_puppet_loadout 1\n" in config.read_text()
    pt.write_puppet_config(tmp_path, 8, "http://127.0.0.1:1/step")
    assert not file.exists()
    assert "loadout" not in config.read_text()


def block(name: str, *lines: str) -> str:
    return "\n".join([f'"{name}"', "{", *lines, "}"])


def theater() -> th.Theater:
    def weapon(name: str, slot: str) -> str:
        return block(name, f'"weapon_slot" "{slot}"')

    weapons = block(
        "weapons", weapon("rifle_a", "primary"), weapon("bang_a", "explosive"), weapon("bang_b", "explosive")
    )
    gear = block(
        "player_gear",
        block("vest_a", block("extra_ammo", '"explosive" "0"')),
        block("vest_b", block("extra_ammo", block("explosive", '"1" "1"'))),
    )
    text = block("theater", weapons, gear)
    return th.load(lambda name: text.encode() if name == "default.theater" else None, "default.theater")


def test_the_theater_says_what_each_item_is() -> None:
    good = {"0": SlotLoadout(["vest_a"], ["rifle_a"], {"bang_a": 2})}
    assert pl.check_theater(good, theater()) == []
    wrong = {"1": SlotLoadout(["rifle_a"], ["bang_a", "gone"], {"rifle_a": 1})}
    assert pl.check_theater(wrong, theater()) == [
        "puppet_loadout slot 1: 'rifle_a' is not gear of the server's theater",
        "puppet_loadout slot 1: 'bang_a' belongs in 'explosives', not in 'weapons'",
        "puppet_loadout slot 1: 'gone' is not a weapon of the server's theater",
        "puppet_loadout slot 1: 'rifle_a' belongs in 'weapons', not in 'explosives'",
    ]


@pytest.mark.parametrize(
    ("gear", "explosives", "order"),
    [
        ("vest_a", {"bang_a": 2}, [("bang_a", 2)]),
        ("vest_b", {"bang_a": 1}, [("bang_a", 1)]),
        ("vest_b", {"bang_a": 3}, [("bang_a", 2)]),
        # The place with one more explosive is the second: the other explosive is bought first.
        ("vest_b", {"bang_a": 2, "bang_b": 1}, [("bang_b", 1), ("bang_a", 1)]),
        ("vest_b", {"bang_a": 1, "bang_b": 2}, [("bang_a", 1), ("bang_b", 1)]),
        # Measured: two buys of one kind, then one of another, give 3 and 2, the new kind taking the second place.
        ("vest_b", {"bang_a": 3, "bang_b": 2}, [("bang_a", 2), ("bang_b", 1)]),
        # So that order gives 2 of the other kind: for 1 of it, it is bought first.
        ("vest_b", {"bang_a": 3, "bang_b": 1}, [("bang_b", 1), ("bang_a", 2)]),
        ("vest_b", {"bang_a": 2}, None),
        ("vest_b", {"bang_a": 1, "bang_b": 1}, None),
    ],
)
def test_the_order_of_the_buys_gives_the_numbers_carried(
    gear: str, explosives: dict[str, int], order: list[tuple[str, int]] | None
) -> None:
    items = SlotLoadout([gear], [], explosives)
    assert pl.buy_order(items, theater()) == order
    errors = pl.check_theater({"1": items}, theater())
    assert (errors == []) == (order is not None), errors
    if order is not None:
        lines = [f"1 weapon {name} {explosives[name]} {buys}" for name, buys in order]
        assert pl.file_text({"1": items}, theater()).splitlines()[1:] == lines


def test_the_log_gives_the_spawns_read_and_each_shortfall_once() -> None:
    stamp = "L 12/30/2026 - 10:00:00: mapgen_puppet "
    lines = [
        stamp + "loadout uid=2 slot=2 items=bang_a:1/2 carried=rifle_a:1,bang_a:1 supply=0 t=1.00",
        stamp + "loadout_refused uid=2 slot=2 item=bang_a wanted=2 got=1",
        stamp + "loadout uid=2 slot=2 items=bang_a:1/2 carried=rifle_a:1,bang_a:1 supply=0 t=90.00",
        stamp + "loadout_refused uid=2 slot=2 item=bang_a wanted=2 got=1",
        stamp + "loadout_buy uid=2 item=bang_a id=4 supply_before=2 supply_after=0",
    ]
    assert pl.read_loadout(lines) == (2, [LoadoutRefusal(2, "bang_a", 2, 1)], [])


def test_the_log_gives_each_item_carried_in_a_greater_number_than_asked() -> None:
    line = (
        "L 12/30/2026 - 10:00:00: mapgen_puppet loadout uid=2 slot=3 items=vest_a:1/1,bang_a:3/2,bang_b:2/1 "
        "carried=bang_a:3,bang_b:2 supply=1 t=3.43"
    )
    assert pl.read_loadout([line, line]) == (
        2,
        [],
        [
            "puppet_loadout slot 3: carried 3 of 'bang_a', asked 2",
            "puppet_loadout slot 3: carried 2 of 'bang_b', asked 1",
        ],
    )


def test_each_round_counts_its_own_loadout_lines() -> None:
    def at(second: int) -> str:
        return f"L 12/30/2026 - 10:00:{second:02d}: mapgen_puppet loadout uid=2 slot=2 items=a:1/1"

    start = pt.log_epoch(at(0))
    assert start is not None
    windows = [(start + 5, start + 10), (start + 20, start + 30)]
    assert pt.loadouts_by_round([at(1), at(25), at(26), at(40)], windows, {"2": SlotLoadout()}) == [
        (1, [], []),
        (2, [], []),
    ]
    assert pt.loadouts_by_round([at(1)], windows, None) == [(None, None, None), (None, None, None)]


def test_the_plugin_is_off_by_default_and_the_image_builds_it() -> None:
    source = (SOURCEMOD / "mapgen_loadout.inc").read_text()
    assert 'CreateConVar("mapgen_puppet_loadout", "0",' in source
    assert '#include "mapgen_loadout.inc"' in (SOURCEMOD / "mapgen_puppet.sp").read_text()
    assert "mapgen_loadout.inc" in (SOURCEMOD.parent / "Dockerfile").read_text()
