"""The reader of the combat rule lines: hit slow-down, spawn protection and the ``bot_damage`` factor."""

from __future__ import annotations

import json
from typing import Any

import pytest

from mapgen.build.measure import MeasureError, read_measurements, to_json

STAMP = "L 12/03/2026 - 10:00:00: mapgen_puppet measure"
MAP = "fixture_measure"
# A made-up slow-down: the speed and the factor at each time after the hit, for a top speed of 200.
SLOWED = ((0.0, 200.0, 0.6), (0.5, 120.0, 0.6), (1.0, 180.0, 0.9), (1.2, 196.0, 1.0), (3.0, 200.0, 1.0))
UNCHANGED = ((0.0, 200.0, 1.0), (1.5, 198.0, 1.0), (3.0, 200.0, 1.0))


def slow_lines(
    case: str,
    ticks: tuple[tuple[float, float, float], ...],
    *,
    gait: str = "run",
    armour: str = "none",
    number: int = 0,
    attempt: int = 1,
    traced: int = 2,
    second: tuple[int, float] = (0, -1.0),
) -> list[str]:
    at = f"map={MAP} uid=2"
    return [
        *(
            f"{STAMP} hit_slow_tick {at} try={number} attempt={attempt} seconds={seconds:.4f} speed={speed:.1f} "
            f"modifier={modifier:.4f}"
            for seconds, speed, modifier in ticks
        ),
        f"{STAMP} hit_slow {at} weapon=weapon_m4a1 gait={gait} case={case} armour={armour} try={number} "
        f"attempt={attempt} traced={traced} second={second[0]} second_at={second[1]:.4f} top=200.0 lost=40",
    ]


def shot_line(case: str, *, planned: float = 10.0, acted: float = -1.0, pellets: int = 1, lost: int = 0) -> str:
    return (
        f"{STAMP} spawn_protection map={MAP} uid=2 weapon=weapon_m4a1 case={case} planned={planned:.1f} "
        f"shot={planned + 0.016:.3f} acted={acted:.3f} in_zone=1 protected={int(lost == 0)} pellets={pellets} "
        f"lost={lost}"
    )


def hit_line(value: float, lost: int, group: int = 2) -> str:
    return f"{STAMP} bot_damage map={MAP} uid=2 value={value:.2f} weapon=weapon_akm hitgroup={group} lost={lost}"


def try_line(value: float, pellets: int, hits: int, held: float | None = None) -> str:
    return (
        f"{STAMP} bot_damage_try map={MAP} uid=2 value={value:.2f} set={value if held is None else held:.2f} "
        f"seconds=9.50 pellets={pellets} hits={hits}"
    )


def victim_line(client: int, is_bot: int) -> str:
    return f"{STAMP} bot_damage_victim map={MAP} uid=2 victim=2 client={client} is_bot={is_bot} flags=65793"


def section(lines: list[str], name: str) -> Any:
    return read_measurements(lines, {})[name]


def test_a_slowed_runner_gives_its_lowest_speed_and_the_time_it_is_back() -> None:
    lines = slow_lines("chest", SLOWED) + slow_lines("head", UNCHANGED, number=3, traced=1)
    assert section(lines, "hit_slow") == [
        {
            "weapon": "weapon_m4a1",
            "gait": "run",
            "case": "chest",
            "armour": "none",
            "tries": 1,
            "mismatches": 0,
            "stuck": 0,
            "top": 200.0,
            "lost": 40.0,
            "lowest": 0.6,
            "back": 1.0,
            "modifier_lowest": 0.6,
            "modifier_back": 1.0,
        },
        {
            "weapon": "weapon_m4a1",
            "gait": "run",
            "case": "head",
            "armour": "none",
            "tries": 1,
            "mismatches": 0,
            "stuck": 0,
            "top": 200.0,
            "lost": 40.0,
            "lowest": 0.99,
            "back": 0.0,
            "modifier_lowest": 1.0,
            "modifier_back": 0.0,
        },
    ]


def test_a_runner_still_slow_at_the_end_has_no_time_back() -> None:
    (row,) = section(slow_lines("leg", ((0.0, 200.0, 0.2), (3.0, 40.0, 0.2)), traced=6), "hit_slow")
    assert (row["lowest"], row["back"], row["modifier_back"]) == (0.2, None, None)


def test_a_modifier_that_the_plugin_cannot_read_is_null_and_not_a_slow_down() -> None:
    (row,) = section(slow_lines("chest", ((0.0, 200.0, -1.0), (3.0, 200.0, -1.0))), "hit_slow")
    assert (row["lowest"], row["modifier_lowest"], row["modifier_back"]) == (1.0, None, None)


def test_a_bullet_in_another_hit_group_counts_only_as_a_mismatch() -> None:
    stray = slow_lines("head", SLOWED, attempt=1, traced=2)
    planned = slow_lines("head", UNCHANGED, attempt=2, traced=1)
    (row,) = section([*stray, *planned], "hit_slow")
    assert (row["tries"], row["mismatches"], row["lowest"]) == (1, 1, 0.99)


@pytest.mark.parametrize(("second", "tries"), [((4, 0.516), 1), ((5, 0.516), 1), ((2, 0.516), 0), ((0, -1.0), 0)])
def test_a_leg_then_arm_try_counts_only_with_the_second_bullet_in_an_arm(second: tuple[int, float], tries: int) -> None:
    (row,) = section(slow_lines("leg_arm", SLOWED, traced=7, second=second), "hit_slow")
    assert (row["tries"], row["mismatches"]) == (tries, 1 - tries)
    assert row["second_at"] == (0.516 if tries else None)


def test_the_ticks_of_a_try_that_a_round_end_cut_short_do_not_count() -> None:
    cut = slow_lines("chest", ((0.0, 200.0, 0.1), (0.5, 20.0, 0.1)))[:-1]
    (row,) = section([*cut, *slow_lines("chest", SLOWED)], "hit_slow")
    assert (row["tries"], row["lowest"], row["modifier_lowest"]) == (1, 0.6, 0.6)


def test_gaits_and_armour_have_their_own_rows() -> None:
    lines = [
        *slow_lines("chest", SLOWED, gait="sprint", number=1),
        *slow_lines("chest_armour", SLOWED, gait="sprint", armour="heavy_armor", number=2),
        *slow_lines("chest", SLOWED, number=0),
    ]
    rows = section(lines, "hit_slow")
    assert [(row["gait"], row["case"], row["armour"]) for row in rows] == [
        ("run", "chest", "none"),
        ("sprint", "chest", "none"),
        ("sprint", "chest_armour", "heavy_armor"),
    ]


def test_a_missed_protection_shot_says_nothing_about_the_protection() -> None:
    lines = [
        shot_line("early"),
        shot_line("early", pellets=0),
        shot_line("late", planned=31.0, lost=80),
        shot_line("fired_late", acted=6.02, lost=80),
        shot_line("fired_late", acted=6.02),
        shot_line("wave", pellets=0),
    ]
    rows = {row["case"]: row for row in section(lines, "spawn_protection")}
    assert list(rows) == ["early", "fired_late", "late", "wave"]
    assert rows["early"] == {
        "weapon": "weapon_m4a1",
        "case": "early",
        "planned": 10.0,
        "tries": 1,
        "misses": 1,
        "shot": 10.016,
        "acted": None,
        "in_zone": "yes",
        "protected": "yes",
        "hurt": "no",
        "lost": 0.0,
    }
    assert (rows["late"]["hurt"], rows["late"]["lost"], rows["late"]["protected"]) == ("yes", 80.0, "no")
    assert (rows["fired_late"]["hurt"], rows["fired_late"]["acted"]) == ("mixed", 6.02)
    assert (rows["wave"]["tries"], rows["wave"]["misses"], rows["wave"]["hurt"]) == (0, 1, None)


def test_the_bot_damage_rows_keep_each_value_and_hit_group_apart() -> None:
    lines = [
        victim_line(1, 0),
        hit_line(1.0, 40),
        hit_line(1.0, 44),
        hit_line(1.0, 90, group=1),
        try_line(1.0, 3, 3),
        victim_line(1, 0),
        try_line(0.0, 5, 0),
    ]
    document = read_measurements(lines, {})
    assert document["bot_damage_victim"] == {"tries": 2, "client": "yes", "is_bot": "no"}
    assert document["bot_damage_values"] == [
        {"value": 0.0, "tries": 1, "not_held": 0, "pellets": 5, "hits": 0},
        {"value": 1.0, "tries": 1, "not_held": 0, "pellets": 3, "hits": 3},
    ]
    chest = {"weapon": "weapon_akm", "hitgroup": "chest", "value": 1.0, "hits": 2}
    head = {"weapon": "weapon_akm", "hitgroup": "head", "value": 1.0, "hits": 1}
    assert document["bot_damage"] == [
        {**chest, "lost": 42.0, "lost_least": 40, "lost_most": 44},
        {**head, "lost": 90.0, "lost_least": 90, "lost_most": 90},
    ]


def test_a_bot_damage_value_that_the_game_did_not_hold_gives_no_damage_rows_and_keeps_the_others() -> None:
    lines = [hit_line(1.0, 40), try_line(1.0, 1, 1), hit_line(0.25, 40), try_line(0.25, 1, 1, held=1.0)]
    document = read_measurements(lines, {})
    assert document["bot_damage_values"] == [
        {"value": 0.25, "tries": 0, "not_held": 1, "pellets": 0, "hits": 0},
        {"value": 1.0, "tries": 1, "not_held": 0, "pellets": 1, "hits": 1},
    ]
    # The other sections of the document are there as before.
    ((held,), (runner,)) = (section([*lines, *slow_lines("chest", SLOWED)], n) for n in ("bot_damage", "hit_slow"))
    assert (held["value"], runner["tries"]) == (1.0, 1)


def test_a_runner_that_did_not_move_counts_as_stuck_and_keeps_the_other_tries() -> None:
    still = [line.replace("top=200.0", "top=0.0") for line in slow_lines("chest", SLOWED, number=1)]
    (row,) = section([*slow_lines("chest", SLOWED), *still], "hit_slow")
    assert (row["tries"], row["stuck"], row["mismatches"], row["lowest"]) == (1, 1, 0, 0.6)


def test_a_victim_that_the_game_counts_as_a_bot_shows_in_the_document() -> None:
    assert section([victim_line(0, 1)], "bot_damage_victim") == {"tries": 1, "client": "no", "is_bot": "yes"}


def test_a_log_without_combat_lines_has_no_combat_sections() -> None:
    names = {"hit_slow", "spawn_protection", "bot_damage", "bot_damage_values", "bot_damage_victim"}
    assert not names & set(read_measurements([], {}))


def test_the_document_does_not_depend_on_the_order_of_the_tries() -> None:
    first, second = slow_lines("chest", SLOWED, number=0), slow_lines("leg", SLOWED, number=1, traced=6)
    shots = [shot_line("late", planned=31.0, lost=80), shot_line("early")]
    hits = [hit_line(1.0, 40), hit_line(0.25, 40)]
    one = to_json(read_measurements([*first, *second, *shots, *hits, try_line(1.0, 1, 1)], {}))
    other = to_json(read_measurements([try_line(1.0, 1, 1), *hits[::-1], *shots[::-1], *second, *first], {}))
    assert one == other
    assert json.loads(one)["hit_slow"][0]["case"] == "chest"


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        (slow_lines("chest", ()), "no speed after the hit"),
        (slow_lines("knee", SLOWED), "case must be one of"),
        (slow_lines("chest", SLOWED, gait="fly"), "gait must be one of"),
        (slow_lines("chest", ((0.0, 2001.0, 1.0),)), "speed must be from 0"),
        (slow_lines("chest", ((0.0, 200.0, -0.5),)), "modifier must be from 0"),
        ([shot_line("early", pellets=0, lost=5)], "met nobody"),
        ([shot_line("never")], "case must be one of"),
        ([shot_line("early").replace("in_zone=1", "in_zone=2")], "in_zone must be 0 or 1"),
        ([hit_line(1.0, -5)], "lost must be a whole number"),
        ([shot_line("early") + " extra=1"], "extra"),
    ],
)
def test_a_line_that_cannot_be_right_stops_the_read(lines: list[str], message: str) -> None:
    with pytest.raises(MeasureError, match=message):
        read_measurements(lines, {})
