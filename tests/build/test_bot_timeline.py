import json

from mapgen.build import playtest as pt
from mapgen.build import telemetry as tm
from mapgen.build.models import BotSegment, BuildSummary
from mapgen.build.summary import summary_json


def tick(bot: int, action: str, dist: float, has_target: int, t: float) -> str:
    return (
        "L 01/02/2030 - 10:00:00: mapgen_director bot_timeline "
        f"bot={bot} action={action} dist={dist:.1f} has_target={has_target} t={t:.2f}"
    )


def test_a_bot_that_leaves_the_escort_shows_each_change_as_a_segment() -> None:
    lines = [
        tick(5, "CINSBotEscort", 300.0, 1, 5.0),
        tick(5, "CINSBotEscort", 120.0, 1, 10.0),
        tick(5, "CINSBotCombat", 900.0, 0, 15.0),
        tick(5, "CINSBotCombat", 1500.0, 0, 20.0),
    ]
    (bot,) = tm.parse_round(lines).bot_timeline
    assert bot.bot == 5
    assert bot.samples == 4
    assert bot.actions == {"CINSBotCombat": 2, "CINSBotEscort": 2}
    assert bot.with_target == 2
    assert bot.closest == 120.0
    assert bot.last_dist == 1500.0
    assert bot.segments == [
        BotSegment(5.0, 10.0, "CINSBotEscort", True, 120.0, 300.0),
        BotSegment(15.0, 20.0, "CINSBotCombat", False, 900.0, 1500.0),
    ]


def test_bots_are_sorted_and_a_bot_without_a_leader_has_no_distance() -> None:
    lines = [tick(9, "other", -1.0, 0, 5.0), tick(2, "CINSBotInvestigate", 50.0, 0, 5.0)]
    result = tm.parse_round(lines)
    assert [b.bot for b in result.bot_timeline] == [2, 9]
    nine = result.bot_timeline[1]
    assert (nine.closest, nine.last_dist) == (None, None)
    assert nine.segments == [BotSegment(5.0, 5.0, "other", False, None, None)]


def test_malformed_timeline_lines_are_skipped_and_counted() -> None:
    good = tick(1, "CINSBotEscort", 10.0, 1, 5.0)
    bad = [
        good.replace(" bot=1", ""),
        good.replace("has_target=1", "has_target=2"),
        good.replace("has_target=1", "has_target=x"),
        good.replace("dist=10.0", "dist=nan"),
        good.replace("dist=10.0", "dist=-5.0"),
        good.replace("action=CINSBotEscort", "action=a/b"),
        good.replace("t=5.00", "t=-1.00"),
        good + " x" * 300,
    ]
    result = tm.parse_round([*bad, good])
    assert result.skipped == len(bad)
    assert [b.samples for b in result.bot_timeline] == [1]


def test_a_round_without_timeline_lines_has_none_and_the_summary_carries_them() -> None:
    assert pt.round_result(["L 01/02/2030 - 10:00:00: x"], [], 1.0, "time").bot_timeline == []
    r = pt.round_result([tick(3, "CINSBotEscort", 40.0, 1, 5.0)], [], 1.0, "time")
    doc = json.loads(summary_json(BuildSummary("b", "mg_x_coop", "succeeded", rounds=[r])))
    assert doc["rounds"][0]["bot_timeline"][0]["actions"] == {"CINSBotEscort": 1}
    assert doc["rounds"][0]["bot_timeline"][0]["segments"][0]["has_target"] is True


def test_the_timeline_is_the_same_bytes_on_two_runs() -> None:
    lines = [tick(b, "CINSBotEscort", 10.0 * b, b % 2, 5.0 * t) for t in range(1, 4) for b in (4, 2, 3)]
    one = json.dumps(tm.parse_round(lines).bot_timeline, default=lambda o: o.__dict__, sort_keys=True)
    two = json.dumps(tm.parse_round(lines).bot_timeline, default=lambda o: o.__dict__, sort_keys=True)
    assert one == two
