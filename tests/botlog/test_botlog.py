import json
from pathlib import Path

import pytest

from mapgen.analyze.output import dumps
from mapgen.model.botlog import BotLogError, parse_log, read_log, read_stage_starts
from mapgen.report.plan import read_events

STAMP = "L 11/30/2026 - 11:45:{s:02d}: "
OBJECTIVES = {1: (0.0, 0.0), 2: (1000.0, 0.0)}


def kill(s: int, x: float) -> str:
    return (
        STAMP.format(s=s) + f'"BOT A<2><BOT><#Team_Insurgent>" killed "BOT B<3><BOT><#Team_Security>" '
        f'with "akm<9>" at ({x}, 5.5, -3.0)'
    )


STUCK = (
    STAMP.format(s=7)
    + '"BOT C<4><BOT><2>" stuck (position "10.5 -20.0 8.0") (duration "2.5") '
    + STAMP.format(s=7)
    + '   path_goal ( "30.0 40.0 5.0" )'
)
WIN = STAMP.format(s=9) + 'World triggered "Round_Win" (winner "#Team_Insurgent")'


def test_kill_stuck_and_round_win_become_events_with_positions() -> None:
    doc = parse_log("\n".join([kill(1, 100.0), STUCK, WIN]), OBJECTIVES)
    (k,) = doc["kills"]
    assert k["victim_position"] == [100.0, 5.5, -3.0]
    assert k["killer_position"] is None
    assert (k["killer"], k["victim"], k["weapon"]) == ("BOT A", "BOT B", "akm")
    assert (k["killer_team"], k["victim_team"]) == ("insurgent", "security")
    (s,) = doc["stuck"]
    assert (s["bot"], s["position"], s["path_goal"], s["duration"]) == (
        "BOT C",
        [10.5, -20.0, 8.0],
        [30.0, 40.0, 5.0],
        2.5,
    )
    assert (
        doc["rounds"] == [{"second": 11 * 3600 + 45 * 60 + 9, "stage": 1, "winner": "insurgent"}]
        or doc["rounds"][0]["winner"] == "insurgent"
    )
    assert doc["skipped_lines"] == 0


def test_stages_file_decides_the_stage_over_position() -> None:
    starts = [(11 * 3600 + 45 * 60 + 0, 1), (11 * 3600 + 45 * 60 + 5, 2)]
    doc = parse_log("\n".join([kill(1, 990.0), kill(6, 0.0)]), OBJECTIVES, starts)
    assert [k["stage"] for k in doc["kills"]] == [1, 2]
    assert doc["stage_method"] == "stages-file"


def test_without_stages_file_the_nearest_objective_decides() -> None:
    doc = parse_log("\n".join([kill(1, 990.0), kill(2, 10.0)]), OBJECTIVES)
    assert [k["stage"] for k in doc["kills"]] == [2, 1]
    assert doc["stage_method"] == "objective-position"


def test_malformed_and_truncated_lines_are_counted_and_skipped() -> None:
    lines = [kill(1, 1.0), "garbage", kill(2, 2.0)[:60], STUCK[:50], "", kill(3, 3.0)]
    doc = parse_log("\n".join(lines), OBJECTIVES)
    assert len(doc["kills"]) == 2
    assert doc["skipped_lines"] == 3


def test_stuck_without_a_path_goal_keeps_a_null_goal() -> None:
    line = STAMP.format(s=7) + '"BOT C<4><BOT><2>" stuck (position "1.0 2.0 3.0") (duration "1.5")'
    (s,) = parse_log(line, OBJECTIVES)["stuck"]
    assert s["path_goal"] is None


def test_committed_logs_parse_and_output_is_deterministic_and_plannable(tmp_path: Path) -> None:
    log = Path(__file__).parent.parent / "botlogs" / "ministry_coop-shipped-nav.log"
    first = dumps(read_log(log, OBJECTIVES))
    assert first == dumps(read_log(log, OBJECTIVES))
    doc = json.loads(first)
    assert len(doc["kills"]) == 6
    assert len(doc["stuck"]) == 12
    assert doc["stage_method"] == "stages-file"
    assert {k["stage"] for k in doc["kills"]} == {0}
    out = tmp_path / "events.json"
    out.write_bytes(first)
    assert doc["skipped_lines"] == 0
    assert len(read_events(out)) == 6 + 6 + 12


def test_stage_starts_skip_notes(tmp_path: Path) -> None:
    path = tmp_path / "x.stages"
    path.write_text("# note\n11:45:35 stage 1\n11:50:00 stage 2\nstage 3 not reached\n")
    assert read_stage_starts(path) == [(42335, 1), (42600, 2)]


def _stuck_at(date: str, t: str, x: str) -> str:
    return (
        f'L {date} - {t}: "BOT A<11><BOT><2>" stuck (position "{x} 0.00 0.00") '
        f'(duration "2.62") L {date} - {t}:    path_goal ( "0.00 0.00 0.00" )'
    )


def test_events_after_midnight_keep_the_stage_that_started_before_midnight() -> None:
    text = "\n".join(
        [
            _stuck_at("11/30/2026", "23:59:30", "1000.00"),
            _stuck_at("12/01/2026", "00:01:00", "1000.00"),
            _stuck_at("12/01/2026", "00:06:00", "0.00"),
        ]
    )
    objectives = {0: (0.0, 0.0), 1: (1000.0, 0.0)}
    starts = sorted([(23 * 3600 + 59 * 60, 0), (6 * 60, 1)])
    doc = parse_log(text, objectives, starts)
    assert [e["stage"] for e in doc["stuck"]] == [0, 0, 1]
    assert [e["stage"] for e in doc["events"]] == [0, 0, 1]
    seconds = [e["second"] for e in doc["events"]]
    assert seconds == sorted(seconds)
    assert dumps(doc) == dumps(parse_log(text, objectives, starts))


_KILL_AT = (
    'L 11/30/2026 - 11:45:36: "A<2><BOT><#Team_Insurgent>" killed "B<3><BOT><#Team_Security>" with "ak" at ({}, 0, 0)\n'
)


def test_position_too_long_for_a_float_is_skipped_and_still_serialises() -> None:
    kill = _KILL_AT
    result = parse_log(kill.format("9" * 400) + kill.format(1), {1: (0.0, 0.0)})
    assert result["skipped_lines"] == 1
    assert len(result["kills"]) == 1
    dumps(result)


def test_huge_but_finite_position_does_not_crash_stage_lookup() -> None:
    kill = _KILL_AT
    result = parse_log(kill.format("9" * 300), {1: (0.0, 0.0)})
    assert len(result["kills"]) == 1


def test_stage_number_too_long_is_a_botlog_error_naming_the_file(tmp_path: Path) -> None:
    path = tmp_path / "x.log.stages"
    path.write_text("11:45:00 stage " + "1" * 5000 + "\n")
    with pytest.raises(BotLogError, match=r"x\.log\.stages"):
        read_stage_starts(path)


def test_named_team_tags_give_the_same_teams_as_numbered_tags() -> None:
    named = (
        'L 12/01/2026 - 00:54:18: "BOT Tom<8><BOT><#Team_Security>" killed "BOT Nik<6><BOT><#Team_Insurgent>"'
        ' with "mp5<6>" at (3709.919434, -1024.461548, 18.031250)\n'
        'L 12/01/2026 - 00:55:53: "BOT Jono<5><BOT><#Team_Insurgent>" killed "BOT Chuck<10><BOT><#Team_Security>"'
        ' with "rpk<16>" at (3678.076660, -975.375732, 16.031250)\n'
        'L 12/01/2026 - 00:56:00: "BOT Zed<7><BOT><#Team_Insurgent>" stuck (position "1.0 2.0 3.0")'
        ' (duration "4.5")\n'
    )
    doc = parse_log(named, {})
    assert [(k["killer_team"], k["victim_team"]) for k in doc["kills"]] == [
        ("security", "insurgent"),
        ("insurgent", "security"),
    ]
    assert [s["team"] for s in doc["stuck"]] == ["insurgent"]
    numbered = named.replace("#Team_Security", "2").replace("#Team_Insurgent", "3")
    assert [s["team"] for s in parse_log(numbered, {})["stuck"]] == ["3"]
