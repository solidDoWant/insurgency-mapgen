"""The plugin's log lines: stages reached, capture times and the per-round telemetry file, built in code."""

import json
from pathlib import Path

from mapgen.build import objective as obj
from mapgen.build import playtest as pt
from mapgen.build import telemetry as tm
from mapgen.build.models import BuildSummary, CacheFall, Capture, StageWaves
from mapgen.build.summary import summary_json
from tests.model.test_nav import two_area_nav


def line(event: str, rest: str = "", second: int = 0) -> str:
    return f"L 01/02/2030 - 10:00:{second:02d}: mapgen_telemetry {event} {rest}".rstrip()


def pos(uid: int, t: float, *, x: float = 10.0, y: float = 10.0, z: float = 15.0, team: int = 2) -> str:
    return line("pos", f"uid={uid} team={team} x={x} y={y} z={z} t={t:.2f}")


def test_stages_reached_counts_the_objectives_completed_in_the_round() -> None:
    lines = [
        line("stage_start", "i=0"),
        line("captured", "i=0 team=2 t=61.50"),
        line("stage_end", "i=0 reason=captured"),
        line("stage_start", "i=1"),
        line("destroyed", "i=1 team=2 t=130.25"),
    ]
    result = tm.parse_round(lines)
    assert result.stages_reached == 2
    assert result.captures == [Capture(0, 61.5), Capture(1, 130.25)]


def win(team: str, second: int) -> str:
    return f'L 01/02/2030 - 10:00:{second:02d}: Team "#Team_{team}" triggered "Round_Win"'


def two_game_rounds() -> list[str]:
    return [
        line("stage_start", "i=0", 0),
        line("captured", "i=0 team=2 t=50.00", 10),
        line("stage_start", "i=1", 11),
        line("captured", "i=1 team=2 t=90.00", 30),
        win("Insurgent", 40),
        # The game restarts: stage 0 begins again and is completed again.
        line("stage_start", "i=0", 45),
        line("captured", "i=0 team=2 t=40.00", 50),
        line("captured", "i=0 team=2 t=41.00", 51),
        win("Security", 55),
    ]


def test_one_round_with_two_game_rounds_lists_each_and_counts_the_first() -> None:
    result = tm.parse_round(two_game_rounds())
    assert result.stages_reached == 2
    assert [(g.stages_reached, g.winner, g.ended) for g in result.game_rounds] == [
        (2, "insurgent", "round_win"),
        (1, "security", "round_win"),
    ]
    assert [c.t for g in result.game_rounds for c in g.captures] == [50.0, 90.0, 40.0]
    assert [c.t for c in result.captures] == [50.0, 90.0, 40.0]


def test_a_game_round_the_log_cut_off_has_no_winner_and_is_open() -> None:
    result = tm.parse_round(two_game_rounds()[:-1])
    assert [(g.winner, g.ended) for g in result.game_rounds] == [("insurgent", "round_win"), (None, "open")]


def test_the_top_level_count_is_the_first_game_round_that_began_at_stage_zero() -> None:
    lines = [
        line("captured", "i=3 team=2 t=5.00"),
        line("captured", "i=4 team=2 t=6.00"),
        line("stage_start", "i=0"),
        line("captured", "i=0 team=2 t=9.00"),
    ]
    result = tm.parse_round(lines)
    assert [g.stages_reached for g in result.game_rounds] == [2, 1]
    assert result.stages_reached == 1


def test_a_second_stage_zero_start_before_anything_happened_does_not_begin_a_game_round() -> None:
    # The plugin starts twice when a round begins, a second apart, so the log can hold two starts of stage 0.
    lines = [
        line("stage_start", "i=0", 0),
        line("stage_start", "i=0", 1),
        line("captured", "i=0 team=2 t=110.00", 10),
        line("stage_start", "i=1", 11),
        line("destroyed", "i=1 team=3 t=193.00", 30),
        win("Insurgent", 40),
        line("stage_start", "i=0", 45),
    ]
    result = tm.parse_round(lines)
    assert result.stages_reached == 2
    assert [(g.stages_reached, g.winner, g.ended) for g in result.game_rounds] == [
        (2, "insurgent", "round_win"),
        (0, None, "open"),
    ]
    # The game round's lines begin at the restart, not at the start that came before it.
    assert (result.game_rounds[0].start, result.game_rounds[0].end) == (1, 6)


def test_a_stage_zero_start_after_a_win_with_no_objective_begins_a_new_game_round() -> None:
    lines = [
        line("stage_start", "i=0", 0),
        win("Insurgent", 20),
        line("stage_start", "i=0", 25),
        line("captured", "i=0 team=2 t=40.00", 30),
    ]
    result = tm.parse_round(lines)
    assert [(g.stages_reached, g.winner) for g in result.game_rounds] == [(0, "insurgent"), (1, None)]
    assert result.stages_reached == 0


def test_a_counterattack_stage_counts_like_any_other_stage() -> None:
    lines = [
        line("stage_start", "i=0"),
        line("destroyed", "i=0 team=2 t=60.00"),
        line("stage_start", "i=1"),
        line("captured", "i=1 team=3 t=100.00"),
        line("captured", "i=1 team=3 t=101.00"),
    ]
    assert tm.parse_round(lines).stages_reached == 2


def test_the_game_round_minutes_come_from_the_log_stamps_up_to_the_win_line() -> None:
    lines = two_game_rounds()
    result = pt.round_result(lines, lines, 9.0, "round_win", timescale=2)
    assert [(g.minutes, g.winner) for g in result.game_rounds] == [(1.33, "insurgent"), (0.33, "security")]
    assert result.stages_reached == 2


def test_a_round_without_a_completed_objective_reached_zero_and_one_without_lines_is_unknown() -> None:
    assert tm.parse_round([line("stage_start", "i=0")]).stages_reached == 0
    assert tm.parse_round(["L 01/02/2030 - 10:00:00: something else"]).stages_reached is None


def test_malformed_lines_are_skipped_and_counted() -> None:
    bad = [
        line("captured", "i=0 team=2"),  # no time
        line("captured", "i=x team=2 t=1"),
        line("captured", "i=0 team=2 t=nan"),
        line("captured", "i=0 team=2 t=inf"),
        line("pos", "uid=1 team=2 x=1e99 y=0 z=0 t=1"),
        line("pos", "uid=1.5 team=2 x=0 y=0 z=0 t=1"),
        line("explode", "i=0"),
        line("captured", "i=0 junk team=2 t=1"),
        line("captured", "i=-1 team=2 t=1"),
        line("captured", "i=0 team=2 t=1 " + "a=1 " * 200),
    ]
    result = tm.parse_round([*bad, line("captured", "i=0 team=2 t=7")])
    assert result.skipped == len(bad)
    assert result.stages_reached == 1
    assert result.samples == []


def test_the_telemetry_file_has_rounded_whole_units_sorted_keys_and_lines_by_time_then_uid(tmp_path: Path) -> None:
    nav = tmp_path / "m.nav"
    nav.write_bytes(two_area_nav(4))
    lines = [pos(9, 5.0), pos(3, 5.0, x=10.6, y=10.4, z=14.5), pos(7, 0.0), pos(1, 10.0, x=9000, y=9000)]
    path = tmp_path / "telemetry-1.jsonl"
    tm.write_telemetry(path, tm.parse_round(lines).samples, tm.locate(nav))
    text = path.read_text(encoding="utf-8")
    rows = [json.loads(row) for row in text.splitlines()]
    assert [(r["t"], r["uid"]) for r in rows] == [(0.0, 7), (5.0, 3), (5.0, 9), (10.0, 1)]
    assert (rows[1]["x"], rows[1]["y"], rows[1]["z"]) == (11, 10, 14)
    assert all(isinstance(r[k], int) for r in rows for k in "xyz")
    assert text.splitlines()[0] == json.dumps(rows[0], sort_keys=True)
    # Areas come from the nav file; a point over no area has none.
    assert rows[0]["area"] == 1
    assert rows[3]["area"] is None
    again = tmp_path / "again.jsonl"
    tm.write_telemetry(again, tm.parse_round(list(reversed(lines))).samples, tm.locate(nav))
    assert again.read_bytes() == path.read_bytes()


def test_a_missing_or_broken_nav_gives_samples_without_areas(tmp_path: Path) -> None:
    broken = tmp_path / "m.nav"
    broken.write_bytes(b"not a nav")
    assert tm.locate(tmp_path / "none.nav") is None
    assert tm.locate(broken) is None
    rows = tm.telemetry_lines(tm.parse_round([pos(1, 0.0)]).samples, None)
    assert json.loads(rows[0])["area"] is None


def test_round_result_carries_the_telemetry_counts() -> None:
    lines = [line("captured", "i=0 team=2 t=3.00"), pos(1, 0.0), pos(2, 0.0), line("bogus")]
    r = pt.round_result(lines, lines, 1.0, "time")
    assert (r.stages_reached, r.telemetry_samples, r.telemetry_skipped) == (1, 2, 1)
    assert r.captures == [Capture(0, 3.0)]


def test_the_summary_json_has_the_new_fields_and_the_telemetry_files_are_allowed() -> None:
    doc = json.loads(summary_json(BuildSummary("b", "mg_x_coop", "succeeded", stages_reached=2)))
    assert doc["stages_reached"] == 2
    assert doc["schema_version"] == 17
    assert {"telemetry-1.jsonl", "telemetry-2.jsonl", "telemetry-3.jsonl"} <= pt.artifact_names("mg_x_coop")


def test_a_destroyed_line_completes_only_its_own_cache_stage() -> None:
    destroyed = line("destroyed", "i=1 team=2 t=3.00")
    assert obj.destroyed([destroyed], 1)
    assert not obj.destroyed([destroyed], 0)
    assert not obj.destroyed([line("destroyed", "i=12 team=2 t=3.00")], 1)


def test_the_round_records_the_tick_interval_the_plugin_logged() -> None:
    lines = [line("stage_start", "i=0"), line("tick_interval", "s=0.031250")]
    assert tm.parse_round(lines).tick_interval == 0.03125
    assert pt.round_result(lines, lines, 1.0, "time").tick_interval == 0.03125


def test_a_round_without_a_tick_interval_line_records_none() -> None:
    lines = [line("stage_start", "i=0")]
    assert pt.round_result(lines, lines, 1.0, "time").tick_interval is None


def test_a_bad_tick_interval_is_skipped_and_counted() -> None:
    result = tm.parse_round([line("tick_interval", "s=0"), line("tick_interval", "s=abc"), line("tick_interval", "")])
    assert result.tick_interval is None
    assert result.skipped == 3


STAMP = "L 01/02/2030 - 10:00:00: "


def leader(uid: int) -> str:
    return f"{STAMP}mapgen_director leader uid={uid} x=1.0 y=2.0 z=3.0 stage=0 t=1.00"


def joined(name: str, slot: int, team: str) -> str:
    return f'{STAMP}"{name}<{slot}><BOT><#Team_Unassigned>" joined team "#Team_{team}"'


def entered(name: str, slot: int) -> str:
    return f'{STAMP}"{name}<{slot}><BOT><>" entered the game'


def killed(killer: str, victim: str) -> str:
    return (
        f'{STAMP}"{killer}<2><BOT><#Team_Insurgent>" killed "{victim}<9><BOT><#Team_Security>"'
        ' with "weapon_ak74" at (1.0, 2.0, 3.0)'
    )


def stuck(bot: str) -> str:
    return f'{STAMP}"{bot}<3><BOT><#Team_Security>" stuck (position "1.0 2.0 3.0") (duration "4.5")'


def test_the_director_leader_is_not_a_measured_bot_in_the_round_result() -> None:
    lines = [
        entered("Bot A", 2),
        joined("Bot A", 2, "Security"),
        entered("Bot B", 3),
        joined("Bot B", 3, "Insurgent"),
        entered(pt.LEADER_NAME, 4),
        joined(pt.LEADER_NAME, 4, "Security"),
        leader(4),
        killed("Bot B", "Bot A"),
        killed("Bot B", pt.LEADER_NAME),
        killed(pt.LEADER_NAME, "Bot B"),
        stuck("Bot A"),
        stuck(pt.LEADER_NAME),
        pos(2, 5.0),
        pos(4, 5.0),
    ]
    r = pt.round_result(lines, lines, 1.0, "time")
    assert (r.bots, r.security_bots, r.insurgent_bots) == (2, 1, 1)
    assert (r.kills, r.stuck_events) == (1, 1)
    assert r.telemetry_samples == 1
    counts = pt.count_bots(lines)
    assert counts.entered == 2


def test_the_telemetry_file_has_no_samples_of_the_director_leader() -> None:
    samples = tm.parse_round([pos(2, 5.0), leader(4), pos(4, 5.0), pos(4, 10.0), pos(3, 10.0)]).samples
    assert sorted(s.uid for s in samples) == [2, 3]


def wave(n: int, respawned: int, stage: int, t: float) -> str:
    return f"L 01/02/2030 - 10:00:00: mapgen_director wave n={n} respawned={respawned} stage={stage} t={t:.2f}"


def test_the_director_waves_are_counted_per_stage_with_the_bots_they_respawned() -> None:
    lines = [
        line("stage_start", "i=0"),
        wave(1, 5, 0, 30.0),
        wave(2, 6, 0, 45.5),
        line("captured", "i=0 team=2 t=50.00"),
        wave(3, 2, 1, 80.0),
        # A second game round inside the round adds to the same stages.
        line("stage_start", "i=0"),
        wave(1, 4, 0, 31.0),
    ]
    result = tm.parse_round(lines)
    assert result.waves == [StageWaves(stage=0, waves=3, respawned=15), StageWaves(stage=1, waves=1, respawned=2)]
    assert result.skipped == 0


def test_the_waves_are_sorted_by_stage_whatever_the_log_order() -> None:
    result = tm.parse_round([wave(1, 1, 2, 10.0), wave(2, 1, 0, 20.0)])
    assert [w.stage for w in result.waves] == [0, 2]


def test_malformed_wave_lines_are_skipped_and_counted() -> None:
    bad = [
        "L 01/02/2030 - 10:00:00: mapgen_director wave n=1 respawned=2 t=3.00",  # no stage
        wave(1, 2, 0, 3.0).replace("respawned=2", "respawned=x"),
        wave(1, 65, 0, 3.0),  # more bots than a team holds
        wave(1, -1, 0, 3.0),
        wave(1, 2, -1, 3.0),
        wave(1, 2, 256, 3.0),
        wave(0, 2, 0, 3.0),
        wave(1, 2, 0, 3.0).replace("t=3.00", "t=nan"),
        wave(1, 2, 0, 3.0) + " x" * 300,
    ]
    result = tm.parse_round([*bad, wave(1, 64, 255, 3.0)])
    assert result.skipped == len(bad)
    assert result.waves == [StageWaves(stage=255, waves=1, respawned=64)]


def test_the_round_and_the_summary_carry_the_waves() -> None:
    lines = [line("stage_start", "i=0"), wave(1, 3, 0, 30.0)]
    r = pt.round_result(lines, lines, 1.0, "time")
    assert r.waves == [StageWaves(stage=0, waves=1, respawned=3)]
    doc = json.loads(summary_json(BuildSummary("b", "mg_x_coop", "succeeded", rounds=[r])))
    assert doc["rounds"][0]["waves"] == [{"respawned": 3, "stage": 0, "waves": 1}]
    assert pt.round_result([line("stage_start", "i=0")], [], 1.0, "time").waves == []


def charge(stage: int, bot: int = 7, t: float = 40.0) -> str:
    return f"L 01/02/2030 - 10:00:00: mapgen_director cache_charge stage={stage} bot={bot} t={t:.2f}"


def test_each_destroyed_cache_says_whether_a_planted_charge_or_other_damage_destroyed_it() -> None:
    lines = [
        line("stage_start", "i=0"),
        charge(0, t=40.0),
        line("destroyed", "i=0 team=2 t=40.00"),
        line("stage_start", "i=1"),
        line("captured", "i=1 team=2 t=90.00"),
        line("stage_start", "i=2"),
        line("destroyed", "i=2 team=2 t=150.00"),
    ]
    result = tm.parse_round(lines)
    assert result.caches == [CacheFall(stage=0, t=40.0, by="charge"), CacheFall(stage=2, t=150.0, by="damage")]
    assert result.skipped == 0


def test_a_charge_counts_only_for_its_own_stage_and_game_round() -> None:
    lines = [
        line("stage_start", "i=0"),
        charge(0),
        line("destroyed", "i=0 team=2 t=40.00"),
        line("stage_start", "i=1"),
        # A charge of another stage does not explain this cache.
        charge(0, t=60.0),
        line("destroyed", "i=1 team=2 t=61.00"),
        # The next game round starts again; the earlier charge of stage 0 is not this one's.
        line("stage_start", "i=0"),
        line("destroyed", "i=0 team=2 t=30.00"),
    ]
    assert [c.by for c in tm.parse_round(lines).caches] == ["charge", "damage", "damage"]


def test_malformed_cache_charge_lines_are_skipped_and_counted() -> None:
    bad = [
        "L 01/02/2030 - 10:00:00: mapgen_director cache_charge bot=7 t=3.00",  # no stage
        charge(0).replace("stage=0", "stage=x"),
        charge(-1),
        charge(256),
        charge(0, bot=-1),
        charge(0).replace("t=40.00", "t=nan"),
        charge(0) + " x" * 300,
    ]
    result = tm.parse_round([line("stage_start", "i=0"), *bad, line("destroyed", "i=0 team=2 t=50.00")])
    assert result.skipped == len(bad)
    assert result.caches == [CacheFall(stage=0, t=50.0, by="damage")]


def test_the_round_and_the_summary_carry_how_each_cache_fell() -> None:
    lines = [line("stage_start", "i=0"), charge(0), line("destroyed", "i=0 team=2 t=40.00")]
    r = pt.round_result(lines, lines, 1.0, "time")
    assert r.caches == [CacheFall(stage=0, t=40.0, by="charge")]
    doc = json.loads(summary_json(BuildSummary("b", "mg_x_coop", "succeeded", rounds=[r])))
    assert doc["rounds"][0]["caches"] == [{"by": "charge", "stage": 0, "t": 40.0}]


def leader_area(stage: int, area: int, length: float) -> str:
    return f"L 01/02/2030 - 10:00:00: mapgen_director leader_area stage={stage} area={area} length={length:.1f} t=1.00"


def test_leader_areas_are_listed_per_stage_in_stage_order() -> None:
    result = tm.parse_round([leader_area(1, 70, 900.5), leader_area(0, 12, 400.0), leader_area(0, 12, 400.0)])
    assert [(a.stage, a.area, a.length) for a in result.leader_areas] == [(0, 12, 400.0), (1, 70, 900.5)]


def test_malformed_leader_area_lines_are_skipped_and_counted() -> None:
    bad = [
        "L 01/02/2030 - 10:00:00: mapgen_director leader_area stage=0 area=3 t=1.00",  # no length
        leader_area(0, 3, 1.0).replace("area=3", "area=x"),
        leader_area(-1, 3, 1.0),
        leader_area(0, -3, 1.0),
        leader_area(0, 3, -1.0),
        leader_area(256, 3, 1.0),
    ]
    result = tm.parse_round([*bad, leader_area(0, 3, 1.0)])
    assert result.skipped == len(bad)
    assert len(result.leader_areas) == 1


def test_samples_carry_the_view_direction_and_fire_and_death_events_are_listed() -> None:
    lines = [
        line("pos", "uid=4 team=3 x=1.0 y=2.0 z=3.0 pitch=-12.5 yaw=135.0 t=5.00"),
        line("weapon_fire", "uid=4 team=3 t=6.25"),
        line("death", "uid=9 team=2 t=7.50"),
        line("weapon_fire", "uid=5 team=3 t=8.00"),
    ]
    result = tm.parse_round(lines)
    assert result.skipped == 0
    assert result.samples == [tm.Sample(uid=4, team=3, x=1.0, y=2.0, z=3.0, t=5.0, pitch=-12.5, yaw=135.0)]
    assert result.fires == [tm.PlayerEvent(uid=4, team=3, t=6.25), tm.PlayerEvent(uid=5, team=3, t=8.0)]
    assert result.deaths == [tm.PlayerEvent(uid=9, team=2, t=7.5)]


def test_old_pos_lines_without_angles_read_as_before() -> None:
    result = tm.parse_round([pos(3, 5.0, x=7.0)])
    assert result.skipped == 0
    assert result.samples == [tm.Sample(uid=3, team=2, x=7.0, y=10.0, z=15.0, t=5.0)]
    assert result.samples[0].pitch is None
    assert result.samples[0].yaw is None
    assert result.fires == []
    assert result.deaths == []


def test_the_view_direction_accepts_its_limits() -> None:
    lines = [
        line("pos", "uid=1 team=3 x=0 y=0 z=0 pitch=90 yaw=360 t=1"),
        line("pos", "uid=2 team=3 x=0 y=0 z=0 pitch=-90 yaw=-360 t=1"),
    ]
    result = tm.parse_round(lines)
    assert result.skipped == 0
    assert [(s.pitch, s.yaw) for s in result.samples] == [(90.0, 360.0), (-90.0, -360.0)]


def test_malformed_angles_fire_and_death_lines_are_skipped_and_counted() -> None:
    bad = [
        line("pos", "uid=1 team=3 x=0 y=0 z=0 pitch=90.1 yaw=0 t=1"),
        line("pos", "uid=1 team=3 x=0 y=0 z=0 pitch=0 yaw=360.1 t=1"),
        line("pos", "uid=1 team=3 x=0 y=0 z=0 pitch=0 yaw=-360.1 t=1"),
        line("pos", "uid=1 team=3 x=0 y=0 z=0 pitch=nan yaw=0 t=1"),
        line("pos", "uid=1 team=3 x=0 y=0 z=0 pitch=0 yaw=inf t=1"),
        line("pos", "uid=1 team=3 x=0 y=0 z=0 pitch=0 t=1"),  # yaw missing
        line("pos", "uid=1 team=3 x=0 y=0 z=0 yaw=0 t=1"),  # pitch missing
        line("weapon_fire", "uid=1 team=3"),  # no time
        line("weapon_fire", "uid=x team=3 t=1"),
        line("weapon_fire", "uid=-1 team=3 t=1"),
        line("weapon_fire", "uid=1 team=3 t=-1"),
        line("weapon_fire", "uid=1 team=256 t=1"),
        line("death", "uid=1 team=3 t=nan"),
        line("death", "team=3 t=1"),  # no uid
        line("death", "uid=1.5 team=3 t=1"),
    ]
    result = tm.parse_round([*bad, line("death", "uid=2 team=3 t=1")])
    assert result.skipped == len(bad)
    assert result.samples == []
    assert result.fires == []
    assert result.deaths == [tm.PlayerEvent(uid=2, team=3, t=1.0)]


def test_the_director_leader_has_no_fire_or_death_events() -> None:
    leader = "L 01/02/2030 - 10:00:00: mapgen_director leader uid=7 x=0 y=0 z=0 stage=0 point=0 t=0.00"
    lines = [leader, line("weapon_fire", "uid=7 team=2 t=1"), line("death", "uid=7 team=2 t=2")]
    result = tm.parse_round(lines)
    assert result.fires == []
    assert result.deaths == []
