"""Version 2 human traces: full samples, kits, settings and events, read and checked."""

from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from mapgen.sim.trace import TraceError, load_trace, parse, read_trace
from mapgen_trace.record import RoundRecord
from mapgen_trace.v2 import parse_v2 as parse_trace
from mapgen_trace.v2 import round_record

FIXTURES = Path(__file__).parents[1] / "fixtures" / "human_trace"
V2 = FIXTURES / "round_v2.json.gz"
V1 = FIXTURES / "round.json"
D = "d00dd00dd00dd00dd00dd00dd00dd00d"  # the shotgunner's id in the fixture
EVENT_TYPES = {
    "shot",
    "damage",
    "kill",
    "throw",
    "detonate",
    "reload_start",
    "reload_end",
    "round_loaded",
    "resupply",
    "kit_change",
    "objective_active",
    "zone_enter",
    "zone_leave",
    "capture_start",
    "capture_interrupted",
    "capture_end",
    "cache_destroyed",
    "cache_damage",
    "counterattack_start",
    "counterattack_end",
    "round_start",
    "round_end",
}


def document() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(gzip.decompress(V2.read_bytes()))
    return loaded


def refused(doc: object) -> str:
    with pytest.raises(TraceError) as caught:
        parse(doc)
    return str(caught.value)


def test_v2_fixture_reads_to_the_round_record_of_its_paths() -> None:
    # The fixture's builder describes the paths: A runs +x at 40 units/s from x=100 over 0..12 s,
    # bot B runs -x at 20 units/s from x=500 over 2.5..11 s, D stands at the origin over 15..20 s.
    # Objective 0 is captured at 8 s and the cache of objective 1 destroyed at 19.5 s.
    expected = RoundRecord(
        cells=((100.0, 200.0), (300.0, 200.0), (500.0, 200.0), (450.0, 200.0), (350.0, 200.0), (0.0, 0.0), (0.0, 0.0)),
        lives=(10.0, 10.0, 15.0),
        kills=((330.0, 200.0), (580.0, 200.0)),
        objective_seconds=(8.0, 11.5),
        censored_seconds=None,
    )
    assert read_trace(V2) == expected


def test_v2_fixture_exposes_samples_kits_settings_and_every_event_type() -> None:
    trace = load_trace(V2)
    assert {event.type for event in trace.events} == EVENT_TYPES
    rifleman, bot, shotgunner = trace.players
    assert bot.bot
    assert len(bot.lives[0].samples) == 8.5 * 8 + 1
    assert len(rifleman.lives[0].samples) == 12 * 16 + 1
    assert rifleman.lives[0].kit.explosives == (("weapon_m18", 1), ("weapon_m67", 2))
    assert {s.weapon for s in shotgunner.lives[0].samples} == {"weapon_toz"}
    assert bot.lives[0].kit.secondary == ""
    assert [life.died for player in trace.players for life in player.lives] == [True, True, False]
    assert shotgunner.lives[0].mags[0] == (15.0, ())
    assert {e.kind for e in trace.events if e.type == "reload_start"} == {"tactical", "empty"}
    pellets = [e.pellets for e in trace.events if e.type == "shot" and e.pellets]
    assert pellets == [((9.0, 1.0), (10.5, -0.5), (11.0, 0.5), (9.5, 0.0))]
    assert dict(trace.settings.cvars)["sm_firesupport_team_damage_scale"] == "1.0"
    assert trace.settings.theater.sha256 == "ab" * 32


def test_v2_reads_the_same_plain_or_gzipped(tmp_path: Path) -> None:
    plain = tmp_path / "round.trace.json"
    plain.write_text(json.dumps(document()))
    assert read_trace(plain) == read_trace(V2)
    assert load_trace(plain) == load_trace(V2)


def test_v1_fixture_still_reads() -> None:
    assert read_trace(V1).censored_seconds == 12.0


IDENTITY_KEYS = ["name", "steamid", "steam_id", "SteamID64", "ip", "ip_address", "player_name"]
PLACES: list[tuple[str | int, ...]] = [
    (),
    ("settings",),
    ("settings", "theater"),
    ("settings", "cvars"),
    ("players", 0),
    ("players", 0, "lives", 0),
    ("players", 0, "lives", 0, "kit"),
    ("players", 0, "lives", 0, "kit", "explosives"),
    ("events", 4),
    ("events", 26, "kit"),
]


# The theater's own `name` field is the one place the format uses that key.
@pytest.mark.parametrize(
    ("key", "where"),
    [(key, where) for key in IDENTITY_KEYS for where in PLACES if (key, where) != ("name", ("settings", "theater"))],
)
def test_identity_key_is_refused_at_any_depth(key: str, where: tuple[str | int, ...]) -> None:
    doc = document()
    target: Any = doc
    for step in where:
        target = target[step]
    target[key] = 1  # a value every place accepts, so only the key is wrong
    assert f"unknown field {key!r}" in refused(doc)


@pytest.mark.parametrize(
    "value", ["STEAM_0:1:12345", "[U:1:24691]", "76561198000000000", "203.0.113.7", "connected from 10.0.0.1:27015"]
)
def test_identity_value_is_refused_without_repeating_it(value: str) -> None:
    doc = document()
    doc["settings"]["cvars"]["mp_cp_note"] = value
    message = refused(doc)
    assert "settings.cvars.mp_cp_note" in message
    assert value not in message


def test_a_sliding_stance_sample_reads() -> None:
    doc = copy.deepcopy(document())
    doc["players"][0]["lives"][0]["samples"][3][8] = 3
    assert parse_trace(doc).players[0].lives[0].samples[3].stance == 3


def with_ladder_and_jump() -> dict[str, Any]:
    doc = copy.deepcopy(document())
    doc["players"][0]["lives"][0]["samples"][3][8] = 4
    at = next(i for i, e in enumerate(doc["events"]) if e["type"] == "throw")
    doc["events"].insert(at, {"t": 8.1, "type": "jump", "player": doc["players"][0]["id"], "pos": [1.0, 2.0, 3.0]})
    return doc


def test_ladder_stance_and_jump_event_read() -> None:
    trace = parse_trace(with_ladder_and_jump())
    assert any(e.type == "jump" and e.pos == (1.0, 2.0, 3.0) for e in trace.events)
    assert trace.players[0].lives[0].samples[3].stance == 4


def test_jump_without_pos_is_refused_with_its_path() -> None:
    doc = with_ladder_and_jump()
    at = next(i for i, e in enumerate(doc["events"]) if e["type"] == "jump")
    del doc["events"][at]["pos"]
    assert refused(doc).startswith(f"events[{at}]")
    assert "pos" in refused(doc)


def test_theater_name_is_not_an_identity() -> None:
    assert load_trace(V2).settings.theater.name == "fixture_theater"


@pytest.mark.parametrize("version", [0, 3, "2", True])
def test_wrong_version_is_refused(version: object) -> None:
    doc = document()
    doc["version"] = version
    assert refused(doc).startswith("version:")


@pytest.mark.parametrize(
    ("path", "value", "field"),
    [
        (("rate_hz",), 15.9, "rate_hz"),
        (("rate_hz",), 128.5, "rate_hz"),
        (("bot_rate_hz",), -1, "bot_rate_hz"),
        (("bot_rate_hz",), 17, "bot_rate_hz"),
        (("bot_rate_hz",), 8.5, "bot_rate_hz"),
        (("stages",), 0, "stages"),
        (("stages",), 65, "stages"),
        (("players", 0, "team"), 4, "players[0].team"),
        (("players", 0, "lives", 0, "samples", 3, 8), 5, "players[0].lives[0].samples[3] stance"),
        (("players", 0, "lives", 0, "samples", 3, 9), -2, "players[0].lives[0].samples[3] lean"),
        (("players", 0, "lives", 0, "samples", 3, 11), 16, "players[0].lives[0].samples[3] buttons"),
        (("players", 0, "lives", 0, "samples", 3, 14), 101, "players[0].lives[0].samples[3] health"),
        (("players", 0, "lives", 0, "samples", 3, 3), 180.5, "players[0].lives[0].samples[3] yaw"),
        (("players", 0, "lives", 0, "samples", 3, 0), float("nan"), "players[0].lives[0].samples[3] x"),
        (("players", 0, "lives", 0, "mags", 2, 1, 0), -1, "players[0].lives[0].mags[2][1][0]"),
        (("events", 3, "attackers_alive"), 129, "events[3].attackers_alive"),
        (("events", 4, "spread"), -0.1, "events[4].spread"),
        (("events", 1, "stage"), 2, "events[1].stage"),
        (("events", 6, "kind"), "partial", "events[6].kind"),
        (("events", 5, "hitgroup"), 8, "events[5].hitgroup"),
        (("events", 32, "reason"), "objectives_done", "events[32].reason"),
        (("players", 0, "lives", 0, "samples", 3, 13), -2, "players[0].lives[0].samples[3] clip"),
        (("players", 0, "lives", 0, "samples", 3, 12), 3, "players[0].lives[0].samples[3] weapon"),
        (("players", 0, "lives", 0, "died"), 1, "players[0].lives[0].died"),
        (("players", 0, "lives", 0, "kit", "armor"), None, "players[0].lives[0].kit.armor"),
        (("settings", "tickrate"), 64.5, "settings.tickrate"),
        (("events", 32, "t"), 20.5, "events[32].t"),
    ],
)
def test_out_of_range_value_is_refused_with_its_path(path: tuple[str | int, ...], value: object, field: str) -> None:
    doc = copy.deepcopy(document())
    target: Any = doc
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    assert refused(doc).startswith(field + ":")


@pytest.mark.parametrize(("players", "ok"), [(128, True), (129, False)])
def test_player_count_limit(players: int, ok: bool) -> None:
    doc = document()
    base = doc["players"][2]
    doc["players"] = doc["players"][:2] + [{**base, "id": f"{n:032x}", "lives": []} for n in range(players - 2)]
    doc["events"] = [e for e in doc["events"] if D not in e.values()]
    if ok:
        parse(doc)
    else:
        assert refused(doc).startswith("players:")


def test_unknown_event_type_is_refused_with_its_path() -> None:
    doc = document()
    doc["events"][7]["type"] = "chat"
    assert refused(doc).startswith("events[7].type:")


def test_unknown_event_field_is_refused() -> None:
    doc = document()
    doc["events"][4]["text"] = "gg"
    assert refused(doc).startswith("events[4]: unknown field 'text'")


def test_cvar_outside_the_recorded_prefixes_is_refused() -> None:
    doc = document()
    doc["settings"]["cvars"]["sv_password"] = "secret"
    message = refused(doc)
    assert message.startswith("settings.cvars:")
    assert "secret" not in message


def test_events_out_of_time_order_are_refused() -> None:
    doc = document()
    doc["events"][10]["t"] = 1.0
    assert refused(doc).startswith("events[10].t:")


def test_event_naming_an_unknown_player_is_refused() -> None:
    doc = document()
    doc["events"][4]["player"] = "f" * 32
    assert refused(doc).startswith("events[4].player: no such player")


def test_bot_samples_beyond_the_bot_rate_are_refused() -> None:
    doc = document()
    bot = doc["players"][1]["lives"][0]
    bot["samples"].append(bot["samples"][-1])
    assert refused(doc).startswith("players[1].lives[0].samples:")


def test_reading_twice_gives_equal_traces() -> None:
    assert load_trace(V2) == load_trace(V2)


def test_load_trace_refuses_version_1() -> None:
    with pytest.raises(TraceError, match="version"):
        load_trace(V1)


def test_truncated_gzip_names_the_path(tmp_path: Path) -> None:
    bad = tmp_path / "cut.trace.json.gz"
    bad.write_bytes(V2.read_bytes()[:100])
    with pytest.raises(TraceError, match=r"cut\.trace\.json\.gz"):
        read_trace(bad)


def test_the_documented_example_reads() -> None:
    doc_text = (Path(__file__).parents[2] / "docs" / "dev" / "human-trace.md").read_text()
    example = doc_text.split("## Example", 1)[1].split("```json", 1)[1].split("```", 1)[0]
    assert len(parse(json.loads(example)).cells) == 1


def with_grenade_events() -> dict[str, Any]:
    """The fixture plus a rack, a pin pull, a cancelled throw and a cooked throw, kept in time order."""
    doc = copy.deepcopy(document())
    a = doc["players"][0]["id"]
    at = next(i for i, e in enumerate(doc["events"]) if e["type"] == "throw")
    extra = [
        {"t": 8.5, "type": "rack", "player": a, "weapon": "weapon_m4a1"},
        {"t": 8.6, "type": "pin_pulled", "player": a, "weapon": "weapon_m67"},
        {"t": 8.8, "type": "throw_cancelled", "player": a, "weapon": "weapon_m67"},
    ]
    doc["events"][at:at] = extra
    doc["events"][at + 3]["cooked"] = 2.5
    return doc


def test_new_grenade_events_and_cooked_read() -> None:
    trace = parse_trace(with_grenade_events())
    by_type = {e.type: e for e in trace.events if e.type in {"rack", "pin_pulled", "throw_cancelled", "throw"}}
    assert by_type["rack"].weapon == "weapon_m4a1"
    assert by_type["pin_pulled"].weapon == "weapon_m67"
    assert by_type["throw_cancelled"].player == trace.players[0].id
    assert by_type["throw"].cooked == 2.5


def test_throw_without_cooked_reads_as_zero() -> None:
    throws = [e for e in load_trace(V2).events if e.type == "throw"]
    assert throws
    assert all(e.cooked == 0.0 for e in throws)


@pytest.mark.parametrize("kind", ["rack", "pin_pulled", "throw_cancelled"])
def test_new_event_without_weapon_is_refused_with_its_path(kind: str) -> None:
    doc = with_grenade_events()
    event = next(e for e in doc["events"] if e["type"] == kind)
    del event["weapon"]
    assert refused(doc).startswith("events[")
    assert "weapon" in refused(doc)


@pytest.mark.parametrize(("cooked", "ok"), [(0, True), (10, True), (-0.1, False), (10.1, False)])
def test_cooked_bounds(cooked: float, ok: bool) -> None:
    doc = with_grenade_events()
    at = next(i for i, e in enumerate(doc["events"]) if e["type"] == "throw")
    doc["events"][at]["cooked"] = cooked
    if ok:
        parse(doc)
    else:
        assert refused(doc).startswith(f"events[{at}].cooked:")


def test_dropped_throw_reads_without_dir_and_defaults_to_false() -> None:
    doc = with_grenade_events()
    at = next(i for i, e in enumerate(doc["events"]) if e["type"] == "throw")
    doc["events"][at]["dropped"] = True
    del doc["events"][at]["dir"]
    throws = [e for e in parse_trace(doc).events if e.type == "throw"]
    assert throws[0].dropped is True
    assert throws[0].dir is None
    assert all(e.dropped is False for e in load_trace(V2).events if e.type == "throw")


def test_throw_without_dir_is_refused_unless_dropped() -> None:
    doc = with_grenade_events()
    at = next(i for i, e in enumerate(doc["events"]) if e["type"] == "throw")
    del doc["events"][at]["dir"]
    assert refused(doc).startswith(f"events[{at}].dir:")


@pytest.mark.parametrize("value", [1, "true", None])
def test_non_boolean_dropped_is_refused_with_its_path(value: object) -> None:
    doc = with_grenade_events()
    at = next(i for i, e in enumerate(doc["events"]) if e["type"] == "throw")
    doc["events"][at]["dropped"] = value
    assert refused(doc).startswith(f"events[{at}].dropped:")


def with_item_and_misc_events() -> dict[str, Any]:
    """The fixture plus the item, door, break, fire support, fire mode and bipod events."""
    doc = copy.deepcopy(document())
    a = doc["players"][0]["id"]
    at = next(i for i, e in enumerate(doc["events"]) if e["type"] == "throw")
    doc["events"][at:at] = [
        {"t": 8.1, "type": "drop", "player": a, "item": "weapon_m9", "pos": [1.0, 2.0, 3.0], "clip": 7},
        {"t": 8.1, "type": "drop", "player": a, "item": "item_kevlar", "pos": [1.0, 2.0, 3.0]},
        {"t": 8.2, "type": "pickup", "player": a, "item": "weapon_m9", "clip": 0, "replaced": "weapon_makarov"},
        {"t": 8.2, "type": "pickup", "player": a, "item": "item_kevlar", "clip": 0},
        {"t": 8.3, "type": "door", "entity": 11, "state": "open"},
        {"t": 8.3, "type": "door", "entity": 11, "state": "closed", "player": a},
        {"t": 8.4, "type": "break", "entity": 12, "class": "func_breakable"},
        {
            "t": 8.4,
            "type": "break",
            "entity": 13,
            "class": "func_breakable",
            "player": a,
            "weapon": "weapon_m4a1",
        },
        {"t": 8.5, "type": "fire_support_call", "player": a, "kind": "mortar", "target": [5.0, 6.0, 7.0]},
        {"t": 8.5, "type": "fire_support_impact", "kind": "mortar", "pos": [5.0, 6.0, 7.0]},
        {"t": 8.5, "type": "fire_mode", "player": a, "weapon": "weapon_m4a1", "mode": "burst"},
        {"t": 8.5, "type": "bipod", "player": a, "weapon": "weapon_m249", "deployed": True},
    ]
    return doc


def test_item_door_break_support_mode_and_bipod_events_read() -> None:
    events = {(e.type, e.player is None): e for e in parse_trace(with_item_and_misc_events()).events}
    assert events[("drop", False)].item in {"weapon_m9", "item_kevlar"}
    assert events[("pickup", False)].replaced in {None, "weapon_makarov"}
    assert events[("door", True)].state == "open"
    assert events[("break", False)].klass == "func_breakable"
    assert events[("fire_support_call", False)].kind == "mortar"
    assert events[("fire_mode", False)].mode == "burst"
    assert events[("bipod", False)].deployed is True


@pytest.mark.parametrize(
    ("kind", "field", "value"),
    [
        ("drop", "pos", None),
        ("drop", "clip", -1),
        ("pickup", "clip", None),
        ("pickup", "clip", -1),
        ("door", "state", "ajar"),
        ("door", "entity", "door_1"),
        ("door", "entity", -1),
        ("fire_mode", "mode", "single"),
        ("bipod", "deployed", 1),
        ("break", "class", None),
    ],
)
def test_bad_item_or_misc_event_field_is_refused_with_its_path(kind: str, field: str, value: object) -> None:
    doc = with_item_and_misc_events()
    at = next(i for i, e in enumerate(doc["events"]) if e["type"] == kind)
    if value is None and field in {"pos", "clip"} and kind in {"drop", "pickup"}:
        del doc["events"][at][field]
    else:
        doc["events"][at][field] = value
    assert refused(doc).startswith(f"events[{at}]")
    assert field in refused(doc)


def test_round_time_cvars_are_recorded() -> None:
    doc = document()
    doc["settings"]["cvars"].update({"mp_roundtime": "900", "mp_timer_preround": "5"})
    cvars = dict(parse_trace(doc).settings.cvars)
    assert cvars["mp_roundtime"] == "900"
    assert cvars["mp_timer_preround"] == "5"


def with_timer_blind_and_light_events() -> dict[str, Any]:
    doc = copy.deepcopy(document())
    a = doc["players"][0]["id"]
    doc["events"][1:1] = [
        {"t": 0.0, "type": "round_timer", "deadline": 900.0},
        {"t": 0.0, "type": "door", "entity": 11, "state": "open", "hammer": 4021},
        {"t": 0.0, "type": "break", "entity": 12, "class": "func_breakable", "hammer": 77},
        {"t": 0.0, "type": "blinded", "player": a, "hold": 1.5, "fade": 3.0, "alpha": 200, "source": "weapon_m18"},
        {"t": 0.0, "type": "blinded", "player": a, "hold": 0.0, "fade": 0.5, "alpha": 0},
        {"t": 0.0, "type": "light", "player": a, "weapon": "weapon_m4a1", "kind": "laser", "on": True},
        {"t": 0.0, "type": "nvg", "player": a, "on": False},
    ]
    return doc


def test_timer_hammer_blinded_light_and_nvg_events_read() -> None:
    events = parse_trace(with_timer_blind_and_light_events()).events
    by_type = {e.type: e for e in events if e.type in {"round_timer", "door", "break", "light", "nvg"}}
    assert by_type["round_timer"].deadline == 900.0
    assert by_type["door"].hammer == 4021
    assert by_type["break"].hammer == 77
    assert (by_type["light"].kind, by_type["light"].on) == ("laser", True)
    assert by_type["nvg"].on is False
    blinded = [e for e in events if e.type == "blinded" and e.t == 0.0]
    assert [(e.hold, e.fade, e.alpha) for e in blinded] == [(1.5, 3.0, 200), (0.0, 0.5, 0)]
    assert [getattr(e, "source", None) for e in blinded] == ["weapon_m18", None]


@pytest.mark.parametrize(
    ("kind", "field", "value"),
    [
        ("round_timer", "deadline", -1.0),
        ("round_timer", "deadline", "900"),
        ("round_timer", "deadline", 1e9),
        ("door", "hammer", -1),
        ("door", "hammer", "4021"),
        ("break", "hammer", 1.5),
        ("blinded", "hold", -0.1),
        ("blinded", "fade", "long"),
        ("blinded", "alpha", 256),
        ("blinded", "alpha", -1),
        ("blinded", "source", 5),
        ("light", "kind", "torch"),
        ("light", "on", 1),
        ("light", "weapon", None),
        ("nvg", "on", "yes"),
    ],
)
def test_bad_timer_hammer_blinded_light_or_nvg_field_is_refused_with_its_path(
    kind: str, field: str, value: object
) -> None:
    doc = with_timer_blind_and_light_events()
    at = next(i for i, e in enumerate(doc["events"]) if e["type"] == kind and field in e)
    doc["events"][at][field] = value
    message = refused(doc)
    assert message.startswith(f"events[{at}].{field}")


@pytest.mark.parametrize("kind", ["round_timer", "blinded", "light", "nvg"])
def test_a_required_field_of_a_new_event_is_refused_when_missing(kind: str) -> None:
    doc = with_timer_blind_and_light_events()
    at = next(i for i, e in enumerate(doc["events"]) if e["type"] == kind)
    del doc["events"][at]["deadline" if kind == "round_timer" else "on" if kind != "blinded" else "alpha"]
    assert refused(doc).startswith(f"events[{at}]")


def test_times_are_measured_from_the_round_start_event_not_the_freeze() -> None:
    # The fixture's paths start at t=0; moving round_start to 2 s puts 2 s of freeze before it.
    # Objectives are taken at 8 s and 19.5 s, so they last 6 s and 11.5 s from the round start,
    # and a life counts 5-second steps from the round start (the bot and the shotgunner get one each).
    doc = copy.deepcopy(document())
    doc["events"][0]["t"] = 2.0
    doc["events"].sort(key=lambda e: e["t"])
    record = round_record(parse_trace(doc))
    assert record.objective_seconds == (6.0, 11.5)
    assert record.lives == (5.0, 5.0, 15.0)
    assert record.censored_seconds is None


def test_cache_damage_reads_its_fields_a_null_or_missing_attacker_and_an_empty_weapon() -> None:
    doc = document()
    damaged = [e for e in doc["events"] if e["type"] == "cache_damage"]
    del damaged[1]["attacker"]
    del damaged[1]["health"]
    events = [e for e in parse_trace(doc).events if e.type == "cache_damage"]
    assert [(e.stage, e.amount, e.weapon, e.attacker, e.health) for e in events] == [
        (1, 150.5, "weapon_m67", D, 180),
        (1, 40.0, "", None, None),
    ]


def test_cache_damaged_reads_with_the_values_of_cache_damage() -> None:
    doc = document()
    expected = [e for e in parse_trace(doc).events if e.type == "cache_damage"]
    for event in doc["events"]:
        if event["type"] == "cache_damage":
            event["type"] = "cache_damaged"
    events = parse_trace(doc).events
    assert [e for e in events if e.type == "cache_damage"] == expected
    assert len(expected) == 2
    assert [e for e in events if e.type == "cache_damaged"] == []


def test_cache_damaged_names_the_attacker_in_by() -> None:
    doc = document()
    doc["events"] = [e for e in doc["events"] if e["type"] != "cache_damage"]
    doc["events"].append(
        {"amount": 200.0, "by": D, "stage": 0, "t": 19.5, "type": "cache_damaged", "weapon": "rocket_rpg7"}
    )
    doc["events"].sort(key=lambda e: e["t"])
    events = [e for e in parse_trace(doc).events if e.type == "cache_damage"]
    assert [(e.stage, e.amount, e.weapon, e.attacker, e.health) for e in events] == [(0, 200.0, "rocket_rpg7", D, None)]


def test_cache_damaged_refuses_an_unknown_player_in_by_like_an_unknown_attacker() -> None:
    doc = document()
    next(e for e in doc["events"] if e["type"] == "cache_damage")["attacker"] = "f" * 32
    expected = refused(doc)
    doc = document()
    for event in doc["events"]:
        if event["type"] == "cache_damage":
            event["type"] = "cache_damaged"
            event["by"] = event.pop("attacker")
    next(e for e in doc["events"] if e["type"] == "cache_damaged")["by"] = "f" * 32
    assert refused(doc) == expected


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("stage", 2),
        ("stage", -1),
        ("amount", -1.0),
        ("amount", "5"),
        ("weapon", 3),
        ("attacker", "f" * 32),
        ("health", -1),
        ("health", 1.5),
    ],
)
def test_cache_damage_refuses_bad_values(field: str, value: object) -> None:
    doc = document()
    next(e for e in doc["events"] if e["type"] == "cache_damage")[field] = value
    assert "events[" in refused(doc)


def test_cache_damage_health_accepts_a_whole_number_float_and_refuses_a_fraction() -> None:
    doc = document()
    event = next(e for e in doc["events"] if e["type"] == "cache_damage")
    event["health"] = 140.0
    damage = next(e for e in parse_trace(doc).events if e.type == "cache_damage")
    assert damage.health == 140
    event["health"] = 140.5
    assert "events[" in refused(doc)


def test_cache_damage_amount_accepts_the_largest_damage() -> None:
    doc = document()
    next(e for e in doc["events"] if e["type"] == "cache_damage")["amount"] = 100_000.0
    assert next(e.amount for e in parse_trace(doc).events if e.type == "cache_damage") == 100_000.0


@pytest.mark.parametrize("amount", [141_031, 5e9])
def test_damage_amount_accepts_raw_damage_before_health_clamping(amount: float) -> None:
    doc = document()
    next(e for e in doc["events"] if e["type"] == "damage")["amount"] = amount
    assert next(e.amount for e in parse_trace(doc).events if e.type == "damage") == amount


@pytest.mark.parametrize("amount", [-0.5, float("inf")])
def test_damage_amount_refuses_negative_and_infinite(amount: float) -> None:
    doc = document()
    next(e for e in doc["events"] if e["type"] == "damage")["amount"] = amount
    assert "events[" in refused(doc)


def test_trace_without_cache_damage_still_reads() -> None:
    doc = document()
    doc["events"] = [e for e in doc["events"] if e["type"] != "cache_damage"]
    events = parse_trace(doc).events
    assert events
    assert not any(e.type == "cache_damage" for e in events)


def test_cache_destroyed_accepts_an_empty_weapon() -> None:
    doc = document()
    destroyed = next(e for e in doc["events"] if e["type"] == "cache_destroyed")
    destroyed["weapon"] = ""
    events = [e for e in parse_trace(doc).events if e.type == "cache_destroyed"]
    assert [e.weapon for e in events] == [""]
