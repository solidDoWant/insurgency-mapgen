"""The schemas of an exam episode: the light record the trainer writes and the instrumented output of a re-run.

**Light record** (`replays/step-N.episode-K.light.json`, schema `episode-light/1`): just enough to re-run the
episode exactly. `seed`, `episode` (its index in the exam batch), `checkpoint_step`, `commit`, `dt` (seconds
per tick), `bots` (how many), `actions` (one list per tick, one integer per bot: the action the policy chose)
and `keyframes` (about one per second: `tick` and one `[x, y, z]` per bot, to check a re-run against)
and, when present, `heights` (one `[z, ...]` per bot for every tick), `views` (the learner's `[yaw, pitch]` in
degrees for every tick), `seen` (1 for every tick the target is in the learner's sight) and `end` (`tick`,
the frame the episode ended at, and `kind`, `goal` when the bot reached its goal reward and `time` when the
time limit ended it; the bots are frozen after a `goal` end). A
record of 60 ticks of 4 bots is about 0.5 KB of actions and 1 KB of keyframes before compression, so a
checkpoint with 8 exam episodes holds about 12 KB, and writing it adds no measurable time to an exam.

**Instrumented output** (`replays/step-N.episode-K.full.json`, schema `episode-full/1`): the re-run with the
recorded actions forced. `stage` names the curriculum stage, `fields` lists the per-bot fields the stage
declares and `ticks` holds, for each tick, one object per bot with exactly those fields. `events` lists
shots, hits, kills, deaths, reloads and captures. `resim` holds `status` (`ok` or `drifted`),
`max_keyframe_error` and `tolerance`, in Hammer units: past the tolerance the page says so instead of showing
the replay. The results are cached per (checkpoint, episode) in the run folder.

A light record whose checkpoint is no longer in `checkpoints/` cannot be rebuilt; the page says so.
"""

from __future__ import annotations

from typing import Any, Final

LIGHT_SCHEMA: Final = "episode-light/1"
FULL_SCHEMA: Final = "episode-full/1"
END_KINDS: Final = ("goal", "time")
EVENT_TYPES: Final = ("shot", "hit", "kill", "death", "reload", "switch", "capture")
RESIM_STATUS: Final = ("ok", "drifted")
_END_KINDS_SET: Final = frozenset(END_KINDS)
_EVENT_TYPES_SET: Final = frozenset(EVENT_TYPES)
_RESIM_STATUS_SET: Final = frozenset(RESIM_STATUS)
# The fields of a full record that `mapgen.sim.core_replays` writes, under the stage names "core-levelN".
CORE_FIELDS: Final = ("position", "speed", "stance", "lean", "health", "magazine", "reserve", "alive", "aim")
# Extended core fields including L1 directive utility kind and pickup order status.
CORE_UTILITY_FIELDS: Final = (*CORE_FIELDS, "directive_utility", "pickup_order")
# Replays exported before `lean` was recorded carry these fields; the player still accepts them.
CORE_LEGACY_FIELDS: Final = ("position", "speed", "stance", "health", "magazine", "reserve", "alive", "aim")


class EpisodeSchemaError(ValueError):
    """A record that does not follow its schema."""


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise EpisodeSchemaError(message)


def _is_int(value: object) -> bool:
    return type(value) is int or (isinstance(value, int) and not isinstance(value, bool))


def _is_num(value: object) -> bool:
    return (
        type(value) is float or type(value) is int or (isinstance(value, int | float) and not isinstance(value, bool))
    )


def _validate_num_matrix(rows: Any, expected_rows: int, expected_cols: int, message: str) -> None:
    _need(isinstance(rows, list) and len(rows) == expected_rows, message)
    for row in rows:
        if (
            type(row) is not list
            or len(row) != expected_cols
            or not all(type(c) is float or type(c) is int for c in row)
        ):
            _need(isinstance(row, list) and len(row) == expected_cols and all(_is_num(c) for c in row), message)


def validate_light(record: Any) -> None:
    """Raise `EpisodeSchemaError` unless `record` is a well-formed light record."""
    _need(isinstance(record, dict), "a light record is an object")
    _need(record.get("schema") == LIGHT_SCHEMA, f"schema must be {LIGHT_SCHEMA}")
    for key in ("seed", "checkpoint_step", "bots"):
        _need(_is_int(record.get(key)), f"{key} must be an integer")
    _need(isinstance(record.get("commit"), str) and bool(record["commit"]), "commit must be a string")
    _need(_is_num(record.get("dt")) and record["dt"] > 0, "dt must be a positive number")
    bots = record["bots"]
    actions = record.get("actions")
    _need(isinstance(actions, list) and bool(actions), "actions must be a non-empty list")
    n_actions = len(actions)
    for tick in actions:
        if type(tick) is not list or len(tick) != bots or not all(type(a) is int for a in tick):
            _need(
                isinstance(tick, list) and len(tick) == bots and all(_is_int(a) for a in tick),
                "one action per bot per tick",
            )
    heights = record.get("heights")
    if heights is not None:
        _validate_num_matrix(heights, n_actions, bots, "heights hold one number per bot for every tick")
    views = record.get("views")
    if views is not None:
        _validate_num_matrix(views, n_actions, 2, "views hold a yaw and a pitch for every tick")
    seen = record.get("seen")
    if seen is not None:
        _need(
            isinstance(seen, list) and len(seen) == n_actions and all(s in (0, 1) for s in seen),
            "seen holds 0 or 1 for every tick",
        )
    end = record.get("end")
    if end is not None:
        _need(
            isinstance(end, dict) and _is_int(end.get("tick")) and 0 <= end["tick"] < n_actions,
            "end holds a tick inside the episode",
        )
        _need(end.get("kind") in _END_KINDS_SET, "end holds a known kind")
    keyframes = record.get("keyframes")
    _need(isinstance(keyframes, list), "keyframes must be a list")
    for frame in keyframes:
        _need(isinstance(frame, dict) and _is_int(frame.get("tick")), "a keyframe needs a tick")
        _need(0 <= frame["tick"] < n_actions, "a keyframe tick is inside the episode")
        _validate_num_matrix(frame.get("positions"), bots, 3, "a keyframe holds one [x, y, z] per bot")


def validate_full(record: Any, declared_fields: tuple[str, ...]) -> None:
    """Raise `EpisodeSchemaError` unless `record` is well formed and carries exactly `declared_fields` per bot."""
    _need(isinstance(record, dict), "an instrumented record is an object")
    _need(record.get("schema") == FULL_SCHEMA, f"schema must be {FULL_SCHEMA}")
    _need(isinstance(record.get("stage"), str), "stage must be a string")
    _need(record.get("fields") == list(declared_fields), "fields must be the fields the stage declares")
    ticks = record.get("ticks")
    _need(isinstance(ticks, list) and bool(ticks), "ticks must be a non-empty list")
    expected_keys = frozenset(declared_fields)
    for tick in ticks:
        if type(tick) is not list or not tick:
            _need(isinstance(tick, list) and bool(tick), "a tick holds one object per bot")
        for bot in tick:
            if type(bot) is not dict or bot.keys() != expected_keys:
                _need(
                    isinstance(bot, dict) and bot.keys() == expected_keys,
                    "a bot carries exactly the declared fields",
                )
    events = record.get("events")
    _need(isinstance(events, list), "events must be a list")
    for event in events:
        if type(event) is not dict or event.get("type") not in _EVENT_TYPES_SET:
            _need(isinstance(event, dict) and event.get("type") in _EVENT_TYPES_SET, "an event has a known type")
        tick_val, bot_val = event.get("tick"), event.get("bot")
        if type(tick_val) is not int or type(bot_val) is not int:
            _need(_is_int(tick_val) and _is_int(bot_val), "an event has a tick and a bot")
    resim = record.get("resim")
    _need(isinstance(resim, dict) and resim.get("status") in _RESIM_STATUS_SET, "resim.status is ok or drifted")
    _need(_is_num(resim.get("max_keyframe_error")) and _is_num(resim.get("tolerance")), "resim holds numbers")
