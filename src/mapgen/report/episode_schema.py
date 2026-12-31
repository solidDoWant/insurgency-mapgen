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
    return isinstance(value, int) and not isinstance(value, bool)


def _is_num(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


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
    for tick in actions:
        _need(
            isinstance(tick, list) and len(tick) == bots and all(_is_int(a) for a in tick),
            "one action per bot per tick",
        )
    heights = record.get("heights")
    if heights is not None:
        _need(
            isinstance(heights, list)
            and len(heights) == len(actions)
            and all(isinstance(h, list) and len(h) == bots and all(_is_num(c) for c in h) for h in heights),
            "heights hold one number per bot for every tick",
        )
    views = record.get("views")
    if views is not None:
        _need(
            isinstance(views, list)
            and len(views) == len(actions)
            and all(isinstance(v, list) and len(v) == 2 and all(_is_num(c) for c in v) for v in views),
            "views hold a yaw and a pitch for every tick",
        )
    seen = record.get("seen")
    if seen is not None:
        _need(
            isinstance(seen, list) and len(seen) == len(actions) and all(s in (0, 1) for s in seen),
            "seen holds 0 or 1 for every tick",
        )
    end = record.get("end")
    if end is not None:
        _need(
            isinstance(end, dict) and _is_int(end.get("tick")) and 0 <= end["tick"] < len(actions),
            "end holds a tick inside the episode",
        )
        _need(end.get("kind") in END_KINDS, "end holds a known kind")
    keyframes = record.get("keyframes")
    _need(isinstance(keyframes, list), "keyframes must be a list")
    for frame in keyframes:
        _need(isinstance(frame, dict) and _is_int(frame.get("tick")), "a keyframe needs a tick")
        _need(0 <= frame["tick"] < len(actions), "a keyframe tick is inside the episode")
        positions = frame.get("positions")
        _need(
            isinstance(positions, list)
            and len(positions) == bots
            and all(isinstance(p, list) and len(p) == 3 and all(_is_num(c) for c in p) for p in positions),
            "a keyframe holds one [x, y, z] per bot",
        )


def validate_full(record: Any, declared_fields: tuple[str, ...]) -> None:
    """Raise `EpisodeSchemaError` unless `record` is well formed and carries exactly `declared_fields` per bot."""
    _need(isinstance(record, dict), "an instrumented record is an object")
    _need(record.get("schema") == FULL_SCHEMA, f"schema must be {FULL_SCHEMA}")
    _need(isinstance(record.get("stage"), str), "stage must be a string")
    _need(record.get("fields") == list(declared_fields), "fields must be the fields the stage declares")
    ticks = record.get("ticks")
    _need(isinstance(ticks, list) and bool(ticks), "ticks must be a non-empty list")
    for tick in ticks:
        _need(isinstance(tick, list) and bool(tick), "a tick holds one object per bot")
        for bot in tick:
            _need(
                isinstance(bot, dict) and set(bot) == set(declared_fields), "a bot carries exactly the declared fields"
            )
    events = record.get("events")
    _need(isinstance(events, list), "events must be a list")
    for event in events:
        _need(isinstance(event, dict) and event.get("type") in EVENT_TYPES, "an event has a known type")
        _need(_is_int(event.get("tick")) and _is_int(event.get("bot")), "an event has a tick and a bot")
    resim = record.get("resim")
    _need(isinstance(resim, dict) and resim.get("status") in RESIM_STATUS, "resim.status is ok or drifted")
    _need(_is_num(resim.get("max_keyframe_error")) and _is_num(resim.get("tolerance")), "resim holds numbers")
