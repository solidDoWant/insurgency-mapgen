"""Centralized UI copy for the replay player, 3D map viewer, run overview, and core run pages.

Python reads strings directly by key; browser scripts receive their subset as a JSON block emitted by
`block(...)` and read via `ui.js`. `{name}` placeholders are interpolated by `str.format` in Python and
`UI.fill` in JS. Keys are part of the internal contract—keep keys stable when editing copy.

Import as `from mapgen.report import copy as texts` to avoid shadowing the stdlib `copy` module.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Final, NamedTuple

# ---- Every page ----

LIVE_JS: Final = {
    "updated": "Dashboard updated. ",
    "reload": "Reload",
    "stale": "New data available. Reload to update (clears selection).",
    "failed": "Update failed — retrying.",
    "no_data": "No data yet.",
    "range": "min {low}, max {high}",
    "plateau": "{stage} plateau",
    "values": "Values",
    "step": "step",
    "missing": "Missing metrics: {names}",
}

# ---- Run overview and run/level switcher ----

NOT_CHECKED: Final = "not checked"
RUNS: Final = {
    "bar": "Runs and levels",
    "runs": "Runs",
    "levels": "Levels",
    "run": "Run: {name}",
    "level": "Level:",
    "all_runs": "All runs",
    "all_levels": "All levels",
    "brand": "Training",
    "none": "No runs yet.",
    "note": "Each level is a separate stage — scores are not comparable across columns.",
    "more": "{count} more runs",
    "measure": "Metric",
    "no_run": "no run",
    "unreadable": "unreadable",
    "found": "{count} found",
    "none_found": "none found",
    "none_of_these": "none",
    "gate_score": "{name} (gate {score})",
}
# Non-exam summary rows in the run comparison matrix.
RUN_ROWS: Final = {
    "state": "State",
    "step": "Step",
    "exam": "Exam",
    "best": "Best checkpoint",
    "regressions": "Regressions",
    "stalled": "Stalled metrics",
    "collisions": "Collisions",
}
EXAM_VERDICTS: Final = {True: "passed", False: "not passed", None: "no verdict"}

# ---- Live panels: progress and metrics ----

PROGRESS_ROWS: Final = {
    "state": "Status",
    "resumes": "Resumed",
    "phase": "Phase",
    "step": "Step",
    "eta": "ETA",
    "episodes_per_minute": "Episodes / min",
    "wall": "Wall time",
    "device": "Device",
    "seen": "Last activity",
}
PROGRESS_TITLE: Final = "Training progress"
PROGRESS_METRICS_LINK: Final = "Explore all metrics"
METRICS_TITLE: Final = "Metrics"
METRICS_NOTE: Final = "Select metrics to plot. Shaded bands mark stage plateaus."
METRICS_SMOOTHING: Final = "Smoothing"
METRICS_POINTS: Final = "points"

# ---- Core run pages ----

# Exam score labels keyed by `exams.json` field name.
EXAM_SCORES: Final = {
    "mean_reward": "Mean episode reward",
    "lives_ratio": "Lives ratio",
    "elo": "Elo",
    "kills_per_attacker": "Kills per attacker",
    "kills_per_episode": "Kills per episode",
    "deaths_per_attacker": "Deaths per attacker",
    "deaths_per_episode": "Deaths per episode",
    "damage_per_attacker": "Damage dealt per attacker",
    "damage_dealt_per_episode": "Damage dealt per episode",
    "damage_taken_per_attacker": "Damage taken per attacker",
    "team_kills_per_episode": "Team kills per episode",
    "objectives_per_round": "Objectives per round",
    "win_rate": "Round win rate",
    "directive_progress_u": "Objective progress (units)",
    "frags_thrown_per_episode": "Frags thrown per episode",
    "cache_damage_per_episode": "Cache damage per episode",
    "target_route_angle_deg": "Target route angle",
    "directive_move_progress_u": "Directive move progress (units)",
    "directive_move_angle_deg": "Directive move angle",
    "directive_watch_yaw_error_deg": "Directive watch yaw error",
    "utility_exact_compliance_rate": "Utility exact compliance",
    "utility_wrong_kind_rate": "Utility wrong-kind rate",
    "utility_uncommanded_rate": "Uncommanded utility rate",
    "pickup_completion_rate": "Pickup completion rate",
    "l2_order_target_angle_deg": "L2 order target angle",
    "l2_order_hold_within_200u_frac": "L2 order hold rate (\u2264200u)",
    "l2_order_leave_progress_u": "L2 order leave progress (units)",
    "aim_yaw_deg": "Yaw aim error",
    "aim_pitch_deg": "Pitch aim error",
    "extreme_pitch_frac": "Extreme pitch fraction",
    "empty_mag_reload_frac": "Empty-mag reload rate",
    "stuck_walk_frac": "Stuck while walking",
    "gate_score": "Gate score",
}
EXAM_CONDITIONS: Final = {
    "pass.beats_random": "Beats random baseline",
    "pass.beats_scripted": "Beats scripted baseline",
    "pass.beats_idle": "Beats idle baseline",
    "pass.has_combat_skill": "Combat skill",
}
EXAM_BASELINES: Final = {
    "scripted": "Scripted benchmark",
    "random": "Random baseline",
    "idle": "Idle baseline",
}
EXAM_GROUPS: Final = {
    "combat": "Combat",
    "objectives": "Objectives & win rate",
    "obedience": "Obedience & utility",
    "aim": "Aim",
    "habits": "Habits",
    "rating": "Rating",
}
MAP_MEASURES: Final = (("kills", "Kills"), ("obj", "Objectives"))
NOT_MEASURED: Final = "not measured"
# Short baseline labels used on KPI cards.
EXAM_BASELINES_SHORT: Final = {"scripted": "scripted", "random": "random", "idle": "idle"}
EXAMS: Final = {
    "exam": "Exam",
    "measure": "Metric",
    "head_change": "Delta",
    "better": "{change} (better)",
    "worse": "{change} (worse)",
    "since": "{change} vs {checkpoint}",
    "best": "best {value} at {checkpoint}",
    "earlier": "earlier exam",
    "yes": "yes",
    "no": "no",
    "map": "Map",
    "verdict": "Verdict",
    "no_change": "no change",
    "from_to": "{before} \u2192 {after}",
    "no_trend": "Single exam \u2014 no trend yet.",
    "of": "Checkpoint {checkpoint}.",
    "of_change": "Checkpoint {checkpoint} (delta vs {previous}).",
    "previous": "previous exam",
    "unnamed": "unnamed",
    "side_by_side": "Exam comparison",
    "change": "Delta compares the latest exam against the previous one.",
    "one": "Only one exam so far.",
    "lower": "Lower is better.",
    "higher": "Higher is better.",
    "each_map": "Per-map breakdown",
    "unknown_checkpoint": "unknown checkpoint",
    "latest": "Latest exam: {checkpoint}.",
    "no_step": "Omitted from charts (no step): {names} ({count}).",
    "none": "No exam results yet.",
}
CORE: Final = {
    "no_exam_short": "no exam",
    "verdict_at": "{verdict} at {checkpoint}",
    "elo": "{verdict}, Elo {elo}",
    "overview": "Overview",
    "stages": "Stages",
    "exams": "Exams",
    "checkpoints": "Checkpoints",
    "head_stage": "Stage",
    "head_state": "State",
    "head_step": "Step",
    "head_exam": "Exam",
    "head_checkpoint": "Checkpoint",
    "head_measure": "Metric",
    "head_model": "Model",
    "head_scripted": "Scripted",
    "head_random": "Random",
    "head_condition": "Condition",
    "head_met": "Met",
    "none_yet": "none yet",
    "none": "none",
    "step_of": "{step} / {target}",
    "exam_decides": 'stages.json marks {stage} as "passed", but the exam did not pass (exam takes precedence).',
    "nan_values": "{count} non-finite value(s) omitted.",
    "not_finite": "not finite",
    "at_step": "step {step}",
    "several": "several",
    "lines_lost": "Skipped {count} malformed line(s) in metrics.jsonl.",
    "bad_time": "invalid timestamp",
    "no_exam": "No exams.json found. Completed stages show as finished until an exam passes.",
    "run_note": "run.json reflects the latest chunk only; maps and iteration counts are not cumulative.",
    "title": "Core training run",
    "no_metrics": "No training metrics logged yet.",
    "no_value": "No finite values yet.",
    "many_maps": "Steps rotate across {count} maps; curve variance includes map difficulty.",
    "other_values": "{count} additional metrics",
    "failed": "Failed: {names}.",
    "other_score": "Other metrics",
    "value": "Value",
    "maps": "Maps (latest chunk): {names}.",
    "seen": "Last activity: {when}.",
    "how_well": "Gameplay performance",
    "optimizer": "PPO & optimizer health",
    "no_checkpoint": "No checkpoints yet.",
    "latest_exam": "Latest checkpoint exam: {verdict}.",
    "run_info": "Run info",
    "no_run_info": "Unable to read run.json.",
    "replays": "Exam replays",
    "player": "Replay player",
}

# ---- Core run alerts ----

ALERTS: Final = {
    "label": "Alerts",
    "not_checked": "Not checked",
    "exams_unread": "Cannot read exam results; regression checks skipped.",
    "regression": "Regression",
    "worse": " \u2014 regressed across the last {count} exams:",
    "exam": "Exam",
    "a_bot": "A bot",
    "bot": "Bot {number}",
    "step": "step {step}",
    "map": "map {name}",
    "episode": "episode {episode}",
    "tick": "tick {first}",
    "ticks": "ticks {first}\u2013{last}",
    "open": "Open replay",
    "more": "{count} more collision issues",
    "more_listed": "{count} more collision issues (showing first {listed})",
}
# Collision finding titles and descriptions by finding kind.
COLLISIONS: Final = {
    "Clip": ("Clip", "{bot} clipped into a wall"),
    "Freeze": ("Freeze", "{bot} froze mid-air"),
}

# ---- Replay player: page chrome ----

PLAYER_TITLE: Final = "Replay player"
PLAYER_EMPTY: Final = "No replays yet."
PLAYER_NO_SCRIPT: Final = "JavaScript is required to run the replay player."

# Top bar pickers and view toggles.
STRIP: Final = {
    "checkpoint": "Checkpoint",
    "compare": "Compare",
    "episode": "Episode",
    "map": "Map",
    "views": "Views",
    "2d": "2D",
    "3d": "3D",
    "both": "Both",
    "panel": "Panel",
}
VIEWS: Final = {
    "canvas_a": "Primary checkpoint 2D replay",
    "canvas_b": "Comparison checkpoint 2D replay",
    "3d": "3D replay",
}
# Bottom transport dock and controls.
DOCK: Final = {
    "frame": "Frame",
    "events": "Match events",
    "play": "Play",
    "back": "Previous frame",
    "forward": "Next frame",
    "speed": "Speed",
    "past_end": "Play past end",
    "camera": "3D camera",
    "follow": "Follow",
    "eye": "1P Eye",
    "behind": "Behind aim",
    "behind_hint": "Rotate Follow 3P camera with player aim (off: manual mouse orbit).",
    "objective": "Objective",
    "objective_hint": "Focus active objective (O)",
    "focus_region": "Focus region",
    "focus_bot": "Focus bot",
    "focus_target": "Focus target",
    "layers": "Layers",
    "layers_label": "Map layers",
    "paths": "Paths",
    "walls": "Walls",
    "walls_follow": "follow bot",
    "legend": "Legend",
}
CAMERA_MODES: Final = (("free", "Free"), ("follow", "Follow 3P"), ("eye", "1P Eye"), ("top", "Top-Down"))
# Path visibility presets for multi-player replays: (key, label).
PATH_SETS: Final = (
    ("none", "None"),
    ("selected", "Selected"),
    ("model", "Model team"),
    ("attackers", "Attackers"),
    ("defenders", "Defenders"),
    ("all", "All"),
)
PATH_LAYERS: Final = {"route": "Planned route", "bot": "Learner path", "target": "Target path"}

# Side panel tabs: (key, label).
DRAWER_LABEL: Final = "Side panel"
DRAWER_TABS: Final = (("match", "Match & Roster"), ("events", "Events"), ("inspector", "Inspector"))
ROSTER: Final = {"attackers": "Attackers", "defenders": "Defenders"}
# Event log filter buttons: (key, label, tooltip).
LOG_LABELS: Final = {"filter": "Filter", "types": "Event types"}
LOG_FILTERS: Final = (
    ("all", "All", "All events"),
    ("combat", "Combat", "Kills, deaths, damage, and shots"),
    ("objectives", "Objectives", "Objective captures"),
    ("selected", "Selected", "Selected player's events"),
    ("model", "Model team", "Model-controlled players' events"),
    ("tk", "TK only", "Team kills"),
)
# Toggleable event types across all filters.
LOG_TYPES: Final = (("hit", "damage"), ("shot", "shots"), ("reload", "reloads"), ("switch", "switches"))
INSPECTOR: Final = {
    "hint": "Select a bot on the map or from the list:",
    "side_a": "primary checkpoint",
    "side_b": "comparison checkpoint",
    "rebuild": "Re-simulate episode",
    "timeline": "Health, ammo & events",
    "shots": "show shots",
    "cannot_rebuild": "Cannot rebuild replay: {error}.",
}
# Selected player floating card.
CARD: Final = {
    "label": "Selected player",
    "model": "model",
    "close": "Clear selection",
    "hp": "HP",
    "ammo": "Ammo",
    "cone": "Spread cone",
    "actions": "Selected player actions",
    "follow": "Follow 3P",
    "eye": "1P Eye",
    "path": "Path",
    "inspect": "Inspect",
}

# Episode task summary matched by substring in the stage name (first match wins).
STAGE_TASKS: Final = (
    ("respawn", "Team combat against enemy bots with respawns."),
    ("many-v-many", "Team combat against enemy bots."),
    ("one-v-one", "1v1 duel against an enemy bot."),
    ("skill", "Select tactical skills to engage enemy bots."),
    ("core-level", "Full-team Checkpoint round: model team (ringed) vs. scripted bots."),
    ("grenade", "Throw a grenade at the target."),
    ("positional", "Move to cover and engage the target."),
    ("move-and-shoot", "Track and shoot a moving target while moving along the route."),
    ("moving-target", "Track and hit the moving target."),
    ("movement-aim", "Navigate to the goal while tracking the target."),
    ("movement", "Navigate from start to goal along the route."),
    ("aim", "Acquire and hit the target."),
)
STAGE_UNKNOWN: Final = "Checkpoint stage not recorded."
STAGE_OTHER: Final = "Stage {stage}."

# 2D map legend entries for two-bot episodes: (css swatch class, label, description).
LEGEND: Final = (
    ("path", "Path taken", "Bot trajectory; color ramps from start to end with direction chevrons"),
    ("route", "Scripted path", "Planned route up to the goal, color-ramped from start to end"),
    ("tpath", "Target path", "Target trajectory, color-ramped from dark (early) to bright (late)"),
    ("aim", "Aim line", "Orange: view direction while firing; dashed grey: target occluded"),
    ("target", "Target", "Red square marking the target"),
    ("start", "Start", "Green ring marking the bot's spawn point"),
    ("goal", "Goal", "Purple diamond marking the goal (or route end if unrecorded)"),
    ("hit", "Hit", "Green ring around the target on a hit tick"),
    (
        "terrain",
        "Walkable terrain",
        "Navmesh tiles shaded by elevation (darker is lower); dark background is unwalkable",
    ),
    ("outside", "Outside region", "Faint nav areas outside this episode's region"),
    ("outline", "Region outline", "Cyan boundary of this episode's region"),
    ("wall", "Wall", "Amber collision-mesh slice at the bot's eye height"),
    ("drop", "Drop", "Red dashed arrow showing a one-way drop to a lower area"),
    ("height", "Height", "Bot and target Z-heights and their delta on the aim line"),
)
# Legend entries for full-team core replays: (key, label, description).
PLAYER_LEGEND: Final = (
    ("attacker", "Attacker", "Attacking team player; tick mark shows look direction"),
    ("defender", "Defender", "Defending team player"),
    ("model", "Model", "White ring marking a model-controlled player"),
    ("stance", "Stance & death", "Disc = standing, small ringed disc = crouched, elongated = prone, cross = dead"),
    ("lean", "Lean", "White wedge shows lean side (L/R tag in 3D)"),
    ("picked", "Selected player", "Ring, enlarged tag, and spread cone; S/C/P indicates stance"),
    ("yellow", "Yellow name", "Reloading or empty magazine"),
    ("paths", "Paths", "Single path ramps dark to light; multiple paths color-coded to roster underlines"),
    ("shot", "Shot", "Yellow tracer along look direction (not scaled to range)"),
    ("hit", "Just hit", "Orange floor ring in 3D when a player takes damage"),
    (
        "marks",
        "Timeline marks",
        "Team-colored triangle (killer) + cross (victim), pink frame (TK), yellow diamond (capture); click to jump",
    ),
    ("objective", "Objective", "Yellow circle with capture progress; \u2713 marks captured"),
    (
        "ordnance",
        "Typed utility",
        "Active projectiles & detonations: FRG (red), SMK (grey), FLS (yellow), INC (orange), "
        "C4 (magenta), RKT (crimson), 40HE (amber), 40SMK (sky)",
    ),
    ("pickup", "Pickup order", "Teal diamond marking an ordered ground pickup target"),
)

# ---- Replay player: keyboard shortcuts ----


class Shortcut(NamedTuple):
    action: str  # handled by `handleKey` in `player.js`
    keys: tuple[str, ...]  # lowercase `KeyboardEvent.key` values
    shown: str
    text: str
    players: bool = False  # multi-player replays only


SHORTCUTS_TITLE: Final = "Keyboard shortcuts"
SHORTCUTS_CLOSE: Final = "Close"
# Authoritative keybinding list shared by the help modal, player.js, and map3d.js.
SHORTCUTS: Final[tuple[tuple[str, tuple[Shortcut, ...]], ...]] = (
    (
        "Playback",
        (
            Shortcut("play", (" ", "k"), "Space, K", "Play / pause"),
            Shortcut("slower", ("<",), "<", "Slow down (min 0.25x)"),
            Shortcut("faster", (">",), ">", "Speed up (max 4x)"),
        ),
    ),
    (
        "Timeline",
        (
            Shortcut("frame_back", (",",), ",", "Step back 1 frame (pauses)"),
            Shortcut("frame_on", (".",), ".", "Step forward 1 frame (pauses)"),
            Shortcut("second_back", ("arrowleft",), "Left", "Jump back ~1 s"),
            Shortcut("second_on", ("arrowright",), "Right", "Jump forward ~1 s"),
            Shortcut("five_back", ("j",), "J", "Jump back ~5 s"),
            Shortcut("five_on", ("l",), "L", "Jump forward ~5 s"),
            Shortcut("first", ("home", "0"), "Home, 0", "First frame"),
            Shortcut("last", ("end",), "End", "Last frame"),
            Shortcut("tenth", tuple("123456789"), "1 to 9", "Seek to 10%\u201390%"),
            Shortcut("next_event", ("n",), "N", "Next kill, death, or capture (pauses)", players=True),
            Shortcut("last_event", ("p",), "P", "Previous kill, death, or capture (pauses)", players=True),
        ),
    ),
    (
        "Players",
        (
            Shortcut("player_back", ("[",), "[", "Select previous player", players=True),
            Shortcut("player_on", ("]",), "]", "Select next player", players=True),
            Shortcut("model", ("m",), "M", "Select next live model player", players=True),
        ),
    ),
    (
        "3D view",
        (
            Shortcut("reset", ("r",), "R", "Reset camera"),
            Shortcut("camera", ("v",), "V", "Cycle camera (free, follow, 1P eye, top-down)", players=True),
            Shortcut("objective", ("o",), "O", "Focus active objective", players=True),
            Shortcut("cut", ("c",), "C", "Toggle height cut", players=True),
        ),
    ),
    ("Help", (Shortcut("help", ("?",), "?", "Toggle shortcuts"),)),
)


def shortcut_keys() -> dict[str, str]:
    """Map each key string to its action name."""
    return {key: s.action for _title, group in SHORTCUTS for s in group for key in s.keys}


# ---- Replay player: `player.js` strings ----

PLAYER_JS: Final = {
    # names & status tags
    "bot_0": "Bot 0 (learner)",
    "bot_1": "Bot 1 (target)",
    "bot_name": "{id} ({team})",
    "bot_name_model": "{id} ({team}, model)",
    "a_player": "a player",
    "lean_left": "Lean L",
    "lean_right": "Lean R",
    "lean_none": "No lean",
    "tag_reload": "RLD",
    "tag_empty": "EMPTY",
    "stand": "standing",
    "crouch": "crouched",
    "prone": "prone",
    "dead": "dead",
    "reloading": "reloading",
    "empty": "empty",
    "not_recorded": "not recorded",
    # match summary banner
    "alive_of": "{alive}/{all}",
    "model_alive": "{alive}/{all} alive",
    "score": "Outcome: {outcome} \u00b7 {objective} \u00b7 alive: ATK {attackers}, DEF {defenders}",
    "score_model": "Outcome: {outcome} \u00b7 {objective} \u00b7 alive: ATK {attackers}, DEF {defenders} \u00b7 "
    "model: {model}",
    "score_objective": "objective {letter}/{count} ({percent}%)",
    "score_all_taken": "all objectives captured",
    "banner_objective": "Objective {letter}/{count}: {percent}%",
    "banner_all_taken": "All objectives captured",
    "banner_attackers": "Attackers {alive}/{all}",
    "banner_defenders": "Defenders {alive}/{all}",
    # selected player card
    "speed": "speed {speed}",
    "no_weapon": "weapon unknown",
    "cone_show": "Toggle weapon spread cone on map",
    "cone_unknown": "No spread data in this replay",
    "gun_class": "Class",
    "gun_ammo": "Ammo",
    "gun_magazine": "Magazine",
    "gun_rate": "Rate",
    "gun_rpm": "{rpm} RPM",
    "gun_modes": "Fire modes",
    "gun_pellets": "Pellets",
    "gun_spread": "Spread",
    "card_utility": "Utility: {kind}",
    "card_pickup": "Pickup: {item} ({status})",
    "pickup_active": "active",
    "pickup_completed": "done",
    "ord_frag": "Frag",
    "ord_smoke": "Smoke",
    "ord_flash": "Flash",
    "ord_incendiary": "Incendiary",
    "ord_c4": "C4",
    "ord_rocket": "Rocket",
    "ord_gl_40mm_he": "40mm HE",
    "ord_gl_40mm_smoke": "40mm Smoke",
    # timeline & transport controls
    "play": "Play",
    "pause": "Pause",
    "frame": "frame {frame}/{last} \u00b7 {time} s",
    "frame_spoken": "frame {frame}, {time} s",
    "frame_goal": " (goal reached)",
    "frame_limit": " (time limit)",
    "frame_frozen": " (frozen: episode ended)",
    "end_goal": "goal reached at frame {frame}",
    "end_limit": "time limit at frame {frame}",
    "end_frozen": '; {count} frozen trailing frames (enable "Play past end" to view)',
    "frozen": "frozen frames (episode ended)",
    "walls_follow": "follow bot",
    "no_3d": "3D maps unavailable on this page.",
    "bad_viewer": "Invalid 3D viewer URL.",
    # pickers & status banners
    "all_maps": "all maps",
    "no_compare": "none",
    "pick_step": "step {step}",
    "pick_episode": "episode {episode}",
    "pick_episode_map": "episode {episode} \u00b7 {map}",
    "link_no_player": "Linked player not found in this replay.",
    "link_no_step": "Linked checkpoint not found \u2014 showing step {step}, episode {episode}.",
    "link_no_episode": "Linked episode not found \u2014 showing step {step}, episode {episode}.",
    "link_no_second": "Comparison checkpoint not found.",
    "ok": "OK",
    "retry": "Retry",
    "loading": "Loading step {step}\u2026",
    "loading_two": "Loading steps {step} and {other}\u2026",
    "load_failed": "Failed to load replay.",
    "loading_list": "Loading replays\u2026",
    "list_failed": "Failed to load replay list \u2014 retrying.",
    # view headers & results
    "view_title": "Step {step}, episode {episode}",
    "view_empty": "No episode {episode} in this checkpoint.",
    "of_step": "Step {step}. {text}",
    "no_shared_seed": "Seeds differ \u2014 these episodes are not the same round.",
    "header": "Run {run} \u00b7 stage {stage} \u00b7 step {step} \u00b7 episode {episode} \u00b7 {map}",
    "header_empty": "Run {run}: episode {episode} not found at this checkpoint.",
    "stage_unknown": "unknown",
    "map_unknown": "map unknown",
    "map_region": "{map}, area {area}",
    "task": "Task: {task}",
    "result": "Result: {result}",
    "result_two": "Result: {result} \u00b7 compare step {step}: {other}",
    "result_players": "{outcome}, {time} s, model reward {reward}",
    "result_return": "return {value}",
    "goal": "goal reached",
    "no_goal": "goal not reached",
    "goal_unknown": "goal not recorded",
    "result_in": "Result: {result} in {time} s",
    "hit_one": "1 hit",
    "hits": "{count} hits",
    "hit_score": "Score: {hits} in {ticks} ticks; first hit at tick {first} ({time} s)",
    "hit_score_none": "Score: {hits} in {ticks} ticks; no hits",
    # 2D map tooltips & labels
    "map_hint": "Top-down map view (see Legend for symbols)",
    "walls_at": "walls z = {z} \u00b7 eye {eye}",
    "walls_pinned": "walls z = {z} (pinned) \u00b7 eye {eye}",
    "path_point": "{name}: frame {frame}, {time} s (click to jump)",
    "point_bot": "{name} \u2014 click to inspect",
    "point_target": "Target \u2014 click to inspect",
    "point_start": "Start position",
    "point_goal": "Goal position",
    "point_goal_drawn": "Route end (goal not recorded)",
    # roster tooltips
    "row_hint": "{id}: click to select, double-click to follow",
    "row_hint_model": "{id} (model): click to select, double-click to follow",
    # event log
    "capture": "Objective {letter} captured",
    "capture_unknown": "Objective captured",
    "death": "{victim} died (killer unknown)",
    "suicide": "{bot} self-killed",
    "kill": "{bot} killed {victim}",
    "kill_unknown": "{bot} killed a player",
    "hit": "{bot} dealt damage",
    "shot": "{bot} fired",
    "reload": "{bot} reloaded",
    "switch": "{bot} switched to {weapon}",
    "switch_unknown": "{bot} switched weapon",
    "mark": "{text} at {time} s",
    "mark_team_kill": "{text} (team kill) at {time} s",
    "team_kill": "TK",
    "team_kill_hint": "Team kill (friendly fire)",
    "log_empty": "No events recorded.",
    "log_pick": "Select a player to filter events.",
    "log_none": "No events match this filter.",
    "log_no_team_kill": "No team kills recorded.",
    "log_open_death": "No team kills recorded (1 death with unknown killer could be a TK).",
    "log_open_deaths": "No team kills recorded ({count} deaths with unknown killer could be TKs).",
    "log_old": "No event log in this replay. Use the Inspector for per-bot events.",
    # inspector
    "pick_bot": "select a bot",
    "inspect_none": "Select a bot on the map to inspect its observations and actions.",
    "inspect_nothing": "Nothing to inspect on this side.",
    "inspect_drift": "Re-simulation drifted by {drift} units from recorded keyframes; inspector hidden.",
    "inspect_gone": "Cannot rebuild replay: checkpoint {step} is missing from the run folder.",
    "inspect_no_record": "No light record found for this episode.",
    "inspect_not_built": "Episode not yet re-simulated.",
    "inspect_static": "Not yet re-simulated. Run the dashboard with --serve to inspect this episode.",
    "inspect_now": "Stage {stage}, {bot}, tick {tick}",
    "inspect_mark": "{type} at tick {tick}",
    "rebuilding": "Re-simulating (this may take a minute)\u2026",
    "rebuild_failed": "Re-simulation failed: {error}",
}

# ---- 3D map viewer ----

MAP3D: Final = {
    "title": "3D map",
    "help": "Drag: orbit \u00b7 Right/Shift+drag: pan \u00b7 Wheel: zoom \u00b7 WASDQE: fly \u00b7 "
    "Click area: show visibility & cut roof \u00b7 Alt+click area: cast sight ray.",
    "help_hint": "Hover for mouse and keyboard controls",
    "back": "Back to dashboard",
    "map": "Map",
    "layers": "Layers",
    "connections": "Connections:",
    "cut": "height cut",
    "auto": "auto",
    "auto_hint": "Auto-cut to followed player's floor",
    "focus": "Focus region",
    "focus_hint": "Frame outlined region",
    "reset": "Reset view",
}
# Layers menu checkboxes keyed by DOM id.
MAP3D_LAYERS: Final = {
    "show-mesh": "geometry",
    "show-props": "props",
    "show-areas": "areas",
    "show-regions": "regions",
    "show-path-route": "planned route",
    "show-path-bot": "learner path",
    "show-path-target": "target path",
    "areas-on-top": "areas on top",
    "hide-outside": "hide outside region",
    "hide-dead": "hide dead",
    "show-cone": "selected player spread cone",
    "sight-debug": "sight debug (click area)",
}
MAP3D_CONE_HINT: Final = "Weapon base spread from replay (excludes stance, ADS, and recoil)"
MAP3D_JS: Final = {
    **{k: PLAYER_JS[k] for k in ("lean_left", "lean_right", "stand", "crouch", "prone", "tag_reload", "tag_empty")},
    **{k: PLAYER_JS[k] for k in ("reloading", "empty", "retry", "path_point", "row_hint")},
    **{
        k: PLAYER_JS[k]
        for k in (
            "card_utility",
            "card_pickup",
            "pickup_active",
            "pickup_completed",
            "ord_frag",
            "ord_smoke",
            "ord_flash",
            "ord_incendiary",
            "ord_c4",
            "ord_rocket",
            "ord_gl_40mm_he",
            "ord_gl_40mm_smoke",
        )
    },
    "loading": "Loading {map}...",
    "load_failed": "Failed to load {map}.",
    "ready": "{areas} areas, {faces} faces. Click an area to inspect visibility.",
    "area_sees": "Area {area} sees {count}/{others} areas ({source} sight). Alt+click another area to cast a ray.",
    "ray": "Area {area} \u2192 {other}: ray {ray} ({distance} u); matrix: {matrix}.",
    "ray_disagrees": "Area {area} \u2192 {other}: ray {ray} ({distance} u); matrix: {matrix} (mismatch).",
    "ray_blocked": "blocked",
    "ray_far": "out of range",
    "ray_clear": "clear",
    "visible": "visible",
    "not_visible": "not visible",
    "hud_dead": "{id} \u00b7 dead",
    "hud_health": "{id} \u00b7 HP {health}",
    "hud_spread": "spread {spread}\u00b0",
    # status line under the 3D viewport
    "info": "Frame {frame}: ATK {attackers}/{all_attackers} alive, DEF {defenders}/{all_defenders} alive.",
    "info_player": "Frame {frame}: ATK {attackers}/{all_attackers} alive, DEF {defenders}/{all_defenders} alive "
    "\u00b7 {player}.",
    "player_dead": "{id} (dead)",
    "player": "{id}: {state}",
    "player_health": "HP {health}",
    "info_two": "Frame {frame}: {parts}.",
    "part_sight": "sight {sight}",
    "part_view": "yaw {yaw}\u00b0",
    "part_turned": "turn {turn}\u00b0",
    "part_shot": "shot",
    "part_hit": "hit",
}


def block(name: str) -> str:
    """Emit the JSON copy block for script `name` ("live", "player", or "map3d")."""
    table: dict[str, object] = dict({"live": LIVE_JS, "player": PLAYER_JS, "map3d": MAP3D_JS}[name])
    if name != "live":
        table["keys"] = shortcut_keys()
    return f'<script type="application/json" id="text-{name}">{embed(table)}</script>'


def embed(document: Mapping[str, object]) -> str:
    """Serialize JSON safely for inline `<script>` embedding."""
    text = json.dumps(document, sort_keys=True, separators=(",", ":"))
    for char, code in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026")):
        text = text.replace(char, code)
    return text
