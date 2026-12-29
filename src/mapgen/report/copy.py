"""The texts of the replay player, the 3D map, the overview of runs and the pages of a core run, in one place.

Python takes a text by its name. A browser script takes its table from the page: `block` writes it as JSON, and `ui.js`
reads it. `{name}` in a text is a placeholder: `str.format` fills it in Python and `UI.fill` in a script. A key names
a text for the code, so change the text and keep the key.

Import it as `from mapgen.report import copy as texts`: the standard library has a `copy` too.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Final, NamedTuple

# ---- Every page ----

LIVE_JS: Final = {
    "updated": "The dashboard was updated. ",
    "reload": "Reload",
    "stale": "New data is available. Reload the page to see it (this clears your selection).",
    "failed": "Update failed, retrying.",
    "no_data": "No data yet.",
    "range": "min {low}, max {high}",
    "plateau": "plateau of {stage}",
    "values": "Values",
    "step": "step",
    "missing": "Not recorded in this folder: {names}",
}

# ---- The overview of runs, and the bar that switches between them ----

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
    "none": "No run here yet.",
    "note": "Each level is its own stage: do not compare a score across columns.",
    "more": "{count} more runs",
    "measure": "Measure",
    "no_run": "no run",
    "unreadable": "cannot be read",
    "found": "{count} found",
    "none_found": "none found",
    "none_of_these": "none",
    "gate_score": "{name}, gate score {score}",
}
# The rows of the comparison that are not a score of the exam.
RUN_ROWS: Final = {
    "state": "State",
    "step": "Step",
    "exam": "Exam",
    "best": "Best checkpoint",
    "regressions": "Regressions",
    "stalled": "Stalled values",
    "collisions": "Collisions",
}
EXAM_VERDICTS: Final = {True: "passed", False: "not passed", None: "no verdict"}

# ---- The live panels: progress and metrics ----

PROGRESS_ROWS: Final = {
    "state": "Status",
    "resumes": "Resumed",
    "phase": "Phase",
    "step": "Step",
    "eta": "Time left",
    "episodes_per_minute": "Episodes per minute",
    "wall": "Wall time",
    "device": "Device",
    "seen": "Last sign of life",
}
PROGRESS_TITLE: Final = "Training progress"
PROGRESS_METRICS_LINK: Final = "Every metric as a curve"
METRICS_TITLE: Final = "Metrics"
METRICS_NOTE: Final = "Tick the metrics to draw. A shaded band is a plateau of a stage."
METRICS_SMOOTHING: Final = "Smoothing"
METRICS_POINTS: Final = "points"

# ---- The pages of a core run ----

# The scores of an exam, by their key in `exams.json`.
EXAM_SCORES: Final = {
    "mean_reward": "Mean reward per episode",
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
    "directive_progress_u": "Progress to the objective, map units",
    "aim_yaw_deg": "Aim error, left to right",
    "aim_pitch_deg": "Aim error, up and down",
    "extreme_pitch_frac": "Time looking far up or down",
    "empty_mag_reload_frac": "Reload ordered with an empty magazine",
    "stuck_walk_frac": "Walking but stuck",
    "gate_score": "Gate score",
}
EXAM_CONDITIONS: Final = {
    "pass.beats_random": "Beats the random baseline",
    "pass.beats_scripted": "Beats the scripted baseline",
    "pass.beats_idle": "Beats the idle baseline",
    "pass.has_combat_skill": "Combat skill",
}
EXAM_BASELINES: Final = {
    "scripted": "Scripted benchmark",
    "random": "Random baseline",
    "idle": "Idle baseline",
}
EXAM_GROUPS: Final = {
    "combat": "Combat",
    "objectives": "Objectives and rounds won",
    "aim": "Aim error",
    "habits": "Habits",
    "rating": "Rating",
}
MAP_MEASURES: Final = (("kills", "Kills"), ("obj", "Objectives"))
NOT_MEASURED: Final = "not measured"
# The short names of the baselines, on the cards.
EXAM_BASELINES_SHORT: Final = {"scripted": "scripted", "random": "random", "idle": "idle"}
EXAMS: Final = {
    "exam": "exam",
    "measure": "Measure",
    "head_change": "Change",
    "better": "{change} (better)",
    "worse": "{change} (worse)",
    "since": "{change} since {checkpoint}",
    "best": "best {value} at {checkpoint}",
    "earlier": "an earlier exam",
    "yes": "yes",
    "no": "no",
    "map": "Map",
    "verdict": "Verdict",
    "no_change": "no change",
    "from_to": "{before} to {after}",
    "no_trend": "One exam so far: no trend yet.",
    "of": "Exam of {checkpoint}.",
    "of_change": "Exam of {checkpoint}, with the change since {previous}.",
    "previous": "the previous exam",
    "unnamed": "unnamed",
    "side_by_side": "Exams side by side",
    "change": "Change is from the exam before the latest one.",
    "one": "One exam so far: nothing to compare with.",
    "lower": "Lower is better.",
    "higher": "Higher is better.",
    "each_map": "Each map",
    "unknown_checkpoint": "unknown checkpoint",
    "latest": "Latest exam: {checkpoint}.",
    "no_step": "{count} exam(s) name no step and are not on the charts: {names}.",
    "none": "No exam result yet, so there is nothing to show how well the model plays.",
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
    "head_measure": "Measure",
    "head_model": "Model",
    "head_scripted": "Scripted",
    "head_random": "Random",
    "head_condition": "Condition",
    "head_met": "Met",
    "none_yet": "none yet",
    "none": "none",
    "step_of": "{step} of {target}",
    "exam_decides": 'stages.json records "passed" for {stage}. The exam result says not passed, and the exam decides.',
    "nan_values": "{count} value(s) are NaN or infinity and are not drawn.",
    "not_finite": "not finite",
    "at_step": "at step {step}",
    "several": "several",
    "lines_lost": "{count} line(s) of metrics.jsonl could not be read and are left out.",
    "bad_time": "at an unreadable time",
    "no_exam": "No exam result (exams.json) in this run folder. A stage whose iterations are done is finished, "
    "not passed.",
    "run_note": "run.json is rewritten by each chunk: maps and iterations are those of the last one, so the run "
    "records no total.",
    "title": "Core training run",
    "no_metrics": "No training metrics yet: metrics.jsonl holds no step.",
    "no_value": "No finite value yet.",
    "many_maps": "Each step ran on one of {count} maps, so a curve also jumps with the map.",
    "other_values": "{count} other logged value(s)",
    "failed": "Failed: {names}.",
    "other_score": "Other score of the model",
    "value": "Value",
    "maps": "Maps of the last chunk: {names}.",
    "seen": "Last sign of life: {when}.",
    "how_well": "How well it plays",
    "optimizer": "Optimizer and PPO health",
    "no_checkpoint": "No checkpoint yet.",
    "latest_exam": 'Exam of "latest": {verdict}.',
    "run_info": "Run info",
    "no_run_info": "run.json cannot be read yet.",
    "replays": "Replays of the exam episodes",
    "player": "Replay player",
}

# ---- The alerts of a core run ----

ALERTS: Final = {
    "label": "Alerts",
    "not_checked": "Not checked",
    "exams_unread": "The exam file of this run cannot be read, so no regression alert can be raised.",
    "regression": "Regression",
    "worse": ", worse at each of the last {count} exams:",
    "exam": "exam",
    "a_bot": "A bot",
    "bot": "Bot {number}",
    "step": "step {step}",
    "map": "map {name}",
    "episode": "episode {episode}",
    "tick": "tick {first}",
    "ticks": "ticks {first} to {last}",
    "open": "Open the replay",
    "more": "{count} more collision findings",
    "more_listed": "{count} more collision findings, the first {listed} listed",
}
# By the kind of a collision finding: the title of its card and what the bot did.
COLLISIONS: Final = {
    "Clip": ("Clip", "{bot} went into a wall"),
    "Freeze": ("Freeze", "{bot} hung in the air"),
}

# ---- The replay player: the page ----

PLAYER_TITLE: Final = "Replay player"
PLAYER_EMPTY: Final = "No replays yet."
PLAYER_NO_SCRIPT: Final = "The player needs JavaScript."

# The strip at the top: the pickers and the view buttons.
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
    "canvas_a": "Replay of the first checkpoint",
    "canvas_b": "Replay of the second checkpoint",
    "3d": "3D replay",
}
# The dock at the bottom: the timeline and the controls below it.
DOCK: Final = {
    "frame": "Frame",
    "events": "Events of the match",
    "play": "Play",
    "back": "Previous frame",
    "forward": "Next frame",
    "speed": "Speed",
    "past_end": "Play past the end",
    "camera": "3D camera",
    "follow": "Follow",
    "eye": "Bot's eye",
    "behind": "Behind aim",
    "behind_hint": "Follow 3P turns with the aim of the player. Off: the mouse turns it.",
    "objective": "Objective",
    "objective_hint": "Go to the active objective (O)",
    "focus_region": "Focus region",
    "focus_bot": "Focus bot",
    "focus_target": "Focus target",
    "layers": "Layers",
    "layers_label": "Map layers",
    "paths": "Paths",
    "walls": "Walls",
    "walls_follow": "follow the bot",
    "legend": "Legend",
}
CAMERA_MODES: Final = (("free", "Free"), ("follow", "Follow 3P"), ("eye", "1P Eye"), ("top", "Top-Down"))
# Whose paths a replay with every player shows: (key, name).
PATH_SETS: Final = (
    ("none", "None"),
    ("selected", "Selected"),
    ("model", "Model team"),
    ("attackers", "Attackers"),
    ("defenders", "Defenders"),
    ("all", "All"),
)
PATH_LAYERS: Final = {"route": "Planned route", "bot": "Learner path", "target": "Target path"}

# The tabs of the panel beside the views: (key, name).
DRAWER_LABEL: Final = "Side panel"
DRAWER_TABS: Final = (("match", "Match & Roster"), ("events", "Events"), ("inspector", "Inspector"))
ROSTER: Final = {"attackers": "Attackers", "defenders": "Defenders"}
# The filters of the event log, one at a time: (key, name, hint).
LOG_LABELS: Final = {"filter": "Filter", "types": "Event types"}
LOG_FILTERS: Final = (
    ("all", "All", "Every event"),
    ("combat", "Combat", "Kills, deaths, damage and shots"),
    ("objectives", "Objectives", "Captures"),
    ("selected", "Selected", "Events of the picked player"),
    ("model", "Model team", "Events of the players the model plays"),
    ("tk", "TK only", "Team kills"),
)
# The event types of the log that can be switched off, for any filter.
LOG_TYPES: Final = (("hit", "damage"), ("shot", "shots"), ("reload", "reloads"), ("switch", "switches"))
INSPECTOR: Final = {
    "hint": "Click a bot on the map to inspect it, or pick it:",
    "side_a": "first checkpoint",
    "side_b": "second checkpoint",
    "rebuild": "Re-simulate this episode",
    "timeline": "Health, ammo and events",
    "shots": "show shots",
    "cannot_rebuild": "This replay can't be rebuilt: {error}.",
}
# The card of the picked player.
CARD: Final = {
    "label": "Picked player",
    "model": "model",
    "close": "Clear the pick",
    "hp": "HP",
    "ammo": "Ammo",
    "cone": "Spread cone",
    "actions": "Actions for the picked player",
    "follow": "Follow 3P",
    "eye": "1P Eye",
    "path": "Path",
    "inspect": "Inspect",
}

# The task of an episode, by a word in the stage name; the first match wins.
STAGE_TASKS: Final = (
    ("respawn", "Fight as a team against enemy bots, with respawns."),
    ("many-v-many", "Fight as a team against enemy bots."),
    ("one-v-one", "Fight one enemy bot."),
    ("skill", "Choose skills to fight enemy bots."),
    (
        "core-level",
        "The model plays one whole team (ringed) in a Checkpoint round; the scripted bots play the other team.",
    ),
    ("grenade", "Throw a grenade at the target."),
    ("positional", "Move to a position in cover and hit the target from there."),
    ("move-and-shoot", "Move along the route and hit the moving target."),
    ("moving-target", "Hit the moving target."),
    ("movement-aim", "Move from the start to the goal and aim at the target."),
    ("movement", "Move from the start to the goal along the route."),
    ("aim", "Aim at the target and hit it."),
)
STAGE_UNKNOWN: Final = "The stage of this checkpoint is not recorded."
STAGE_OTHER: Final = "Stage {stage}."

# Every mark the map draws: (css class of its swatch, name, what it means).
LEGEND: Final = (
    (
        "path",
        "Path taken",
        "the line is where the bot went; its colour runs from the first colour of the ramp at the first frame "
        "to the last colour at the last frame, and the small chevrons point the way it went",
    ),
    (
        "route",
        "Scripted path",
        "the line is the route the bot is supposed to take, up to the goal (the route past the goal is not part of "
        "the task, so it stops there); it has its own ramp and points like the path",
    ),
    (
        "tpath",
        "Target path",
        "the line is where the target went, with its own ramp: dark is early and bright is late on every line",
    ),
    (
        "aim",
        "Aim line",
        "the orange line shows where the bot's view points while it fires; grey and dashed: the target is out of sight",
    ),
    ("target", "Target", "the red square is the target"),
    ("start", "Start", "the green ring is where the bot began"),
    (
        "goal",
        "Goal",
        "the purple diamond is the goal the bot is to reach; a replay that did not record its goal "
        "marks the end of the drawn route instead",
    ),
    ("hit", "Hit", "the green ring round the target shows a hit on this tick"),
    (
        "terrain",
        "Walls and height",
        "lighter tiles are the region's walkable ground, and a darker tile is lower; "
        "the dark background is where nothing is walkable",
    ),
    (
        "outside",
        "Walkable, outside this episode's region",
        "the faint tiles are nav areas of the map that this episode's region does not include",
    ),
    ("outline", "Region outline", "the cyan outline marks the areas of this episode's region"),
    ("wall", "Wall", "the amber line is a wall at the bot's eye height, from the collision mesh"),
    ("drop", "Drop", "the red dashed arrow is a drop from a higher area to a lower one"),
    ("height", "Height", "the label on the aim line gives the bot's and the target's height and their difference"),
)
# The marks of a replay that holds every player (a core run): (key, name, what it means).
PLAYER_LEGEND: Final = (
    ("attacker", "Attacker", "a player of the attacking team; the short line is where it looks"),
    ("defender", "Defender", "a player of the defending team"),
    ("model", "Model", "the white ring marks a player the model plays"),
    (
        "stance",
        "Stance and death",
        "a disc stands, a smaller disc with a ring is crouched, a long body with a head is prone, a cross is dead",
    ),
    ("lean", "Lean", "the white wedge is on the side the player leans to; in 3D the name tag has L or R"),
    ("picked", "Picked player", "the ring, the larger name tag and the spread cone; S, C or P in a tag is its stance"),
    ("yellow", "Yellow name", "the player is reloading, or its magazine is empty"),
    (
        "paths",
        "Paths",
        "one path runs from dark to light; of several, the roster underlines each name in the path's colour",
    ),
    ("shot", "Shot", "the yellow line shows a shot along the view; its length is not the range"),
    ("hit", "Just hit", "in 3D, an orange ring on the floor round a player whose health has just dropped"),
    (
        "marks",
        "Timeline marks",
        "below the timeline: a triangle is the killer and a cross the player who died, each in its team's colour; "
        "a pink frame is a team kill and a yellow diamond a capture; click one to jump to it",
    ),
    (
        "objective",
        "Objective",
        "the yellow circle is the active objective with its capture progress; \u2713 marks a taken one",
    ),
)

# ---- The replay player: the keys ----


class Shortcut(NamedTuple):
    action: str  # what `handleKey` in `player.js` does
    keys: tuple[str, ...]  # as the browser names them (`KeyboardEvent.key`), letters in lower case
    shown: str
    text: str
    players: bool = False  # only for a replay that holds every player


SHORTCUTS_TITLE: Final = "Keyboard shortcuts"
SHORTCUTS_CLOSE: Final = "Close"
# The one list of keys: the window shows it, and the player and the 3D map handle these keys and no others.
SHORTCUTS: Final[tuple[tuple[str, tuple[Shortcut, ...]], ...]] = (
    (
        "Playback",
        (
            Shortcut("play", (" ", "k"), "Space, K", "play or pause"),
            Shortcut("slower", ("<",), "<", "slower, down to 0.25x"),
            Shortcut("faster", (">",), ">", "faster, up to 4x"),
        ),
    ),
    (
        "Move in time",
        (
            Shortcut("frame_back", (",",), ",", "one frame back (pauses first)"),
            Shortcut("frame_on", (".",), ".", "one frame forward (pauses first)"),
            Shortcut("second_back", ("arrowleft",), "Left", "about 1 second back"),
            Shortcut("second_on", ("arrowright",), "Right", "about 1 second forward"),
            Shortcut("five_back", ("j",), "J", "about 5 seconds back"),
            Shortcut("five_on", ("l",), "L", "about 5 seconds forward"),
            Shortcut("first", ("home", "0"), "Home, 0", "first frame"),
            Shortcut("last", ("end",), "End", "last frame"),
            Shortcut("tenth", tuple("123456789"), "1 to 9", "jump to 10% to 90% of the episode"),
            Shortcut("next_event", ("n",), "N", "next kill, death or capture (pauses first)", players=True),
            Shortcut("last_event", ("p",), "P", "previous kill, death or capture (pauses first)", players=True),
        ),
    ),
    (
        "Players",
        (
            Shortcut("player_back", ("[",), "[", "pick the previous player", players=True),
            Shortcut("player_on", ("]",), "]", "pick the next player", players=True),
            Shortcut("model", ("m",), "M", "pick the next living player of the model", players=True),
        ),
    ),
    (
        "3D view",
        (
            Shortcut("reset", ("r",), "R", "reset the view"),
            Shortcut("camera", ("v",), "V", "next camera: free, follow, eye, top-down", players=True),
            Shortcut("objective", ("o",), "O", "go to the active objective", players=True),
            Shortcut("cut", ("c",), "C", "height cut on or off", players=True),
        ),
    ),
    ("Help", (Shortcut("help", ("?",), "?", "show or hide this window"),)),
)


def shortcut_keys() -> dict[str, str]:
    """The action of each key."""
    return {key: s.action for _title, group in SHORTCUTS for s in group for key in s.keys}


# ---- The replay player: the texts of `player.js` ----

PLAYER_JS: Final = {
    # names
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
    # the state of the match
    "alive_of": "{alive} of {all}",
    "model_alive": "{alive} of {all} alive",
    "score": "Outcome: {outcome} · {objective} · alive: attackers {attackers}, defenders {defenders}",
    "score_model": "Outcome: {outcome} · {objective} · alive: attackers {attackers}, defenders {defenders} · "
    "model: {model}",
    "score_objective": "objective {letter} of {count}, {percent}% taken",
    "score_all_taken": "all objectives taken",
    "banner_objective": "Objective {letter} of {count}: {percent}%",
    "banner_all_taken": "All objectives taken",
    "banner_attackers": "Attackers {alive}/{all}",
    "banner_defenders": "Defenders {alive}/{all}",
    # the card of the picked player
    "speed": "speed {speed}",
    "no_weapon": "weapon not recorded",
    "cone_show": "Show the spread of the weapon on the map",
    "cone_unknown": "This replay has no spread for the weapon",
    "gun_class": "Class",
    "gun_ammo": "Ammo",
    "gun_magazine": "Magazine",
    "gun_rate": "Rate",
    "gun_rpm": "{rpm} RPM",
    "gun_modes": "Fire modes",
    "gun_pellets": "Pellets",
    "gun_spread": "Spread",
    # the timeline and the controls
    "play": "Play",
    "pause": "Pause",
    "frame": "frame {frame} of {last} · {time} s",
    "frame_spoken": "frame {frame}, {time} s",
    "frame_goal": " (goal reached, episode over)",
    "frame_limit": " (time limit)",
    "frame_frozen": " (frozen: episode over)",
    "end_goal": "goal reached, episode over at frame {frame}",
    "end_limit": "time limit reached at frame {frame}",
    "end_frozen": '; the {count} frames after it are frozen and are not played unless you tick "Play past the end"',
    "frozen": "frozen frames: the episode is over",
    "walls_follow": "follow the bot",
    "no_3d": "No 3D maps on this page.",
    "bad_viewer": "The viewer address is not usable.",
    # the pickers and the notes over the views
    "all_maps": "all maps",
    "no_compare": "none",
    "pick_step": "step {step}",
    "pick_episode": "episode {episode}",
    "pick_episode_map": "episode {episode} · {map}",
    "link_no_player": "The player of this link is not in this replay.",
    "link_no_step": "The checkpoint of this link is not here. This is step {step}, episode {episode}.",
    "link_no_episode": "The episode of this link is not here. This is step {step}, episode {episode}.",
    "link_no_second": "The second checkpoint of this link is not here.",
    "ok": "OK",
    "retry": "Retry",
    "loading": "Loading step {step}…",
    "loading_two": "Loading steps {step} and {other}…",
    "load_failed": "Could not load the replay.",
    "loading_list": "Loading the replay list…",
    "list_failed": "Could not load the replay list. Retrying.",
    # the results
    "view_title": "Step {step}, episode {episode}",
    "view_empty": "This checkpoint has no episode {episode}.",
    "of_step": "Step {step}. {text}",
    "no_shared_seed": "These two episodes do not share a seed, so they are not the same round.",
    "header": "Run {run} · stage {stage} · checkpoint {step} · episode {episode} · {map}",
    "header_empty": "Run {run}: no episode {episode} at this checkpoint.",
    "stage_unknown": "unknown",
    "map_unknown": "map unknown",
    "map_region": "{map}, region around area {area}",
    "task": "Task: {task}",
    "result": "Result: {result}",
    "result_two": "Result: {result}. Second checkpoint {step}: {other}",
    "result_players": "{outcome}, {time} s, the model's reward {reward}",
    "result_return": "return {value}",
    "goal": "goal reached",
    "no_goal": "goal not reached",
    "goal_unknown": "no goal recorded",
    "result_in": "Result: {result} in {time} s",
    "hit_one": "1 hit",
    "hits": "{count} hits",
    "hit_score": "Score: {hits} in {ticks} ticks; first hit at tick {first} ({time} s)",
    "hit_score_none": "Score: {hits} in {ticks} ticks; the target was not hit",
    # the map
    "map_hint": "Map seen from above: see the legend for every mark",
    "walls_at": "walls at z = {z} · bot eye {eye}",
    "walls_pinned": "walls at z = {z} (pinned) · bot eye {eye}",
    "path_point": "{name}: frame {frame}, {time} s (click to jump here)",
    "point_bot": "{name}: click to inspect it",
    "point_target": "Target: click to inspect it",
    "point_start": "Start: where the bot began",
    "point_goal": "Goal: the point the route is scored to",
    "point_goal_drawn": "Goal: end of the drawn route (goal not recorded)",
    # the roster
    "row_hint": "{id}: click to select, double-click to follow",
    "row_hint_model": "{id}, played by the model: click to select, double-click to follow",
    # the event log: {bot} and {victim} are players
    "capture": "Objective {letter} captured",
    "capture_unknown": "Objective captured",
    "death": "{victim} died, killer unknown",
    "suicide": "{bot} killed itself",
    "kill": "{bot} killed {victim}",
    "kill_unknown": "{bot} killed a player",
    "hit": "{bot} did damage",
    "shot": "{bot} fired",
    "reload": "{bot} started a reload",
    "switch": "{bot} switched to {weapon}",
    "switch_unknown": "{bot} switched weapon",
    "mark": "{text} at {time} s",
    "mark_team_kill": "{text} (team kill) at {time} s",
    "team_kill": "TK",
    "team_kill_hint": "Team kill: both players are of one team",
    "log_empty": "This replay holds no events.",
    "log_pick": "Pick a player to see its events.",
    "log_none": "No event passes the filter.",
    "log_no_team_kill": "No team kill is recorded.",
    "log_open_death": "No team kill is recorded. 1 death names no killer. A team kill can be one of them.",
    "log_open_deaths": "No team kill is recorded. {count} deaths name no killer. A team kill can be one of them.",
    "log_old": "This replay has no list of events. The Inspector shows the events of a bot.",
    # the inspector
    "pick_bot": "pick a bot",
    "inspect_none": "No bot picked yet. Click a bot on the map to see what it knows and why it acts.",
    "inspect_nothing": "Nothing to inspect on this side.",
    "inspect_drift": "This re-run drifted: it is {drift} units from a recorded position. "
    "The inspector is not shown, because it would be wrong.",
    "inspect_gone": "This replay can't be rebuilt: checkpoint {step} is no longer in the run folder.",
    "inspect_no_record": "There is no light record of this episode.",
    "inspect_not_built": "This episode has not been re-simulated yet.",
    "inspect_static": "This episode has not been re-simulated yet. The static site cannot re-simulate it: "
    "run the dashboard with --serve to inspect this episode.",
    "inspect_now": "Stage {stage}, {bot}, tick {tick}",
    "inspect_mark": "{type} at tick {tick}",
    "rebuilding": "Re-simulating, this can take a minute…",
    "rebuild_failed": "The server could not re-simulate this episode: {error}",
}

# ---- The 3D map ----

MAP3D: Final = {
    "title": "3D map",
    "help": "Drag: orbit. Right drag or Shift+drag: pan. Wheel: zoom. W A S D Q E: fly. "
    "Click an area: show what it sees, move the view to it and cut the geometry above it. "
    "Alt+click another area: draw the ray to it.",
    "help_hint": "Hover this bar for the mouse and key help",
    "back": "Back to the dashboard",
    "map": "Map",
    "layers": "Layers",
    "connections": "Connections:",
    "cut": "height cut",
    "auto": "auto",
    "auto_hint": "Cut to the floor of the followed player",
    "focus": "Focus region",
    "focus_hint": "Frame the outlined region",
    "reset": "Reset view",
}
# The boxes of the menu "Layers", by their id.
MAP3D_LAYERS: Final = {
    "show-mesh": "geometry",
    "show-props": "props",
    "show-areas": "areas",
    "show-regions": "regions",
    "show-path-route": "planned route",
    "show-path-bot": "learner path",
    "show-path-target": "target path",
    "areas-on-top": "areas on top",
    "hide-outside": "hide outside the region",
    "hide-dead": "hide the dead",
    "show-cone": "spread cone of the picked player",
    "sight-debug": "sight debug (click an area)",
}
MAP3D_CONE_HINT: Final = "The weapon's spread from the replay, without the effect of stance, sights or recoil"
MAP3D_JS: Final = {
    **{k: PLAYER_JS[k] for k in ("lean_left", "lean_right", "stand", "crouch", "prone", "tag_reload", "tag_empty")},
    **{k: PLAYER_JS[k] for k in ("reloading", "empty", "retry", "path_point", "row_hint")},
    "loading": "Loading {map}...",
    "load_failed": "Could not load {map}.",
    "ready": "{areas} areas, {faces} faces. Click an area to see what it sees.",
    "area_sees": "Area {area} sees {count} of {others} other areas ({source} sight). "
    "Alt+click another area to draw the ray.",
    "ray": "Area {area} to area {other}: the ray is {ray} at {distance} units; the matrix says {matrix}.",
    "ray_disagrees": "Area {area} to area {other}: the ray is {ray} at {distance} units; the matrix says {matrix}. "
    "They disagree.",
    "ray_blocked": "blocked",
    "ray_far": "out of range",
    "ray_clear": "clear",
    "visible": "visible",
    "not_visible": "not visible",
    "hud_dead": "{id} · dead",
    "hud_health": "{id} · HP {health}",
    "hud_spread": "spread {spread}°",
    # the line below the map, for a replay with every player and for one with two bots
    "info": "Frame {frame}: attackers {attackers} of {all_attackers} alive, defenders {defenders} of {all_defenders} "
    "alive.",
    "info_player": "Frame {frame}: attackers {attackers} of {all_attackers} alive, defenders {defenders} of "
    "{all_defenders} alive · {player}.",
    "player_dead": "{id} is dead",
    "player": "{id}: {state}",
    "player_health": "HP {health}",
    "info_two": "Frame {frame}: {parts}.",
    "part_sight": "sight {sight}",
    "part_view": "view {yaw} degrees",
    "part_turned": "turned {turn} degrees",
    "part_shot": "shot",
    "part_hit": "hit",
}


def block(name: str) -> str:
    """The table of the script `name` ("live", "player" or "map3d") as an element of the page."""
    table: dict[str, object] = dict({"live": LIVE_JS, "player": PLAYER_JS, "map3d": MAP3D_JS}[name])
    if name != "live":
        table["keys"] = shortcut_keys()
    return f'<script type="application/json" id="text-{name}">{embed(table)}</script>'


def embed(document: Mapping[str, object]) -> str:
    """JSON that is safe inside a `script` element: nothing in it can close the element or start a comment."""
    text = json.dumps(document, sort_keys=True, separators=(",", ":"))
    for char, code in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026")):
        text = text.replace(char, code)
    return text
