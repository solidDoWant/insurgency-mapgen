"""The settings of the owner's server as data: one file, made from the server's cfgs and theater.

``python -m mapgen.sim.server_settings CONFIG THEATERS`` writes ``server_settings.json`` beside this module;
``--check`` compares the file with the cfgs and names each difference. ``CONFIG`` is the server's game folder (the one
that holds ``cfg``) or a checkout of the server config repository; ``THEATERS`` is the folder of the theater files.
The simulator reads the file when it starts (``MAPGEN_SERVER_SETTINGS`` names another one), so a change of the server
needs no edit of code.

Only gameplay settings go into the file, by the names of `PLAYED` and `NOT_PLAYED`. Of every other setting the command
prints the name, never the value: the cfgs hold passwords and other private values.

The file holds two layers. ``settings`` is what the game itself runs: the playlist's ``cvars``, ``server.cfg``
(``+servercfgfile``), ``server_checkpoint.cfg`` (the engine runs it for the mode) and the playlist's ``forced_cvars``,
a later one winning. This is what the simulator plays. ``plugins`` holds, under the plugin's name, what only a plugin
runs: the respawn plugin ``bm2_respawn`` reads ``plugin.respawn.cfg`` and runs ``betterbots.cfg`` two seconds after a
map has started (``Timer_MapStart``). That layer is off unless a caller asks for it (`ServerSettings.with_plugin`).
A setting that ``server_checkpoint.cfg`` also sets keeps the value of that file in the layer too: the cvars that the
server's real rounds recorded have it. Where the playlist stands against the cfgs can't be read from the files. The
file lists each setting that two of them set differently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any, Final

FILE: Final = Path(__file__).with_name("server_settings.json")
ENV: Final = "MAPGEN_SERVER_SETTINGS"
SCHEMA: Final = 1
_GAME_FOLDER: Final = "server config/main/opt/insurgency-server/insurgency"
_PLAYLIST: Final = "scripts/playlists/tug2/main.playlist"
# The cfgs that the game runs, between the playlist's `cvars` and its `forced_cvars`: a later one wins.
LOAD_ORDER: Final = ("cfg/server.cfg", "cfg/server_checkpoint.cfg")
# The cfgs that only the respawn plugin reads or runs, a later one winning.
PLUGIN: Final = "bm2_respawn"
PLUGIN_FILES: Final = ("cfg/sourcemod/plugin.respawn.cfg", "cfg/betterbots.cfg")
_CHECKPOINT: Final = "cfg/server_checkpoint.cfg"

# The settings the simulator plays: those that set a field of `mapgen.sim.settings.GameSettings` ...
GAME_FIELDS: Final[dict[str, str]] = {
    "mp_roundtime": "round_time",
    "mp_cp_capture_time": "capture_time",
    "mp_cp_speedup_rate": "speedup_rate",
    "mp_cp_speedup_max": "speedup_max",
    "mp_checkpoint_counterattack_capture_speedup": "counterattack_capture_speedup",
    "mp_checkpoint_counterattack_delay": "counterattack_delay",
    "mp_checkpoint_counterattack_delay_finale": "counterattack_delay_finale",
    "mp_checkpoint_counterattack_wave_finale": "counterattack_wave_finale",
    "mp_timer_preround": "preround_time",
    "mp_coop_lobbysize": "lobby_size",
    "mp_spawnprotectontime": "spawn_protect_time",
    "mp_restricted_area_wpn_time": "restricted_area_time",
    "mp_friendlyfire_damage": "friendly_fire_damage",
    "mp_friendlyfire_damage_spawnarea": "friendly_fire_damage_spawn_area",
    "mp_player_resupply_coop_delay_base": "resupply_delay",
    "mp_player_resupply_coop_delay_max": "resupply_delay_max",
    "mp_player_resupply_coop_delay_penalty": "resupply_penalty",
    "mp_player_resupply_coop_grace": "resupply_grace",
    "mp_player_resupply_coop_grace_initial": "resupply_grace_initial",
    "mp_supply_token_max": "supply_token_max",
    "mp_supply_gain_kill_assist_threshold": "supply_kill_threshold",
    "mp_supply_gain_kill_assist_amount": "supply_kill_amount",
    "mp_supply_gain_obj_cap": "supply_capture_amount",
    "sm_botspawn_objmax": "bm2_objmax",
    "sm_botspawn_next": "bm2_retry_step",
    "sm_botspawn_capped": "bm2_capped",
    "sm_respawn_delay_team_ins": "respawn_delay",
    "sm_respawn_reinforce_time": "reinforce_time",
    "sm_respawn_reinforce_time_subsequent": "reinforce_time_subsequent",
    "sm_respawn_reinforce_multiplier": "reinforce_multiplier",
    "sm_respawn_reinforce_multiplier_base": "reinforce_multiplier_base",
    # The stock bot's dark silhouette, head's turn and look, new enemy and arousal (`mapgen.sim.jaxstock.STOCK_CVARS`).
    "bot_silhouette_range_close": "stock_dark_near",
    "bot_silhouette_light_threshold_low": "stock_light_low",
    "bot_silhouette_light_threshold_medium": "stock_light_medium",
    "bot_aim_angularvelocity_base": "stock_turn_fight",
    "bot_aim_angularvelocity_base_ooc": "stock_turn_idle",
    "ins_bot_pathfollower_aimahead": "stock_look_ahead",
    "bot_attack_aimtolerance_newthreat_time": "stock_newthreat",
    "ins_bot_arousal_suppression_falloff": "stock_falloff_suppressed",
    "ins_bot_arousal_combat_falloff": "stock_falloff_combat",
    "ins_bot_arousal_default_falloff": "stock_falloff_default",
    # The movement and damage rules, which a play reads as `mapgen.sim.settings.PlayValues`.
    "sv_stopspeed_prone": "stop_speed_low",
    "sv_crawl_grace_timer": "crawl_grace",
    "player_slide_speedfrac_max": "slide_speedfrac_max",
    "player_slide_speedfrac_warmup": "slide_speedfrac_warmup",
    "player_slide_warmup_interval": "slide_warmup_interval",
    "mp_fall_speed_safe": "fall_speed_safe",
    "mp_fall_speed_fatal": "fall_speed_fatal",
    "mp_fall_damage_threshold": "fall_damage_threshold",
    "ins_cache_health": "cache_health",
    "func_breakdmg_bullet": "breakdmg_bullet",
    "func_breakdmg_club": "breakdmg_club",
    "func_breakdmg_explosive": "breakdmg_explosive",
    "sv_slowonhit": "slow_on_hit",
    "player_slide_probe_dot": "slide_probe_dot",
    "player_slide_sample_period": "slide_sample_period",
    "player_slide_impact_epsilon": "slide_impact_epsilon",
}
# ... the game's switches, which hold the game's own value when no cfg sets them ...
_SWITCHES: Final = {
    "mp_checkpoint_counterattack_disable": "counterattack_disable",
    "mp_checkpoint_counterattack_always": "counterattack_always",
    "mp_supply_gain": "supply_gain",
    "mp_friendlyfire_explosives": "friendly_fire_explosives",
}
# ... the switch of the respawn plugin, the lives of its pool for each number of players, the theater's name ...
_PLUGIN_SWITCH: Final = "sm_respawn_enabled"
_LIVES: Final = "sm_respawn_lives_team_ins_player_count_"
_THEATER: Final = "mp_theater_override"
# ... and what a stock bot does (`mapgen.sim.jaxstock.STOCK_CVARS`, `mapgen.build.bot_settings`).
BOT_CVARS: Final = (
    "bot_attack_burst_maxtime",
    "bot_attack_burst_mintime",
    "bot_attack_retarget_maxtime",
    "bot_attack_retarget_mintime",
    "bot_attackdelay_base",
    "bot_attackdelay_frac_desiredrange",
    "bot_attackdelay_frac_difficulty_easy",
    "bot_attackdelay_frac_difficulty_hard",
    "bot_attackdelay_frac_difficulty_impossible",
    "bot_attackdelay_frac_hipfirerange",
    "bot_attackdelay_frac_maxrange",
    "bot_attackdelay_frac_outofrange",
    "bot_attackdelay_frac_outsidefov",
    "bot_aim_aimtracking_base",
    "bot_aim_aimtracking_frac_impossible",
    "bot_aim_angularvelocity_frac_hard",
    "bot_aim_angularvelocity_frac_impossible",
    "bot_aim_angularvelocity_frac_sprinting_target",
    "bot_aim_attack_aimtolerance_frac_impossible",
    "bot_silhouette_range_movement",
    "bot_damage",
    "bot_recoil_multiplier",
    "bot_attack_aimtolerance_newthreat_amt",
    "ins_bot_attack_pistol_fire_rate",
    "bot_attack_aimpenalty_time_frac_dark",
    "bot_attack_aimpenalty_amt_close",
    "bot_attack_aimpenalty_amt_far",
    "bot_attack_aimpenalty_time_close",
    "bot_attack_aimpenalty_time_far",
    "ins_bot_suppressing_fire_duration",
    "ins_bot_suppress_visible_requirement",
    "bot_vis_recognizetime_base",
    "bot_vis_recognizetime_frac_easy",
    "bot_vis_recognizetime_frac_hard",
    "bot_vis_recognizetime_frac_impossible",
    *(
        f"ins_bot_arousal_frac_{what}_{level}"
        for what in ("recognizetime", "angularvelocity", "aimtolerance", "aimtracking", "attackdelay")
        for level in ("min", "med", "max")
    ),
    "ins_bot_arousal_combat_max",
    "ins_bot_arousal_firing_max",
    "ins_bot_arousal_suppression_max",
)
_HEARING: Final = (
    "ins_bot_radio_range",
    "bot_hearing_silenced_weapon_sound_reduction",
    "ins_bot_friendly_death_hearing_distance",
)
# Rockets (`CINSBotFireRPG::HasRPGTarget`) and aiming into the dark (`CINSNextBot::ApplyAimPenalty`).
_AIMING: Final = (
    "ins_bot_rpg_minimum_firing_distance",
    "ins_bot_rpg_minimum_player_cluster",
    "ins_bot_rpg_player_cluster_radius",
    "bot_attack_aimpenalty_amt_frac_dark",
    "bot_attack_aimpenalty_time_frac_dark",
)
# Where a person's gun points beside the view (`mapgen.sim.gunaim.SETTINGS`).
_HANDLING: Final = ("fov_desired", "viewmodel_fov", "sv_simulatebreathing")
# The difficulty of the bots and the factors of its levels that `BOT_CVARS` lacks (`mapgen.sim.jaxstock`).
_DIFFICULTY: Final = (
    "ins_bot_difficulty",
    "bot_aim_aimtracking_frac_easy",
    "bot_aim_aimtracking_frac_hard",
    "bot_aim_angularvelocity_frac_easy",
    *(f"bot_attack_aimpenalty_amt_frac_{level}" for level in ("easy", "hard", "impossible")),
)
# Settings that the cfgs set and the game's library reads nowhere, or only in a debug print or in a function that
# nothing calls (static read of `server_srv.so`): they change nothing on the server, so the simulator has no rule for
# them either.
UNREAD_BY_THE_GAME: Final = (
    "bot_aim_angularvelocity_frac_sprinting_target",
    "bot_attack_aimtolerance_newthreat_amt",
    "bot_attack_retarget_maxtime",
    "bot_attack_retarget_mintime",
    "bot_rpg_spawn_attackdelay",
    "ins_bot_attack_pistol_fire_rate",  # `CINSNextBot::GetPistolFireRate` has no caller
    "ins_bot_radio_range",  # its only use words a line that co-op drops (ledger `stock_bot.sharing`)
    *(
        f"ins_bot_arousal_frac_{what}_{level}"
        for what in ("aimtolerance", "attackdelay")
        for level in ("min", "med", "max")
    ),
)
# Of `BOT_CVARS`, those that no rule of the simulator reads yet.
_BOTS_NOT_PLAYED: Final = (
    # `TOLERANCE` of the stock bots is a constant of the simulator, so its difficulty factor has nothing to scale.
    "bot_aim_attack_aimtolerance_frac_impossible",
    *UNREAD_BY_THE_GAME,
    "bot_attackdelay_frac_outsidefov",
    "bot_silhouette_range_movement",
    "bot_damage",
)
PLAYED: Final = frozenset(
    (
        *GAME_FIELDS,
        *_SWITCHES,
        _THEATER,
        *(f"{_LIVES}{n:02d}" for n in range(1, 21)),
        *BOT_CVARS,
        *_HEARING,
        *_AIMING,
        *_HANDLING,
        *_DIFFICULTY,
        "mp_supply_token_base",  # the exams' supply points (`mapgen.sim.kit_draw.EXAM_BUDGETS`)
    )
) - frozenset(_BOTS_NOT_PLAYED)
# Gameplay settings whose values the file keeps although the simulator does not read them.
NOT_PLAYED: Final = frozenset(
    (
        *_BOTS_NOT_PLAYED,
        _PLUGIN_SWITCH,
        "mp_supply_token_bot_base",
        "mp_supply_rate_losing_team_high",
        "mp_supply_rate_losing_team_low",
        "mp_supply_rate_winning_team_high",
        "mp_supply_rate_winning_team_low",
        "mp_maxgames",
        "mp_maxrounds",
        "mp_roundlives",
        "mp_winlimit_coop",
        "mp_cp_deteriorate_time",
        "mp_cp_proximity_distance",
        "mp_cp_proximity_distance_sabotage",
        "mp_conquer_last_man_standing_capture_speedup",
        "mp_friendlyfire",
        "mp_timer_postround",
        "mp_timer_postgame",
        "mp_timer_pregame",
        "mp_minteamplayers",
        "mp_coop_min_bots",
        "mp_coop_max_bots",
        "mp_player_resupply_delay_base",
        "mp_player_resupply_delay_max",
        "mp_voice_max_distance",
        "mp_voice_use_3d_voip",
        "sv_alltalk",
        "sv_alltalk_dead",
        "sv_deadtalk",
        "sv_deadtalk_team",
        "sv_deadvoice",
        "sv_footsteps",
        "sv_playlist",
        "host_timescale",
        "ins_bot_change_difficulty",
        "ins_bot_count_checkpoint",
        "ins_bot_count_checkpoint_default",
        "ins_bot_count_checkpoint_max",
        "ins_bot_count_checkpoint_min",
        "ins_bot_enemy_seen_notify_distance",
        "ins_bot_max_grenade_range",
        "ins_bot_max_setup_gate_defend_range",
        "ins_bot_min_setup_gate_defend_range",
        "ins_bot_retreat_to_cover_range",
        "ins_bot_rpg_player_cluster_bloat",
        "sm_revive_enabled",
        "sm_botspawns_min_player_distance",
        "sm_botspawns_min_objective_distance",
        "sm_respawn_type_team_sec",
        "sm_respawn_type_team_ins",
        "sm_respawn_lives_team_sec",
        "sm_respawn_counterattack_type",
        "sm_respawn_counter_chance",
        "sm_respawn_min_counter_dur_sec",
        "sm_respawn_max_counter_dur_sec",
        "sm_respawn_final_counter_dur_sec",
        "sm_respawn_security_on_counter",
        "sm_respawn_delay_team_sec",
        *(f"sm_respawn_delay_team_sec_player_count_{n:02d}" for n in range(1, 21)),
        "sm_respawn_enable_track_ammo",
        "sm_respawn_fatal_chance",
        "sm_respawn_fatal_head_chance",
        "sm_heal_cap_for_bonus",
        "sm_revive_cap_for_bonus",
        "sm_heal_amount_medpack",
        "sm_heal_amount_paddles",
        "sm_non_medic_heal_amt",
        "sm_non_medic_revive_hp",
        "sm_non_medic_heal_self_max",
        "sm_non_medic_max_heal_other",
        "sm_non_medic_revive_time",
        "sm_minor_wound_dmg",
        "sm_moderate_wound_dmg",
        "sm_minor_revive_time",
        "sm_moderate_revive_time",
        "sm_critical_revive_time",
        "sm_elite_counter_attacks",
        "sm_finale_counter_spec_enabled",
    )
)
# Names that only run or describe the server.
_ADMINISTRATION: Final = re.compile(
    r"^(exec|echo|hostname|fps_max|rcon_\w+|sv_(workshop|lan|log|region|allow|download|pure|vote|map_voting|tags|hibernate"
    r"|visiblemaxplayers|hud|voiceenable|nwi|max|min)\w*|mp_(allowspectators|autokick|tkpunish)"
    r"|sm_respawn_enable_donor_tag)$"
)
_NAME: Final = re.compile(r"^[a-z][a-z0-9_]{1,79}$")
_PLAYER_KEYS: Final = ("speed/", "stamina/", "suppression/")


class ServerSettingsError(ValueError):
    """The settings file or a cfg can't be read."""


def _value(text: str) -> str:
    text = text.strip().strip('"').strip()
    return f"0{text}" if text.startswith(".") else text


def cfg_lines(text: str) -> list[tuple[str, str]]:
    """Each ``name value`` of a cfg, without comments and ``sm_cvar``."""
    out = []
    for line in text.splitlines():
        words = line.split("//")[0].split(None, 1)
        if words and words[0].strip('"') == "sm_cvar":
            words = words[1].split(None, 1) if len(words) > 1 else []
        if words:
            out.append((words[0].strip('"').lower(), _value(words[1]) if len(words) > 1 else ""))
    return out


def playlist_lines(text: str, block: str) -> list[tuple[str, str]]:
    """Each ``name value`` of the playlist's block ``cvars`` or ``forced_cvars``."""
    plain = "\n".join(line.split("//")[0] for line in text.splitlines())
    found = re.search(rf'"{block}"\s*\{{([^{{}}]*)\}}', plain)
    return [] if found is None else [(n.lower(), v) for n, v in re.findall(r'"([^"]+)"\s+"([^"]*)"', found[1])]


def _sources(folder: Path) -> list[tuple[str, list[tuple[str, str]]]]:
    missing = [name for name in (*LOAD_ORDER, *PLUGIN_FILES) if not (folder / name).is_file()]
    if missing:
        raise ServerSettingsError(f"{folder} holds no {', '.join(missing)}")
    playlist = folder / _PLAYLIST
    text = playlist.read_text(errors="replace") if playlist.is_file() else ""
    return [
        ("playlist cvars", playlist_lines(text, "cvars")),
        *((name, cfg_lines((folder / name).read_text(errors="replace"))) for name in (*LOAD_ORDER, *PLUGIN_FILES)),
        ("playlist forced_cvars", playlist_lines(text, "forced_cvars")),
    ]


def _player_values(theaters: Path, name: str) -> dict[str, float]:
    """The player block's movement values in the checkpoint theater `name`."""
    from mapgen.build import theater  # noqa: PLC0415 - only the command parses a theater

    stem = name if name.endswith("_checkpoint") else f"{name}_checkpoint"
    record = theater.player_record(theater.load_path(theaters / f"{stem}.theater"))
    if record is None:
        raise ServerSettingsError(f"the theater {stem} has no player block")
    return {
        key: v.value
        for key, v in sorted(record.values.items())
        if key.startswith(_PLAYER_KEYS) and isinstance(v.value, (int, float))
    }


def _digest(document: Mapping[str, Any]) -> str:
    hashed = {k: document.get(k) for k in ("settings", "plugins", "theater")}
    text = json.dumps(hashed, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def build(config: Path, theaters: Path) -> dict[str, Any]:
    """The settings document of the server in `config` with the theater files in `theaters`."""
    folder = config / _GAME_FOLDER if (config / _GAME_FOLDER).is_dir() else config
    seen: dict[str, dict[str, str]] = {}
    settings: dict[str, str] = {}
    plugin: dict[str, str] = {}
    other: set[str] = set()
    administration: set[str] = set()
    unreadable = 0
    for source, lines in _sources(folder):
        for name, raw in lines:
            # The engine adds the game mode to a theater's name itself.
            value = raw.removesuffix("_checkpoint") if name == _THEATER else raw
            if name in PLAYED or name in NOT_PLAYED:
                seen.setdefault(name, {})[source] = value
                (plugin if source in PLUGIN_FILES else settings)[name] = value
            elif not _NAME.match(name):
                unreadable += 1
            elif _ADMINISTRATION.match(name):
                administration.add(name)
            else:
                other.add(name)
    if _THEATER not in settings:
        raise ServerSettingsError(f"no cfg sets {_THEATER}")
    plugin = {n: v for n, v in plugin.items() if _CHECKPOINT not in seen[n]}
    lives = [plugin.get(f"{_LIVES}{n:02d}") for n in range(1, 21)]
    if lives[0] is not None and any(v is not None and int(v) != n * int(lives[0]) for n, v in enumerate(lives, 1)):
        raise ServerSettingsError(f"{_LIVES}NN is not the same number for each player; the simulator can't play that")
    document: dict[str, Any] = {
        "schema": SCHEMA,
        "settings": dict(sorted(settings.items())),
        "plugins": {PLUGIN: dict(sorted(plugin.items()))},
        "theater": {"name": settings[_THEATER], "player": _player_values(theaters, settings[_THEATER])},
        # A value of 1 and of 1.0 is one value.
        "conflicts": {n: v for n, v in sorted(seen.items()) if len({_number(x) for x in v.values()}) > 1},
        "not_played": sorted(n for n in {**plugin, **settings} if n in NOT_PLAYED),
        "unknown": sorted(other),
        "administration": sorted(administration),
        "unreadable_lines": unreadable,
    }
    document["hash"] = _digest(document)
    return document


def _number(text: str) -> float | str:
    try:
        return float(text)
    except ValueError:
        return text


def differences(committed: Mapping[str, Any], server: Mapping[str, Any]) -> list[str]:
    """One line for each setting, theater value and unknown name in which the file and the server differ."""
    out = []
    for title, ours, theirs in (
        ("setting", committed["settings"], server["settings"]),
        ("theater value", committed["theater"]["player"], server["theater"]["player"]),
        (f"{PLUGIN} setting", committed["plugins"][PLUGIN], server["plugins"][PLUGIN]),
    ):
        for name in sorted(set(ours) | set(theirs)):
            a, b = ours.get(name), theirs.get(name)
            if a is None or b is None or _number(str(a)) != _number(str(b)):
                unset = "not set"
                out.append(f"{title} {name}: file {unset if a is None else a}, server {unset if b is None else b}")
    if committed["theater"]["name"] != server["theater"]["name"]:
        out.append(f"theater: file {committed['theater']['name']}, server {server['theater']['name']}")
    for name in sorted(set(server["unknown"]) - set(committed["unknown"])):
        out.append(f"new setting the simulator doesn't know: {name}")
    return out


@dataclass(frozen=True)
class ServerSettings:
    """The settings file as the simulator reads it."""

    settings: Mapping[str, str]
    player: Mapping[str, float]
    theater: str
    hash: str
    plugins: Mapping[str, Mapping[str, str]]

    def with_plugin(self, name: str = PLUGIN) -> ServerSettings:
        """These settings with the layer of the plugin `name` switched on."""
        return replace(self, settings={**self.settings, **self.plugins[name]})

    def number(self, name: str, default: float) -> float:
        """The server's value of `name`; `default`, the game's own value, when no cfg sets it."""
        value = self.settings.get(name)
        return default if value is None else float(value)

    def game_fields(self) -> dict[str, Any]:
        """The fields of `mapgen.sim.settings.GameSettings` that the server sets, without those it leaves alone."""
        out: dict[str, Any] = {
            field: float(self.settings[name]) for name, field in GAME_FIELDS.items() if name in self.settings
        }
        whole = ("speedup_max", "lobby_size", "reinforce_multiplier", "reinforce_multiplier_base", "slow_on_hit")
        for field in (*whole, *(f for f in GAME_FIELDS.values() if f.startswith("supply_"))):
            if field in out:
                out[field] = int(out[field])
        if f"{_LIVES}01" in self.settings:  # only with the respawn plugin's layer
            out["lives_per_player"] = int(self.settings[f"{_LIVES}01"])
        # The game's own counterattacks (both cvars are 0 in the library). What the server's plugins do (their odds and
        # lengths, their placing of respawns, their pool of lives) is not part of these settings.
        # `mp_supply_gain` is on in the library.
        out |= {field: bool(self.number(name, name == "mp_supply_gain")) for name, field in _SWITCHES.items()}
        return out


def read(path: Path) -> ServerSettings:
    """The settings file at `path`; its hash must be that of its values, so an edit by hand is found."""
    try:
        document = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise ServerSettingsError(f"can't read the server settings file {path}: {e}") from None
    if document.get("schema") != SCHEMA or document.get("hash") != _digest(document):
        raise ServerSettingsError(f"{path} is not a settings file of schema {SCHEMA} with the hash of its values")
    theater = document["theater"]
    return ServerSettings(
        document["settings"], theater["player"], theater["name"], document["hash"], document["plugins"]
    )


@cache
def load() -> ServerSettings:
    """The settings the simulator plays: the committed file, or the one `MAPGEN_SERVER_SETTINGS` names."""
    return read(Path(os.environ.get(ENV) or FILE))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mapgen.sim.server_settings", description=__doc__.split("\n")[0])
    parser.add_argument("config", type=Path, help="the server's game folder, or a checkout of the config repository")
    parser.add_argument("theaters", type=Path, help="the folder of the theater files")
    parser.add_argument("--out", type=Path, default=FILE)
    parser.add_argument("--check", action="store_true", help="compare the file with the server and write nothing")
    args = parser.parse_args(argv)
    server = build(args.config, args.theaters)
    lines = differences(json.loads(args.out.read_text()), server) if args.check else []
    for line in lines:
        print(line)
    if not args.check:
        args.out.write_text(json.dumps(server, indent=2) + "\n")
        print(f"wrote {args.out}: {len(server['settings'])} settings, hash {server['hash'][:12]}")
    for name, values in server["conflicts"].items():
        print(f"set differently: {name}: {', '.join(f'{k} {v}' for k, v in values.items())} (the last one wins)")
    unread = [n for n in server["not_played"] if n in UNREAD_BY_THE_GAME]
    print(f"not played by the simulator: {', '.join(n for n in server['not_played'] if n not in unread)}")
    print(f"set in the cfgs but read by no rule of the game: {', '.join(unread) or 'none'}")
    print(f"not known to the simulator: {', '.join(server['unknown']) or 'none'}")
    print(f"taken as server administration: {len(server['administration'])} names")
    if args.check:
        print(f"{len(lines)} differences")
    return 1 if lines else 0


if __name__ == "__main__":
    sys.exit(main())
