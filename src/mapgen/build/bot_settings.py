"""The bot settings of the owner's servers, for an engine-check run that measures a stock bot.

The round server of an engine check runs the game's defaults. The owner's servers change how a stock bot aims, sees
and fires in ``cfg/betterbots.cfg`` (server config, ``main`` tree of the tug2 reference repository, commit
``9a2b630``). ``BOT_SETTINGS`` holds each cvar of that file that can change the fire of a bot that stands and sees
one player. It leaves out the cvars of grenades, rockets, movement, hearing and spawning. The file sets no
``ins_bot_difficulty``; the entry here is 1 (normal), the game's default, at which the exams play the stock bots.
"""

from __future__ import annotations

from collections.abc import Collection

# Under the game folder of the round server; ``StockFireApplySettings`` (mapgen_stock_fire.inc) reads it.
BOT_SETTINGS_FILE = "addons/sourcemod/data/mapgen_bot_settings.txt"
BOT_SETTINGS: tuple[tuple[str, str], ...] = (
    ("ins_bot_difficulty", "1"),
    ("bot_attack_burst_maxtime", "3"),
    ("bot_attack_burst_mintime", "1"),
    ("bot_attack_retarget_maxtime", "0.75"),
    ("bot_attack_retarget_mintime", "0.4"),
    ("bot_attackdelay_base", "0.75"),
    ("bot_attackdelay_frac_desiredrange", "0.3"),
    ("bot_attackdelay_frac_difficulty_easy", "0.5"),
    ("bot_attackdelay_frac_difficulty_hard", "0.4"),
    ("bot_attackdelay_frac_difficulty_impossible", "0.2"),
    ("bot_attackdelay_frac_hipfirerange", "0.75"),
    ("bot_attackdelay_frac_maxrange", "1"),
    ("bot_attackdelay_frac_outofrange", "0.5"),
    ("bot_attackdelay_frac_outsidefov", "0.5"),
    ("bot_aim_aimtracking_base", "0.4"),
    ("bot_aim_aimtracking_frac_impossible", "0.7"),
    ("bot_aim_angularvelocity_frac_hard", "1.3"),
    ("bot_aim_angularvelocity_frac_impossible", "1.2"),
    ("bot_aim_angularvelocity_frac_sprinting_target", "1.6"),
    ("bot_aim_attack_aimtolerance_frac_impossible", "0.5"),
    ("bot_silhouette_range_movement", "4000"),
    ("bot_damage", "0.25"),
    ("bot_recoil_multiplier", "0.3"),
    ("bot_attack_aimtolerance_newthreat_amt", "1.5"),
    ("ins_bot_attack_pistol_fire_rate", "3"),
    ("bot_attack_aimpenalty_time_frac_dark", "1.6"),
    ("bot_attack_aimpenalty_amt_close", "25"),
    ("bot_attack_aimpenalty_amt_far", "45"),
    ("bot_attack_aimpenalty_time_close", "0.85"),
    ("bot_attack_aimpenalty_time_far", "8"),
    ("ins_bot_suppressing_fire_duration", "5.0"),
    ("ins_bot_suppress_visible_requirement", "0.25"),
    ("bot_vis_recognizetime_base", "0.8"),
    ("bot_vis_recognizetime_frac_easy", "0.7"),
    ("bot_vis_recognizetime_frac_hard", "0.5"),
    ("bot_vis_recognizetime_frac_impossible", "0.4"),
    ("ins_bot_arousal_frac_recognizetime_min", "0.8"),
    ("ins_bot_arousal_frac_recognizetime_med", "0.85"),
    ("ins_bot_arousal_frac_recognizetime_max", "0.5"),
    ("ins_bot_arousal_frac_angularvelocity_min", "1.05"),
    ("ins_bot_arousal_frac_angularvelocity_med", "1.6"),
    ("ins_bot_arousal_frac_angularvelocity_max", "1.6"),
    ("ins_bot_arousal_frac_aimtolerance_min", "1.15"),
    ("ins_bot_arousal_frac_aimtolerance_med", "1.15"),
    ("ins_bot_arousal_frac_aimtolerance_max", "1.25"),
    ("ins_bot_arousal_frac_aimtracking_min", "1.9"),
    ("ins_bot_arousal_frac_aimtracking_med", "1.6"),
    ("ins_bot_arousal_frac_aimtracking_max", "0.85"),
    ("ins_bot_arousal_frac_attackdelay_min", "0.85"),
    ("ins_bot_arousal_frac_attackdelay_med", "0.7"),
    ("ins_bot_arousal_frac_attackdelay_max", "0.4"),
    ("ins_bot_arousal_combat_max", "10"),
    ("ins_bot_arousal_firing_max", "10"),
    ("ins_bot_arousal_suppression_max", "12"),
)


def settings_text(without: Collection[str] = ()) -> str:
    """The settings file the plugin reads: one ``name value`` line for each cvar that is not in ``without``."""
    return "".join(f"{name} {value}\n" for name, value in BOT_SETTINGS if name not in without)
