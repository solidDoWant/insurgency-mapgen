"""Where every field of a level-0, level-1 and level-2 observation comes from.

A policy of level 1 or 2 sees only what its bot knows or remembers, as a player does. Every observation field
therefore states one source (`Source`). The registries below are checked against the observation types by
`tests/sim/test_observation_sources.py`: a field with no source, or a stale entry, fails the test, so a new field
cannot be added without saying where it comes from.

`Source.UNMODELLED` marks a field that still reads the simulator's world state (or a team member's raw state)
without a perception, memory or channel model in between. Such a field is a known leak of the design rule. It
is listed in `UNMODELLED` with the way to fix it, and the test pins that list, so it can only shrink: a new field
can never be added as unmodelled without editing the test.
"""

from __future__ import annotations

from enum import Enum
from typing import Final, NamedTuple

from mapgen.sim import level0env, level1env, level2env


class Source(Enum):
    OWN_STATE = "the bot's own health, ammo, weapon, stance, position or knobs"
    PERCEPTION = "its current sight, hearing and noise, as level 0 models them"
    MEMORY = "its memory of earlier perception, aged, with noise that grows with time"
    TEAM_CHANNEL = "information a player gets from the team, with its own delay and noise"
    MAP_KNOWLEDGE = "what a player knows before the round: layout, objectives, spawns, server settings"
    HOST_ONLY = "read by the host (replays, scores, indexing), never fed to a policy"
    UNMODELLED = "reads the simulator's state with no model in between: a leak to remove"


OWN, P, M, T, K, H, U = (
    Source.OWN_STATE,
    Source.PERCEPTION,
    Source.MEMORY,
    Source.TEAM_CHANNEL,
    Source.MAP_KNOWLEDGE,
    Source.HOST_ONLY,
    Source.UNMODELLED,
)

LEVEL0: Final[dict[str, Source]] = {
    "time": K,
    "position": OWN,
    "yaw": OWN,
    "pitch": OWN,
    "knobs": OWN,
    "skill": OWN,
    "server": OWN,
    "waypoint": K,
    "route_point": K,
    "next_link": K,
    "lookahead": K,
    "target_position": H,
    "target_visible": H,
    "target_seen": M,
    "target_velocity": M,
    "target_age": M,
    "target_never_seen": M,
    "view_rate": OWN,
    "speed": OWN,
    "on_ground": OWN,
    # The current sight of the target: it must follow the same sight test that updates `target_seen`, so a
    # detection chance added to level-0 sight must apply to it too.
    "exposure": P,
    "last_choices": OWN,
    # How long it has held its breath, the cooldown left and whether its key is down: its own.
    "breath": OWN,
    "ray_dist": P,
    "ray_floor": P,
    "ray_low": P,
    "ammo_estimate": OWN,
    "reloading": OWN,
    "shot_wait": OWN,
    "recoil_settled": OWN,
    "bipod_down": OWN,
    # The fire mode of its gun and whether a change of it is under way: the bot pressed the button itself.
    "fire_mode": OWN,
    "magazines": OWN,
    "weapon_wait": OWN,
    # The launcher in the bot's hands: out or away, and a switch under way. It knows both, as it knows its ammunition.
    "launcher_out": OWN,
    "launcher_switching": OWN,
    # The stat vector of its own weapon (`level0loadout.weapon_vectors`): the TUG table's values of the played
    # weapon (`weapon_stats.gun_vector`), its gun row and kit recoil values, and the damage the hit model lands
    # for the drawn ammo, with 0 in the columns the episode does not play. What a player knows of the gun in hand.
    "own_weapon": OWN,
    # A glance at the target's model: the armour vector (`weapon_stats.armour_vector`, the theater's gear hit-group
    # factors) of the class read, misread more often with range, and never the target's ammo. The misread curve is
    # interim (`level0loadout.MISREAD_CURVE`).
    "armour_seen": P,
    # The armour class the bot wears itself (`level0loadout.ARMOUR_CLASSES`), one-hot: it knows what it put on.
    "own_armour": OWN,
    # The weight the bot carries over the heaviest kit: it knows its own load.
    "own_weight": OWN,
    # The level-0 command's weight of time against risk: level 1 sets it, as it sets the route.
    "urgency": K,
    # The level-0 order: level 1 gives it, as it gives the route.
    "order": K,
    # What the conflict rows did to the order this step: the bot's own state decides them.
    "conflict_flag": OWN,
    "conflict_rows": OWN,
    # With orders, the bot's own velocity and stance, which level 0 also reads under level 1.
    "velocity": OWN,
    "crouched": OWN,
    "prone": OWN,
    "sights": OWN,
    # The bot's own health, which its falls take: it feels its own hurt.
    "health": OWN,
}

LEVEL1: Final[dict[str, Source]] = {
    "time": K,
    "time_left": K,
    "objective_status": T,
    "capture_progress": T,
    "alive": OWN,
    "area": OWN,
    "position": OWN,
    "sees_enemy": P,
    "goal_kind": OWN,
    "goal_area": OWN,
    "ammo": OWN,
    "magazines": OWN,
    "knobs": OWN,
    "settings": K,
    "ally_position": T,
    "ally_in_sight": P,
    "ally_place_known": T,
    "ally_place_ago": T,
    "ally_place_error": T,
    "ally_alive": T,
    "ally_sees_enemy": T,
    "ally_mask": K,
    "enemy_position": M,
    "enemy_seen_ago": M,
    "enemy_known": M,
    "enemy_in_sight": P,
    "health": OWN,
    "health_age": OWN,
    "area_ids": H,
    "area_features": M,
    "area_mask": K,
    "heard_ago": P,
    "heard_bearing": P,
    "heard_distance": P,
    "heard_known": P,
    "seen_fire_ago": P,
    "seen_fire_position": P,
    "seen_fire_kind": P,
    "seen_fire_known": P,
    "hit_direction": P,
    "hit_ago": P,
    "enemy_uncertainty": M,
    "enemy_event_ago": M,
    "enemy_event_known": M,
    "enemy_shot_count": M,
    "explosives_held": OWN,
    "magazine_capacity": OWN,
    "area_offset": OWN,
    "player_slots": K,  # the number of player rows of the input: only its width is read
    "gun_modes": OWN,
    "has_bipod": OWN,
    "own_bipod_down": OWN,
    "has_sights": OWN,
    "own_sights": OWN,
    "own_fire_mode": OWN,
    "own_lights": OWN,
    "own_charge": OWN,
    "own_charge_position": OWN,
    "own_plant": OWN,
    "own_plant_position": OWN,
    "charge_reach": OWN,
    "molotov_reach": OWN,
    "incendiary_reach": OWN,
    "can_prone": OWN,
    "bundle_reach": OWN,
    "skill_intent": H,  # a cloning label: agent ids and world points
    "skill_aim_slot": H,
    "round_left": H,  # when the training round is cut off: the critic's value head reads it, no policy head does
    "team_truth": H,  # the training critic's true team state: the value head reads it, no policy head does
    # The bot's own level-0 state: it knows its speed, stance, weapon, reload, primitive, throw and pickup, and what
    # level 0 did to its last order (the flag and the row of the conflict table are the bot's own order's).
    "own_speed": OWN,
    "stamina": OWN,
    "own_crouch": OWN,
    "own_prone": OWN,
    "stance_changing": OWN,
    "weapon_lowered": OWN,
    "raise_in": OWN,
    "reloading": OWN,
    "reload_left": OWN,
    "primitive_kind": OWN,
    "primitive_state": OWN,
    "hold_left": OWN,
    # `throwing` is always false: the simulator keeps no throw-under-way state for level 0 yet (the learned level 0
    # that runs the throws adds it). `pickup_status` is always none until the pickup order exists.
    "throwing": OWN,
    "pickup_status": OWN,
    "conflict_flag": OWN,
    "conflict_rows": OWN,
    # The weapon cache: the map gives its place, and the HUD marks it and shows when it is lost.
    "cache_position": K,
    "cache_area": K,
    "cache_reach": K,
    "cache_stands": T,
    "round_in_play": K,  # the game state every player sees (the round clock and the freeze time)
    "in_weapon_lower_zone": K,  # the map's `func_weapon_lower` zones, which a player knows by the map
    # The scoreboard (own team, live) and the kill feed (enemy team, `CHANNELS.kill_feed_delay` late).
    "own_alive_count": T,
    "enemy_alive_count": T,
    # With lives on, the server's respawn hints (`docs/design/game-mechanics.md`, "Total enemies alive hint" row):
    # "Total enemies alive" every 30 s (`enemy_alive_count` is then that hint, with its age), the kill-feed deaths
    # since it, and the "enemies reinforce in N" and "reinforcements arrived" messages with their ages.
    "enemy_hint_age": T,
    "enemy_deaths_since_hint": T,
    "reinforce_hint": T,
    "reinforce_hint_age": T,
    "reinforce_arrived_ago": T,
    # Live grenades: what the bot sees now (position, kind, seconds since it landed; never the fuse), the landings
    # it hears (a noisy bearing and distance), and the teammates' "grenade!" callouts after the share delay. With
    # launchers on, the same rows hold the launcher rounds it sees in flight and the firing and impact it hears.
    "grenade_known": P,
    "grenade_position": P,
    "grenade_first_ago": P,
    "grenade_seen_ago": P,
    "grenade_in_view": P,
    "grenade_kind": P,
    "grenade_values": P,
    "grenade_heard_ago": P,
    "grenade_heard_bearing": P,
    "grenade_heard_distance": P,
    "grenade_heard_known": P,
    "ally_saw_grenade": T,
    # The steps the learner hears: a noisy bearing and distance, never whose they are.
    "step_heard_known": P,
    "step_heard_ago": P,
    "step_heard_bearing": P,
    "step_heard_distance": P,
    "step_heard_sound": P,
    # Fire the learner sees (its area sees the fire's area, past smoke and flash blindness) or is told of, and
    # hears (within the hearing range of the burning).
    "flame_seen_position": P,
    "flame_seen_ago": P,
    "flame_seen_known": P,
    "flame_heard_bearing": P,
    "flame_heard_distance": P,
    "flame_heard_known": P,
    # How many flames burn on the learner itself: it feels them.
    "own_flames": OWN,
    "own_air_used": OWN,
    # The game says so when a player comes into the enemy's spawn area.
    "own_restricted": OWN,
    # How deaf a blast or a flash has left the learner: its ears ring.
    "own_deaf": OWN,
    # The weapon stat blocks of the gun the bot plays, and of each enemy's gun it saw itself (a teammate's callout
    # gives a place, not a kit), from `weapon_stats.played_kit_vectors`.
    "gun_rows": OWN,
    "gun_mask": OWN,
    "gun_place": OWN,
    "enemy_gun": M,
    # The armour class the bot wears, and the class of each enemy it saw itself (one-hot, all 0 for an unseen one).
    # It knows the spawn protection rule and its own clock.
    "own_protected": OWN,
    # Its view blurs, so it feels it.
    "own_suppression": OWN,
    "own_armour": OWN,
    "enemy_armour": M,
    # Reserved columns of the contract switch, all 0 for now. A teammate's velocity is seen, else told after the
    # share delay; its goal, class and kit come over the team channel. The rest is the bot's own:
    # the allowed items are what the class gives, the resupply timer, budget and pending flag its own
    # state.
    "ally_velocity": T,
    "ally_known": T,
    "ally_report_age": T,
    "ally_next_waypoint": T,
    "resupply_in": OWN,
    "supply_budget": OWN,
    "kit_change_pending": OWN,
    "allowed_items": OWN,
    # The order from above (contract switch): the bot's own order, as the goal of `goal_kind` is. The waypoints come
    # from the order's route or the nav mesh, relative to the bot's own position; the watch point is the order's.
    "order_kind": OWN,
    "order_center": OWN,
    "order_urgency": OWN,
    "order_waypoints": OWN,
    "watch_point": OWN,
    "has_watch": OWN,
    "order_age": OWN,
    "utility_kind": OWN,
    "utility_center": OWN,
    "utility_age": OWN,
    # The dropped items the bot itself saw (contract switch): a slot is a memory of its own sightings, a position
    # last seen and a belief of fill and count; teammates share none. Only the sight test of now is perception.
    "item_known": M,
    "item_position": M,
    "item_seen_ago": M,
    "item_in_sight": P,
    "item_kind": M,
    "item_class": M,
    "item_fill": M,
    "item_grenade_kind": M,
    "item_count": M,
    "item_not_found": M,
}

LEVEL2: Final[dict[str, Source]] = {
    # The kinds of explosives each bot called out as thrown.
    "thrown": T,
    # The commander knows which objective of the map is a cache.
    "takes_cache": K,
    # The place of the objective's cache, which the map shows, and the health that the server's setting gives one.
    "cache_place": K,
    "cache_health": K,
    # The health the cache lost by hits that a living member of the team saw or did.
    "cache_seen": T,
    # Called out by the bots, after the report delay.
    "sound_place": T,
    "sound_amount": T,
    "time": K,
    "stage": T,
    "stage_time": T,
    "alive": T,
    "area": T,
    "position": T,
    "sees_enemy": T,
    "objective_progress": T,
    "counterattack": T,
    "skill": OWN,
    "server": OWN,
    "side": K,
    "knobs": OWN,
    "settings": K,
    "key": H,
    "round_key": H,
    # The kit block of each of the commander's own bots, from `weapon_stats.played_kit_vectors`.
    "kit": OWN,
    # What each bot calls out of its goal and its utility order, delayed and lost like the other reports.
    "goal_status": T,
    "utility_status": T,
    # Each bot's last delivered `kit` report: the team channel, after `report_delay`.
    "kit_report": T,
    # The sighting events the bots reported (level contract), after the report delay and loss.
    "known_enemy": T,
    "known_enemy_reporter": T,
    "known_enemy_position": T,
    "known_enemy_age": T,
}

REGISTRIES: Final[dict[str, tuple[type[NamedTuple], dict[str, Source]]]] = {
    "level0": (level0env.Observation, LEVEL0),
    "level1": (level1env.Observation, LEVEL1),
    "level2": (level2env.CommanderObs, LEVEL2),
}

# The fields that still leak, by observation. This list may only shrink.
UNMODELLED: Final[dict[str, frozenset[str]]] = {
    name: frozenset(f for f, s in fields.items() if s is Source.UNMODELLED) for name, (_, fields) in REGISTRIES.items()
}
