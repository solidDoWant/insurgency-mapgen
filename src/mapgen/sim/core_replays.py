"""Replays of the exam episodes of a run of the unified core, for the dashboard.

    python -m mapgen.sim.core_replays RUN_DIR MAPS_DIR

RUN_DIR is a level folder (with `run.json`) or the folder that holds `l0/`, `l1/` and `l2/`. MAPS_DIR holds the
`*.simmap.json` files. Each held-out map is played as `mapgen.sim.core.exams` plays it: the model plays every
agent of agent 0's team, the scripted policy all others. The whole exam batch is played and the first `--keep`
lanes are recorded, so a replay is one of the episodes the exam scored (on the same device; another device may
round differently).

Each level folder gets, in `replays/`: `step-N.json` (the trajectory file of the player, plus `players` with
the events and every agent's pose, health, ammunition, reload and weapon, and the names
and basic stats of the weapons held), and for each episode a light record
(`episode-light/1`) and a full one (`episode-full/1`), so no re-run is needed. Positions are in world
coordinates. Level 0, Level 1 (L1 -> L0), and Level 2 (L2 -> L1 -> L0, L2 -> L0, or L2 -> scripted) are all
supported.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.build.core_policy import weapon_ids
from mapgen.report.episode_schema import (
    CORE_FIELDS,
    CORE_UTILITY_FIELDS,
    FULL_SCHEMA,
    LIGHT_SCHEMA,
    validate_full,
    validate_light,
)
from mapgen.sim.core import exams, train_runner
from mapgen.sim.core.ballistics import BallisticsTables, default_ballistics_tables
from mapgen.sim.core.checkpoint import LoadedCorePolicy, compute_checkpoint_digest, load_core_policy
from mapgen.sim.core.exams_eval import _flat_act_cap
from mapgen.sim.core.map_bridge import MapSpec, default_game_weapon_stats_doc, tables_on_default_device
from mapgen.sim.core.state import OUTCOME_ATTACK_WIN, OUTCOME_DEFEND_WIN, OUTCOME_TIMEOUT, SimState
from mapgen.sim.core.step import (
    LEGACY_OBS_LAYOUT_VERSION,
    LEGACY_V6_OBS_LAYOUT_VERSION,
    LEGACY_V7_OBS_LAYOUT_VERSION,
    OBS_LAYOUT_VERSION,
    sim_reset,
    sim_step,
)
from mapgen.sim.map import SimMap, read_sim_map

# The exam of the training runs: these maps are not trained on, and these are its numbers.
HELD_OUT: Final = ("heights_coop", "revolt_coop", "siege_coop", "verticality_coop")
EXAM_EPISODES: Final = 32
EXAM_TICKS: Final = 600
EXAM_SEED: Final = 42
KEEP: Final = 2
MAX_FRAMES: Final[int | None] = None
MAP_SUFFIX: Final = ".simmap.json"
STANCES: Final = ("stand", "crouch", "prone")
# Canonical names for ordnance kind codes 0..8 (`ORD_NONE`..`ORD_GL_40MM_SMOKE`).
ORDNANCE_KINDS: Final[tuple[str, ...]] = (
    "none",
    "frag",
    "smoke",
    "flash",
    "incendiary",
    "c4",
    "rocket",
    "gl_40mm_he",
    "gl_40mm_smoke",
)
# The per-frame values of each player in the `players` block of `step-N.json`, beside its track.
PLAYER_SERIES: Final = (
    "yaw", "pitch", "stance", "lean", "alive", "shot", "health", "clip", "reserve", "clip_size", "weapon", "speed",
    "reload_kind", "reload_timer",
)  # fmt: skip
OUTCOMES: Final = {
    OUTCOME_ATTACK_WIN: "attackers won",
    OUTCOME_DEFEND_WIN: "defenders won",
    OUTCOME_TIMEOUT: "time ran out",
}


class CoreReplayError(ValueError):
    """A run, checkpoint or map that no replay can be made of."""


def _snapshot(state: SimState, keep: int, tables: Any, directive: Any = None) -> dict[str, jax.Array]:
    agents, objectives, world = state.agents, state.objectives, state.world
    weapons = (
        tables.weapon_tables if isinstance(tables.weapon_tables, BallisticsTables) else default_ballistics_tables()
    )
    weapon = agents.weapon.weapon_id
    clip_size = jnp.where(weapon >= 0, weapons.clip_size[jnp.clip(weapon, 0, weapons.clip_size.shape[0] - 1)], 0)
    snap: dict[str, jax.Array] = {
        name: value[:keep]
        for name, value in (
            ("pos", agents.pos),
            ("vel", agents.vel),
            ("yaw", agents.yaw),
            ("pitch", agents.pitch),
            ("stance", agents.stance),
            ("lean", agents.motor.lean),
            ("health", agents.health),
            ("alive", agents.alive),
            ("weapon", agents.weapon.weapon_id),
            ("clip", agents.weapon.ammo_in_clip),
            ("reserve", agents.weapon.ammo_reserve),
            ("clip_size", clip_size),
            ("reload_kind", agents.weapon.reload_kind),
            ("reload_timer", agents.weapon.reload_timer),
            ("stage", objectives.stage),
            ("progress", objectives.capture_progress),
            ("outcome", objectives.outcome),
            ("ordnance_active", world.ordnance_active),
            ("ordnance_pos", world.ordnance_pos),
            ("ordnance_kind", world.ordnance_kind),
            ("ordnance_owner", world.ordnance_owner),
            ("smoke_active", world.smoke_active),
            ("smoke_pos", world.smoke_pos),
            ("fire_active", world.fire_active),
            ("fire_pos", world.fire_pos),
        )
    }
    if directive is not None:
        snap["directive_utility_kind"] = jnp.where(
            directive.has_directive[:keep], directive.utility_kind[:keep], jnp.int8(0)
        )
    if state.pickups is not None:
        snap["pickup_active"] = state.pickups.order_active[:keep]
        snap["pickup_completed"] = state.pickups.order_completed[:keep]
        snap["pickup_item_kind"] = state.pickups.order_item_kind[:keep]
        snap["pickup_ordnance_kind"] = state.pickups.order_ordnance_kind[:keep]
        snap["pickup_pos"] = state.pickups.order_pos[:keep]
    return snap


@functools.partial(
    jax.jit, static_argnames=("config", "rules", "episodes", "keep", "max_ticks", "policy_meta", "lower_meta")
)
def _rollout(
    key: jax.Array,
    tables: Any,
    policy: Any,
    lower: Any,
    *,
    config: Any,
    rules: Any,
    episodes: int,
    keep: int,
    max_ticks: int,
    policy_meta: Any,
    lower_meta: Any,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
    """The exam's rollout (the same keys, carry and action function), recording the first `keep` lanes."""
    k_reset, k_scan = jax.random.split(key)
    state, _ = sim_reset(k_reset, tables, config, batch_size=episodes, rules=rules, skip_obs=True)
    num_agents = config.caps.agents
    zero = jnp.zeros((episodes,), dtype=jnp.float32)
    carry = exams._ExamCarry(
        state=state,
        policy_hidden=jnp.zeros((episodes, num_agents, policy_meta.hidden_dim), dtype=jnp.float32),
        lower_hidden=jnp.zeros(
            (episodes, num_agents, 1 if lower_meta is None else lower_meta.hidden_dim), dtype=jnp.float32
        ),
        last_policy_action=jnp.zeros(
            (episodes, num_agents, min(policy_meta.action_dim, _flat_act_cap(policy_meta))), dtype=jnp.float32
        ),
        active_directive=exams.empty_l1_directive(episodes, num_agents),
        total_reward=zero,
        kills=zero,
        team_kills=zero,
        deaths=zero,
        objectives=zero,
        damage_dealt=zero,
        cache_damage=zero,
        frags_thrown=zero,
        ordnance_thrown=jnp.zeros((episodes, 8), dtype=jnp.float32),
        extreme_pitch_ticks=zero,
        alive_ticks=zero,
        no_vis_extreme_pitch_ticks=zero,
        no_vis_alive_ticks=zero,
        visible_enemy_streak=jnp.zeros((episodes, num_agents), dtype=jnp.int32),
        aim_yaw_error_sum=zero,
        aim_pitch_error_sum=zero,
        aim_visible_ticks=zero,
        empty_mag_reload_ticks=zero,
        empty_mag_ticks=zero,
        stuck_walk_ticks=zero,
        walk_cmd_ticks=zero,
        fire_order_ticks=zero,
        no_vis_fire_ticks=zero,
        loaded_reload_ticks=zero,
        no_vis_pitch_hist=jnp.zeros((episodes, exams._PITCH_HIST_BINS), dtype=jnp.int32),
        no_vis_crouch_ticks=zero,
        no_vis_speed_hist=jnp.zeros((episodes, 1), dtype=jnp.int32),
        target_route_angle_hist=jnp.zeros((episodes, 1), dtype=jnp.int32),
    )

    def body(c: Any, tick_key: jax.Array) -> tuple[Any, dict[str, jax.Array]]:
        step_key, action, pol_h, low_h, last, next_dir = exams._select_exam_policy_action(
            c,
            tick_key,
            tables,
            config,
            rules,
            mode="policy",
            obs_max_ticks=max_ticks,
            controlled_agent=0,
            control_full_team=True,
            policy_params=policy[0],
            policy_obs_norm=policy[1],
            policy_meta=policy_meta,
            lower_params=None if lower is None else lower[0],
            lower_obs_norm=None if lower is None else lower[1],
            lower_meta=lower_meta,
        )
        after, out = sim_step(
            step_key, c.state, action, tables, config, rules=rules, max_ticks=max_ticks, skip_obs=True
        )
        frame = _snapshot(after, keep, tables, directive=next_dir) | {
            "kills": out.info["kills"][:keep],
            "team_kills": out.info["team_kills"][:keep],
            "deaths": out.info["deaths"][:keep],
            "damage": out.info["damage_dealt"][:keep],
            "captured": out.info["stage_captured"][:keep],
            "reward": out.reward[:keep, 0],
        }
        nxt = c._replace(
            state=after,
            policy_hidden=pol_h,
            lower_hidden=low_h,
            last_policy_action=last,
            active_directive=next_dir,
        )
        return nxt, frame

    tick_keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(k_scan, jnp.arange(max_ticks, dtype=jnp.int32))
    _, frames = jax.lax.scan(body, carry, tick_keys)
    first = _snapshot(state, keep, tables, directive=carry.active_directive) | {
        "team": state.agents.team[:keep],
        "active": state.agents.active_mask[:keep],
    }
    return first, frames


@functools.partial(
    jax.jit,
    static_argnames=(
        "config",
        "rules",
        "episodes",
        "keep",
        "max_ticks",
        "min_defenders",
        "max_defenders",
        "min_order_hold_ticks",
        "l2_meta",
        "l1_meta",
        "l0_meta",
    ),
)
def _rollout_level2(
    key: jax.Array,
    tables: Any,
    l2: Any,
    l1: Any,
    l0: Any,
    *,
    config: Any,
    rules: Any,
    episodes: int,
    keep: int,
    max_ticks: int,
    min_defenders: int | None,
    max_defenders: int | None,
    min_order_hold_ticks: int,
    l2_meta: Any,
    l1_meta: Any,
    l0_meta: Any,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
    """The Level-2 commander exam rollout (L2 -> L1 -> L0, L2 -> L0, or L2 -> scripted), recording `keep` lanes."""
    k_reset, k_def, k_scan = jax.random.split(key, 3)
    state, _ = sim_reset(k_reset, tables, config, batch_size=episodes, rules=rules, skip_obs=True)
    if min_defenders is not None or max_defenders is not None:
        state = exams._apply_variable_defenders(
            k_def,
            state,
            attacking_team=rules.attacking_team,
            min_defenders=min_defenders,
            max_defenders=max_defenders,
        )
    ctrl_mask = exams._team_control_mask(state, controlled_agent=0, control_full_team=True)
    state = state._replace(controlled_mask=ctrl_mask)
    num_agents = config.caps.agents
    l1_h_dim = 1 if l1_meta is None else l1_meta.hidden_dim
    l0_h_dim = 1 if l0_meta is None else l0_meta.hidden_dim
    l1_act_dim = exams.FLAT_ACTION_DIM if l1_meta is None else min(l1_meta.action_dim, exams.FLAT_ACTION_DIM)
    obs_max_ticks = max(1, int(max_ticks))
    zero = jnp.zeros((episodes,), dtype=jnp.float32)
    carry = exams._L2ExamCarry(
        state=state,
        l2_hidden=jnp.zeros((episodes, l2_meta.hidden_dim), dtype=jnp.float32),
        l1_hidden=jnp.zeros((episodes, num_agents, l1_h_dim), dtype=jnp.float32),
        l0_hidden=jnp.zeros((episodes, num_agents, l0_h_dim), dtype=jnp.float32),
        active_orders=exams.empty_bot_order(episodes, num_agents),
        last_l1_action=jnp.zeros((episodes, num_agents, l1_act_dim), dtype=jnp.float32),
        active_directive=exams.empty_l1_directive(episodes, num_agents),
        total_reward=zero,
        kills=zero,
        team_kills=zero,
        deaths=zero,
        objectives=zero,
        damage_dealt=zero,
        cache_damage=zero,
        frags_thrown=zero,
        ordnance_thrown=jnp.zeros((episodes, 8), dtype=jnp.float32),
        extreme_pitch_ticks=zero,
        alive_ticks=zero,
        no_vis_extreme_pitch_ticks=zero,
        no_vis_alive_ticks=zero,
        visible_enemy_streak=jnp.zeros((episodes, num_agents), dtype=jnp.int32),
        aim_yaw_error_sum=zero,
        aim_pitch_error_sum=zero,
        aim_visible_ticks=zero,
        empty_mag_reload_ticks=zero,
        empty_mag_ticks=zero,
        stuck_walk_ticks=zero,
        walk_cmd_ticks=zero,
        fire_order_ticks=zero,
        no_vis_fire_ticks=zero,
        loaded_reload_ticks=zero,
        no_vis_pitch_hist=jnp.zeros((episodes, exams._PITCH_HIST_BINS), dtype=jnp.int32),
        no_vis_crouch_ticks=zero,
        no_vis_speed_hist=jnp.zeros((episodes, 1), dtype=jnp.int32),
        target_route_angle_hist=jnp.zeros((episodes, 1), dtype=jnp.int32),
    )

    def body(c: Any, tick_key: jax.Array) -> tuple[Any, dict[str, jax.Array]]:
        npc_key, act_key, step_key = jax.random.split(tick_key, 3)
        npc_action = exams.scripted_sim_action(npc_key, c.state, tables, config, rules=rules)
        ctrl_action, next_l2_h, next_l1_h, next_l0_h, next_orders, next_last_l1, next_dir = (
            exams._select_l2_exam_ctrl_action(
                c,
                act_key,
                tables,
                config,
                rules,
                obs_max_ticks=obs_max_ticks,
                controlled_agent=0,
                ctrl_mask=ctrl_mask,
                l2_params=l2[0],
                l2_obs_norm=l2[1],
                l2_meta=l2_meta,
                l1_params=None if l1 is None else l1[0],
                l1_obs_norm=None if l1 is None else l1[1],
                l1_meta=l1_meta,
                l0_params=None if l0 is None else l0[0],
                l0_obs_norm=None if l0 is None else l0[1],
                l0_meta=l0_meta,
                deterministic=True,
                disable_l2_orders=False,
                min_order_hold_ticks=min_order_hold_ticks,
            )
        )
        action = exams._merge_controlled_action(ctrl_action, npc_action, num_agents, 0, controlled_mask=ctrl_mask)
        after, out = sim_step(
            step_key, c.state, action, tables, config, rules=rules, max_ticks=max_ticks, skip_obs=True
        )
        frame = _snapshot(after, keep, tables, directive=next_dir) | {
            "kills": out.info["kills"][:keep],
            "team_kills": out.info["team_kills"][:keep],
            "deaths": out.info["deaths"][:keep],
            "damage": out.info["damage_dealt"][:keep],
            "captured": out.info["stage_captured"][:keep],
            "reward": out.reward[:keep, 0],
        }
        nxt = c._replace(
            state=after,
            l2_hidden=next_l2_h,
            l1_hidden=next_l1_h,
            l0_hidden=next_l0_h,
            active_orders=next_orders,
            last_l1_action=next_last_l1,
            active_directive=next_dir,
        )
        return nxt, frame

    tick_keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(k_scan, jnp.arange(max_ticks, dtype=jnp.int32))
    _, frames = jax.lax.scan(body, carry, tick_keys)
    first = _snapshot(state, keep, tables, directive=carry.active_directive) | {
        "team": state.agents.team[:keep],
        "active": state.agents.active_mask[:keep],
    }
    return first, frames


def _layout(meta: dict[str, Any]) -> dict[str, Any]:
    """The extra metadata of a checkpoint; refuses one with another layout of the inputs than this build's."""
    extra = meta.get("extra_meta")
    extra = extra if isinstance(extra, dict) else meta
    layout = extra.get("obs_layout_version")
    if layout not in (
        OBS_LAYOUT_VERSION,
        LEGACY_V7_OBS_LAYOUT_VERSION,
        LEGACY_V6_OBS_LAYOUT_VERSION,
        LEGACY_OBS_LAYOUT_VERSION,
    ):
        raise CoreReplayError(
            f"the checkpoint has input layout {layout!r}, this build plays only layouts "
            f"{LEGACY_OBS_LAYOUT_VERSION}, {LEGACY_V6_OBS_LAYOUT_VERSION}, "
            f"{LEGACY_V7_OBS_LAYOUT_VERSION}, and {OBS_LAYOUT_VERSION}: "
            "replay it with the commit that trained it, or train it again"
        )
    return extra


def _killers(
    kills: np.ndarray[Any, Any],
    team_kills: np.ndarray[Any, Any],
    deaths: np.ndarray[Any, Any],
    team: np.ndarray[Any, Any],
) -> tuple[dict[int, np.ndarray[Any, Any]], bool]:
    """One tick's killers by the team of the dead (a kill's victim is of another team, a team kill's of the killer's
    own), and whether the counts account for every death: then no death has another cause."""
    killers, answered = {}, True
    for side in np.unique(team):
        credit = np.where(team == side, team_kills, kills)
        killers[int(side)] = np.flatnonzero(credit > 0)
        answered = answered and int(credit.sum()) == int(deaths[team == side].sum())
    return killers, answered


def _events(
    frames: dict[str, np.ndarray[Any, Any]],
    shot: np.ndarray[Any, Any],
    full: dict[str, np.ndarray[Any, Any]],
    frame_of: Any,
    team: np.ndarray[Any, Any],
) -> list[dict[str, Any]]:
    """The events of a lane, by agent. `full` holds the state before the first tick and after each one: a reload
    starts where the player's reload kind leaves none, and a switch where the weapon in its hands changes, both
    only for a player that lives through the tick. A kill names its victim and a death its killer only where the
    tick's counts leave one answer. A team kill is a kill whose victim is of the killer's team; one whose killer and
    victim both stay open is left out, so that it does not pass for a kill of an enemy. A capture is the team's, not
    a bot's."""
    events: list[dict[str, Any]] = []
    alive, reloading, weapon = full["alive"], full["reload_kind"] > 0, full["weapon"]
    lived = alive[:-1] & alive[1:]
    killed = (frames["kills"] > 0) | (frames["team_kills"] > 0)
    for kind, flags in (("shot", shot), ("hit", frames["damage"] > 0), ("kill", killed),
                        ("death", frames["deaths"] > 0), ("reload", lived & ~reloading[:-1] & reloading[1:]),
                        ("switch", lived & (weapon[:-1] != weapon[1:]))):  # fmt: skip
        for t, b in np.argwhere(flags):
            event = {"type": kind, "tick": frame_of(int(t) + 1), "bot": int(b)}
            if kind not in ("kill", "death"):
                events.append(event)
                continue
            dead = frames["deaths"][t] > 0
            killers, answered = _killers(frames["kills"][t], frames["team_kills"][t], frames["deaths"][t], team)
            if kind == "death":
                found = killers[int(team[b])]
                if answered and found.size == 1:
                    event["killer"] = int(found[0])
                events.append(event)
                continue
            mine: list[dict[str, Any]] = []  # one player can kill an enemy and a teammate in one tick
            for side, found in killers.items():
                if b not in found:
                    continue
                one = dict(event)
                victims = np.flatnonzero(dead & (team == side))
                if answered and found.size == 1:
                    if victims.size == 1:
                        one["victim"] = int(victims[0])
                elif side == team[b]:
                    continue
                if one not in mine:
                    mine.append(one)
            events.extend(mine)
    for t in np.flatnonzero(frames["captured"]):
        events.append({"type": "capture", "tick": frame_of(int(t) + 1), "bot": -1, "stage": int(full["stage"][t])})
    return events


def _of_players(events: list[dict[str, Any]], active: list[int]) -> list[dict[str, Any]]:
    """The events of the agents that play, numbered as the replay numbers its bots. A team event has bot -1."""
    number = {agent: k for k, agent in enumerate(active)} | {-1: -1}
    return [
        {k: number[v] if k in ("bot", "killer", "victim") else v for k, v in e.items()}
        for e in events
        if e["bot"] in number
    ]


def _ordnance_kind_name(code: int) -> str:
    return ORDNANCE_KINDS[code] if 1 <= code < len(ORDNANCE_KINDS) else "frag"


def _extract_ordnance_frames(
    full: dict[str, np.ndarray[Any, Any]],
    picked: list[int],
    shift: np.ndarray[Any, Any],
    owner_map: dict[int, int],
    frame_of: Any,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not ({"ordnance_active", "ordnance_pos", "ordnance_kind"} <= full.keys()):
        return out
    ord_act = np.asarray(full["ordnance_active"], dtype=bool)
    ord_pos = np.asarray(full["ordnance_pos"], dtype=np.float64) + shift
    ord_kind = np.asarray(full["ordnance_kind"], dtype=np.int32)
    ord_owner = np.asarray(full["ordnance_owner"], dtype=np.int32) if "ordnance_owner" in full else None
    per_frame: list[list[dict[str, Any]]] = []
    for t in picked:
        items: list[dict[str, Any]] = []
        for slot in np.flatnonzero(ord_act[t]):
            s = int(slot)
            entry: dict[str, Any] = {
                "kind": _ordnance_kind_name(int(ord_kind[t, s])),
                "pos": [round(float(v), 1) for v in ord_pos[t, s]],
            }
            if ord_owner is not None:
                entry["owner"] = owner_map.get(int(ord_owner[t, s]), -1)
            items.append(entry)
        per_frame.append(items)
    if any(per_frame):
        out["ordnance"] = per_frame
    detonations: list[list[dict[str, Any]]] = [[] for _ in picked]
    for t, slot in np.argwhere(ord_act[:-1] & ~ord_act[1:]):
        ti, si = int(t), int(slot)
        detonations[frame_of(ti + 1)].append(
            {
                "kind": _ordnance_kind_name(int(ord_kind[ti, si])),
                "pos": [round(float(v), 1) for v in ord_pos[ti, si]],
            }
        )
    if any(detonations):
        out["explosions"] = detonations
    return out


def _extract_pickup_orders(
    full: dict[str, np.ndarray[Any, Any]],
    picked: list[int],
    shift: np.ndarray[Any, Any],
) -> list[dict[str, Any] | None] | None:
    if not ({"pickup_active", "pickup_completed"} <= full.keys()):
        return None
    p_act = np.asarray(full["pickup_active"], dtype=bool)
    p_done = np.asarray(full["pickup_completed"], dtype=bool)
    p_kind = np.asarray(full["pickup_item_kind"], dtype=np.int32) if "pickup_item_kind" in full else None
    p_ord = np.asarray(full["pickup_ordnance_kind"], dtype=np.int32) if "pickup_ordnance_kind" in full else None
    p_pos = (np.asarray(full["pickup_pos"], dtype=np.float64) + shift) if "pickup_pos" in full else None
    orders: list[dict[str, Any] | None] = []
    for t in picked:
        if not (p_act[t] or p_done[t]):
            orders.append(None)
            continue
        ik = int(p_kind[t]) if p_kind is not None else 0
        ok = int(p_ord[t]) if p_ord is not None else 0
        order: dict[str, Any] = {
            "status": "completed" if p_done[t] else "active",
            "item_kind": "firearm" if ik == 1 else "grenade" if ik == 2 else "item",
            "ordnance_kind": ORDNANCE_KINDS[ok] if 1 <= ok < len(ORDNANCE_KINDS) else None,
        }
        if p_pos is not None:
            order["pos"] = [round(float(v), 1) for v in p_pos[t]]
        orders.append(order)
    return orders if any(o is not None for o in orders) else None


def _extract_world_effects(
    full: dict[str, np.ndarray[Any, Any]],
    picked: list[int],
    origin: tuple[float, float],
    active: list[int],
    frame_of: Any,
) -> dict[str, Any]:
    """Extract optional per-frame ordnance, explosions, smokes, fires, and pickup orders in world coordinates."""
    shift = np.array((origin[0], origin[1], 0.0), dtype=np.float64)
    owner_map = {agent: idx for idx, agent in enumerate(active)}
    extra = _extract_ordnance_frames(full, picked, shift, owner_map, frame_of)
    for act_key, pos_key, out_key in (("smoke_active", "smoke_pos", "smokes"), ("fire_active", "fire_pos", "fires")):
        if act_key in full and pos_key in full:
            act = np.asarray(full[act_key], dtype=bool)
            pos = np.asarray(full[pos_key], dtype=np.float64) + shift
            clouds = [[[round(float(v), 1) for v in pos[t, int(s)]] for s in np.flatnonzero(act[t])] for t in picked]
            if any(clouds):
                extra[out_key] = clouds
    if "directive_utility_kind" in full:
        extra["directive_utility_kind"] = full["directive_utility_kind"][picked][:, active].astype(int)
    if (orders := _extract_pickup_orders(full, picked, shift)) is not None:
        extra["pickup_order"] = orders
    return extra


def _pickup_summary(order: dict[str, Any] | None) -> str:
    if order is None:
        return "none"
    item = order.get("ordnance_kind") or order.get("item_kind") or "item"
    return f"{item} ({order['status']})"


def episode(
    first: dict[str, np.ndarray[Any, Any]],
    frames: dict[str, np.ndarray[Any, Any]],
    origin: tuple[float, float],
    max_frames: int | None = MAX_FRAMES,
) -> dict[str, Any]:
    """One lane as the dashboard draws it: ticks up to the round's end, optionally thinned to about `max_frames`
    frames (`None` or `<= 0` records every sim tick with `stride = 1`), positions moved back to world coordinates."""
    stride = (
        1 if max_frames is None or max_frames <= 0 else max(1, math.ceil(len(frames["outcome"]) / max_frames))
    )  # from the time limit: one for all episodes
    over = np.flatnonzero(frames["outcome"] != 0)
    ticks = int(over[0]) + 1 if over.size else len(frames["outcome"])
    frames = {k: v[:ticks] for k, v in frames.items()}
    full = {k: np.concatenate([first[k][None], frames[k]]) for k in frames if k in first}
    picked = list(range(0, ticks + 1, stride))
    if picked[-1] != ticks:
        picked.append(ticks)

    def frame_of(tick: int) -> int:
        return min(math.ceil(tick / stride), len(picked) - 1)

    spent = full["clip"][:-1].astype(np.int32) - full["clip"][1:]
    same_gun = full["weapon"][:-1] == full["weapon"][1:]
    # A capture refills magazines, so the smaller magazine after it is no shot.
    shot = (spent > 0) & same_gun & full["alive"][:-1] & ~frames["captured"][:, None]
    world = full["pos"].astype(np.float64) + np.array((origin[0], origin[1], 0.0))
    active = [int(a) for a in np.flatnonzero(first["active"])]
    shot_frames = np.zeros((len(picked), shot.shape[1]), dtype=bool)
    hit_frames = np.zeros(len(picked), dtype=bool)
    for t, b in np.argwhere(shot):
        shot_frames[frame_of(int(t) + 1), b] = True
    for t in np.flatnonzero(frames["damage"][:, 0] > 0):
        hit_frames[frame_of(int(t) + 1)] = True
    last = int(full["outcome"][-1])
    return {
        "stride": stride,
        "picked": picked,
        "active": active,
        "teams": [int(first["team"][a]) for a in active],
        # The exam's full-team mode: the model steers every player of agent 0's team.
        "model": [bool(first["team"][a] == first["team"][0]) for a in active],
        "track": np.round(world[picked][:, active], 1),
        "yaw": np.round(full["yaw"][picked][:, active].astype(np.float64), 1),
        "pitch": np.round(full["pitch"][picked][:, active].astype(np.float64), 1),
        "speed": np.round(np.linalg.norm(full["vel"][picked][:, active], axis=-1).astype(np.float64), 1),
        "stance": full["stance"][picked][:, active].astype(int),
        "lean": (
            np.round(np.clip(full["lean"][picked][:, active].astype(np.float64), -1.0, 1.0), 2)
            if "lean" in full
            else np.zeros((len(picked), len(active)), dtype=np.float64)
        ),
        "health": np.round(full["health"][picked][:, active].astype(np.float64), 1),
        "alive": full["alive"][picked][:, active].astype(int),
        "clip": full["clip"][picked][:, active].astype(int),
        "reserve": full["reserve"][picked][:, active].astype(int),
        "clip_size": full["clip_size"][picked][:, active].astype(int),
        "weapon": full["weapon"][picked][:, active].astype(int),
        "reload_kind": full["reload_kind"][picked][:, active].astype(int),
        "reload_timer": np.round(full["reload_timer"][picked][:, active].astype(np.float64), 2),
        "shot": shot_frames[:, active].astype(int),
        "hit": hit_frames.astype(int),
        "objective_stage": full["stage"][picked].astype(int),
        "progress": np.round(full["progress"][picked].astype(np.float64), 3),
        "outcome": OUTCOMES.get(last, "still running at the last tick"),
        "reward": float(frames["reward"].sum()),
        "events": _of_players(_events(frames, shot, full, frame_of, first["team"]), active),
        **_extract_world_effects(full, picked, origin, active, frame_of),
    }


def weapons_held(rows: np.ndarray[Any, Any]) -> dict[str, dict[str, Any]]:
    """Name and basic stats of each row of core's weapon table in `rows`, from the weapon stat table. A row below 0
    is no weapon."""
    doc = default_game_weapon_stats_doc()
    names = {row: name for name, row in weapon_ids().items()}
    found: dict[str, dict[str, Any]] = {}
    for row in sorted({int(v) for v in rows.ravel()} & names.keys()):
        entry = doc["weapons"][names[row]]
        values, ammo = entry["values"], doc["ammo"][entry["ammo"]]
        stats = {
            "name": names[row],
            "class": entry["class"],
            "ammo": entry["ammo"],
            "fire_modes": entry["fire_modes"],
            "clip": values.get("ammo_clip/clip_max_rounds", ammo.get("magsize")),
            "rpm": values.get("rounds_per_minute"),  # a bolt or pump gun has none
            "spread": (values.get("ballistics/spread") or [None])[0],  # degrees
            "pellets": ammo.get("bulletcount"),
        }
        found[str(row)] = {k: v for k, v in stats.items() if v is not None}
    return found


def _area_map(sim_map: SimMap, name: str) -> dict[str, Any]:
    index = {area.id: i for i, area in enumerate(sim_map.areas)}
    links = [[index[e.source], index[e.target]] for e in sim_map.edges if e.source in index and e.target in index]
    return {
        "map_name": name,
        "anchor": sim_map.areas[0].id,
        "area_ids": [],  # the whole map: no region to outline
        "areas": [[round(float(v), 1) for v in area.center] for area in sim_map.areas],
        "links": links,
    }


@functools.lru_cache(maxsize=1)
def _commit() -> str:
    try:
        found = subprocess.run(
            ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return found.stdout.strip() or "unknown"


def _dump(path: Path, document: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(document, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def write_replays(
    folder: Path,
    step: int,
    level: str,
    *,
    played: Sequence[tuple[dict[str, Any], int, int, list[list[float]], int, int]],
    area_maps: list[dict[str, Any]],
    dt: float,
    objective_polygons: Sequence[list[list[list[list[float]]]]] | None = None,
    objective_kinds: Sequence[list[str]] | None = None,
) -> Path:
    """The files of one checkpoint. `played` holds, per replay, `(episode, map index, seed, objectives,
    attacking team, lane)`, all thinned alike."""
    stage = f"core-{level}"
    replays = folder / "replays"
    replays.mkdir(parents=True, exist_ok=True)
    stride = played[0][0]["stride"]
    commit = _commit()
    out: dict[str, Any] = {
        k: [] for k in ("bot", "target_track", "route_points", "hits", "returns", "episode_map", "players")
    }
    for k, (e, map_index, seed, objectives, attacking, lane) in enumerate(played):
        track = e["track"]
        frames, players = len(track), track.shape[1]
        learner = track[:, 0].tolist()
        out["bot"].append(learner)
        out["target_track"].append([learner[0]] * frames)  # no single target: the player then draws none
        out["route_points"].append([])
        out["hits"].append(e["hit"].tolist())
        out["returns"].append(round(e["reward"], 3))
        out["episode_map"].append(map_index)
        player_block: dict[str, Any] = {
            "attacking_team": attacking,
            "outcome": e["outcome"],
            "objectives": objectives,
            "stage": e["objective_stage"].tolist(),
            "progress": e["progress"].tolist(),
            "events": e["events"],
            "weapons": weapons_held(e["weapon"]),
            "list": [
                {
                    "team": e["teams"][p],
                    "model": e["model"][p],
                    "track": track[:, p].tolist(),
                    **{n: e[n][:, p].tolist() for n in PLAYER_SERIES},
                    **(
                        {"directive_utility_kind": e["directive_utility_kind"][:, p].tolist()}
                        if "directive_utility_kind" in e
                        else {}
                    ),
                }
                for p in range(players)
            ],
        }
        for opt_key in ("ordnance", "explosions", "smokes", "fires", "pickup_order"):
            if e.get(opt_key):
                player_block[opt_key] = e[opt_key]
        if objective_polygons is not None and k < len(objective_polygons):
            player_block["objective_polygons"] = objective_polygons[k]
        if objective_kinds is not None and k < len(objective_kinds):
            player_block["objective_kinds"] = objective_kinds[k]
        out["players"].append(player_block)
        keyed = max(1, round(1.0 / (dt * e["stride"])))
        light = {
            "schema": LIGHT_SCHEMA,
            "seed": seed,
            "episode": lane,
            "checkpoint_step": step,
            "commit": commit,
            "dt": dt * e["stride"],
            "bots": players,
            "actions": e["shot"].tolist(),  # bit 0: fired in this frame
            "views": [[float(e["yaw"][t, 0]), float(e["pitch"][t, 0])] for t in range(frames)],
            "keyframes": [{"tick": t, "positions": track[t].tolist()} for t in range(0, frames, keyed)],
        }
        validate_light(light)
        _dump(replays / f"step-{step:08d}.episode-{k}.light.json", light)
        has_utility_meta = "directive_utility_kind" in e or "pickup_order" in e
        full_fields = CORE_UTILITY_FIELDS if has_utility_meta else CORE_FIELDS
        dir_util = e.get("directive_utility_kind")
        pickup_orders = e.get("pickup_order")
        full = {
            "schema": FULL_SCHEMA,
            "stage": stage,
            "fields": list(full_fields),
            "ticks": [
                [
                    {
                        "position": track[t, p].tolist(),
                        "speed": float(e["speed"][t, p]),
                        "stance": STANCES[e["stance"][t, p]],
                        "lean": round(float(e["lean"][t, p]), 2),
                        "health": float(e["health"][t, p]),
                        "magazine": int(e["clip"][t, p]),
                        "reserve": int(e["reserve"][t, p]),
                        "alive": bool(e["alive"][t, p]),
                        "aim": [float(e["yaw"][t, p]), float(e["pitch"][t, p])],
                        **(
                            {
                                "directive_utility": (
                                    ORDNANCE_KINDS[int(dir_util[t, p])]
                                    if dir_util is not None and 0 <= int(dir_util[t, p]) < len(ORDNANCE_KINDS)
                                    else "none"
                                ),
                                "pickup_order": (
                                    _pickup_summary(pickup_orders[t]) if pickup_orders is not None else "none"
                                ),
                            }
                            if has_utility_meta
                            else {}
                        ),
                    }
                    for p in range(players)
                ]
                for t in range(frames)
            ],
            "events": e["events"],
            "resim": {"status": "ok", "max_keyframe_error": 0.0, "tolerance": 0.0},  # recorded, not re-run
        }
        validate_full(full, full_fields)
        _dump(replays / f"step-{step:08d}.episode-{k}.full.json", full)
    path = replays / f"step-{step:08d}.json"
    _dump(path, out | {"time_step": dt * stride, "stage": stage, "area_maps": area_maps})
    return path


def _warn_digest_mismatch(path: Path, digest: Any, label: str) -> None:
    if isinstance(digest, str) and digest and compute_checkpoint_digest(path) != digest:
        print(f"warning: {path} is not the {label} this run was trained on (other digest)", file=sys.stderr)


def _checkpoint_level(path: Path) -> str | None:
    meta_path = path / "meta.json"
    if not meta_path.is_file():
        return None
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    level = raw.get("level") if isinstance(raw, dict) else None
    return str(level) if isinstance(level, str) else None


def _lower_checkpoint(folder: Path, ckpt_dir: Path, info: dict[str, Any], given: Path | None) -> Path:
    """The frozen level 0 of a level 1 run: the given one, else nested `lower/`, sibling folder's, or recorded path."""
    recorded = info.get("lower_checkpoint")
    name = Path(recorded).name if isinstance(recorded, str) else "latest"
    nested = ckpt_dir / "lower"
    sibling = folder.resolve().parent / "l0" / "checkpoints" / name
    tried = [given] if given else ([nested, sibling, Path(recorded)] if recorded else [nested, sibling])
    for path in tried:
        if (path / "meta.json").is_file():
            _warn_digest_mismatch(path, info.get("lower_checkpoint_digest"), "level 0")
            return path
    raise CoreReplayError(f"level 1 needs its frozen level 0, not found at {', '.join(map(str, tried))}: give --l0")


def _pick_checkpoint_candidate(
    candidates: Sequence[Path],
    *,
    given: Path | None,
    recorded: Any,
    digest: Any,
    label: str,
    flag: str,
) -> Path | None:
    """Resolve an optional frozen checkpoint from an explicit override or ordered fallback candidates."""
    if given is not None:
        if not (given / "meta.json").is_file():
            raise CoreReplayError(f"level 2 {flag} checkpoint not found at {given}")
        _warn_digest_mismatch(given, digest, label)
        return given
    for cand in candidates:
        if (cand / "meta.json").is_file():
            _warn_digest_mismatch(cand, digest, label)
            return cand
    if isinstance(recorded, str) and recorded:
        raise CoreReplayError(
            f"level 2 needs its frozen {label}, not found at {', '.join(map(str, candidates))}: give {flag}"
        )
    return None


def _resolve_level2_lower_checkpoints(
    folder: Path,
    ckpt_dir: Path,
    extra: Mapping[str, Any],
    info: Mapping[str, Any],
    *,
    given_l1: Path | None,
    given_l0: Path | None,
) -> tuple[Path | None, Path | None]:
    """Resolve optional frozen L1 and L0 checkpoints for a Level-2 run.

    Resolution order:
    - L1: explicit `--l1`, else `<ckpt>/lower` (when it is a `level1` checkpoint), else sibling `l1/checkpoints/<name>`,
      else recorded `lower_checkpoint`.
    - L0: explicit `--l0`, else `<ckpt>/lower/lower`, else `<l1>/lower`, else `<ckpt>/lower` (when it is a direct
      `level0` checkpoint), else sibling `l0/checkpoints/<name>`, else recorded `l0_checkpoint`.
    """
    recorded_l1 = extra.get("lower_checkpoint") or info.get("lower_checkpoint")
    digest_l1 = extra.get("lower_checkpoint_digest") or info.get("lower_checkpoint_digest")
    nested_lower = ckpt_dir / "lower"
    nested_lower_level = _checkpoint_level(nested_lower)

    l1_candidates: list[Path] = []
    if nested_lower_level == "level1":
        l1_candidates.append(nested_lower)
    if isinstance(recorded_l1, str) and recorded_l1:
        l1_candidates.extend(
            [folder.resolve().parent / "l1" / "checkpoints" / Path(recorded_l1).name, Path(recorded_l1)]
        )
    l1_path = _pick_checkpoint_candidate(
        l1_candidates, given=given_l1, recorded=recorded_l1, digest=digest_l1, label="level 1", flag="--l1"
    )

    recorded_l0 = extra.get("l0_checkpoint") or info.get("l0_checkpoint")
    digest_l0 = extra.get("l0_checkpoint_digest") or info.get("l0_checkpoint_digest")
    raw_l0_candidates: list[Path | None] = [
        ckpt_dir / "lower" / "lower",
        None if l1_path is None else l1_path / "lower",
        nested_lower if nested_lower_level == "level0" else None,
    ]
    if isinstance(recorded_l0, str) and recorded_l0:
        raw_l0_candidates.extend(
            [folder.resolve().parent / "l0" / "checkpoints" / Path(recorded_l0).name, Path(recorded_l0)]
        )
    l0_candidates = list(dict.fromkeys(c for c in raw_l0_candidates if c is not None))
    l0_path = _pick_checkpoint_candidate(
        l0_candidates, given=given_l0, recorded=recorded_l0, digest=digest_l0, label="level 0", flag="--l0"
    )
    return l1_path, l0_path


def _resolve_min_order_hold_ticks(meta: Mapping[str, Any]) -> int:
    raw_extra = meta.get("extra_meta")
    raw_cfg = meta.get("config")
    raw_hold: Any = None
    if isinstance(raw_extra, Mapping) and "min_order_hold_ticks" in raw_extra:
        raw_hold = raw_extra["min_order_hold_ticks"]
    elif isinstance(raw_cfg, Mapping) and "min_order_hold_ticks" in raw_cfg:
        raw_hold = raw_cfg["min_order_hold_ticks"]
    hold = int(raw_hold) if isinstance(raw_hold, int) and not isinstance(raw_hold, bool) else 50
    if hold < 0:
        raise CoreReplayError(f"min_order_hold_ticks must be >= 0, got {hold}")
    return hold


def _resolve_optional_int(mapping: Mapping[str, Any], key: str) -> int | None:
    raw = mapping.get(key)
    return int(raw) if isinstance(raw, int) and not isinstance(raw, bool) else None


def _resolve_attacker_frag_stock_max(extra: Mapping[str, Any], info: Mapping[str, Any]) -> int | None:
    for src in (extra, info):
        val = _resolve_optional_int(src, "attacker_frag_stock_max")
        if val is not None and val > 0:
            return val
    return None


_CACHE_MARKER_RADIUS: Final[float] = 40.0


def _objective_positions(spec: MapSpec) -> list[list[float]]:
    """World-space `[x, y, z, radius]` for each stage, keeping zone XY and anchoring Z on the floor objective area."""
    origin = (float(spec.origin_xy[0]), float(spec.origin_xy[1]))
    zones = np.asarray(spec.tables.objective_zones, dtype=np.float64).reshape(-1, 5)[: spec.rules.num_stages]
    area_centers = np.asarray(spec.tables.area_centers, dtype=np.float64)
    obj_area_idx = (
        None
        if spec.tables.objective_area_idx is None
        else np.asarray(spec.tables.objective_area_idx, dtype=np.int64).reshape(-1)
    )
    out: list[list[float]] = []
    for stage_idx, z in enumerate(zones.tolist()):
        is_cache = z[4] > 0.5
        radius = _CACHE_MARKER_RADIUS if is_cache else round(z[3], 1)
        floor_z = z[2]
        if obj_area_idx is not None and stage_idx < len(obj_area_idx):
            area_idx = int(obj_area_idx[stage_idx])
            if 0 <= area_idx < len(area_centers):
                floor_z = float(area_centers[area_idx][2])
        out.append([round(z[0] + origin[0], 1), round(z[1] + origin[1], 1), round(floor_z, 1), radius])
    return out


def _objective_polygons(
    spec: MapSpec,
    sim_map: SimMap | None = None,
    *,
    area_corners: Sequence[list[list[float]]] | None = None,
) -> tuple[list[list[list[list[float]]]], list[str]]:
    """Per-stage world-space 3D nav-area quad polygons and objective kinds (`capture_zone` or `cache`).

    Uses exact `SimArea.corners` when `sim_map` or `area_corners` is provided (preserving sloped Z on
    stairs/ramps and multi-floor layouts), falling back to `spec.tables.area_rects` + `area_centers`
    otherwise. Cache objectives and stages without `objective_area_mask` emit an empty polygon list
    so viewers fall back to the circular marker.
    """
    origin_x, origin_y = float(spec.origin_xy[0]), float(spec.origin_xy[1])
    zones = np.asarray(spec.tables.objective_zones, dtype=np.float64).reshape(-1, 5)[: spec.rules.num_stages]
    mask = (
        None if spec.tables.objective_area_mask is None else np.asarray(spec.tables.objective_area_mask, dtype=np.bool_)
    )
    area_rects = np.asarray(spec.tables.area_rects, dtype=np.float64)
    area_centers = np.asarray(spec.tables.area_centers, dtype=np.float64)
    valid_areas = min(int(spec.valid_area_count), len(area_rects), len(area_centers))
    if area_corners is not None:
        valid_areas = min(valid_areas, len(area_corners))
    elif sim_map is not None:
        valid_areas = min(valid_areas, len(sim_map.areas))

    polygons: list[list[list[list[float]]]] = []
    kinds: list[str] = []
    for stage_idx, z in enumerate(zones.tolist()):
        is_cache = z[4] > 0.5
        kinds.append("cache" if is_cache else "capture_zone")
        if is_cache or mask is None or mask.ndim != 2 or stage_idx >= mask.shape[0] or valid_areas <= 0:
            polygons.append([])
            continue
        area_idxs = np.flatnonzero(mask[stage_idx, :valid_areas])
        stage_polys: list[list[list[float]]] = []
        for raw_idx in area_idxs.tolist():
            i = int(raw_idx)
            if area_corners is not None:
                quad = area_corners[i]
            elif sim_map is not None:
                quad = [
                    [round(float(c[0]), 1), round(float(c[1]), 1), round(float(c[2]), 1)]
                    for c in sim_map.areas[i].corners
                ]
            else:
                x0 = round(float(area_rects[i, 0]) + origin_x, 1)
                y0 = round(float(area_rects[i, 1]) + origin_y, 1)
                x1 = round(float(area_rects[i, 2]) + origin_x, 1)
                y1 = round(float(area_rects[i, 3]) + origin_y, 1)
                az = round(float(area_centers[i, 2]), 1)
                quad = [[x0, y0, az], [x1, y0, az], [x1, y1, az], [x0, y1, az]]
            stage_polys.append(quad)
        polygons.append(stage_polys)
    return polygons, kinds


def _load_replay_lower_policies(
    folder: Path,
    ckpt_dir: Path,
    level: str,
    extra: Mapping[str, Any],
    info: dict[str, Any],
    *,
    l0: Path | None,
    l1: Path | None,
) -> tuple[LoadedCorePolicy | None, LoadedCorePolicy | None, LoadedCorePolicy | None]:
    """Load and layout-check frozen lower policies for `level1` (`lower`) or `level2` (`l1`, `l0`)."""
    if level == "level1":
        lower = load_core_policy(_lower_checkpoint(folder, ckpt_dir, info, l0))
        _layout(lower.meta)
        return lower, None, None
    if level == "level2":
        l1_path, l0_path = _resolve_level2_lower_checkpoints(folder, ckpt_dir, extra, info, given_l1=l1, given_l0=l0)
        l1_policy = load_core_policy(l1_path) if l1_path is not None else None
        l0_policy = load_core_policy(l0_path) if l0_path is not None else None
        if l1_policy is not None:
            _layout(l1_policy.meta)
        if l0_policy is not None:
            _layout(l0_policy.meta)
        return None, l1_policy, l0_policy
    return None, None, None


def _validate_level2_replay_spec(
    folder: Path,
    spec: MapSpec,
    policy_meta: Any,
    l1_policy: LoadedCorePolicy | None,
    l0_policy: LoadedCorePolicy | None,
) -> None:
    try:
        exams._validate_commander_lower_policies(
            spec.config.caps, controlled_agent=0, lower_policy=l1_policy, l0_policy=l0_policy
        )
        expected_cmd_obs = exams.commander_obs_dim(spec.config.caps)
        if policy_meta.obs_dim != expected_cmd_obs:
            raise ValueError(
                f"Incompatible L2 commander obs_dim={policy_meta.obs_dim}; "
                f"expected commander_obs_dim={expected_cmd_obs}"
            )
        if policy_meta.action_dim != exams.COMMANDER_ACTION_DIM:
            raise ValueError(
                f"Incompatible L2 commander action_dim={policy_meta.action_dim}; expected {exams.COMMANDER_ACTION_DIM}"
            )
    except ValueError as error:
        raise CoreReplayError(f"{folder}: {error}") from error


_MAP_GEOMETRY_LOCK = threading.Lock()
_MAP_GEOMETRY_CACHE: dict[tuple[str, int, int], tuple[dict[str, Any], list[list[list[float]]]]] = {}


class _AsyncReplayWriter:
    """Single-worker background executor for CPU replay serialization."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._futures: list[Future[Path]] = []
        self._last_future: Future[Path] | None = None

    def submit(self, fn: Callable[[], Path]) -> Future[Path]:
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="core-replay-writer")
            fut = self._executor.submit(fn)
            self._futures.append(fut)
            self._last_future = fut
            return fut

    def pop_last_future(self) -> Future[Path] | None:
        with self._lock:
            fut = self._last_future
            self._last_future = None
            return fut

    def flush(self, *, timeout: float | None = None, ignore_errors: bool = False) -> list[Path]:
        with self._lock:
            futures = list(self._futures)
            self._futures.clear()
            self._last_future = None
            executor = self._executor
            self._executor = None

        written: list[Path] = []
        first_error: BaseException | None = None
        try:
            for fut in futures:
                try:
                    written.append(fut.result(timeout=timeout))
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        if first_error is not None and not ignore_errors:
            raise first_error
        return written


_REPLAY_WRITER = _AsyncReplayWriter()


def pop_last_replay_write_future() -> Future[Path] | None:
    """Return and clear the most recently submitted background replay write future."""
    return _REPLAY_WRITER.pop_last_future()


def flush_replay_writes(*, timeout: float | None = None, ignore_errors: bool = False) -> list[Path]:
    """Wait for all pending background replay writes to finish and shut down the writer thread."""
    return _REPLAY_WRITER.flush(timeout=timeout, ignore_errors=ignore_errors)


def _finalize_rollouts_and_write(
    folder: Path,
    step: int,
    level: str,
    *,
    raw_rollouts: Sequence[
        tuple[
            dict[str, Any],
            dict[str, Any],
            int,
            int,
            tuple[float, float],
            list[list[float]],
            list[list[list[list[float]]]],
            list[str],
            int,
        ]
    ],
    area_maps: list[dict[str, Any]],
    dt: float,
    keep: int,
    max_frames: int | None,
) -> Path:
    """Build episode dicts, validate schemas, and write replay JSON files on CPU."""
    played: list[tuple[dict[str, Any], int, int, list[list[float]], int, int]] = []
    played_polygons: list[list[list[list[list[float]]]]] = []
    played_kinds: list[list[str]] = []
    for (
        first_host,
        frames_host,
        map_index,
        map_seed,
        origin,
        objectives,
        obj_polygons,
        obj_kinds,
        attacking_team,
    ) in raw_rollouts:
        for lane in range(keep):
            one = episode(
                {k: np.asarray(v[lane]) for k, v in first_host.items()},
                {k: np.asarray(v[:, lane]) for k, v in frames_host.items()},
                origin,
                max_frames,
            )
            played.append((one, map_index, map_seed, objectives, attacking_team, lane))
            played_polygons.append(obj_polygons)
            played_kinds.append(obj_kinds)
    return write_replays(
        folder,
        step,
        level,
        played=played,
        area_maps=area_maps,
        dt=dt,
        objective_polygons=played_polygons,
        objective_kinds=played_kinds,
    )


def _load_cached_map_geometry(path: Path, map_name: str) -> tuple[dict[str, Any], list[list[list[float]]]]:
    """Load and cache `(area_map, area_corners)` for `path`, keyed by `(resolved_path, mtime_ns, size)`."""
    resolved = path.resolve()
    st = resolved.stat()
    cache_key = (str(resolved), int(st.st_mtime_ns), int(st.st_size))
    with _MAP_GEOMETRY_LOCK:
        cached = _MAP_GEOMETRY_CACHE.get(cache_key)
    if cached is not None:
        area_map, area_corners = cached
        if area_map["map_name"] != map_name:
            area_map = {**area_map, "map_name": map_name}
        return area_map, area_corners
    sim_map = read_sim_map(path)
    area_map = _area_map(sim_map, map_name)
    area_corners = [
        [[round(float(c[0]), 1), round(float(c[1]), 1), round(float(c[2]), 1)] for c in area.corners]
        for area in sim_map.areas
    ]
    with _MAP_GEOMETRY_LOCK:
        _MAP_GEOMETRY_CACHE[cache_key] = (area_map, area_corners)
    return area_map, area_corners


def _index_preloaded_map_specs(
    map_specs: Mapping[str, MapSpec] | Sequence[MapSpec] | None,
) -> dict[str, MapSpec]:
    """Normalize optional pre-loaded `map_specs` into a `{map_name: MapSpec}` mapping."""
    if map_specs is None:
        return {}
    if isinstance(map_specs, Mapping):
        return {str(k): v for k, v in map_specs.items()}
    return {spec.map_name: spec for spec in map_specs}


def _resolve_replay_map_spec(
    path: Path,
    *,
    map_name: str,
    preloaded_specs: Mapping[str, MapSpec],
    num_agents: int,
    num_rays: int,
    map_cache_dir: Path | None,
) -> MapSpec:
    """Reuse a compatible pre-loaded `MapSpec` when available, else load via `train_runner._resolve_map_specs`."""
    preloaded = preloaded_specs.get(map_name)
    if preloaded is not None and preloaded.config.enable_rays and preloaded.config.caps.rays == num_rays:
        if preloaded.config.caps.agents == num_agents:
            return preloaded
        new_caps = replace(preloaded.config.caps, agents=num_agents)
        return preloaded._replace(config=replace(preloaded.config, caps=new_caps))
    return train_runner._resolve_map_specs(
        [path],
        enable_rays=True,
        num_agents=num_agents,
        num_rays=num_rays,
        map_cache_dir=map_cache_dir,
    )[0]


def _run_map_rollout(
    folder: Path,
    level: str,
    spec: MapSpec,
    *,
    seed: int,
    episodes: int,
    keep: int,
    max_ticks: int,
    policy: LoadedCorePolicy,
    policy_meta: Any,
    lower: LoadedCorePolicy | None,
    lower_meta: Any,
    l1_policy: LoadedCorePolicy | None,
    l1_meta: Any,
    l0_policy: LoadedCorePolicy | None,
    l0_meta: Any,
    min_defenders: int | None,
    max_defenders: int | None,
    min_order_hold_ticks: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one map's replay rollout on the active JAX device and return host arrays."""
    staged_tables = tables_on_default_device(spec.tables)
    try:
        if level == "level2":
            _validate_level2_replay_spec(folder, spec, policy_meta, l1_policy, l0_policy)
            return jax.device_get(
                _rollout_level2(
                    jax.random.PRNGKey(seed),
                    staged_tables,
                    (policy.params, policy.obs_norm),
                    None if l1_policy is None else (l1_policy.params, l1_policy.obs_norm),
                    None if l0_policy is None else (l0_policy.params, l0_policy.obs_norm),
                    config=spec.config,
                    rules=spec.rules,
                    episodes=episodes,
                    keep=keep,
                    max_ticks=max_ticks,
                    min_defenders=min_defenders,
                    max_defenders=max_defenders,
                    min_order_hold_ticks=min_order_hold_ticks,
                    l2_meta=policy_meta,
                    l1_meta=l1_meta,
                    l0_meta=l0_meta,
                )
            )
        return jax.device_get(
            _rollout(
                jax.random.PRNGKey(seed),
                staged_tables,
                (policy.params, policy.obs_norm),
                None if lower is None else (lower.params, lower.obs_norm),
                config=spec.config,
                rules=spec.rules,
                episodes=episodes,
                keep=keep,
                max_ticks=max_ticks,
                policy_meta=policy_meta,
                lower_meta=lower_meta,
            )
        )
    finally:
        del staged_tables


def export_level(
    folder: Path,
    maps_dir: Path,
    *,
    checkpoint: str = "latest",
    l0: Path | None = None,
    l1: Path | None = None,
    held_out: Sequence[str] = HELD_OUT,
    episodes: int = EXAM_EPISODES,
    keep: int = KEEP,
    max_ticks: int = EXAM_TICKS,
    seed: int = EXAM_SEED,
    max_frames: int | None = MAX_FRAMES,
    map_specs: Mapping[str, MapSpec] | Sequence[MapSpec] | None = None,
    map_cache_dir: Path | None = None,
    async_write: bool = False,
) -> Path:
    """Replays of one level folder; the path of the trajectory file.

    When `map_specs` is provided, matching pre-loaded `MapSpec` entries are reused directly without
    rebuilding from `.simmap.json`. Parsed map geometry (`area_maps` and nav-area corners) is cached
    in-process by `(path, mtime_ns, size)`. When `async_write=True`, CPU episode dict construction,
    schema validation, and JSON serialization are offloaded to a background `ThreadPoolExecutor`
    after `jax.device_get`; call `flush_replay_writes()` before exiting to wait for completion.
    """
    ckpt_dir = folder / "checkpoints" / checkpoint
    try:
        info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        policy: LoadedCorePolicy = load_core_policy(ckpt_dir)
    except (OSError, ValueError) as error:
        raise CoreReplayError(f"{folder}: {error}") from error
    extra = _layout(policy.meta)
    level = str(policy.meta.get("level"))
    if level not in ("level0", "level1", "level2"):
        raise CoreReplayError(
            f"{folder}: no replays of {level}: the core exam plays level 0, level 1, and level 2 only"
        )
    lower, l1_policy, l0_policy = _load_replay_lower_policies(folder, ckpt_dir, level, extra, info, l0=l0, l1=l1)
    if not 1 <= keep <= episodes:
        raise CoreReplayError(f"--keep must be from 1 to the exam's {episodes} episodes")
    caps: dict[str, Any] = extra.get("caps") or {}
    num_agents = int(caps.get("agents") or info["num_agents"])
    num_rays = int(caps.get("rays") or info["num_rays"])
    paths = sorted(maps_dir / f"{name}{MAP_SUFFIX}" for name in held_out)
    if missing := [p.name for p in paths if not p.is_file()]:
        raise CoreReplayError(f"{maps_dir} lacks {', '.join(missing)}")
    policy_meta = exams._extract_policy_meta(policy)
    lower_meta = None if lower is None else exams._extract_policy_meta(lower)
    l1_meta = None if l1_policy is None else exams._extract_policy_meta(l1_policy)
    l0_meta = None if l0_policy is None else exams._extract_policy_meta(l0_policy)
    min_order_hold_ticks = _resolve_min_order_hold_ticks(policy.meta) if level == "level2" else 0
    min_defenders = _resolve_optional_int(info, "min_defenders") if level == "level2" else None
    max_defenders = _resolve_optional_int(info, "max_defenders") if level == "level2" else None
    attacker_frag_stock_max = _resolve_attacker_frag_stock_max(extra, info)
    preloaded_specs = _index_preloaded_map_specs(map_specs)
    raw_rollouts: list[
        tuple[
            dict[str, Any],
            dict[str, Any],
            int,
            int,
            tuple[float, float],
            list[list[float]],
            list[list[list[list[float]]]],
            list[str],
            int,
        ]
    ] = []
    area_maps: list[dict[str, Any]] = []
    dt = 0.0
    for index, path in enumerate(paths):  # the exam's order: its seed is `seed + index`
        spec = _resolve_replay_map_spec(
            path,
            map_name=path.name.removesuffix(MAP_SUFFIX),
            preloaded_specs=preloaded_specs,
            num_agents=num_agents,
            num_rays=num_rays,
            map_cache_dir=map_cache_dir,
        )
        if attacker_frag_stock_max is not None:
            spec = spec._replace(rules=replace(spec.rules, attacker_frag_stock_max=attacker_frag_stock_max))
        first, frames = _run_map_rollout(
            folder,
            level,
            spec,
            seed=seed + index,
            episodes=episodes,
            keep=keep,
            max_ticks=max_ticks,
            policy=policy,
            policy_meta=policy_meta,
            lower=lower,
            lower_meta=lower_meta,
            l1_policy=l1_policy,
            l1_meta=l1_meta,
            l0_policy=l0_policy,
            l0_meta=l0_meta,
            min_defenders=min_defenders,
            max_defenders=max_defenders,
            min_order_hold_ticks=min_order_hold_ticks,
        )
        origin = (float(spec.origin_xy[0]), float(spec.origin_xy[1]))
        objectives = _objective_positions(spec)
        area_map, area_corners = _load_cached_map_geometry(path, spec.map_name)
        obj_polygons, obj_kinds = _objective_polygons(spec, area_corners=area_corners)
        area_maps.append(area_map)
        dt = float(spec.config.dt)
        raw_rollouts.append(
            (first, frames, index, seed + index, origin, objectives, obj_polygons, obj_kinds, spec.rules.attacking_team)
        )

    step = int(policy.meta["step"])
    finalize = functools.partial(
        _finalize_rollouts_and_write,
        folder,
        step,
        level,
        raw_rollouts=raw_rollouts,
        area_maps=area_maps,
        dt=dt,
        keep=keep,
        max_frames=max_frames,
    )
    if async_write:
        _REPLAY_WRITER.submit(finalize)
        return folder / "replays" / f"step-{step:08d}.json"
    return finalize()


def level_folders(run: Path) -> list[Path]:
    if (run / "run.json").is_file():
        return [run]
    found = [run / name for name in ("l0", "l1", "l2") if (run / name / "run.json").is_file()]
    if not found:
        raise CoreReplayError(f"{run} is no run folder: no run.json in it, l0/, l1/ or l2/")
    return found


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mapgen.sim.core_replays", description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="a level folder, or the folder that holds l0/, l1/ and l2/")
    parser.add_argument("maps", type=Path, help="the folder of the *.simmap.json files")
    parser.add_argument("--checkpoint", default="latest", help="name under checkpoints/ (default: latest)")
    parser.add_argument("--l0", type=Path, help="the frozen level 0 of a level 1 or level 2 run")
    parser.add_argument("--l1", type=Path, help="the frozen level 1 of a level 2 run")
    parser.add_argument("--held-out", nargs="+", default=list(HELD_OUT), help="the exam's maps")
    parser.add_argument("--episodes", type=int, default=EXAM_EPISODES, help="episodes per map of the exam")
    parser.add_argument("--keep", type=int, default=KEEP, help="how many of them to record per map")
    parser.add_argument("--max-ticks", type=int, default=EXAM_TICKS, help="length of an exam episode")
    parser.add_argument("--seed", type=int, default=EXAM_SEED, help="the exam's seed")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=MAX_FRAMES,
        help="thin longer episodes to about this many frames (default: unthinned, every sim tick)",
    )
    a = parser.parse_args(argv)
    status = 0
    try:
        folders = level_folders(a.run)
    except CoreReplayError as error:
        print(error, file=sys.stderr)
        return 1
    for folder in folders:
        try:
            path = export_level(
                folder,
                a.maps,
                checkpoint=a.checkpoint,
                l0=a.l0,
                l1=a.l1,
                held_out=a.held_out,
                episodes=a.episodes,
                keep=a.keep,
                max_ticks=a.max_ticks,
                seed=a.seed,
                max_frames=a.max_frames,
            )
        except CoreReplayError as error:
            print(error, file=sys.stderr)
            status = 1
            continue
        print(f"{path} ({path.stat().st_size / 1e6:.1f} MB)")
    return status


if __name__ == "__main__":
    sys.exit(main())
