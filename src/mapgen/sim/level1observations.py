"""The exam observations of level 1: counts that put names on what the learner's bots did.

They are information only. They are never a pass rule, a reward term, an action name or a goal name: the exam
computes its pass result from the cells alone, and these counts sit beside it. Each one is counted from a
`Recording`, the per-step facts of one round. An observation whose field is missing from the recording (damage
below a kill, suppression) is reported as `{"not_measured": <field>}`, never as 0.

The counts use the learner's side as the subject and the other side as the enemy. A time window is
`WINDOW_SECONDS` of game time.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import jax
import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.level0order import ordered_speed
from mapgen.sim.level1intent import IntentTrace, RoutePoint, aim_errors, alert, path_errors
from mapgen.sim.policy import DECISION_STEP

WINDOW_SECONDS: Final = 2.0
MISSING_DAMAGE: Final = "damage below a kill (health)"
MISSING_SUPPRESSION: Final = "suppression"
MISSING_HITS: Final = "rounds that hit"
MISSING_THROW_DETAIL: Final = "grenade landing and dwell"
MISSING_INTENT: Final = "level 0's output against the order"


@dataclass(frozen=True)
class Recording:
    """One round, step by step (T steps, A agents). `sight[t, a, b]` is true when `a` sees `b`.

    `learner` marks the subject's agents. `goal_kind` and `goal_area` are the learner's goal. `damage_taken`,
    `suppressed` and `round_over` (true from the step the round is over) are None when the recording has no such
    field."""

    step_seconds: float
    learner: np.ndarray[Any, Any]
    alive: np.ndarray[Any, Any]
    area: np.ndarray[Any, Any]
    sight: np.ndarray[Any, Any]
    fired: np.ndarray[Any, Any]
    reload_started: np.ndarray[Any, Any]
    throws: np.ndarray[Any, Any]
    goal_kind: str
    goal_area: int
    damage_taken: np.ndarray[Any, Any] | None = None
    suppressed: np.ndarray[Any, Any] | None = None
    round_over: np.ndarray[Any, Any] | None = None
    # Rounds fired and rounds that hit in each step (T x A, counts; a step may fire several rounds); the share
    # of a thrown grenade's blast at its target and the seconds it lay on the ground before the blast (T x A, read
    # at the steps of a throw); level 0's output against the order.
    rounds: np.ndarray[Any, Any] | None = None
    hits: np.ndarray[Any, Any] | None = None
    throw_share: np.ndarray[Any, Any] | None = None
    throw_dwell: np.ndarray[Any, Any] | None = None
    intent: IntentTrace | None = None


@dataclass
class Counts:
    """The sums over rounds; `observations` turns them into the report."""

    episodes: int = 0  # learner bots x rounds
    bot_seconds: float = 0.0
    seen: int = 0
    seen_and_fired: int = 0
    reloads: int = 0
    reloads_in_sight: int = 0
    throws: int = 0
    take_rounds: int = 0
    take_kills: int = 0
    hold_entries: int = 0
    hold_saw_first: int = 0
    peeks: int = 0
    seconds_in_sight: float = 0.0
    damaged: int = 0
    left_sight_after_damage: int = 0
    suppressed_seconds: float = 0.0
    suppressed_in_sight: int = 0
    left_sight_while_suppressed: int = 0
    take_damage: float = 0.0
    has_damage: bool = False
    has_suppression: bool = False
    rounds_fired: int = 0
    rounds_hit: int = 0
    thrown_measured: int = 0
    throw_share_sum: float = 0.0
    throw_dwell_sum: float = 0.0
    # How many rounds of play were counted, and how many of them had each optional field: an entry is measured
    # only when every round had its fields.
    played: int = 0
    with_hits: int = 0
    with_throw_detail: int = 0
    with_intent: int = 0
    path_error_sum: float = 0.0
    path_error_n: int = 0
    aim_error_sum: float = 0.0
    aim_error_n: int = 0


def _window(seconds: float, step: float) -> int:
    return max(1, round(seconds / step))


def count_round(counts: Counts, rec: Recording) -> None:
    """Add one round to `counts`."""
    steps, agents = rec.alive.shape
    window = _window(WINDOW_SECONDS, rec.step_seconds)
    mine = [int(i) for i in np.flatnonzero(rec.learner)]
    enemies = np.flatnonzero(~rec.learner)
    counts.episodes += len(mine)
    counts.has_damage = rec.damage_taken is not None
    counts.has_suppression = rec.suppressed is not None
    counts.throws += int(rec.throws[:, mine].sum())
    _count_removed_tactics(counts, rec, mine)
    for a in mine:
        counts.bot_seconds += float(rec.alive[:, a].sum()) * rec.step_seconds
        sees = rec.sight[:, a][:, :] & rec.alive  # sees[t, b]: the bot sees b
        seen_by = (rec.sight[:, :, a] & rec.alive)[:, enemies].any(axis=1) & rec.alive[:, a]
        ahead = np.zeros(agents, bool)
        in_sight_since: int | None = None
        for t in range(steps):
            if not rec.alive[t, a]:
                in_sight_since, ahead = None, np.zeros(agents, bool)
                continue
            for b in enemies:
                if sees[t, b] and not (t and sees[t - 1, b]):
                    counts.seen += 1
                    counts.seen_and_fired += int(rec.fired[t : t + window + 1, a].any())
                pair = sees[t, b] or rec.sight[t, b, a]
                if rec.goal_kind == "hold" and pair and not ahead[b]:
                    counts.hold_entries += 1
                    counts.hold_saw_first += int(sees[t, b] and not rec.sight[t, b, a])
                ahead[b] = pair
            if rec.reload_started[t, a]:
                counts.reloads += 1
                counts.reloads_in_sight += int(sees[t, enemies].any())
            if seen_by[t]:
                counts.seconds_in_sight += rec.step_seconds
                in_sight_since = t if in_sight_since is None else in_sight_since
            elif in_sight_since is not None:
                counts.peeks += int(t - in_sight_since <= window)
                in_sight_since = None
        _count_cover(counts, rec, a, seen_by, window)
    if rec.goal_kind == "take":
        counts.take_rounds += len(mine)
        counts.take_kills += _kills_in_area_before_taken(rec)
        if rec.damage_taken is not None:
            counts.take_damage += float(rec.damage_taken[:, mine].sum())


def _count_removed_tactics(counts: Counts, rec: Recording, mine: list[int]) -> None:
    """The measures of what level 0 is no longer graded on, and the intent error, for the learner's agents."""
    counts.played += 1
    if rec.hits is not None and rec.rounds is not None:
        counts.with_hits += 1
        counts.rounds_fired += int(rec.rounds[:, mine].sum())
        counts.rounds_hit += int(rec.hits[:, mine].sum())
    if rec.throw_share is not None and rec.throw_dwell is not None:
        counts.with_throw_detail += 1
        thrown = rec.throws[:, mine]
        counts.thrown_measured += int(thrown.sum())
        counts.throw_share_sum += float((np.asarray(rec.throw_share)[:, mine] * thrown).sum())
        counts.throw_dwell_sum += float((np.asarray(rec.throw_dwell)[:, mine] * thrown).sum())
    if rec.intent is not None:
        counts.with_intent += 1
        live = np.zeros_like(rec.alive)
        live[:, mine] = rec.alive[:, mine]
        path, aim = path_errors(rec.intent, live), aim_errors(rec.intent, live)
        counts.path_error_sum += float(path.sum())
        counts.path_error_n += len(path)
        counts.aim_error_sum += float(aim.sum())
        counts.aim_error_n += len(aim)


def _count_cover(counts: Counts, rec: Recording, a: int, seen_by: np.ndarray[Any, Any], window: int) -> None:
    """The observations that need damage or suppression, for the learner's agent `a`, when the recording has them."""
    if rec.damage_taken is not None:
        for hit in np.flatnonzero(rec.damage_taken[:, a] > 0):
            counts.damaged += 1
            counts.left_sight_after_damage += int(not seen_by[hit + 1 : hit + window + 1].all())
    if rec.suppressed is not None:
        counts.suppressed_seconds += float(rec.suppressed[:, a].sum()) * rec.step_seconds
        onsets = rec.suppressed[:, a] & ~np.r_[False, rec.suppressed[:-1, a]] & seen_by
        for onset in np.flatnonzero(onsets):
            counts.suppressed_in_sight += 1
            counts.left_sight_while_suppressed += int(not seen_by[onset + 1 : onset + window + 1].all())


def _kills_in_area_before_taken(rec: Recording) -> int:
    """Enemies that died standing in the goal area before a learner was alone in it (or in the whole round)."""
    inside = (rec.area == rec.goal_area) & rec.alive
    own_in = (inside & rec.learner).any(axis=1)
    enemy_in = (inside & ~rec.learner).any(axis=1)
    taken = np.flatnonzero(own_in & ~enemy_in)
    end = int(taken[0]) if len(taken) else rec.alive.shape[0] - 1
    kills = 0
    for t in range(1, end + 1):
        died = rec.alive[t - 1] & ~rec.alive[t] & ~rec.learner
        kills += int((died & (rec.area[t - 1] == rec.goal_area)).sum())
    return kills


def _share(part: int, whole: int) -> float | None:
    return None if whole == 0 else part / whole


def _per(total: float, count: float) -> float | None:
    return None if count == 0 else total / count


def observations(
    counts: Counts,
    intent_limits: Mapping[str, float] | None = None,
    previous_intent: Mapping[str, float | None] | None = None,
) -> dict[str, Any]:
    """The report of `counts`: one entry for each observation of the design, with the number of cases behind it.

    An observation that needs a field the recordings lacked names the field instead of a number. `intent_limits`
    are the scripted benchmark's values in the pinned level-0 checkpoint's exam (for this skill setting) and
    `previous_intent` the intent error of the earlier checkpoint, for the alert of the intent error."""
    damage, suppression = counts.has_damage, counts.has_suppression
    missing_damage = {"not_measured": MISSING_DAMAGE}
    missing_suppression = {"not_measured": MISSING_SUPPRESSION}
    minutes = counts.bot_seconds / 60.0
    return {
        "engage": {
            "enemies_seen": counts.seen,
            "fired_within_window": counts.seen_and_fired,
            "share": _share(counts.seen_and_fired, counts.seen),
        },
        "take_cover": {
            "damage_events": counts.damaged,
            "left_sight_within_window": counts.left_sight_after_damage,
            "share": _share(counts.left_sight_after_damage, counts.damaged),
        }
        if damage
        else missing_damage,
        "reload_timing": {
            "reloads": counts.reloads,
            "with_enemy_in_sight": counts.reloads_in_sight,
            "share": _share(counts.reloads_in_sight, counts.reloads),
        },
        "grenades": {
            "throws": counts.throws,
            "throws_per_episode": _per(counts.throws, counts.episodes),
            "damage_per_throw": missing_damage,
        },
        "suppression_response": {
            "seconds_suppressed_per_episode": _per(counts.suppressed_seconds, counts.episodes),
            "suppressions_in_sight": counts.suppressed_in_sight,
            "left_sight_while_suppressed": counts.left_sight_while_suppressed,
        }
        if suppression
        else missing_suppression,
        "clear_a_room": {
            "take_episodes": counts.take_rounds,
            "enemy_kills_in_area_before_taken_per_episode": _per(counts.take_kills, counts.take_rounds),
            "damage_taken_per_episode": _per(counts.take_damage, counts.take_rounds) if damage else missing_damage,
        },
        "hold_an_angle": {
            "enemies_entering_sight": counts.hold_entries,
            "seen_first": counts.hold_saw_first,
            "share": _share(counts.hold_saw_first, counts.hold_entries),
        },
        "peeks": {
            "peeks": counts.peeks,
            "peeks_per_minute": _per(counts.peeks, minutes),
            "seconds_in_enemy_sight_per_episode": _per(counts.seconds_in_sight, counts.episodes),
        },
        "exposure": {
            "seconds_in_enemy_sight_per_episode": _per(counts.seconds_in_sight, counts.episodes),
            "share_of_seconds": _per(counts.seconds_in_sight, counts.bot_seconds),
        },
        "misses": {
            "rounds_fired": counts.rounds_fired,
            "rounds_hit": counts.rounds_hit,
            "share_missed": _per(max(counts.rounds_fired - counts.rounds_hit, 0), counts.rounds_fired),
        }
        if counts.played and counts.with_hits == counts.played
        else {"not_measured": MISSING_HITS},
        "grenade_landing": {
            "throws": counts.thrown_measured,
            "share_at_target": _per(counts.throw_share_sum, counts.thrown_measured),
            "dwell_seconds_per_throw": _per(counts.throw_dwell_sum, counts.thrown_measured),
        }
        if counts.played and counts.with_throw_detail == counts.played
        else {"not_measured": MISSING_THROW_DETAIL},
        "intent_error": _intent_error(counts, intent_limits, previous_intent),
        "window_seconds": WINDOW_SECONDS,
    }


def _intent_error(
    counts: Counts, limits: Mapping[str, float] | None, previous: Mapping[str, float | None] | None
) -> dict[str, Any]:
    """The intent error: a diagnostic with an alert; never a reward or a pass rule."""
    if not counts.played or counts.with_intent != counts.played:
        return {"not_measured": MISSING_INTENT}
    errors = {
        "path_error": _per(counts.path_error_sum, counts.path_error_n),
        "aim_error": _per(counts.aim_error_sum, counts.aim_error_n),
    }
    return {
        **errors,
        "path_steps": counts.path_error_n,
        "aim_steps": counts.aim_error_n,
        **alert(errors, limits, previous),
    }


class Recorder:
    """Records the rounds of a `Level1Env` step by step, reading only: call `step` after each environment step
    (the constructor records the start), then `recordings` once the rounds are over. The environment has no
    damage or suppression field, so those stay None.

    When the learners are played by a level 0 through `mapgen.sim.level0hook.Level0Hook`, the recording also holds
    the rounds fired and the rounds that hit (the engagement hook's running totals), what each thrown grenade did
    (the explosives hook's command table) and the intent trace (the order that level 0 carries out against the
    bot's state). Without a hook those fields stay None, so the exam reports them as not measured."""

    def __init__(self, env: Any, learner_team: int, goal_kind: str, goal_area: int) -> None:
        self.env, self.goal_kind, self.goal_area = env, goal_kind, goal_area
        self.team = learner_team
        self.learner = np.asarray(env.batch.team) == learner_team
        self.frames: list[dict[str, np.ndarray[Any, Any]]] = []
        self._gun = env.batch.hook_state[env.batch.hooks.index(env._engagement)] if env.config.combat else None
        self._hook: Any = getattr(env, "_level0_hook", None)
        self._route = RoutePoint()
        self._counts_rounds = self._hook is not None and bool(env._engagement.count_rounds)
        self._throws = self._hook is not None and env._explosives is not None
        # Who sees whom in each round, by the batch's own sight test.
        self._pair_sight = jax.jit(jax.vmap(env.batch.pair_sight, in_axes=(0, None)))
        self.step()

    def _ordered(self) -> dict[str, np.ndarray[Any, Any]]:
        """What level 0 carries out for the learners now: the point it goes to, the aim point and its pace (A
        wide, NaN for the agents of other teams and for an order that has none)."""
        hook, batch = self._hook, self.env.batch
        assert hook is not None
        state = batch.hook_state[batch.hooks.index(hook)]
        tree = jax.tree_util.tree_unflatten(hook._tree, [state[n] for n in hook._names])
        order = tree["carry"].last_order
        # A level 0 may play the opponents too: only the recorded team's rows.
        rows = hook.team_rows[self.team]
        players = np.asarray(hook._players)[: hook._learners][rows]
        order = jax.tree.map(lambda leaf: np.asarray(leaf)[:, rows], order)
        rounds, agents = np.asarray(batch.state["alive"]).shape
        centers = np.asarray(batch._centers)
        ids = np.asarray(hook.policies._ids)
        route = np.full((rounds, agents, 3), np.nan)
        aim = np.full((rounds, agents, 3), np.nan)
        move_to = np.asarray(order.move_to)
        has_area = (move_to >= 0) & (ids[None, None, :] == move_to[:, :, None]).any(axis=-1)
        at_area = centers[np.argmax(ids[None, None, :] == move_to[:, :, None], axis=-1)]
        point = np.where(np.asarray(order.has_move_point)[..., None], np.asarray(order.move_point), np.nan)
        route[:, players] = np.where(has_area[..., None] & np.isnan(point), at_area, point)
        aim[:, players] = np.where(np.asarray(order.has_aim_point)[..., None], np.asarray(order.aim_point), np.nan)
        pace = np.zeros((rounds, agents))
        pace[:, players] = np.asarray(ordered_speed(order))
        return {"route": route, "aim": aim, "pace": pace}

    def step(self) -> None:
        batch, state = self.env.batch, self.env.batch.state
        area = np.asarray(batch.area_ids)
        visible = np.asarray(self._pair_sight(batch.state, batch.tick))
        enemies = np.asarray(batch.team)[:, None] != np.asarray(batch.team)[None, :]
        alive = np.asarray(state["alive"])
        extra: dict[str, np.ndarray[Any, Any]] = {}
        if self._hook is not None:
            ordered = self._ordered()
            extra_position = np.asarray(state["positions"], np.float64).copy()
            extra = {
                "position": extra_position,
                "yaw": np.asarray(state["view"], np.float64)[..., 0].copy(),
                "route": self._route.at(ordered["route"], ordered["pace"], extra_position, int(batch.tick) * TICK),
                "aim": ordered["aim"],
            }
        # The hooks' state is replaced at every step, so it is read afresh.
        if self._counts_rounds:
            totals = batch.hook_state[batch.hooks.index(self.env._engagement)]
            extra["rounds_fired"] = np.asarray(totals["rounds_fired"]).copy()
            extra["rounds_hit"] = np.asarray(totals["rounds_hit"]).copy()
        if self._throws:
            g = batch.hook_state[batch.hooks.index(self.env._explosives)]
            extra["slot_state"] = np.asarray(g["command_state"]).copy()
            extra["slot_tick"] = np.asarray(g["command_tick"]).copy()
            extra["slot_agent"] = np.asarray(g["command_agent"]).copy()
            extra["slot_target"] = np.asarray(g["command_target"]).copy()
            extra["slot_blast"] = np.asarray(g["blast_tick"]).copy()
            extra["slot_drop"] = np.asarray(
                g["drop_tick"] if "drop_tick" in g else np.full_like(g["blast_tick"], -1)
            ).copy()
            extra["area_index"] = np.asarray(state["area_index"]).copy()
            extra["slot_release"] = np.asarray(g["release"] if "release" in g else np.full_like(g["blast_tick"], -1))
        self.frames.append(
            {
                **extra,
                "alive": alive.copy(),
                "round_over": np.asarray(batch.round_over).copy(),
                "area": area.copy(),
                "sight": visible & enemies[None] & alive[:, :, None] & alive[:, None, :],
                "shots": np.asarray(self._gun["gun_shots"]).copy() if self._gun else np.zeros_like(area),
                "reloading": np.asarray(self._gun["gun_kind"]).copy() if self._gun else np.zeros_like(area),
                "explosives": np.asarray(state["explosive_count"]).sum(axis=-1)
                if "explosive_count" in state
                else np.zeros_like(area),
            }
        )

    def _later(self, stack: dict[str, np.ndarray[Any, Any]]) -> Callable[[int], dict[str, Any]]:
        """The optional fields of round `r` that a level-0 hook makes measurable."""
        steps, rounds, agents = stack["alive"].shape
        zero = np.zeros((steps, rounds, agents))
        grown: dict[str, np.ndarray[Any, Any]] = {}
        if "rounds_fired" in stack:
            for name in ("rounds_fired", "rounds_hit"):
                total = stack[name].astype(np.int64)
                grown[name] = np.concatenate([zero[:1].astype(np.int64), np.diff(total, axis=0)])
        share, dwell = zero.copy(), zero.copy()
        if "slot_state" in stack:
            self._thrown(stack, share, dwell)

        def fields(r: int) -> dict[str, Any]:
            if self._hook is None:
                return {}
            fields_: dict[str, Any] = {
                "intent": IntentTrace(
                    position=stack["position"][:, r],
                    route_point=stack["route"][:, r],
                    aim_point=stack["aim"][:, r],
                    view_yaw=stack["yaw"][:, r],
                )
            }
            if grown:
                fields_.update(rounds=grown["rounds_fired"][:, r], hits=grown["rounds_hit"][:, r])
            if "slot_state" in stack:
                fields_.update(throw_share=share[:, r], throw_dwell=dwell[:, r])
            return fields_

        return fields

    def _thrown(
        self, stack: dict[str, np.ndarray[Any, Any]], share: np.ndarray[Any, Any], dwell: np.ndarray[Any, Any]
    ) -> None:
        """Fill `share` and `dwell` (T x R x A) at the step each grenade was thrown: 1 when it goes off at the area
        the order named (a grenade dropped at its holder's death lies in the holder's area), and the seconds between
        its release and its blast."""
        state, tick = stack["slot_state"], stack["slot_tick"]
        ids = np.asarray(self._hook.policies._ids)
        began = (state[1:] >= 1) & ((tick[1:] != tick[:-1]) | (state[:-1] < 1))
        for t, r, slot in zip(*np.nonzero(began), strict=True):
            step = t + 1
            agent = int(stack["slot_agent"][step, r, slot])
            # The command's target is the area of the throw request that took the slot, as an index of the map's areas.
            ordered = int(ids[int(stack["slot_target"][step, r, slot])])
            landed = ordered
            dropped = np.nonzero(stack["slot_drop"][step:, r, slot] >= 0)[0]
            if len(dropped):
                # A grenade armed in a hand whose holder died lies where the holder fell.
                landed = int(ids[int(stack["area_index"][step + dropped[0], r, agent])])
            released = int(stack["slot_release"][step, r, slot])
            start = released if released >= 0 else int(tick[step, r, slot])
            share[step, r, agent] = 1.0 if landed == ordered else 0.0
            dwell[step, r, agent] = max(int(stack["slot_blast"][step, r, slot]) - start, 0) * TICK

    def recordings(self) -> list[Recording]:
        stack = {k: np.stack([f[k] for f in self.frames]) for k in self.frames[0]}  # T x R x A

        def first_false(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
            return np.zeros_like(x[:1], dtype=bool)

        fired = np.concatenate([first_false(stack["shots"]), stack["shots"][1:] > stack["shots"][:-1]])
        busy = stack["reloading"] > 0
        started = np.concatenate([first_false(busy), busy[1:] & ~busy[:-1]])
        spent = np.maximum(stack["explosives"][:-1] - stack["explosives"][1:], 0)
        throws = np.concatenate([np.zeros_like(stack["explosives"][:1]), spent])
        later = self._later(stack)
        return [
            Recording(
                **later(r),
                step_seconds=DECISION_STEP,
                learner=self.learner,
                alive=stack["alive"][:, r],
                round_over=stack["round_over"][:, r],
                area=stack["area"][:, r],
                sight=stack["sight"][:, r],
                fired=fired[:, r],
                reload_started=started[:, r],
                throws=throws[:, r],
                goal_kind=self.goal_kind,
                goal_area=self.goal_area,
            )
            for r in range(stack["alive"].shape[1])
        ]


def observe(recordings: Sequence[Recording]) -> dict[str, Any]:
    """The observations of a list of rounds."""
    counts = Counts()
    for rec in recordings:
        count_round(counts, rec)
    return observations(counts)


__all__ = [
    "MISSING_DAMAGE",
    "MISSING_HITS",
    "MISSING_INTENT",
    "MISSING_SUPPRESSION",
    "MISSING_THROW_DETAIL",
    "Counts",
    "Recorder",
    "Recording",
    "count_round",
    "observations",
    "observe",
]
