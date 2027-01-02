"""The puppets that a model of `mapgen.sim.core` plays: one copy of the model, one hidden state for each puppet.

`CorePlayers` is what every round of a build shares: the model, the tables of the map and the compiled functions.
`CoreTeam` is one team in one round server. As in the training, a hidden state starts at zero in a new round, and
neither a death nor a new stage resets it. The training has no freeze before a round, so the model does not decide
until the round runs, and its round clock starts at 0 then. The plugin sends nothing for a dead puppet, so the model
goes on with the last report of it, with no health and nobody in sight. The model decides every `stride` ticks and the
puppet repeats the action in between.

With a level-2 model, one copy of it per team gives the orders that the level-1 model reads
(`mapgen.build.core_commander`).

A level-1 model that was trained above a level-0 model outputs 6-dim tactical directives anchored in world frame
at each L1 stride tick and re-projected into each puppet's body frame at every 0.1 s tick for the level-0 model,
which alone outputs the raw 10 Hz controls (zero action blending).
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.build.brain import GameMap
from mapgen.build.core_commander import CommanderTeam
from mapgen.build.core_policy import (
    CoreModel,
    CoreModelError,
    Hands,
    advance_live_waypoints,
    core_intents,
    exam_order_inputs,
    input_vectors,
    is_legacy_v5_model,
    live_l1_utility_mask,
    live_ordnance_mask,
    load_core_model,
    model_action_layout_version,
    takes_directive,
    unreported,
)
from mapgen.build.puppet_protocol import TeamMember
from mapgen.sim.core.adapters import (
    LEGACY_V2_ACTION_LAYOUT_VERSION,
    LEGACY_V3_ACTION_LAYOUT_VERSION,
)
from mapgen.sim.core.explosives import ORD_DETONATE_C4, ORD_NONE
from mapgen.sim.core.hierarchy import (
    L1_ACTION_DIM,
    L2_ORDER_DIM,
    L1Directive,
    decode_l1_directive_xy_yaw,
    project_l1_directive_obs_xy_yaw,
    project_l1_directive_obs_xy_yaw_v5,
)
from mapgen.sim.core.map_bridge import MapSpec, load_blocked_links_sidecar, map_spec_from_simmap
from mapgen.sim.core.state import NO_INDEX, TEAM_SECURITY
from mapgen.sim.core.step_waypoints import WAYPOINT_STUCK_MIN_MOVE_CMD
from mapgen.sim.core.train_runner import _compute_single_map_digest
from mapgen.sim.intent import Intent
from mapgen.sim.map import SimMap, read_sim_map, source_stamp_path
from mapgen.sim.policy import Observation, PolicyFormatError

log = logging.getLogger(__name__)

# Seconds between two requests of the plugin.
REQUEST_SECONDS: Final = 0.1
# The puppets that a team can have. The functions are compiled for this number, so a puppet that joins costs nothing.
ROWS: Final = 32
# In the folder of a model: the map files of its training, `<map>.simmap.json` with the files beside it.
MAPS_DIR: Final = "maps"


class CorePlayers:
    """A model and a map, compiled. The teams of all rounds of a build may use it."""

    def __init__(
        self, model: CoreModel, sim_map: SimMap, sim_cache: Path | None = None, *, exam_order: bool = False
    ) -> None:
        """`sim_cache` is the folder with the lists of the links that a player can't walk, if there is one.
        `exam_order` gives a level 0 alone the order of core's 8v8 level-0 exam, for test matches."""
        period = model.stride * model.dt
        if period < REQUEST_SECONDS - 1e-6:
            raise CoreModelError(f"the model decides every {period:.3f} s, a puppet is asked every {REQUEST_SECONDS} s")
        if model.lower is not None and not math.isclose(model.dt, REQUEST_SECONDS):
            raise CoreModelError(f"the lower model decides every {model.dt:.3f} s, not every {REQUEST_SECONDS} s")
        if model.team != TEAM_SECURITY:
            raise CoreModelError(f"the model plays team {model.team}; the puppets of a model are Security players")
        commander = model.commander
        if exam_order and (model.level != "level0" or commander is not None):
            raise CoreModelError(
                f"the exam order is for a level 0 alone: this model is a {model.level} and orders its puppets itself"
            )
        self.exam_order = exam_order
        if commander is not None and commander.stride * model.dt < REQUEST_SECONDS - 1e-6:
            raise CoreModelError("the level-2 model decides more often than a puppet is asked")
        self.model = model
        self.action_layout_version = model_action_layout_version(model.lower if model.lower is not None else model)
        self.digest = model.digest
        # Of the checkpoint of each level, for the recording; None without a level 2.
        self.digests = None if commander is None else dict(commander.digests)
        # The map of the brain: doors, stages and areas.
        self.sim_map = sim_map
        with jax.default_device(jax.devices("cpu")[0]):
            self.spec = map_spec_from_simmap(sim_map, num_rays=model.rays, sim_cache=sim_cache)
            _check_map(model, self.spec)
            self.spec = _without_unused_pairs(self.spec)
            self._act = jax.jit(model.policy.act_fn)
            self._act_lower = None if model.lower is None else jax.jit(model.lower.policy.act_fn)
            self._decode_directive = jax.jit(decode_l1_directive_xy_yaw)
            self._project_directive = jax.jit(
                project_l1_directive_obs_xy_yaw_v5
                if (model.lower is not None and is_legacy_v5_model(model.lower))
                else project_l1_directive_obs_xy_yaw
            )
            # Compile now, so the first request of a round is not late.
            self._active_waypoints: np.ndarray | None = None
            nobody = Observation(0.0, 0, (0.0, 0.0, 0.0), 0, (0.0, 0.0), 0)
            everybody, fresh = [nobody] * ROWS, np.ones(ROWS, np.bool_)
            wp0 = np.full(ROWS, NO_INDEX, np.int32)
            nan_pos = np.full((ROWS, 3), np.nan, np.float32)
            self.advance_waypoints(
                everybody,
                wp0,
                wp0,
                np.zeros(ROWS, np.bool_),
                prev_pos=nan_pos,
                prev_anchor_pos=nan_pos,
                prev_stuck_ticks=np.zeros(ROWS, np.int32),
                moving_mask=np.ones(ROWS, np.bool_),
            )
            orders = None
            if commander is not None:
                first = CommanderTeam(commander, self.spec, model.team, model.dt)
                first.step([nobody], None, 0.0)
                orders = first.order_inputs(everybody, [None] * ROWS)
            actions, _ = self.decide(everybody, self.no_memory(), fresh, orders=orders)
            if model.lower is not None:
                directives = self.anchor_directives(everybody, actions)
                actions, _ = self.act_lower(everybody, self.no_memory(model.lower), fresh, directives)
            # With the keywords of a request, or the first request compiles the decoder again.
            core_intents(
                actions,
                [nobody],
                ticks=1.0,
                hand=None,
                action_layout_version=self.action_layout_version,
                **_utility_kwargs(self.action_layout_version, np.full(ROWS, ORD_NONE, np.int8)),
            )
        if model.maps and self.spec.map_name not in model.maps:
            log.warning("the model was trained on %s, this map is %s", ", ".join(model.maps), self.spec.map_name)

        self._places = {s.index: s.objective.position for s in sim_map.stages if s.objective is not None}
        self._checked: set[int] = set()
        self._unreported: set[str] = set()

    def check(self, observations: Sequence[Observation]) -> None:
        """Warn of what is wrong with a request."""
        self.check_stage(observations[0])
        self.check_reports(observations)

    def check_reports(self, observations: Sequence[Observation]) -> None:
        """Warn once for each input that the plugin could report and does not."""
        for name in sorted(unreported(observations) - self._unreported):
            self._unreported.add(name)
            log.warning("the plugin reports no %s: the model reads its stand-in value", name)

    def check_stage(self, o: Observation) -> None:
        """Warn once for each stage when the game's objective index is not the index of the map's stage: the model takes
        its way from the stage, so it would walk to another place."""
        if o.objective is None or o.objective.index in self._checked:
            return
        self._checked.add(o.objective.index)
        at = o.objective.position
        nearest = min(self._places, key=lambda s: (math.dist(self._places[s], at), s), default=None)
        if nearest != o.objective.index:
            log.warning("the game's objective %d stands at stage %s of the map", o.objective.index, nearest)

    def team(self, team: int) -> CoreTeam:
        if team != self.model.team:
            raise PolicyFormatError(f"the model plays team {self.model.team}, not team {team}")
        return CoreTeam(self)

    def no_memory(self, model: CoreModel | None = None) -> np.ndarray:
        """The empty hidden states of the model, or of its lower model."""
        size = int((model or self.model).policy.params.enc_b1.shape[0])
        return np.zeros((ROWS, size), np.float32)

    def advance_waypoints(
        self,
        observations: Sequence[Observation],
        prev_waypoint: np.ndarray,
        prev_stage: np.ndarray,
        prev_alive: np.ndarray,
        *,
        prev_pos: np.ndarray | None = None,
        prev_anchor_pos: np.ndarray | None = None,
        prev_stuck_ticks: np.ndarray | None = None,
        moving_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance per-puppet held nav waypoints using core's exact hysteresis and stuck-recovery rule."""
        with jax.default_device(jax.devices("cpu")[0]):
            return advance_live_waypoints(
                observations,
                prev_waypoint,
                prev_stage,
                prev_alive,
                self.spec,
                prev_pos=prev_pos,
                prev_anchor_pos=prev_anchor_pos,
                prev_stuck_ticks=prev_stuck_ticks,
                moving_mask=moving_mask,
            )

    def decide(
        self,
        observations: Sequence[Observation],
        hidden: np.ndarray,
        fresh: np.ndarray,
        *,
        waypoint_area_idx: np.ndarray | None = None,
        orders: np.ndarray | None = None,
        hands: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The actions and the next hidden states of `ROWS` puppets. A `fresh` row starts with an empty memory.
        `orders` are the inputs of a level-2 order, `ROWS` rows of `L2_ORDER_DIM`."""
        wp = self._active_waypoints if waypoint_area_idx is None else waypoint_area_idx
        with jax.default_device(jax.devices("cpu")[0]):
            vectors = input_vectors(
                observations, self.model.team, self.spec, self.model, waypoint_area_idx=wp, hands=hands
            )
            if self.exam_order:
                if not takes_directive(self.model, int(vectors.shape[-1])):
                    raise CoreModelError("the exam order needs a model that reads a directive: this one has no inputs")
                order = exam_order_inputs(observations, self.model.team, self.spec, self.model)
                vectors = jnp.concatenate([vectors, order.astype(vectors.dtype)], axis=-1)
            if orders is not None:
                assert orders.shape == (ROWS, L2_ORDER_DIM)
                vectors = jnp.concatenate([vectors, jnp.asarray(orders, vectors.dtype)], axis=-1)
            top_act_dim = int(self.model.policy.meta.get("action_dim", 0))
            if top_act_dim == L1_ACTION_DIM:
                top_masks: tuple[jax.Array, ...] = (
                    jnp.asarray(live_l1_utility_mask(observations, None if hands is None else hands[:, 3] > 0)),
                )
            elif model_action_layout_version(self.model) == LEGACY_V2_ACTION_LAYOUT_VERSION:
                top_masks = (jnp.asarray(live_ordnance_mask(observations)),)
            else:
                top_masks = ()
            actions, after, _ = self._act(
                vectors,
                jnp.asarray(hidden),
                prev_done=jnp.asarray(fresh),
                categorical_masks=top_masks,
            )
            return np.asarray(actions), np.asarray(after)

    def anchor_directives(self, observations: Sequence[Observation], l1_actions: np.ndarray) -> L1Directive:
        """Anchor L1 6-dim directive outputs into core map-origin frame at the issue tick."""
        origin = self.spec.origin_xy
        pos_xy = np.asarray([[o.position[0] - origin[0], o.position[1] - origin[1]] for o in observations], np.float32)
        yaw = np.asarray([o.view[0] for o in observations], np.float32)
        with jax.default_device(jax.devices("cpu")[0]):
            return self._decode_directive(
                jnp.asarray(l1_actions[..., :L1_ACTION_DIM], dtype=jnp.float32),
                jnp.asarray(pos_xy),
                jnp.asarray(yaw),
            )

    def act_lower(
        self,
        observations: Sequence[Observation],
        hidden: np.ndarray,
        fresh: np.ndarray,
        directive: L1Directive,
        *,
        waypoint_area_idx: np.ndarray | None = None,
        hands: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Re-project world-anchored ``directive`` into body frame and evaluate the lower L0 model."""
        assert self._act_lower is not None
        assert self.model.lower is not None
        origin = self.spec.origin_xy
        pos_xy = np.asarray([[o.position[0] - origin[0], o.position[1] - origin[1]] for o in observations], np.float32)
        yaw = np.asarray([o.view[0] for o in observations], np.float32)
        wp = self._active_waypoints if waypoint_area_idx is None else waypoint_area_idx
        with jax.default_device(jax.devices("cpu")[0]):
            vectors = input_vectors(
                observations, self.model.team, self.spec, self.model.lower, waypoint_area_idx=wp, hands=hands
            )
            if takes_directive(self.model.lower, int(vectors.shape[-1])):
                dir_obs = self._project_directive(
                    directive, jnp.asarray(pos_xy), jnp.asarray(yaw), tables=self.spec.tables
                )
                l0_in = jnp.concatenate([vectors, dir_obs], axis=-1)
            else:
                l0_in = vectors
            low_masks: tuple[jax.Array, ...] = (
                (jnp.asarray(live_ordnance_mask(observations)),)
                if model_action_layout_version(self.model.lower) == LEGACY_V2_ACTION_LAYOUT_VERSION
                else ()
            )
            actions, after, _ = self._act_lower(
                l0_in,
                jnp.asarray(hidden),
                prev_done=jnp.asarray(fresh),
                categorical_masks=low_masks,
            )
            return np.asarray(actions), np.asarray(after)


def _utility_kwargs(layout: int, ordered: np.ndarray, held: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """What `core_intents` takes of the orders of a grenade or the C4, one per row. `held` is the grenade in the hand.

    From action layout 3 on, the deploy output means "carry out the order", so it throws nothing without one. Core
    reads a missing order as a frag, so the order is passed also when it is `ORD_NONE`. The own output of an older model
    chooses the throw."""
    if layout < LEGACY_V3_ACTION_LAYOUT_VERSION:
        return {}
    detonate = ordered == ORD_DETONATE_C4
    if held is not None:
        # A grenade in the hand keeps its kind, whatever level 1 orders meanwhile.
        ordered = np.where(held > 0, held, ordered)
    return {"ordered_utility_kind": ordered, "detonate_c4": detonate}


def _check_map(model: CoreModel, spec: MapSpec) -> None:
    """Warn when the tables of a map of the training are others than those of the training.

    That is no reason to refuse the model: core's digest also covers the weapon table and the way core reads a map, so
    after a change of core it differs for each older model, also with the right files.
    The model may name more maps than its folder holds: only the played map is compared.
    """
    if spec.map_name not in model.maps:
        return
    trained = model.map_digests.get(spec.map_name)
    if trained is None:
        log.warning("the model names no digest of %s: its map files may be others than in the training", spec.map_name)
    elif _compute_single_map_digest(spec) != trained:
        log.warning(
            "the tables of %s are not those that the model was trained on, so it may play worse. Either the files in "
            "its folder `%s` are others, or core has changed since the training (its weapon table, or how it reads a "
            "map)",
            spec.map_name,
            MAPS_DIR,
        )


def _without_unused_pairs(spec: MapSpec) -> MapSpec:
    """The map without what the input function never reads of its tables of area pairs.

    They are most of the memory of a large map. Core fills them up to a power of two, so that maps share a compiled
    program, and the brain plays one map. Core's input function reads the next area of a way, but not its length. The
    length is None, and not a small table, so that a function that does read it fails."""
    tables = spec.tables
    areas = int(tables.num_areas)
    kind = jnp.int16 if areas <= np.iinfo(np.int16).max else jnp.int32
    sight = tables.sight_table
    walk_next = (
        tables.walk_next[:areas, :].astype(kind)
        if tables.walk_target_col is not None
        else tables.walk_next[:areas, :areas].astype(kind)
    )
    walk_target_col = None if tables.walk_target_col is None else tables.walk_target_col[:areas]
    sight_small = (
        None
        if sight is None
        else (sight[:areas, : (areas + 7) // 8] if sight.dtype == jnp.uint8 else sight[:areas, :areas])
    )
    small = tables._replace(
        walk_next=walk_next,
        walk_dist=None,  # ty: ignore[invalid-argument-type]
        walk_target_col=walk_target_col,
        sight_table=sight_small,
    )
    return spec._replace(tables=small)


def load_players(folder: Path, game: GameMap, *, exam_order: bool = False) -> CorePlayers:
    """The model that a trainer saved in `folder`, ready to play on the game's map. `CoreModelError` when it can't.

    On a map of its training the model plays with the files of the training. The map that a build makes for itself lacks
    the lists of the links that a player can't walk, and so the way points of the model would be others. It also takes
    many minutes to make, so the brain gets the file of the training too when that is of the same BSP and nav mesh.
    """
    model = load_core_model(folder)
    maps = folder / MAPS_DIR
    file = maps / f"{game.name}.simmap.json"
    if not file.is_file():
        if game.name in model.maps:
            raise CoreModelError(f"the model was trained on {game.name}. Copy the map files of the training to {maps}")
        return CorePlayers(model, game.build(), exam_order=exam_order)
    trained = read_sim_map(file)
    if trained.nav_sha256 != game.nav_sha256:
        raise CoreModelError(f"{file} is of another nav mesh than the map in the game")
    if not load_blocked_links_sidecar(maps, trained.map_name, nav_sha256=trained.nav_sha256):
        log.warning("%s has no list of links that a player can't walk: the way points may lead through walls", maps)
    players = CorePlayers(model, trained, maps, exam_order=exam_order)
    if _bsp_of(file) != game.bsp_sha256:
        log.warning("%s is not known to be of the game's BSP: the brain makes its own map for the doors", file)
        players.sim_map = game.build()
    return players


def _bsp_of(file: Path) -> str | None:
    """The hash of the BSP that the map file was made from, or None when the file beside it does not tell."""
    try:
        stamp = json.loads(source_stamp_path(file).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return stamp.get("bsp_sha256") if isinstance(stamp, dict) else None


class CoreTeam:
    """The puppets of one team in the rounds of one server."""

    def __init__(self, players: CorePlayers) -> None:
        self._players = players
        self._period = players.model.stride * players.model.dt
        model = players.model
        self._commander = (
            None if model.commander is None else CommanderTeam(model.commander, players.spec, model.team, model.dt)
        )
        self._records: list[dict[str, object]] = []
        # Only a level 0 under a level 1 of v3+ actions holds a grenade, as in core.
        self._cooks = model.lower is not None and players.action_layout_version >= LEGACY_V3_ACTION_LAYOUT_VERSION
        self.restart()

    def restart(self) -> None:
        """A new round: nobody has a memory."""
        if self._commander is not None:
            self._commander.restart()
        self._records = []
        self._rows: dict[int, int] = {}  # by user id
        self._hands = Hands(ROWS, self._players.model.dt) if self._cooks else None
        self._throws: dict[int, tuple[str | None, float | None]] = {}  # by user id
        self._hidden = self._players.no_memory()
        lower = self._players.model.lower
        self._lower_hidden = None if lower is None else self._players.no_memory(lower)
        self._fresh = np.ones(ROWS, np.bool_)
        self._waypoint = np.full(ROWS, NO_INDEX, np.int32)
        self._waypoint_stage = np.full(ROWS, NO_INDEX, np.int32)
        self._waypoint_alive = np.zeros(ROWS, np.bool_)
        self._waypoint_pos = np.full((ROWS, 3), np.nan, np.float32)
        self._waypoint_anchor_pos = np.full((ROWS, 3), np.nan, np.float32)
        self._waypoint_stuck_ticks = np.zeros(ROWS, np.int32)
        self._waypoint_moving = np.ones(ROWS, np.bool_)
        self._last: list[Observation | None] = [None] * ROWS
        self._due = np.zeros(ROWS)
        self._held: np.ndarray | None = None
        self._held_directive: L1Directive | None = None
        # The request time at 0 of the model's clock; None before the round runs.
        self._start: float | None = None
        self._waited = False

    def _clock(self, time: float, running: bool | None) -> float | None:
        """The model's round clock at the request time `time`, or None while the model waits for the round. Once the
        round ran, the model plays on to the next round: the plugin would keep the last orders without new ones. A
        plugin that does not say whether the round runs gets the time of the request."""
        if self._start is None:
            if running is False:
                self._waited = True
                return None
            self._start = time if running and self._waited else 0.0
        return time - self._start

    def _row(self, player: int, present: set[int]) -> int:
        """The row of a puppet. When all rows are taken, a new puppet gets the one that was silent for the longest."""
        if player in self._rows:
            return self._rows[player]
        row = len(self._rows)
        if row == ROWS:
            silent = [(self._time(r), r, user) for user, r in self._rows.items() if user not in present]
            if not silent:
                raise PolicyFormatError(f"more than {ROWS} puppets in a team")
            _, row, user = min(silent)
            del self._rows[user]
        self._rows[player] = row
        self._fresh[row] = True
        self._waypoint[row] = NO_INDEX
        self._waypoint_stage[row] = NO_INDEX
        self._waypoint_alive[row] = False
        self._waypoint_pos[row] = np.nan
        self._waypoint_anchor_pos[row] = np.nan
        self._waypoint_stuck_ticks[row] = 0
        self._waypoint_moving[row] = True
        self._last[row] = None
        if self._hands is not None:
            self._hands.reset(row)
        return row

    def _time(self, row: int) -> float:
        last = self._last[row]
        return -1.0 if last is None else last.time

    def take_orders(self) -> list[dict[str, object]]:
        """The decisions of the level 2 since the last call, for the recording."""
        records, self._records = self._records, []
        return records

    def _command(self, observations: Sequence[Observation], members: Sequence[TeamMember] | None, time: float) -> None:
        """Let the level 2 decide at `time` of the round clock, when it is due."""
        if self._commander is None:
            return
        with jax.default_device(jax.devices("cpu")[0]):
            self._commander.step(observations, members, time)
        if self._commander.record is not None:
            self._records.append(self._commander.record)

    def _order_inputs(self, observations: Sequence[Observation]) -> dict[str, np.ndarray]:
        """What `CorePlayers.decide` takes of the orders: nothing without a level 2."""
        if self._commander is None:
            return {}
        names: list[int | None] = [None] * ROWS
        for user, row in self._rows.items():
            names[row] = user
        with jax.default_device(jax.devices("cpu")[0]):
            return {"orders": self._commander.order_inputs(observations, names)}

    def see_throws(self, throws: Mapping[int, tuple[str | None, float | None]]) -> None:
        """What the plugin says of the throws with the next request: its state and `held`, by user id."""
        self._throws = dict(throws)

    def _see_hands(
        self, timed: list[Observation], observations: Sequence[Observation]
    ) -> tuple[list[Observation], dict[str, np.ndarray]]:
        """Take the throws of this request. Returns the observations as core would count them, and what
        `CorePlayers.decide` takes of the hands: nothing for a model that holds no grenade."""
        if self._hands is None:
            return timed, {}
        throws = {self._rows[o.player]: self._throws.get(o.player, (None, None)) for o in observations}
        for row in range(ROWS):
            if row in throws:
                timed[row] = self._hands.see(row, timed[row], *throws[row])
            else:
                self._hands.reset(row)
        return timed, {"hands": self._hands.table()}

    def intents(
        self,
        observations: Sequence[Observation],
        running: bool | None = None,
        members: Sequence[TeamMember] | None = None,
    ) -> list[Intent] | None:
        """The orders of the puppets that the plugin reports, in their order; None for no orders, while the round does
        not run yet. `running` is what the plugin says of the round, None when it does not say, and `members` its list
        of the team, None when it sends none."""
        if not observations:
            return []
        now = self._clock(observations[0].time, running)
        if now is None:
            return None
        self._players.check(observations)
        present = {o.player for o in observations}
        rows = [self._row(o.player, present) for o in observations]
        reports = dict(zip(rows, observations, strict=True))
        seen: list[Observation] = []
        for row in range(ROWS):
            last = reports.get(row) or self._last[row]
            if last is None:
                last = replace(observations[0], health=0)
            elif row not in reports:
                # The objective and the team are the same for the whole team, also for a dead player.
                now_team = observations[0]
                last = replace(
                    last,
                    health=0,
                    enemies=(),
                    allies=(),
                    objective=now_team.objective,
                    team_alive=now_team.team_alive,
                    team_size=now_team.team_size,
                )
            seen.append(last)
        for row, o in reports.items():
            self._last[row] = o
        used = np.zeros(ROWS, np.bool_)
        used[list(self._rows.values())] = True
        # The requests don't come exactly on the ticks of core: the nearest one counts.
        due = used & (self._fresh | (now >= self._due - REQUEST_SECONDS / 2))
        timed, cooking = self._see_hands([replace(o, time=now) for o in seen], observations)
        (
            self._waypoint,
            self._waypoint_stage,
            self._waypoint_alive,
            self._waypoint_pos,
            self._waypoint_anchor_pos,
            self._waypoint_stuck_ticks,
        ) = self._players.advance_waypoints(
            timed,
            self._waypoint,
            self._waypoint_stage,
            self._waypoint_alive,
            prev_pos=self._waypoint_pos,
            prev_anchor_pos=self._waypoint_anchor_pos,
            prev_stuck_ticks=self._waypoint_stuck_ticks,
            moving_mask=self._waypoint_moving,
        )
        self._command(observations, members, now)
        fresh = self._fresh
        self._players._active_waypoints = self._waypoint
        try:
            if due.any():
                actions, after = self._players.decide(
                    timed, self._hidden, self._fresh, **self._order_inputs(timed), **cooking
                )
                self._held = actions if self._held is None else np.where(due[:, None], actions, self._held)
                if self._lower_hidden is not None:
                    cand_dir = self._players.anchor_directives(timed, actions)
                    if self._held_directive is None:
                        self._held_directive = cand_dir
                    else:
                        due_j = jnp.asarray(due)
                        self._held_directive = jax.tree.map(
                            lambda a, b: jnp.where(due_j.reshape((ROWS,) + (1,) * (a.ndim - 1)), a, b),
                            cand_dir,
                            self._held_directive,
                        )
                self._hidden = np.where(due[:, None], after, self._hidden)
                self._due = np.where(due, now + self._period, self._due)
                self._fresh = self._fresh & ~due
            assert self._held is not None
            actions = self._held
            if self._lower_hidden is not None:
                assert self._held_directive is not None
                actions, self._lower_hidden = self._players.act_lower(
                    timed, self._lower_hidden, fresh, self._held_directive, **cooking
                )
            move_xy = np.clip(actions[:, :2].astype(np.float32), -1.0, 1.0)
            self._waypoint_moving = (move_xy[:, 0] ** 2 + move_xy[:, 1] ** 2) > np.float32(
                WAYPOINT_STUCK_MIN_MOVE_CMD**2
            )
        finally:
            self._players._active_waypoints = None
        # All rows, the asked ones first: the decoder is compiled for one size only.
        order = [*rows, *(row for row in range(ROWS) if row not in reports)]
        return core_intents(
            actions[order],
            observations,
            ticks=REQUEST_SECONDS / self._players.model.dt,
            action_layout_version=self._players.action_layout_version,
            hand=None if self._hands is None else partial(self._act_hand, rows, timed),
            **self._directive_utility_kwargs(order),
        )

    def _act_hand(
        self, rows: Sequence[int], timed: Sequence[Observation], at: int, code: int, underhand: bool
    ) -> tuple[int, bool | None, bool]:
        assert self._hands is not None
        return self._hands.act(rows[at], timed[rows[at]], code, underhand)

    def _directive_utility_kwargs(self, order: Sequence[int]) -> dict[str, np.ndarray]:
        # A level 0 alone has no level 1, so no order.
        if self._held_directive is None:
            ord_kind = np.full(len(order), ORD_NONE, np.int8)
        else:
            ord_kind = np.asarray(self._held_directive.utility_kind, np.int8)[list(order)]
        held = None if self._hands is None else self._hands.kind[list(order)]
        return _utility_kwargs(self._players.action_layout_version, ord_kind, held)
