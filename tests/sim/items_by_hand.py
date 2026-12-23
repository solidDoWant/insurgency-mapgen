"""The NumPy item memory of level 1 (the reference for `mapgen.sim.level1items`), and views of the compiled one.

`KnownItems` and `RepeatedPickups` are the rules as they were played on the host; `ByHand` plays them for an env, tick
for tick beside its own. `Compiled` and `CompiledSpots` give the compiled functions the same methods, so the tests of
the rules run against them."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim import grenadeperception as grenades
from mapgen.sim import level1items, level1sight
from mapgen.sim.constants import TICK
from mapgen.sim.jaxbatch import peek
from mapgen.sim.jaxdrops import FIREARM, FREE, GRENADE, PICKUP_RANGE, ItemTables, items_in_sight
from mapgen.sim.level0order import PICKUP_DONE, PICKUP_NOT_FOUND
from mapgen.sim.level1env import ITEM_LOOK_STREAM, LEARNER_TEAM, OPPONENT_TEAM, Level1Env
from mapgen.sim.level1items import (
    DROP_REACH,
    FILL_PRIOR,
    GRENADE_KINDS,
    ITEM_KINDS,
    POSITION_SCALE,
    REUSE_DISTANCE,
    SLOTS,
)


@dataclass(eq=False)
class _Slot:
    item: int  # the world item index: the host's handle, never observed
    position: tuple[float, ...]
    seen_at: float
    kind: int  # `jaxdrops.FIREARM` or `jaxdrops.GRENADE`
    gun: int
    fill: float
    grenade_kind: int  # an index into `GRENADE_KINDS`, -1 for none
    count: int
    gen: int  # new each time the slot is made or its belief starts again; part of the handle
    not_found: bool = False


class _Near:
    """The order of one bot's slots, as seen from `here`: newest sighting first, then nearest, then the world index so
    a tie has one order. The distances are kept, because every item in sight is seen again at every tick."""

    def __init__(self, here: np.ndarray[Any, Any]) -> None:
        self._here = here.tolist()
        self._gaps: dict[tuple[float, ...], float] = {}

    def rank(self, seen_at: float, position: tuple[float, ...], item: int) -> tuple[float, float, int]:
        gap = self._gaps.get(position)
        if gap is None:
            gap = self._gaps[position] = math.dist(position, self._here)
        return (-seen_at, gap, item)

    def key(self, slot: _Slot) -> tuple[float, float, int]:
        return self.rank(slot.seen_at, slot.position, slot.item)


@dataclass
class KnownItems:
    """The item memory of one team's bots: R rounds x L bots, each with its own slots.

    `class_rows` is G x width, the class row of each gun of the catalogue (`jaxdrops.ItemTables.gun` indexes it);
    `magazines` is G, each gun's magazine in rounds. `grenade_columns` names, for each column of the agents'
    grenade counts, its kind in `GRENADE_KINDS` (None: a kind the slot cannot show). `fill_prior` is the share of
    the magazine a dropped gun is believed to hold before any shot is counted."""

    rounds: int
    learners: int
    class_rows: np.ndarray[Any, Any]
    magazines: np.ndarray[Any, Any]
    grenade_columns: tuple[str | None, ...]
    fill_prior: float
    slots: list[list[list[_Slot]]] = field(init=False)
    # The item handle (world index, generation) in each observation slot when the last decision was made, R x L lists.
    decided: list[list[list[tuple[int, int]]]] = field(init=False)
    # The kind (`jaxdrops.FIREARM` or `GRENADE`) of each item in `decided`, in the same order.
    decided_kinds: list[list[list[int]]] = field(init=False)
    _gens: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if not 0.0 <= self.fill_prior <= 1.0:
            raise ValueError(f"fill_prior {self.fill_prior} is outside [0, 1]")
        if any(k is not None and k not in GRENADE_KINDS for k in self.grenade_columns):
            raise ValueError(f"grenade columns {self.grenade_columns} name a kind not in {GRENADE_KINDS}")
        self.slots = [[[] for _ in range(self.learners)] for _ in range(self.rounds)]
        self.decided = [[[] for _ in range(self.learners)] for _ in range(self.rounds)]
        self.decided_kinds = [[[] for _ in range(self.learners)] for _ in range(self.rounds)]

    def _new_gen(self) -> int:
        self._gens += 1
        return self._gens

    @property
    def class_width(self) -> int:
        return int(self.class_rows.shape[1])

    def _grenade_kind(self, column: int) -> int:
        if not 0 <= column < len(self.grenade_columns):
            return -1
        kind = self.grenade_columns[column]
        return -1 if kind is None else GRENADE_KINDS.index(kind)

    def _find(self, r: int, i: int, item: int) -> _Slot | None:
        return next((s for s in self.slots[r][i] if s.item == item), None)

    def _keep(self, r: int, i: int, slot: _Slot, near: _Near) -> None:
        """Add `slot`; when the bot then holds too many, its last one in the order of `near` goes."""
        mine = self.slots[r][i]
        mine.append(slot)
        if len(mine) > SLOTS:
            mine.remove(max(mine, key=near.key))

    def see_items(self, items: Any, visible: np.ndarray[Any, Any], positions: np.ndarray[Any, Any], now: float) -> None:
        """Each bot sees the items marked in `visible` (R x L x capacity, the sight test from its eye) of the world
        `items` (`jaxdrops.ItemTables` with R x capacity rows); `positions` is R x L x 3. A seen item updates its
        slot (position, kind, class and grenade kind; fill and count stay what the bot believed) and clears the
        `not found` mark, or makes a slot. Items not seen change nothing."""
        kinds, guns, grenades = (np.asarray(x).tolist() for x in (items.kind, items.gun, items.grenade_kind))
        spots = [[tuple(spot) for spot in row] for row in np.asarray(items.pos, np.float64).tolist()]
        hits = np.argwhere(np.asarray(visible, bool) & (np.asarray(items.kind)[:, None, :] != FREE)).tolist()
        for (r, i), group in itertools.groupby(hits, key=lambda hit: (hit[0], hit[1])):
            near = _Near(np.asarray(positions[r, i], np.float64))
            last: tuple[float, float, int] | None = None  # the rank of the full list's last slot, None when not known
            mine = self.slots[r][i]
            for _, _, n in group:
                where = spots[r][n]
                # Looked up each time: an item seen earlier in this loop can have pushed the slot out.
                slot = self._find(r, i, n)
                if slot is None and len(mine) == SLOTS:
                    last = last or max(map(near.key, mine))
                    if last < near.rank(now, where, n):
                        self._new_gen()  # it would go again at once: only its generation is used up
                        continue
                last = None
                k = kinds[r][n]
                g = guns[r][n] if k == FIREARM else 0
                nade = self._grenade_kind(grenades[r][n]) if k == GRENADE else -1
                fill = self.fill_prior if k == FIREARM else 0.0
                if slot is None:
                    self._keep(r, i, _Slot(n, where, now, k, g, fill, nade, 1, self._new_gen()), near)
                    continue
                moved = where != slot.position and math.dist(where, slot.position) > REUSE_DISTANCE
                if slot.kind != k or slot.gun != g or moved:
                    # The index holds another item than the one remembered: the belief starts again.
                    slot.fill, slot.count = fill, 1
                    slot.gen = self._new_gen()
                slot.position, slot.seen_at, slot.kind, slot.gun, slot.grenade_kind = where, now, k, g, nade
                slot.not_found = False
            mine.sort(key=near.key)

    def see_drop(
        self,
        r: int,
        i: int,
        dropped: list[int],
        *,
        items: Any,
        where: np.ndarray[Any, Any],
        now: float,
        here: np.ndarray[Any, Any],
        own: bool = False,
        rounds_seen_fired: int = 0,
    ) -> None:
        """Bot `i` of round `r` saw an agent die or swap a weapon at `where`, which dropped the world items
        `dropped`. Each gets a slot at `where` (not where the item rests). With `own`, the bot dropped them itself
        and knows the fill and count exactly; else the fill is the prior less `rounds_seen_fired` (the rounds it saw
        the owner fire since its last seen reload) over the gun's magazine, and the count is 1."""
        kind = np.asarray(items.kind)[r]
        near = _Near(np.asarray(here, np.float64))
        for n in dropped:
            k = int(kind[n])
            if k == FREE:
                continue
            g = int(np.asarray(items.gun)[r, n]) if k == FIREARM else 0
            fill, count = 0.0, 1
            if k == FIREARM:
                magazine = max(int(self.magazines[g]), 1)
                if own:
                    fill = float(np.asarray(items.rounds)[r, n]) / magazine
                else:
                    fill = self.fill_prior - rounds_seen_fired / magazine
                fill = float(np.clip(fill, 0.0, 1.0))
            elif own:
                count = int(np.asarray(items.count)[r, n])
            nade = self._grenade_kind(int(np.asarray(items.grenade_kind)[r, n])) if k == GRENADE else -1
            old = self._find(r, i, n)
            if old is not None:
                self.slots[r][i].remove(old)
            spot = tuple(np.asarray(where, np.float64).tolist())
            self._keep(r, i, _Slot(n, spot, now, k, g, fill, nade, count, self._new_gen()), near)
        self.slots[r][i].sort(key=near.key)

    def ordered_item(self, r: int, i: int, slot: int) -> tuple[int, int] | None:
        """The handle `(item, gen)` of the item in observation slot `slot` of bot `i` in round `r` as the last
        decision saw it (None: an empty slot). A pickup order keeps this handle, not the slot number."""
        handles = self.decided[r][i]
        return handles[slot] if 0 <= slot < len(handles) else None

    def ordered_kind(self, r: int, i: int, slot: int) -> int | None:
        """The kind (`jaxdrops.FIREARM` or `GRENADE`) of the item in observation slot `slot`, as `ordered_item` sees
        it (None: an empty slot)."""
        kinds = self.decided_kinds[r][i]
        return kinds[slot] if 0 <= slot < len(kinds) else None

    def mark_not_found(self, r: int, i: int, handle: tuple[int, int] | None) -> None:
        """Level 0 reports "not found" for the item with `handle` (from `ordered_item`) of bot `i` in round `r`. An
        item the bot no longer remembers, or whose world index now holds another item (another generation), is not
        marked."""
        slot = None if handle is None else self._find(r, i, handle[0])
        if slot is not None and handle is not None and slot.gen == handle[1]:
            slot.not_found = True

    def decide(self) -> None:
        """A decision: the slot order that the decision saw is kept for `ordered_item`, then every slot still marked
        `not found` (the item was not seen again since the mark) is removed."""
        for r, row in enumerate(self.slots):
            for i, mine in enumerate(row):
                self.decided[r][i] = [(s.item, s.gen) for s in mine]
                self.decided_kinds[r][i] = [s.kind for s in mine]
                row[i] = [s for s in mine if not s.not_found]

    def pickup_mask(self) -> np.ndarray[Any, Any]:
        """R x L x `SLOTS`: the slots a pickup may name (the used ones)."""
        out = np.zeros((self.rounds, self.learners, SLOTS), bool)
        for r, row in enumerate(self.slots):
            for i, mine in enumerate(row):
                out[r, i, : len(mine)] = True
        return out

    def seen_since(self, moment: float) -> np.ndarray[Any, Any]:
        """R x L x `SLOTS`: the items the bot saw at `moment` or later."""
        out = np.zeros((self.rounds, self.learners, SLOTS), bool)
        for r, row in enumerate(self.slots):
            for i, mine in enumerate(row):
                out[r, i, : len(mine)] = [s.seen_at >= moment for s in mine]
        return out

    def rows(
        self, positions: np.ndarray[Any, Any], now: float, in_sight: np.ndarray[Any, Any] | None = None
    ) -> dict[str, np.ndarray[Any, Any]]:
        """The observation fields (`FIELDS`) for bots at `positions` (R x L x 3) at game second `now`. `in_sight`
        (R x L x `SLOTS`, the sight test from each eye to each slot's item now) fills `item_in_sight`; None is
        none in sight."""
        rounds, learners = self.rounds, self.learners
        f = np.float32
        out = {
            "item_known": np.zeros((rounds, learners, SLOTS), f),
            "item_position": np.zeros((rounds, learners, SLOTS, 3), f),
            "item_seen_ago": np.zeros((rounds, learners, SLOTS), f),
            "item_in_sight": np.zeros((rounds, learners, SLOTS), f),
            "item_kind": np.zeros((rounds, learners, SLOTS, len(ITEM_KINDS)), f),
            "item_class": np.zeros((rounds, learners, SLOTS, self.class_width), f),
            "item_fill": np.zeros((rounds, learners, SLOTS), f),
            "item_grenade_kind": np.zeros((rounds, learners, SLOTS, len(GRENADE_KINDS)), f),
            "item_count": np.zeros((rounds, learners, SLOTS), f),
            "item_not_found": np.zeros((rounds, learners, SLOTS), f),
        }
        sight = np.zeros((rounds, learners, SLOTS), bool) if in_sight is None else np.asarray(in_sight, bool)
        for r, row in enumerate(self.slots):
            for i, mine in enumerate(row):
                if not mine:
                    continue
                here = np.asarray(positions[r, i], np.float64)
                spots = np.array([slot.position for slot in mine])
                out["item_position"][r, i, : len(mine)] = (spots - here) / POSITION_SCALE
                for s, slot in enumerate(mine):
                    out["item_known"][r, i, s] = 1.0
                    out["item_seen_ago"][r, i, s] = max(now - slot.seen_at, 0.0)
                    out["item_in_sight"][r, i, s] = float(sight[r, i, s])
                    out["item_not_found"][r, i, s] = float(slot.not_found)
                    if slot.kind == FIREARM:
                        out["item_kind"][r, i, s, 0] = 1.0
                        out["item_class"][r, i, s] = self.class_rows[slot.gun]
                        out["item_fill"][r, i, s] = slot.fill
                    else:
                        out["item_kind"][r, i, s, 1] = 1.0
                        out["item_count"][r, i, s] = slot.count
                        if slot.grenade_kind >= 0:
                            out["item_grenade_kind"][r, i, s, slot.grenade_kind] = 1.0
        return out


class RepeatedPickups:
    """Counts the pickup orders given at a spot where the same bot's pickup just ended `not found`.

    A `not found` marks a spot. A later pickup order of the same bot (a new order, not the held one given again
    at the next decision) within `radius` of the spot, at most `window` seconds after the `not found`, with no
    sighting of an item near the spot since, is a repeated pickup. Information only: no pass rule reads the count.
    Keys are `(team, round, bot)`.
    """

    def __init__(self, radius: float = PICKUP_RANGE, window: float = 30.0) -> None:
        self.radius, self.window = radius, window
        self.orders = 0
        self.repeated = 0
        self._held: dict[tuple[int, int, int], tuple[int, int]] = {}
        self._spots: dict[tuple[int, int, int], list[tuple[np.ndarray[Any, Any], float]]] = {}

    def order(self, key: tuple[int, int, int], handle: tuple[int, int], point: Any, now: float) -> None:
        """The bot holds the pickup order `handle` going to `point` at time `now`; counted when it is a new one."""
        if self._held.get(key) == handle:
            return
        self._held[key] = handle
        self.orders += 1
        point = np.asarray(point, np.float64)
        spots = [(s, t) for s, t in self._spots.get(key, []) if now - t <= self.window]
        self._spots[key] = spots
        if any(float(np.linalg.norm(point - s)) <= self.radius for s, _ in spots):
            self.repeated += 1

    def not_found(self, key: tuple[int, int, int], spot: Any, now: float) -> None:
        """The bot's pickup order ended `not found` at `spot`."""
        self._held.pop(key, None)
        self._spots.setdefault(key, []).append((np.asarray(spot, np.float64), now))

    def done(self, key: tuple[int, int, int]) -> None:
        """The bot's pickup order ended with the pickup done."""
        self._held.pop(key, None)

    def saw_items(self, team: int, visible: Any, item_pos: Any) -> None:
        """Every bot of `team` saw the items `visible` (R x L x capacity) at `item_pos` (R x capacity x 3). Only the
        bots that hold a `not found` spot are looked at, so a tick with none costs nothing."""
        for key in [k for k, v in self._spots.items() if k[0] == team and v]:
            _, r, i = key
            self.saw(key, item_pos[r][np.asarray(visible)[r, i]])

    def saw(self, key: tuple[int, int, int], item_points: Any) -> None:
        """The bot saw items at `item_points` (K x 3): an unmatched spot near one is no longer an empty spot."""
        points = np.asarray(item_points, np.float64).reshape(-1, 3)
        if points.size and key in self._spots:
            spots = self._spots[key]
            gap = np.linalg.norm(points[None, :, :] - np.stack([s for s, _ in spots])[:, None, :], axis=-1)
            self._spots[key] = [
                spot for spot, near in zip(spots, (gap <= self.radius).any(axis=1), strict=True) if not near
            ]


def in_view(env: Level1Env, where: Any) -> Any:
    """R x A x C: which agent has each of the points `where` (R x C x 3) in its field of view. All of them without the
    fight, which keeps the views."""
    own, positions = env.batch.hook_state[0], peek(env.batch.state, "positions")
    if "perceived.view_yaw" not in own:
        return np.ones((*positions.shape[:2], where.shape[1]), bool)
    return grenades.in_view(where, positions, np.degrees(np.asarray(peek(own, "perceived.view_yaw"), np.float64)))


def clear_of_smoke_and_flash(env: Level1Env, where: Any, stream: int, area: Any = None) -> Any:
    """R x A x C: who makes out the thing at each of `where` (R x C x 3) that lies in `area` (R x C; None for what
    makes its own light), as `level1sight.clear_of_smoke_and_flash` says."""
    level = None if area is None or env._look_rules.dark is None else env._area_light[np.asarray(area)]
    found = level1sight.clear_of_smoke_and_flash(
        env._onlookers(),
        np.asarray(where, np.float32),
        level,
        int(env.batch.tick),
        stream=stream,
        past_smoke=stream == ITEM_LOOK_STREAM,
        looks=env._look_rules,
    )
    return np.asarray(found)


def grenade_tables(hook: Any) -> dict[str, Any]:
    """The fixed tables of the explosives hook, on the host."""
    return {"sight": np.asarray(hook._sight), "fuse": np.asarray(hook._fuse)}


def sees_points(env: Level1Env, players: Any, points: Any, point_area: Any, lies: Any) -> Any:
    """R x P x K: which of `players` see each of `points` (in the areas `point_area`) where a thing `lies` (R x K)
    now: inside its view and by the exact line from the eye when the batch has the sight grid, else by the areas, and
    past the dark, the smoke up and the flash blindness, as grenades are seen."""
    throws = env._throws_hook()
    wanted = np.zeros((*peek(env.batch.state, "alive").shape, np.shape(points)[1]), bool)
    area, alive = peek(env.batch.state, "area_index"), peek(env.batch.state, "alive")
    inside = in_view(env, np.asarray(points))
    wanted[:, players] = (alive[:, :, None] & lies[:, None, :] & inside)[:, players]
    clear = env.batch.eyes_to_floor(points, wanted)
    if clear is None:
        table = np.asarray(env._grenade_hook()[0]._sight if throws else env.batch._vis)
        clear = np.asarray(items_in_sight(table, area, np.asarray(point_area))) & inside
    if throws or env.batch.low_light is not None:
        clear = clear & clear_of_smoke_and_flash(env, np.asarray(points), ITEM_LOOK_STREAM, np.asarray(point_area))
    return clear[:, players]


def compiled_sees(env: Level1Env, points: Any, point_area: Any) -> Any:
    """R x A x K: which agents the compiled rule (`level1items.sees_items`) lets see an item at each of `points`."""
    where = jnp.asarray(points, jnp.float32)
    items = {"kind": jnp.full(where.shape[:2], FIREARM), "pos": where, "area": jnp.asarray(point_area)}
    seen = level1items.sees_items(
        env._item_rules,
        env._item_map(),
        items=items,
        core=env._item_core(),
        who=env._onlookers(),
        tick=int(env.batch.tick),
    )
    return np.asarray(seen)


def host_items(env: Level1Env) -> dict[str, np.ndarray[Any, Any]]:
    """The world's items, copied to the host."""
    return {k: np.array(v) for k, v in env._world_items().items()}


class ByHand:
    """The item memory and the pickup orders of both teams of `env`, played on the host."""

    def __init__(self, env: Level1Env) -> None:
        self.env = env
        rows, magazines, _ = env._item_tables
        columns = tuple(k if k in GRENADE_KINDS else None for k in env.explosives.kinds())
        self.teams = {t: env._team_players(t) for t in (LEARNER_TEAM, OPPONENT_TEAM) if env._team_players(t).size}
        self.memory = {
            t: KnownItems(env.config.rounds, len(p), np.asarray(rows), np.asarray(magazines), columns, FILL_PRIOR)
            for t, p in self.teams.items()
        }
        self.spots = RepeatedPickups()
        self.fired: dict[int, np.ndarray[Any, Any]] = {}
        # Per team, the handle each bot holds (R x L lists) and the point it goes to.
        self.held: dict[int, tuple[list[list[tuple[int, int] | None]], Any]] = {}
        self.drops_seen = 0

    def feed(self, before: dict[str, np.ndarray[Any, Any]]) -> None:
        """One tick: `before` is `host_items` before it."""
        env = self.env
        after = host_items(env)
        items = ItemTables(*(after[name] for name in ItemTables._fields))
        state = env.batch.state
        area, alive = peek(state, "area_index"), np.asarray(peek(state, "alive"), bool)
        positions = np.asarray(peek(state, "positions"), np.float64)
        sees = sees_points(env, np.arange(area.shape[1]), after["pos"], after["area"], after["kind"] != FREE)
        # A bot sees the shots of the players it sees, and its own.
        watches = peek(state, "pair_sight") | np.eye(area.shape[1], dtype=bool)
        own = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
        shots = np.asarray(peek(own, "gun_shots"), np.int64) if "gun_shots" in own else np.zeros(area.shape, np.int64)
        reloading = np.asarray(peek(state, "reloading"), bool) if "reloading" in state else np.zeros(area.shape, bool)
        fresh = (after["kind"] != FREE) & ((before["kind"] == FREE) | (after["pos"] != before["pos"]).any(axis=-1))
        # The agent that dropped each new item stood at its position. One that came back to life elsewhere in this tick
        # is no longer near, and then no other one is taken for its owner.
        drops: dict[tuple[int, int], list[int]] = {}
        near: set[tuple[int, int]] = set()
        for r, n in np.argwhere(fresh).tolist():
            gap = ((positions[r] - after["pos"][r, n]) ** 2).sum(axis=-1)
            drops.setdefault((r, int(np.argmin(gap))), []).append(n)
            if gap.min() <= DROP_REACH**2:
                near.add((r, int(np.argmin(gap))))
        for team, players in self.teams.items():
            memory = self.memory[team]
            visible = sees[:, players] & alive[:, players, None]
            watch = watches[:, players] & alive[:, players, None]
            fired = self.fired.setdefault(team, np.zeros(watch.shape, np.int64))
            fired += np.where(watch, shots[:, None, :], 0)
            fired[watch & reloading[:, None, :]] = 0
            for (r, dropper), dropped in sorted(drops.items()):
                for i, p in enumerate(players.tolist()):
                    # A bot knows what it dropped itself, wherever it looks.
                    own_drop = p == dropper and (r, dropper) in near
                    if visible[r, i, dropped[0]] or (own_drop and alive[r, p]):
                        self.drops_seen += 1
                        memory.see_drop(
                            r,
                            i,
                            dropped,
                            items=items,
                            where=after["pos"][r, dropped[0]],
                            now=env.time,
                            here=positions[r, p],
                            own=own_drop,
                            rounds_seen_fired=int(fired[r, i, dropper]),
                        )
            memory.see_items(items, visible, positions[:, players], env.time)
            self.spots.saw_items(team, visible & (after["kind"] != FREE)[:, None, :], after["pos"])

    def decide(self, team: int) -> None:
        self.memory[team].decide()

    def hold(self, team: int, slot: Any, has_pickup: Any, point: Any) -> None:
        memory, slot, has = self.memory[team], np.asarray(slot), np.asarray(has_pickup, bool)
        point = np.array(point, np.float32)
        handles = [
            [memory.ordered_item(r, i, int(slot[r, i])) if has[r, i] else None for i in range(slot.shape[1])]
            for r in range(slot.shape[0])
        ]
        for r, row in enumerate(handles):
            for i, handle in enumerate(row):
                if handle is None:
                    point[r, i] = 0.0
                else:
                    self.spots.order((team, r, i), handle, point[r, i].copy(), self.env.time)
        self.held[team] = (handles, point)

    def report(self, team: int, status: Any) -> None:
        if team not in self.held:
            return
        handles, point = self.held[team]
        status = np.asarray(status)
        for r, row in enumerate(handles):
            for i, handle in enumerate(row):
                if handle is None or status[r, i] not in (PICKUP_NOT_FOUND, PICKUP_DONE):
                    continue
                if status[r, i] == PICKUP_NOT_FOUND:
                    self.memory[team].mark_not_found(r, i, handle)
                    self.spots.not_found((team, r, i), point[r, i].copy(), self.env.time)
                else:
                    self.spots.done((team, r, i))
                row[i] = None
                point[r, i] = 0.0


@dataclass(frozen=True)
class SlotView:
    """A used slot of the compiled memory, under the names of the reference's."""

    item: int
    position: tuple[float, ...]
    seen_at: float
    kind: int
    gun: int
    fill: float
    grenade_kind: int
    count: int
    not_found: bool


class _State:
    """A compiled state: `env.remembers` when there is an env, else its own."""

    env: Level1Env | None
    state: dict[str, Any]

    @property
    def memory(self) -> dict[str, Any]:
        return self.state if self.env is None else self.env.remembers

    @memory.setter
    def memory(self, value: dict[str, Any]) -> None:
        if self.env is None:
            self.state = value
        else:
            self.env.remembers = value


class Compiled(_State):
    """The compiled item memory of one team, with the methods of `KnownItems`. Its state is `env.remembers` when it is
    made of an env, else its own."""

    def __init__(  # noqa: PLR0917 (the arguments of `KnownItems`)
        self,
        rounds: int = 1,
        learners: int = 1,
        class_rows: Any = None,
        magazines: Any = None,
        grenade_columns: tuple[str | None, ...] = (),
        fill_prior: float = FILL_PRIOR,
        *,
        env: Level1Env | None = None,
        team: int = LEARNER_TEAM,
    ) -> None:
        self.env, self.team, self.fill_prior = env, team, fill_prior
        if env is None:
            rows, magazine, columns = level1items.catalogue(class_rows, magazines, grenade_columns)
            self.state = level1items.setup(rounds, {team: learners}, learners)
        else:
            rows, magazine, columns = env._item_tables
        self.tables = level1items.Tables(rows, magazine, columns, None, None, None, None)

    def _shape(self) -> tuple[int, int]:
        rounds, learners = np.shape(self.memory[f"item.{self.team}.gens"])
        return rounds, learners

    def _take_in(
        self,
        items: dict[str, Any],
        here: Any,
        *,
        visible: Any,
        tick: int,
        order: Any,
        takes: Any,
        where: Any,
        own: bool = False,
        fired: int = 0,
    ) -> None:
        shape = order.shape
        drops = level1items.fallen(
            self.tables,
            items,
            order=order,
            takes=takes,
            where=jnp.broadcast_to(jnp.asarray(where, jnp.float32), (*shape, 3)),
            own=jnp.full(shape, own),
            fired=jnp.full(shape, fired),
            tick=tick,
            fill_prior=self.fill_prior,
        )
        sights = level1items.sighted(self.tables, items, visible, tick=tick, fill_prior=self.fill_prior)
        self.memory = level1items.take_in(
            self.memory, team=self.team, here=jnp.asarray(here, jnp.float32), drops=drops, sights=sights
        )

    def see_items(self, items: Any, visible: Any, positions: Any, now: float) -> None:
        world = {k: jnp.asarray(v) for k, v in items._asdict().items()}
        of_bot = np.shape(visible)
        self._take_in(
            world,
            positions,
            visible=jnp.asarray(visible),
            tick=round(now / TICK),
            order=jnp.broadcast_to(jnp.arange(of_bot[2]), of_bot),
            takes=jnp.zeros(of_bot, bool),
            where=0.0,
        )

    def see_drop(
        self,
        r: int,
        i: int,
        dropped: list[int],
        *,
        items: Any,
        where: Any,
        now: float,
        here: Any,
        own: bool = False,
        rounds_seen_fired: int = 0,
    ) -> None:
        world = {k: jnp.asarray(v) for k, v in items._asdict().items()}
        rounds, learners = self._shape()
        capacity = world["kind"].shape[1]
        of_bot = (rounds, learners, capacity)
        order = np.asarray([*dropped, *(n for n in range(capacity) if n not in dropped)])
        takes = np.zeros(of_bot, bool)
        takes[r, i, : len(dropped)] = True
        places = np.zeros((rounds, learners, 3), np.float32)
        places[r, i] = here
        self._take_in(
            world,
            places,
            visible=jnp.zeros(of_bot, bool),
            tick=round(now / TICK),
            order=jnp.broadcast_to(jnp.asarray(order), of_bot),
            takes=jnp.asarray(takes),
            where=where,
            own=own,
            fired=rounds_seen_fired,
        )

    def ordered_item(self, r: int, i: int, slot: int) -> tuple[int, int] | None:
        asked = jnp.full(self._shape(), slot, jnp.int32)
        used, item, gen, _ = (np.asarray(x) for x in level1items.ordered(self.memory, self.team, asked))
        return (int(item[r, i]), int(gen[r, i])) if used[r, i] else None

    def mark_not_found(self, r: int, i: int, handle: tuple[int, int] | None) -> None:
        """`level1items.report` of a `not found` for a bot that holds the pickup order `handle`."""
        if handle is None:
            return
        key = f"pickup.{self.team}."
        memory = dict(self.memory)
        for name, value in (("has", True), ("item", handle[0]), ("gen", handle[1])):
            memory[key + name] = jnp.asarray(memory[key + name]).at[r, i].set(value)
        status = np.zeros(self._shape(), np.int32)
        status[r, i] = PICKUP_NOT_FOUND
        self.memory = level1items.report(memory, team=self.team, status=jnp.asarray(status), tick=0)

    def decide(self) -> None:
        self.memory = level1items.decide(self.memory, team=self.team)

    def _index(self) -> np.ndarray[Any, Any]:
        return np.asarray(self.memory[f"item.{self.team}.index"])

    def pickup_mask(self) -> np.ndarray[Any, Any]:
        return self._index() >= 0

    def rows(self, positions: Any, now: float) -> dict[str, np.ndarray[Any, Any]]:
        rows = level1items.rows(
            self.memory,
            team=self.team,
            class_rows=self.tables.class_rows,
            positions=jnp.asarray(positions, jnp.float32),
            tick=round(now / TICK),
        )
        return {k: np.asarray(v) for k, v in rows.items()}

    @property
    def slots(self) -> list[list[list[SlotView]]]:
        index = self._index()
        names = ("position", "seen", "kind", "gun", "fill", "nade", "count", "not_found")
        held = {name: np.asarray(self.memory[f"item.{self.team}.{name}"]) for name in names}
        per_second = round(1.0 / TICK)

        def view(at: tuple[int, int, int]) -> SlotView:
            return SlotView(
                int(index[at]),
                tuple(held["position"][at].tolist()),
                int(held["seen"][at]) / per_second,
                int(held["kind"][at]),
                int(held["gun"][at]),
                float(held["fill"][at]),
                int(held["nade"][at]),
                int(held["count"][at]),
                bool(held["not_found"][at]),
            )

        rounds, learners = index.shape[:2]
        return [
            [[view((r, i, s)) for s in range(SLOTS) if index[r, i, s] >= 0] for i in range(learners)]
            for r in range(rounds)
        ]


class CompiledSpots(_State):
    """The compiled count of repeated pickups with the methods of `RepeatedPickups`, for one team's bots. A key is
    `(team, round, bot)`. The state is `env.remembers` when it is made of an env, else its own of `rounds` x
    `learners`."""

    radius = PICKUP_RANGE

    def __init__(self, rounds: int = 1, learners: int = 2, *, env: Level1Env | None = None, team: int = 0) -> None:
        self.env, self.team = env, team if env is None else LEARNER_TEAM
        if env is None:
            self.state = level1items.setup(rounds, {team: learners}, learners)

    def _key(self, name: str) -> str:
        return f"pickup.{self.team}.{name}"

    def _bots(self) -> tuple[int, int]:
        rounds, learners = np.shape(self.memory[self._key("has")])
        return rounds, learners

    def order(self, key: tuple[int, int, int], handle: tuple[int, int], point: Any, now: float) -> None:
        _, r, i = key
        memory = dict(self.memory)
        for name, value in (("index", handle[0]), ("gen", handle[1]), ("kind", FIREARM)):
            entry = f"item.{self.team}.decided_{name}"
            memory[entry] = jnp.asarray(memory[entry]).at[r, i, 0].set(value)
        has = np.zeros(self._bots(), bool)
        has[r, i] = True
        where = np.zeros((*self._bots(), 3), np.float32)
        where[r, i] = point
        self.memory = level1items.hold(
            memory,
            team=self.team,
            slot=jnp.zeros(self._bots(), jnp.int32),
            has_pickup=jnp.asarray(has),
            point=jnp.asarray(where),
            tick=round(now / TICK),
        )

    def _end(self, key: tuple[int, int, int], status: int, point: Any, now: float) -> None:
        _, r, i = key
        memory = dict(self.memory)
        memory[self._key("has")] = jnp.asarray(memory[self._key("has")]).at[r, i].set(True)
        memory[self._key("point")] = (
            jnp.asarray(memory[self._key("point")]).at[r, i].set(jnp.asarray(point, jnp.float32))
        )
        said = np.zeros(self._bots(), np.int32)
        said[r, i] = status
        self.memory = level1items.report(memory, team=self.team, status=jnp.asarray(said), tick=round(now / TICK))

    def not_found(self, key: tuple[int, int, int], spot: Any, now: float) -> None:
        self._end(key, PICKUP_NOT_FOUND, np.asarray(spot, np.float32), now)

    def saw_items(self, team: int, visible: Any, item_pos: Any) -> None:
        name = self._key("spot_tick")
        spot_tick = level1items.seen_spots(
            jnp.asarray(self.memory[self._key("spot")]),
            jnp.asarray(self.memory[name]),
            jnp.asarray(visible),
            jnp.asarray(item_pos, jnp.float32),
        )
        self.memory = {**self.memory, name: spot_tick}

    def saw(self, key: tuple[int, int, int], item_points: Any) -> None:
        _, r, i = key
        points = np.asarray(item_points, np.float32).reshape(-1, 3)
        rounds, learners = self._bots()
        visible = np.zeros((rounds, learners, len(points)), bool)
        visible[r, i] = True
        self.saw_items(self.team, visible, np.broadcast_to(points, (rounds, *points.shape)))

    @property
    def orders(self) -> int:
        return int(np.asarray(self.memory[self._key("orders")]).sum())

    @property
    def repeated(self) -> int:
        return int(np.asarray(self.memory[self._key("repeated")]).sum())
