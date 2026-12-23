"""The path a stock bot asks for (`mapgen.sim.botpath`), against a plain A* with the game's cost."""

from __future__ import annotations

import heapq
import json
import math
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from mapgen.sim import botpath, jaxstock

SIDE = 14


class _Net:
    """A square net of areas about 100 units apart, each linked to its neighbours, with the share `gone` of the links
    away."""

    def __init__(self, seed: int, gone: float = 0.12) -> None:
        rng = np.random.default_rng(seed)
        count = SIDE * SIDE
        at = np.stack(np.divmod(np.arange(count), SIDE), axis=1) * 100.0 + rng.uniform(-35, 35, (count, 2))
        pairs = [
            (a, b)
            for a in range(count)
            for b in (a - 1, a + 1, a - SIDE, a + SIDE)
            if 0 <= b < count and (a // SIDE == b // SIDE or a % SIDE == b % SIDE) and rng.random() > gone
        ]
        self.ids = rng.permutation(5000)[:count].astype(np.int32) + 1
        self.source, self.target = (np.array(c, np.int32) for c in zip(*pairs, strict=True))
        self.length = np.linalg.norm(at[self.source] - at[self.target], axis=1).astype(np.float32)
        self.factor = np.where(rng.random(len(pairs)) < 0.1, 3.0, 1.0).astype(np.float32)
        self.leaving = [np.flatnonzero(self.source == a) for a in range(count)]
        edges = np.full((count, 4), -1, np.int32)
        for row, own in zip(edges, self.leaving, strict=True):
            row[: len(own)] = own
        self.tables = botpath.PathTables(*map(jnp.asarray, (edges, self.target, self.length, self.factor, self.ids)))
        graph: Any = csr_matrix((self.length, (self.target, self.source)), (count, count))
        self.left, after = dijkstra(graph, directed=True, indices=np.arange(count), return_predecessors=True)
        self.onward = np.full((count, count), -1, np.int32)
        for goal in range(count):
            for a in range(count):
                if after[goal, a] >= 0:
                    self.onward[goal, a] = next(e for e in self.leaving[a] if self.target[e] == after[goal, a])
        self.mates = rng.integers(0, 2, count) * (rng.random(count) < 0.1)
        self.paths = rng.integers(0, 4, count) * (rng.random(count) < 0.3)

    def cost(self, edge: int, so_far: float, kind: int, bot: int, now: float) -> float:
        """`CINSNextBotPathCost`, written out."""
        length, end = float(self.length[edge]), self.target[edge]
        if so_far > 1000.0:
            return length
        n = min(int(self.paths[end]), 3)
        shared = 0.0 if n == 0 else 0.5 * length**n if kind == botpath.DEFAULT else 0.5 * n * length
        wish = 1.0
        if kind == botpath.DEFAULT:
            product = (int(self.ids[end]) * bot * (int(now / 10.0) + 1)) % 2**32
            wish = 1.0 + 50.0 * (1.0 + math.cos(product))
        dear = length * float(self.factor[edge])
        return shared + wish * (dear + 5.0 * dear * int(self.mates[end]))

    def reference(self, start: int, goal: int, kind: int, bot: int, now: float) -> tuple[float, list[int]]:
        """The game's search: the cost of the path and its edges."""
        cost: dict[int, float] = {start: 1.0}
        came: dict[int, int] = {}
        line: list[tuple[float, int]] = [(float(self.left[goal, start]), start)]
        closed: set[int] = set()
        while line:
            _, area = heapq.heappop(line)
            if area == goal:
                break
            if area in closed:
                continue
            closed.add(area)
            for edge in self.leaving[area]:
                end = int(self.target[edge])
                new = cost[area] + self.cost(int(edge), cost[area], kind, bot, now)
                if new < cost.get(end, math.inf):
                    cost[end], came[end] = new, int(edge)
                    closed.discard(end)
                    heapq.heappush(line, (new + self.left[goal, end], end))
        way, area = [], goal
        while area != start:
            way.append(came[area])
            area = int(self.source[came[area]])
        return cost[goal], way[::-1]

    def walk(self, start: int, goal: int, kind: int, bot: int, now: float) -> tuple[float, list[int]]:
        """The same from `first_edges` and the shortest walk after them."""
        left, onward = jnp.asarray(self.left[goal], jnp.float32), jnp.asarray(self.onward[goal])
        first, areas = _search(
            self.tables, left, onward, start, kind, bot, now, jnp.asarray(self.mates), jnp.asarray(self.paths)
        )
        chosen = {int(self.source[e]): int(e) for e in np.asarray(first) if e >= 0}
        way, area, cost = [], start, 1.0
        while area != goal:
            edge = chosen.get(area, int(self.onward[goal, area]))
            cost += self.cost(edge, cost, kind, bot, now)
            way.append(edge)
            area = int(self.target[edge])
            assert len(way) < 500
        named = [a for a in np.asarray(areas) if a >= 0]
        assert set(named) <= {int(self.target[e]) for e in way}
        assert len(named) >= min(len(way), botpath.AFTER)
        return cost, way


@jax.jit
def _search(  # noqa: PLR0917 - the arguments of the search
    tables: botpath.PathTables,
    left: Any,
    onward: Any,
    start: Any,
    kind: Any,
    bot: Any,
    now: Any,
    mates: Any,
    paths: Any,
) -> tuple[jax.Array, jax.Array]:
    of = [lambda area, table=t: table[area] for t in (left, onward, mates, paths)]
    return botpath.first_edges(tables, of[0], of[1], start, kind, bot, now, of[2], of[3])


# Where a third of the links is gone, as between the walls of a map, the shortest rest often leads back.
@pytest.mark.parametrize("gone", [0.12, 0.35])
@pytest.mark.parametrize("kind", [botpath.DEFAULT, botpath.FASTEST])
def test_the_path_is_the_one_of_the_games_search(kind: int, gone: float) -> None:
    # On the route types without a preference the search stops earlier, so it may miss a teammate farther on.
    exact = kind == botpath.DEFAULT
    same, longer, cases = 0, [], 0
    for seed in range(3):
        net, rng = _Net(seed, gone), np.random.default_rng(100 + seed)
        for _ in range(50):
            start, goal = (int(a) for a in rng.integers(0, SIDE * SIDE, 2))
            if start == goal or not np.isfinite(net.left[goal, start]):
                continue
            bot, now = int(rng.integers(1, 30)), float(rng.uniform(0, 600))
            wanted, way = net.reference(start, goal, kind, bot, now)
            cost, walked = net.walk(start, goal, kind, bot, now)
            cases += 1
            same += walked == way or cost <= wanted * (1.001 if exact else 1.1)
            longer.append(sum(net.length[e] for e in walked) / net.left[goal, start])
    print(f"kind {kind}, {gone} gone: {same} of {cases} the same, {np.mean(longer):.2f} times the shortest walk")
    assert cases > 120
    assert same >= (0.95 if exact else 0.85) * cases


def test_a_guard_goes_round_where_the_shortest_rest_leads_back() -> None:
    # A bot in area 0 of a ring of 12 areas, whose goal is one area to the left. That area is dear and the one to the
    # right is just dear enough for a way that costs its length alone from there on. The shortest rest from the right
    # leads back through area 0, which the game's search doesn't enter again: the path goes all the way round.
    net, count, bot, now = _Net(0), 12, 5, 0.0
    cost = [1.0 + 50.0 * (1.0 + math.cos(n * bot)) for n in range(1, 2000)]
    dear = next(n for n, c in enumerate(cost, 1) if c > 95.0)
    cheap = next(n for n, c in enumerate(cost, 1) if 11.0 < c < 14.0)
    pairs = [(a, (a + step) % count) for a in range(count) for step in (1, -1)]
    net.source, net.target = (np.array(c, np.int32) for c in zip(*pairs, strict=True))
    net.length, net.factor = np.full(len(pairs), 100.0, np.float32), np.ones(len(pairs), np.float32)
    net.leaving = [np.flatnonzero(net.source == a) for a in range(count)]
    net.ids = np.array([3000, cheap, *range(3001, 3000 + count - 2), dear], np.int32)
    net.mates = net.paths = np.zeros(count, np.int64)
    away = (np.arange(count)[None, :] - np.arange(count)[:, None]) % count
    net.left = 100.0 * np.minimum(away, count - away)
    net.onward = np.where(away == 0, -1, 2 * np.arange(count)[None, :] + np.where(away > count / 2, 0, 1))
    net.tables = botpath.PathTables(
        *map(jnp.asarray, (np.stack(net.leaving), net.target, net.length, net.factor, net.ids))
    )
    wanted, way = net.reference(0, count - 1, botpath.DEFAULT, bot, now)
    assert len(way) == count - 1
    assert net.walk(0, count - 1, botpath.DEFAULT, bot, now) == (pytest.approx(wanted), way)


def test_a_guard_that_asks_again_every_300_units_walks_much_farther() -> None:
    ratios = []
    for seed in range(2):
        net, rng = _Net(seed), np.random.default_rng(seed)
        for bot in range(1, 11):
            start, goal = (int(a) for a in rng.integers(0, SIDE * SIDE, 2))
            if not 700 < net.left[goal, start] < 5000:
                continue
            area, walked, now = start, 0.0, float(rng.uniform(0, 100))
            while area != goal and walked < 60000:
                budget = 300.0
                for edge in net.walk(area, goal, botpath.DEFAULT, bot, now)[1]:
                    walked, budget, area = walked + net.length[edge], budget - net.length[edge], int(net.target[edge])
                    if budget <= 0:
                        break
                now += (300.0 - budget) / 200.0
            assert area == goal
            ratios.append(walked / net.left[goal, start])
    print("walked times the shortest", np.round(np.sort(ratios), 2))
    assert np.median(ratios) > 1.3


def test_a_guards_ways_differ_by_bot_and_time_and_the_other_walks_do_not() -> None:
    net = _Net(7)
    start, goal = SIDE * (SIDE // 2) + SIDE // 2, SIDE * SIDE - 1
    net.mates[:] = net.paths[:] = 0

    def ways(kind: int) -> set[tuple[int, ...]]:
        return {tuple(net.walk(start, goal, kind, bot, now)[1]) for bot in range(1, 13) for now in (5.0, 9.0, 15.0)}

    assert len(ways(botpath.FASTEST)) == 1
    assert len(ways(botpath.DEFAULT)) > 5
    # Within one slot of 10 seconds a bot keeps its way.
    assert net.walk(start, goal, botpath.DEFAULT, 2, 1.0) == net.walk(start, goal, botpath.DEFAULT, 2, 9.0)


def test_an_area_costs_a_guard_1_to_101_times_its_length() -> None:
    ids = jnp.arange(1, 4000)
    draws = np.asarray(botpath.preference(ids, 7, jnp.float32(33.0)))
    assert draws.min() >= 1.0
    assert draws.max() <= 101.0
    assert abs(draws.mean() - 51.0) < 2.0
    assert abs(float(draws[122]) - (51.0 + 50.0 * math.cos(123 * 7 * 4))) < 0.01


def test_the_numbers_are_the_ones_read_from_the_game() -> None:
    golden = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())
    (read,) = (r["expected"] for r in golden["static_reads"] if r["name"] == "stock_bot.path_cost")
    b, names = botpath, {botpath.DEFAULT: "default", botpath.FASTEST: "fastest", botpath.SAFEST: "safest"}
    modes = {"guard": jaxstock.GUARD, "look": jaxstock.LOOK, "combat": jaxstock.COMBAT, "retake": jaxstock.RETAKE}
    assert read == {
        "simple_from": b.SIMPLE_FROM,
        "preference": [1.0, 1.0 + 2 * b.SPREAD],
        "slot": b.SLOT,
        "teammate": b.MATE_COST,
        "step": b.STEP_COST,
        "avoid": b.AVOID_COST,
        "shared": b.SHARED,
        "most_shared": b.MOST_SHARED,
        "guard_every": b.GUARD_EVERY,
        "path_for": b.PATH_FOR,
        "route": {name: names[jaxstock._ROUTES[mode]] for name, mode in modes.items()},
    }
