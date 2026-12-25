"""Environments on different maps that play side by side in one loop, their grids joined: each gets the bytes that it
gets alone on its own arrays."""

from __future__ import annotations

import functools
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import hullfield, jaxbatch, level2env, level2stage
from mapgen.sim.explosives import ExplosiveTables, build_tables
from mapgen.sim.jaxbatch import FramesTogether, play_together
from mapgen.sim.joined import Joined, host_table, hull_sight, join_tables, rows_of, whole
from mapgen.sim.kit_table import KIT_ROWS
from mapgen.sim.level0hook import Level0Hook
from mapgen.sim.level0tables import map_world
from mapgen.sim.level2env import Level2Config, Level2Env, level2_rooms, scripted_commander
from mapgen.sim.level2kits import KitCommander
from mapgen.sim.level2stage import LEVEL2, Level2Environment, LoadedMaps, scripted_defend_commander
from mapgen.sim.map import SimMap, SimObjective, SimStage, SimZone
from mapgen.sim.mapshare import MapGroup, join_maps
from mapgen.sim.sidebyside import Playing, play_alone, play_side_by_side
from tests.sim import test_level2_kit_choice as kit_choice
from tests.sim.parity_world import WINDOW, nearest_area, window_yard
from tests.sim.test_door_walk import DOOR, GOAL, START, _source
from tests.sim.test_level2_cache import _sim
from tests.sim.test_level2stage import _config as training_config
from tests.sim.test_side_by_side import CONFIG
from tests.sim.test_world_sight import _level2_map
from tests.sim.test_world_sight import _source as _strip

# Environments of different servers play side by side.
pytestmark = pytest.mark.drawn_server
SEEDS = (4, 5, 6, 7)
SECONDS = 4
# Where fog begins and where it is full, and how much it hides there: another one on each map.
FOGS = ((50.0, 400.0, 0.9), (80.0, 700.0, 0.6), (20.0, 900.0, 0.95), (100.0, 300.0, 0.4))
# States with a row for each area, or for each waypoint of a route: beside a larger map they have more of them.
LONGER = ("area_fire.", "area_pass.", "area_step.", "area_sound.", "state.", "level0['doors']", "breaking_taken")


def _yard(source: Any) -> SimMap:
    """A yard of the door tests with a cache behind its doorway."""
    sim, last = source.sim, source.sim.areas[-1].id
    start, goal = nearest_area(source, START), nearest_area(source, GOAL)
    centre = {area: sim.areas[area].center for area in (start, goal, last)}
    stage = SimStage(
        0,
        SimObjective("cache", centre[goal], (goal,)),
        SimZone("attack", 2, (centre[start],), (start,)),
        SimZone("defend", 3, (centre[goal],), (goal,)),
    )
    return replace(sim, attacking_team=2, stages=(stage,))


def _tall_strip() -> tuple[SimMap, CollisionMesh]:
    """Five areas in a row beside a wall 900 units high, so its field has many more boxes in a column."""
    source = _strip((-128.0, -8.0, 0.0, 128.0, 8.0, 200.0), (300.0, -20.0, 0.0, 330.0, 20.0, 900.0))
    sim = _level2_map(source)
    middle = sim.areas[2]
    stage = replace(sim.stages[0], objective=SimObjective("cache", middle.center, (middle.id,)))
    assert source.mesh is not None
    return replace(sim, stages=(stage,)), source.mesh


@functools.cache
def _maps() -> list[tuple[SimMap, ExplosiveTables]]:
    """The fixture, a yard with a door, a yard with a window, and the strip with the tall wall."""
    door, window = _source(DOOR), window_yard(WINDOW)
    fixture = _sim()
    plain = [
        (fixture, fixture.collision_mesh(player_clip=True)),
        (_yard(door), door.mesh),
        (_yard(window), window.mesh),
        _tall_strip(),
    ]
    out = []
    for sim, mesh in plain:
        assert mesh is not None
        # Light on every map, or on none: low light is a part of the program.
        lit = replace(sim, areas=tuple(replace(a, light=a.light or 100.0) for a in sim.areas))
        out.append((map_world(lit, mesh), build_tables(lit, mesh)))
    return out


def _config(stock: bool) -> Level2Config:
    """Scripted commanders on both sides, or the game's own bots as defenders with settings drawn for each round."""
    drawn = "drawn" if stock else CONFIG.stock_settings
    return replace(CONFIG, opponent_commanded=not stock, stock_defenders=stock, stock_settings=drawn)


def _group(stock: bool = False) -> MapGroup:
    return _joined(_config(stock))


def _joined(config: Level2Config, maps: tuple[int, ...] = (0, 1, 2, 3)) -> MapGroup:
    joined = [_maps()[k] for k in maps]
    shared = [level2env._map_tables(sim, config) for sim, _ in joined]
    rooms = level2_rooms([s.played for s in shared], [s.tables for s in shared], config.scripted)
    fields = [sim.hull_field for sim, _ in joined if sim.hull_field is not None]
    return join_maps(fields, [tables for _, tables in joined], rooms)


def _env(k: int, stock: bool = False) -> Level2Env:
    sim, tables = _maps()[k]
    env = Level2Env(sim, _config(stock), SEEDS[k], explosive_tables=tables)
    env.batch.set_fog(FOGS[k])
    if k == 2:
        # The window is whole in the first round and broken in the second.
        taken = np.array(env.batch.state["breaking_taken"])
        taken[1, 0] = np.inf
        env.batch.state["breaking_taken"] = taken
    return env


def _leaf_paths(hook: Any) -> list[str]:
    tree = hook._tree
    paths = jax.tree_util.tree_flatten_with_path(tree.unflatten(range(tree.num_leaves)))[0]
    return ["level0" + jax.tree_util.keystr(path) for path, _ in paths]


def _round(k: int, stock: bool) -> Playing[dict[str, Any]]:
    """The rewards and the whole state of the environment on map `k`."""
    env = _env(k, stock)
    assert env.batch._sight_grid is not None
    attack = scripted_commander(env.sim_map, tables=env.tables)
    defend = None if stock else scripted_defend_commander(env.sim_map)
    paid = []
    for _ in range(SECONDS):
        reward = yield from env.playing(attack, defend)
        paid.append(np.stack([*reward]))
    return {**_saved(env), "paid": np.stack(paid)}


def _saved(env: Level2Env) -> dict[str, Any]:
    """The whole state of an environment, by names that are the same beside other maps."""
    saved = env.save()
    arrays = {}
    for name, array in saved.arrays.items():
        # The leaves of level 0's state are numbered, and beside another map there can be more of them: by path here.
        head, _, leaf = name.rpartition(".level0.")
        paths = _leaf_paths(env.batch.hooks[int(head.removeprefix("hook."))]) if head else []
        arrays[f"{head}.{paths[int(leaf)]}" if head else name] = array
    # A walk is the number of a row in the table of routes, which can have more rows beside another map. Compared is the
    # route that it names, and whether it is the one to the objective.
    walk, routes = arrays["core.walk"], np.asarray(env.batch._next_edge)
    policies = next(h.policies for h in env.batch.hooks if isinstance(h, Level0Hook))
    arrays["core.walk"] = np.where(walk[..., None] >= 0, routes[np.maximum(walk, 0)].astype(np.int64), -1)
    arrays["core.walks_to_objective"] = walk >= policies._objective_row
    return {**arrays, "meta": np.array(repr(saved.meta))}


KITS = replace(
    kit_choice.CONFIG, knob_ranges={**kit_choice.KNOBS, "latency": (0.1, 0.9)}, kit_rows=KIT_ROWS, sights=True
)


def _kit_round(k: int) -> Playing[dict[str, Any]]:
    """The whole state of the environment on map `k` whose commander chooses other kits while it plays."""
    sim, tables = _maps()[k]
    env = Level2Env(sim, KITS, SEEDS[k], explosive_tables=tables)
    _, gun, launcher = kit_choice._names()
    lead = scripted_commander(env.sim_map, tables=env.tables)
    first, second = [(gun,), (gun, launcher)][:: 1 if k % 2 else -1]
    chosen = []
    for second_played in range(5):
        kits = first if second_played < 2 else second
        yield from env.playing(KitCommander(lead, kit_choice._policy(env, *kits)))
        chosen.append(np.array(env.batch.state["chosen_kit_explosives"]))
        if second_played == 1 + k % 2:
            kit_choice._kill(env, 0)
    # The bots chose, and chose other kits while it played: the launcher is an explosive, the gun alone is none.
    assert np.array(env.batch.state["kit_chosen"]).any()
    # A round that ended before the death asks nobody again, and some seeds' rounds end in their first seconds.
    assert (chosen[-1] != chosen[0]).any() or np.all(env.batch.state["round_over"])
    return _saved(env)


def _apart(name: str, one: Any, other: Any) -> str:
    """Nothing for the same bytes, else how many entries differ and by how much at most."""
    if one.shape != other.shape:
        assert any(part in name for part in LONGER), (name, one.shape, other.shape)
        other = other[tuple(slice(n) for n in one.shape)]
    if one.dtype == other.dtype and one.tobytes() == other.tobytes():
        return ""
    if one.dtype.kind not in "biuf":
        return f"{one} {other}"
    a, b = np.atleast_1d(one).astype(np.float64), np.atleast_1d(other).astype(np.float64)
    unequal = ~np.isclose(a, b, rtol=0.0, atol=0.0, equal_nan=True)
    most, size = np.abs(a - b)[unequal].max(initial=0.0), np.abs(a[unequal]).max(initial=0.0)
    return f"{one.dtype} {other.dtype}, {unequal.sum()} of {one.size}, at most {most} of {size}"


@pytest.mark.parametrize("stock", [False, True], ids=["commanded", "stock_bots"])
def test_a_group_on_maps_of_other_sizes_gives_the_bytes_of_each_environment_alone(
    monkeypatch: pytest.MonkeyPatch, stock: bool
) -> None:
    alone = []
    for k in range(4):
        alone.append(play_alone(_round(k, stock)))
        # Each map has a program of its own here, and all of them at once take gigabytes.
        jaxbatch.clear_loop_cache()
        jax.clear_caches()
    sizes, frames = [], FramesTogether.frames

    def counted(self: FramesTogether, count: int, playing: Any = None) -> list[Iterator[int]]:
        sizes.append(len(self.batches))
        return frames(self, count, playing)

    monkeypatch.setattr(FramesTogether, "frames", counted)
    group = _group(stock)
    together = play_side_by_side([_round(k, stock) for k in range(4)], 4)
    assert set(sizes) == {4}
    _assert_same(alone, together)
    # The door was opened in play, so its walls were read open and shut.
    assert stock or any("doors" in name and np.isfinite(array).any() for name, array in alone[1].items())
    del group


def test_commanders_on_different_maps_choose_kits_while_their_group_plays(monkeypatch: pytest.MonkeyPatch) -> None:
    maps, alone = (0, 3), []
    for k in maps:
        alone.append(play_alone(_kit_round(k)))
        jaxbatch.clear_loop_cache()
        jax.clear_caches()
    sizes, frames = set(), FramesTogether.frames

    def counted(self: FramesTogether, count: int, playing: Any = None) -> list[Iterator[int]]:
        sizes.add(len(self.batches))
        return frames(self, count, playing)

    monkeypatch.setattr(FramesTogether, "frames", counted)
    group = _joined(KITS)
    together = play_side_by_side([_kit_round(k) for k in maps], 2)
    assert sizes == {2}
    _assert_same(alone, together)
    del group


def _taking_round(k: int) -> Playing[tuple[dict[str, Any], tuple[bool, bool, bool]]]:
    """The rewards and the whole state of the environment on map `k` through a death and the taking of the objective,
    and whether a bot walked to an order's goal, one died and the objective fell."""
    env = _env(k)
    attack = scripted_commander(env.sim_map, tables=env.tables)
    defend = scripted_defend_commander(env.sim_map)
    paid, walked = [], False
    for second in range(SECONDS):
        if second == 2:
            kit_choice._kill(env, env.config.attackers)
            rules = env.batch.hooks.index(env.rules)
            env.batch.hook_state[rules]["progress"] = np.ones(env.config.rounds, np.float32)
        reward = yield from env.playing(attack, defend)
        walked |= bool((np.asarray(env.batch.state["walk"]) >= 0).any())
        paid.append(np.stack([*reward]))
    died = not np.asarray(env.batch.state["alive"]).all()
    taken = bool((np.asarray(env.batch.state["stages_done"]) == 1).all())
    return {**_saved(env), "paid": np.stack(paid)}, (walked, died, taken)


def test_two_maps_keep_their_bytes_through_orders_a_death_and_a_taken_objective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    maps, alone = (0, 1), []
    for k in maps:
        saved, happened = play_alone(_taking_round(k))
        assert happened == (True, True, True), k
        alone.append(saved)
        jaxbatch.clear_loop_cache()
        jax.clear_caches()
    # The fixture has fewer areas than the yard, so the group pads its tables of orders.
    areas = [len(_maps()[k][0].areas) for k in maps]
    assert areas[0] < areas[1]
    group = _joined(_config(False), maps)
    together = play_side_by_side([_taking_round(k) for k in maps], 2)
    _assert_same(alone, [saved for saved, _ in together])

    # A planted fault: the tables are padded at their start, so the smaller map reads padding where its rows were.
    def front(size: int, table: Any, fill: float, axes: tuple[int, ...]) -> np.ndarray[Any, Any]:
        more = [(size - n if k in axes else 0, 0) for k, n in enumerate(np.shape(table))]
        return np.pad(np.asarray(table), more, constant_values=fill)

    jaxbatch.clear_loop_cache()
    jax.clear_caches()
    monkeypatch.setattr(level2env, "filled_up", front)
    monkeypatch.setattr(level2env, "_MAP_TABLES", {})
    faulty = play_side_by_side([_taking_round(k) for k in maps], 2)
    jaxbatch.clear_loop_cache()
    with pytest.raises(AssertionError):
        _assert_same(alone[:1], [faulty[0][0]])
    del group


def _assert_same(alone: list[dict[str, Any]], together: list[dict[str, Any]]) -> None:
    differ = {}
    for k, (one, other) in enumerate(zip(alone, together, strict=True)):
        extra = other.keys() - one.keys()
        # What only another map has stays as it began.
        assert all("doors" in name or "breaking" in name for name in extra), extra
        assert all(len(np.unique(other[name])) <= 1 for name in extra), extra
        differ[k] = {name: apart for name in one if (apart := _apart(name, one[name], other[name]))}
    assert differ == {k: {} for k in range(len(alone))}


class _FourMaps(LoadedMaps):
    """The four maps to train on, whatever a stage asks for, and the first one held out."""

    def get(self, maps: tuple[str, ...], exported: Path | None, *, jumping: bool) -> dict[str, SimMap]:
        sims = [sim for sim, _ in _maps()]
        return {"held": sims[0]} if "holdout" in maps[0] else {f"map{k}": sim for k, sim in enumerate(sims)}


def _train_a_step(
    folder: Path, group_size: int, monkeypatch: pytest.MonkeyPatch
) -> tuple[list[Any], dict[str, Any], list[int]]:
    """What one step of the last stage plays in 8 environments, the parameters after it, and the size of each group."""
    update = {"rollout_episodes": 8, "level2_group_size": group_size, "seed": 1}
    config = training_config(folder).model_copy(update=update)
    stage = Level2Environment(config, folder / str(group_size), len(LEVEL2) - 1, _FourMaps())
    sizes: list[int] = []
    played: list[Any] = []
    init, rollouts = FramesTogether.__init__, Level2Environment._rollouts

    def counted(self: FramesTogether, batches: Any, size: int) -> None:
        sizes.append(len(batches))
        init(self, batches, size)

    def kept(self: Level2Environment, *args: Any) -> list[Any]:
        out = rollouts(self, *args)
        # The step takes the kits out of its rows.
        played.extend((None if rows is None else dict(rows), outcomes) for rows, outcomes in out)
        return out

    def by_itself(playing: Playing[Any]) -> Any:
        out = play_alone(playing)
        # Each map and each kind of opponent has programs of its own here. All of them at once take gigabytes.
        jaxbatch.clear_loop_cache()
        jax.clear_caches()
        return out

    with monkeypatch.context() as patch:
        patch.setattr(level2stage, "play_alone", by_itself)
        patch.setattr(FramesTogether, "__init__", counted)
        patch.setattr(Level2Environment, "_rollouts", kept)
        state = stage.step(stage.start(None), 0)
    leaves = jax.tree_util.tree_flatten_with_path(state.params)[0]
    return played, {jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf in leaves}, sizes


def _flat(rows: dict[str, Any]) -> dict[str, np.ndarray]:
    leaves = jax.tree_util.tree_flatten_with_path(rows)[0]
    return {jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf in leaves}


def test_a_training_step_on_different_maps_learns_the_same_as_one_environment_after_the_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tables = {id(sim.hull_field): table for sim, table in _maps()}
    monkeypatch.setattr(level2env, "_map_explosives", lambda shared: tables[id(shared.played.hull_field)])
    alone, learned, sizes = _train_a_step(tmp_path, 1, monkeypatch)
    assert sizes == []
    jaxbatch.clear_loop_cache()
    jax.clear_caches()
    together, relearned, sizes = _train_a_step(tmp_path, 8, monkeypatch)
    # Self-play and scripted commanders in one group, the stock bots and the scripted defenders by themselves.
    assert sum(sizes) == 8
    assert max(sizes) == 6
    for k, ((one, told), (other, retold)) in enumerate(zip(alone, together, strict=True)):
        assert repr(told) == repr(retold), k
        assert (one is None) == (other is None), k
        if one is None or other is None:
            continue
        a, b = _flat(one), _flat(other)
        assert {n: v.shape for n, v in a.items()} == {n: v.shape for n, v in b.items()}, k
        assert [n for n in a if a[n].dtype != b[n].dtype or a[n].tobytes() != b[n].tobytes()] == [], k
    assert [n for n in learned if learned[n].tobytes() != relearned[n].tobytes()] == []


def test_the_maps_of_a_group_hold_one_array_of_each_kind() -> None:
    group = _group()
    envs = [_env(k) for k in range(4)]
    assert len({play_together(env.batch) for env in envs}) == 1
    for name in ("_sight_grid", "_solid_grid", "_blast_grid", "_hull_grid", "_wall_grid"):
        grids = [getattr(env.batch, name)[0] for env in envs]
        assert all(isinstance(grid, Joined) and grid.values is grids[0].values for grid in grids)
    # The door and the window are there, and only on their own maps.
    fields = [sim.hull_field for sim, _ in _maps()]
    assert [f is not None and f.gates is not None for f in fields] == [False, True, False, False]
    broken = [np.isfinite(np.asarray(env.batch._breaking.health)).sum() for env in envs]
    assert [bool(n) for n in broken] == [False, False, True, False]
    del group


def test_a_line_through_a_joined_hull_grid_is_clear_where_it_is_on_the_map_alone() -> None:
    rng = np.random.default_rng(5)
    group = _group()
    for (sim, _), env in zip(_maps(), [_env(k) for k in range(4)], strict=True):
        field = sim.hull_field
        assert field is not None
        (nx, ny), floors = field.floors.shape[:2], field.floors[np.isfinite(field.floors)]
        low = np.append(field.origin, floors.min())
        size = np.array([nx * hullfield.CELL, ny * hullfield.CELL, 150.0])
        ends = jnp.asarray(low + rng.random((2, 400, 3)) * size, jnp.float32)
        own = tuple(jnp.asarray(a) for a in (field.floors, field.free, field.origin))
        joined = env.batch._hull_grid
        assert joined is not None
        assert isinstance(joined[0], Joined)
        alone = np.asarray(jax.vmap(lambda a, b, grid=own: hullfield.hull_sight(grid, a, b))(*ends))
        assert np.array_equal(jax.vmap(lambda a, b, grid=joined: hull_sight(grid, a, b))(*ends), alone)
        assert 0 < alone.sum() < len(alone)
    del group


def test_a_joined_table_reads_as_the_array_of_its_map() -> None:
    rng = np.random.default_rng(3)
    tables = [rng.integers(1, 99, (nx, ny, 2)) for nx, ny in ((3, 5), (4, 2), (1, 7))]
    for table, joined in zip(tables, join_tables(tables, 2), strict=True):
        i, j = (jnp.asarray(rng.integers(-n, n + 3, 40)) for n in table.shape[:2])
        assert np.array_equal(joined[i, j], jnp.asarray(table)[i, j])
        assert np.array_equal(host_table(joined), table)
        rows = np.asarray(rows_of(joined, jnp.arange(len(table)), -1))
        assert np.array_equal(rows[:, : table.shape[1]], table)
        assert rows.shape[1] == 7
        assert (rows[:, table.shape[1] :] == -1).all()
    lists = [np.arange(n) for n in (3, 5)]
    assert [np.asarray(whole(t, -1)).tolist() for t in join_tables(lists, 1)] == [[0, 1, 2, -1, -1], [0, 1, 2, 3, 4]]
