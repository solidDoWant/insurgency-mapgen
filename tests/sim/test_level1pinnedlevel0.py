"""A pinned level-0 checkpoint plays the learners of a level-1 run, frozen."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import serialization

from mapgen.geometry.collision import CollisionMesh, load_collision_mesh
from mapgen.sim import explosives, fingerprint, level0env, level0loadout, level1run, weapon_stats
from mapgen.sim.jaxskills import MOVE_TO
from mapgen.sim.league import LeagueConfig
from mapgen.sim.level0hook import frozen_level0, gun_vectors, scripted_level0
from mapgen.sim.level0io import GAUSSIAN
from mapgen.sim.level0tables import region_hull_field, region_world
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Action, Level0Plug, Level1Env, no_action
from mapgen.sim.level1exam import LiveLevel0
from mapgen.sim.level1pin import Level0PinError, Level0Spec, pin_level0, pinned_plug
from mapgen.sim.level1trainer import Level1InputError, Level1TrainConfig, checkpoint_level0, train
from mapgen.sim.map import SimMap
from mapgen.sim.regions import Region, RegionSource, sample_regions
from mapgen.sim.screen import load_sim_map
from mapgen.sim.trainer import TrainConfig, initial_params, level0_net
from tests.sim.test_level0hook import _fixture_field, _order, _own
from tests.sim.test_level1env import BSP, _config, _goto, _region_map, _tables

CONFIG = TrainConfig(hidden=8, orders=True)
# The network's mean head and choice head (`trainer.Level0Net`: two actor layers come first).
MEAN, CHOICE = "Dense_2", "Dense_3"


def _checkpoint(
    root: Path, move_x: float, fire: bool, config: TrainConfig = CONFIG, single_value: bool = False
) -> Level0Spec:
    """A level-0 checkpoint in a run folder with its config.yaml and fingerprint, whose greedy action is a move of
    `move_x` (in the network's move units) along x and `fire` whatever the input."""
    params: Any = copy.deepcopy(initial_params(level0_net(config), config))
    net = params["params"]
    net[MEAN]["kernel"] = np.zeros_like(net[MEAN]["kernel"])
    net[MEAN]["bias"] = np.asarray([move_x, 0.0, 0.0, 0.0, 0.0], np.float32)
    net[CHOICE]["kernel"] = np.zeros_like(net[CHOICE]["kernel"])
    choices = np.full(net[CHOICE]["bias"].shape, -1.0, np.float32)
    choices[0] = 1.0 if fire else -1.0
    net[CHOICE]["bias"] = choices
    if single_value:
        # A checkpoint from before the critic had one output per reward term: the value layer has one column.
        terms = len(level0env.REWARD_TERMS)
        (name,) = [
            n for n, layer in net.items() if isinstance(layer, dict) and np.shape(layer["kernel"])[-1:] == (terms,)
        ]
        net[name] = {"kernel": net[name]["kernel"][:, :1], "bias": net[name]["bias"][:1]}
    run = root / "run"
    path = run / "checkpoints" / "step-00000001.msgpack"
    path.parent.mkdir(parents=True)
    (run / "config.yaml").write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")
    path.write_bytes(bytes(serialization.to_bytes({"params": params, "step": 1})))
    fingerprint.write_sidecar(path, fingerprint.level0_fingerprint(config, params))
    return Level0Spec(path, hashlib.sha256(path.read_bytes()).hexdigest())


def _pinned(root: Path, move_x: float, fire: bool = False) -> LiveLevel0:
    plugged = pinned_plug(pin_level0(_checkpoint(root, move_x, fire)))
    assert plugged is not None
    return plugged


def _away(env: Level1Env, team: int) -> Action:
    """Everybody of `team` goes to the end of the map that is farther away along x: a bot that is told to stay in its
    area does not play the move of its network."""
    x = np.asarray(env.batch.positions)[:, np.asarray(env.batch.team) == team, 0]
    ends = sorted(env.sim_map.areas, key=lambda area: float(area.center[0]))
    base = [np.broadcast_to(leaf, (len(x), *np.shape(leaf))) for leaf in no_action(x.shape[1]) if leaf is not None]
    goal = np.where(x > 0.0, ends[0].id, ends[-1].id).astype(np.int32)
    return Action(np.full(x.shape, MOVE_TO, np.int32), goal, *base[2:])


def _play(plug: Level0Plug, ticks: int = 10) -> Level1Env:
    env = Level1Env(
        _region_map(),
        _config(1, opponents="shooting"),
        3,
        explosive_tables=_tables(),
        level0=plug,
        hull_field=_fixture_field(),
    )
    _walk(env, ticks)
    return env


def _walk(env: Level1Env, ticks: int = 10) -> None:
    """Plays `ticks` with one order for every learner: walk to the westmost area that none of them stands in. A bot
    whose order names no place to go stands still whatever its network says (`level0order.may_walk`); with one, the
    network decides where it goes."""
    standing = set(np.asarray(env.batch.area_at(env.batch.positions))[:, : env.learners].ravel().tolist())
    free = [area for i, area in enumerate(env.sim_map.areas) if i not in standing]
    order = _goto(env, min(free, key=lambda area: area.center[0]).id)
    for _ in range(ticks):
        env.step(order)


def _learner_x(env: Level1Env) -> np.ndarray[Any, Any]:
    return np.asarray(env.batch.positions)[:, : env.learners, 0]


def _walked_x(plug: Level0Plug) -> np.ndarray[Any, Any]:
    """How far along x each learner gets from its own start point in the ticks of `_play`."""
    env = _play(plug, ticks=0)
    start = _learner_x(env).copy()
    _walk(env)
    return _learner_x(env) - start


@pytest.fixture(scope="module")
def east_x(tmp_path_factory: pytest.TempPathFactory) -> np.ndarray[Any, Any]:
    """Where a checkpoint that moves east takes the learners. An env compiles its ticks for each checkpoint (about
    15 s), so the tests that need this play share it."""
    x = _learner_x(_play(_pinned(tmp_path_factory.mktemp("east"), 1.0).plug))
    x.setflags(write=False)
    return x


def test_a_pinned_level0_checkpoint_moves_the_learners_of_a_level1_env(
    tmp_path: Path, east_x: np.ndarray[Any, Any]
) -> None:
    west = _play(_pinned(tmp_path / "west", -1.0).plug)
    scripted = _play(Level0Plug(scripted_level0))
    # The network's move, not level 1's order, sets where the learners go: all have the same order.
    assert (east_x - _learner_x(west) > 50.0).all(), east_x - _learner_x(west)
    # The scripted level 0 walks the order's way. From the west wall, where two of them start, that leads east too.
    assert (np.abs(east_x - _learner_x(scripted)) > 50.0).any()


def _play_both(plug: Level0Plug) -> Level1Env:
    """A game as the league and the exam play it: a level-1 policy commands each seat."""
    env = Level1Env(
        _region_map(),
        _config(1, opponents="goals"),
        3,
        explosive_tables=_tables(),
        level0=plug,
        hull_field=_fixture_field(),
    )
    mine, theirs = (_away(env, team) for team in (LEARNER_TEAM, OPPONENT_TEAM))
    for _ in range(10):
        env.step(mine, theirs)
    return env


def test_a_pinned_level0_checkpoint_moves_both_seats_of_a_league_game(tmp_path: Path) -> None:
    # The league swaps the seats, so the policy in training sits in the second seat in half of its games.
    east, west = (
        np.asarray(_play_both(_pinned(tmp_path / name, move).plug).batch.positions)[..., 0]
        for name, move in (("east", 1.0), ("west", -1.0))
    )
    assert (east - west > 50.0).all(), east - west


def test_no_gradient_reaches_the_parameters_of_a_pinned_level0(tmp_path: Path) -> None:
    plugged = _pinned(tmp_path, 1.0)
    level0 = plugged.plug.level0
    own = _own()._replace(rays=jnp.zeros((0, 3), jnp.float32))

    def moved(p: Any) -> jax.Array:
        out, _ = frozen_level0(level0, p)(plugged.plug.carry, own, _order(100.0))
        return jnp.sum(out.move_point) + jnp.sum(out.view_change)

    params = jax.tree.map(jnp.asarray, plugged.plug.params)
    assert float(moved(params)) != 0.0
    frozen = jax.tree.leaves(jax.grad(moved)(params))
    assert frozen
    assert all(float(jnp.abs(g).sum()) == 0.0 for g in frozen)


def test_the_plug_keeps_the_ray_ring_and_motor_switches_of_the_checkpoint_run(tmp_path: Path) -> None:
    config = CONFIG.model_copy(update={"rays": 8, "crouch": True, "weapon_lowering": True})
    plugged = pinned_plug(pin_level0(_checkpoint(tmp_path, 1.0, False, config)))
    assert plugged is not None
    assert plugged.rays == 8
    assert (plugged.plug.switches.crouch, plugged.plug.switches.weapon_lowering) == (True, True)
    assert not plugged.plug.switches.lean
    assert np.shape(plugged.plug.carry) == (GAUSSIAN + np.shape(plugged.plug.params["params"][CHOICE]["bias"])[0],)


def test_a_checkpoint_with_one_value_output_plays_like_one_with_a_value_per_term(
    tmp_path: Path, east_x: np.ndarray[Any, Any]
) -> None:
    old = pinned_plug(pin_level0(_checkpoint(tmp_path / "old", 1.0, False, single_value=True)))
    assert old is not None
    assert np.allclose(_learner_x(_play(old.plug)), east_x)


def test_a_checkpoint_trained_with_ladders_reads_the_next_link_under_level1(tmp_path: Path) -> None:
    config = CONFIG.model_copy(update={"ladder_training": True})
    plugged = pinned_plug(pin_level0(_checkpoint(tmp_path, 1.0, False, config)))
    assert plugged is not None
    assert plugged.plug.switches.ladders
    # The network's input holds the next-link columns, so it plays only when the hook fills them.
    assert (_walked_x(plugged.plug) > 50.0).all()


def test_a_checkpoint_trained_with_a_launcher_mix_plays_its_gun_under_level1(tmp_path: Path) -> None:
    # With the lean on too, as in the committed settings: both add choices to the network's output.
    config = CONFIG.model_copy(update={"launcher_mix": ("weapon_rpg7",), "launcher_share": 0.25, "lean": True})
    plugged = pinned_plug(pin_level0(_checkpoint(tmp_path, 1.0, False, config)))
    assert plugged is not None
    # The network's input holds the two launcher columns, so it plays only when the hook fills them.
    assert (_walked_x(plugged.plug) > 50.0).all()


def test_a_checkpoint_that_only_ever_held_a_launcher_is_refused(tmp_path: Path) -> None:
    config = CONFIG.model_copy(update={"guns": "aim", "launcher": "weapon_rpg7"})
    with pytest.raises(Level0PinError, match="played only the launcher"):
        pinned_plug(pin_level0(_checkpoint(tmp_path, 1.0, False, config)))


def test_a_checkpoint_trained_with_the_own_weapon_input_plays_under_level1(tmp_path: Path) -> None:
    config = CONFIG.model_copy(update={"episode_loadout": True, "weapon_draw": True, "guns": "full"})
    plugged = pinned_plug(pin_level0(_checkpoint(tmp_path, 1.0, False, config)))
    assert plugged is not None
    assert plugged.plug.switches.loadout_guns == "full"
    # The network's input holds the stat vector of the bot's own weapon, so it plays only when the hook fills it.
    assert (_walked_x(plugged.plug) > 50.0).all()


def test_the_own_weapon_input_is_the_row_level0_training_reads_for_the_weapon() -> None:
    weapons = ["weapon_mp5", "weapon_m14"]
    rows = gun_vectors(weapons, "full", False)
    ammo = level0loadout.ammo_types()
    assert rows.shape == (2, len(weapon_stats.LAYOUT))
    for row, weapon in zip(rows, weapons, strict=True):
        np.testing.assert_array_equal(
            row, level0loadout.weapon_vectors(weapon, None, "full", False)[ammo.index(weapon)]
        )
    assert not np.array_equal(rows[0], rows[1])


def test_a_weapon_level0_never_draws_has_the_same_columns_of_its_own_row() -> None:
    shotgun, rifle = gun_vectors(["weapon_m590", "weapon_mp5"], "full", False)
    played = level0loadout.played_columns("full")
    row = dict(zip(weapon_stats.LAYOUT, weapon_stats.vector(weapon_stats.load(), "weapon_m590"), strict=True))
    np.testing.assert_array_equal(shotgun, [np.float32(v) if n in played else 0.0 for n, v in row.items()])
    assert not np.array_equal(shotgun, rifle)


# `crouch` is not listed: a pinned level 0 always has orders, where crouch is an order field the network sets, so the
# run config's `crouch` switch changes nothing about the plug.
@pytest.mark.parametrize("disagrees", [{"ladder_training": True}, {"weapon_lowering": True}, {"lean": True}])
def test_a_run_config_that_disagrees_with_the_checkpoint_about_a_switch_is_refused(
    tmp_path: Path, disagrees: dict[str, bool]
) -> None:
    spec = _checkpoint(tmp_path, 1.0, False)
    run_config = spec.path.parent.parent / "config.yaml"  # ty: ignore[missing-union-attribute]
    run_config.write_text(json.dumps(CONFIG.model_copy(update=disagrees).model_dump(mode="json")))
    with pytest.raises(Level0PinError, match=r"other shapes|config\.yaml sets"):
        pinned_plug(pin_level0(spec))


def test_a_pinned_checkpoint_whose_run_config_builds_another_network_is_refused(tmp_path: Path) -> None:
    spec = _checkpoint(tmp_path, 1.0, False)
    run_config = spec.path.parent.parent / "config.yaml"  # ty: ignore[missing-union-attribute]
    run_config.write_text(json.dumps(CONFIG.model_copy(update={"hidden": 16}).model_dump(mode="json")))
    with pytest.raises(Level0PinError, match="other shapes"):
        pinned_plug(pin_level0(spec))
    run_config.unlink()
    with pytest.raises(Level0PinError, match=r"config\.yaml"):
        pinned_plug(pin_level0(spec))


def test_the_scripted_level0_gives_no_plug() -> None:
    assert pinned_plug(pin_level0(Level0Spec())) is None
    assert level1run.live_level0(None, []) is None


def _regions() -> list[tuple[Region, SimMap, RegionSource]]:
    """Two training regions of the fixture map, with its collision mesh."""
    source = RegionSource(load_sim_map(BSP), load_collision_mesh(BSP))
    drawn = sample_regions({"fixture_checkpoint": source}, 2, 5, holdout=False)
    return [(r, region_world(r, source), source) for r in drawn]


def test_each_training_region_gets_the_pinned_level0_with_its_own_hull_field(
    tmp_path: Path, regions: list[tuple[Region, SimMap, RegionSource]]
) -> None:
    plugged = _pinned(tmp_path, 1.0)
    live = level1run.live_level0(plugged, regions)
    assert live is not None
    assert live.rays == plugged.rays
    assert live.plug.switches == plugged.plug.switches
    for region, sim, source in regions:
        given, expected = live.hull_field_for(sim), region_hull_field(region, source)
        assert given is not None
        assert expected is not None
        assert np.array_equal(np.asarray(given.floors), np.asarray(expected.floors))
        assert np.array_equal(np.asarray(given.origin), np.asarray(expected.origin))


def _mesh(source: RegionSource) -> CollisionMesh:
    assert source.mesh is not None
    return source.mesh


class _Run(NamedTuple):
    """One finished level-1 training run over a pinned level 0."""

    spec: Level0Spec
    live: LiveLevel0
    params_before: bytes
    fields: list[int]  # the map of each hull field an environment asked for, by id
    result: Any
    folder: Path


LEVEL1 = _config(0, opponents="goals", area_rows=6)
TRAINING = Level1TrainConfig(
    seed=5, iterations=1, episodes_per_iteration=2, checkpoint_every=1, league=LeagueConfig(pool_size=2)
)


def _train(
    regions: list[tuple[Region, SimMap, RegionSource]], run: Path, level0: LiveLevel0 | None, *, resume: bool = False
) -> Any:
    tables = {id(sim): explosives.build_tables(sim, _mesh(source)) for _, sim, source in regions}
    sims = [sim for _, sim, _ in regions]
    return train(sims, LEVEL1, TRAINING, run, tables_for=lambda sim: tables[id(sim)], level0=level0, resume=resume)


@pytest.fixture(scope="module")
def regions() -> list[tuple[Region, SimMap, RegionSource]]:
    return _regions()


@pytest.fixture(scope="module")
def pinned_run(tmp_path_factory: pytest.TempPathFactory, regions: list[tuple[Region, SimMap, RegionSource]]) -> _Run:
    """The run the tests below read. A test that writes to its folder works on a copy."""
    root = tmp_path_factory.mktemp("pinned")
    spec = _checkpoint(root / "east", 1.0, False)
    live = level1run.live_level0(pinned_plug(pin_level0(spec)), regions)
    assert live is not None
    given, fields = live.hull_field_for, []

    def field_for(sim: SimMap) -> Any:
        fields.append(id(sim))
        return given(sim)

    before = serialization.to_bytes(live.plug.params)
    result = _train(regions, root / "run", live._replace(hull_field_for=field_for))
    return _Run(spec, live, before, fields, result, root / "run")


def test_a_level1_training_run_plays_every_game_with_the_pinned_level0(
    pinned_run: _Run, regions: list[tuple[Region, SimMap, RegionSource]]
) -> None:
    # Each environment is built over level 0: the one that sizes the initial weights and both seatings of the
    # league's setup.
    assert len(pinned_run.fields) == 3
    assert {id(sim) for _, sim, _ in regions} >= set(pinned_run.fields)
    assert pinned_run.result.episodes
    # Level 1 trained; the level-0 parameters it played over did not move.
    assert serialization.to_bytes(pinned_run.live.plug.params) == pinned_run.params_before


def test_a_run_records_its_pinned_level0_and_does_not_resume_over_another(
    tmp_path: Path, pinned_run: _Run, regions: list[tuple[Region, SimMap, RegionSource]]
) -> None:
    path = pinned_run.spec.path
    assert path is not None
    west = level1run.live_level0(_pinned(tmp_path / "west", -1.0), regions)
    run = tmp_path / "run"
    shutil.copytree(pinned_run.folder, run)
    recorded = {"source": "checkpoint", "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    checkpoints = sorted((run / "checkpoints").glob("*.msgpack"))
    assert {p.name for p in checkpoints} == {"level1-00001.msgpack"}
    for checkpoint in checkpoints:
        assert checkpoint_level0(checkpoint) == recorded, checkpoint
    with pytest.raises(Level1InputError, match=r"trained over level-0 checkpoint .*east.*, not level-0 checkpoint"):
        _train(regions, run, west, resume=True)
    with pytest.raises(Level1InputError, match="not the scripted level 0"):
        _train(regions, run, None, resume=True)
    _train(regions, run, pinned_run.live, resume=True)


def test_a_level1_checkpoint_fingerprint_holds_the_fingerprint_of_its_pinned_level0(
    tmp_path: Path, pinned_run: _Run, regions: list[tuple[Region, SimMap, RegionSource]]
) -> None:
    assert pinned_run.spec.path is not None
    _train(regions, tmp_path / "scripted", None)
    pinned = fingerprint.read_sidecar(pinned_run.spec.path)
    for run, expected in ((pinned_run.folder, pinned), (tmp_path / "scripted", "scripted")):
        paths = sorted((run / "checkpoints").glob("*.msgpack"))
        assert paths
        for path in paths:
            assert (fingerprint.read_sidecar(path) or {})["models"]["level0"] == expected, path
