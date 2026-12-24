"""`level1hearing` against the same hearing by hand in NumPy (`hearing_by_hand`)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level1hearing
from mapgen.sim.breakage import break_range
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import KINDS, PENDING
from mapgen.sim.hullfield import build_field
from mapgen.sim.jaxbatch import peek, round_keys
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Env
from mapgen.sim.sightfield import grid_of
from tests.sim.hearing_by_hand import HearingByHand
from tests.sim.test_hull_clip import _box_mesh
from tests.sim.test_level1env import LEVEL1, _config, _region_map, _tables
from tests.sim.test_live_grenades import _own

_WINDOWS = 6


class _Breakables:
    """The fields of `breakage.Breakables` that the hearing reads, for one map."""

    def __init__(self, centres: Any) -> None:
        self.centre = jnp.asarray(centres, jnp.float32)[None]
        self.window = jnp.asarray([[True] * (_WINDOWS - 1) + [False]])
        self.glass = jnp.ones((1, _WINDOWS), bool)
        self.health = jnp.full((1, _WINDOWS), 50.0, jnp.float32)


def _env(wall: bool) -> Level1Env:
    """Live grenades, launchers, charges and voice lines, with habits that differ between the players."""
    features = LEVEL1[1].stage.features
    features = replace(features, explosives=replace(features.explosives, launcher=True, c4=True))
    config = replace(
        _config(1, live_grenades=True, voice_lines=True), stage=replace(LEVEL1[1].stage, features=features)
    )
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables())
    if wall:
        x, y, z = (float(v) for v in peek(env.batch.state, "positions")[0, 0])
        boxes: list[tuple[float, ...]] = [
            (x - 900.0, y - 900.0, z - 20.0, x + 900.0, y + 900.0, z),
            (x - 60.0, y - 400.0, z, x - 40.0, y + 400.0, z + 120.0),
        ]
        around = np.array([x - 800.0, y - 800.0, x + 800.0, y + 800.0])
        env.batch._sight_grid = grid_of(build_field(_box_mesh(boxes), around, (z - 100.0, z + 256.0)))
    return env


def _disturb(env: Level1Env, rng: np.random.Generator, near: Any) -> None:
    """Another moment: bots elsewhere, some dead, deaf or reloading, and commands of every kind in every state."""
    state, tick = env.batch.state, int(env.batch.tick)
    shape = peek(state, "alive").shape
    state["positions"] = (near + rng.uniform(-400.0, 400.0, (*shape, 3)) * (1.0, 1.0, 0.0)).astype(np.float32)
    areas = len(env.sim_map.areas)
    state["area_index"] = rng.integers(0, areas, shape).astype(np.int32)
    state["alive"] = rng.random(shape) < 0.85
    state["reloading"] = rng.random(shape) < 0.3
    deaf = rng.random(shape) < 0.3
    state["deaf_start"] = np.where(deaf, tick - 5, peek(state, "deaf_start")).astype(np.int32)
    state["deaf_end"] = np.where(deaf, tick + 40, peek(state, "deaf_end")).astype(np.int32)
    state["deaf_share"] = np.where(deaf, rng.random(shape), peek(state, "deaf_share")).astype(np.float32)
    state["sight_key"] = jnp.asarray(round_keys(int(rng.integers(1 << 30)), 0, shape[0]))
    env.death_counts = env.death_counts + (rng.random(shape) < 0.1).astype(np.int32)
    env.batch.hook_state[0]["perceived.view_yaw"] = rng.uniform(-np.pi, np.pi, shape).astype(np.float32)
    own = _own(env)
    slots = own["command_kind"].shape

    def draw(name: str, value: Any) -> None:
        own[name] = np.asarray(value).astype(np.asarray(own[name]).dtype)

    def near_places(count: tuple[int, ...]) -> Any:
        return near + rng.uniform(-400.0, 400.0, (*count, 3)) * (1.0, 1.0, 0.0)

    draw("command_kind", rng.integers(0, len(KINDS), slots))
    state_of = rng.integers(-1, 3, slots)
    draw("command_state", state_of)
    draw("command_agent", rng.integers(0, shape[1], slots))
    draw("command_target", rng.integers(0, areas, slots))
    draw("command_tick", tick - rng.integers(0, 30, slots))
    # A command that waits to go off does so after this tick. (One that did not would be a round both in flight and at
    # its stop: two rows at one place, whose order is the rounding's.)
    draw(
        "blast_tick",
        np.where(state_of == PENDING, tick + rng.integers(1, 40, slots), tick - rng.integers(0, 10, slots)),
    )
    # A third of the commands leaves the hand, and so lands or is fired, in this tick.
    now = rng.random(slots) < 0.33
    draw("land_release", np.where(now, tick, tick - rng.integers(1, 30, slots)))
    draw("land_air", np.where(now, 0.0, rng.uniform(0.0, 1.0, slots)))
    draw("land_late", rng.integers(0, 3, slots))
    for name in ("land_point", "launch_origin", "launch_point"):
        draw(name, near_places(slots))
    draw("launch_armed", rng.random(slots) < 0.5)
    if "local" in own:
        draw("local", rng.random(slots) < 0.2)
        draw("drop_tick", np.where(rng.random(slots) < 0.5, tick, -1))
        draw("drop_at", near_places(slots))
        draw("drop_area", rng.integers(0, areas, slots))
    charges = own["charge_state"].shape
    draw("charge_state", rng.integers(0, 3, charges))
    draw("charge_at", near_places(charges))
    draw("charge_area", rng.integers(0, areas, charges))


@pytest.mark.parametrize("wall", [False, True])
def test_the_hearing_on_the_device_is_that_of_the_host(wall: bool) -> None:
    """Ids, flags and ticks are equal; numbers differ by the rounding of 32 bits alone."""
    env = _env(wall)
    rng = np.random.default_rng(7)
    near = np.array(peek(env.batch.state, "positions")[:1, :1])
    rounds, agents = peek(env.batch.state, "alive").shape
    # Windows that break, which the map of the fixture has none of.
    broken = _Breakables(near[0, 0] + rng.uniform(-500.0, 500.0, (_WINDOWS, 3)) * (1.0, 1.0, 0.0))
    env.__dict__["_hearing_rules"] = env._hearing_rules._replace(broken=break_range())
    env.__dict__["_hearing_map"] = env._hearing_map._replace(
        windows=(broken.centre[0], broken.window[0] & broken.glass[0], broken.health[0])
    )
    env.batch.state["breaking_taken"] = np.zeros((rounds, _WINDOWS), np.float32)
    env.remembers = {
        **env.remembers,
        **level1hearing.setup(
            rounds,
            agents,
            commands=_own(env)["command_kind"].shape[1],
            windows=_WINDOWS,
            voice=True,
            seed=env.seed,
        ),
    }
    hand = HearingByHand(env)
    hand.breaking = broken
    worst: dict[str, float] = {}
    seen: set[str] = set()
    for step in range(60):
        env.batch.tick += int(rng.integers(1, round(2.0 / TICK)))
        _disturb(env, rng, near)
        taken = np.array(peek(env.batch.state, "breaking_taken"))
        taken[rng.random(taken.shape) < 0.05] = 100.0
        env.batch.state["breaking_taken"] = taken
        # Every seventh tick is played twice, as a record at one tick replaces the one before.
        for _ in range(2 if step % 7 == 0 else 1):
            hand.hear()
            env._hear()
        assert np.array_equal(np.asarray(env.remembers["heard.landing"]), hand._landing_heard), step
        for team in (LEARNER_TEAM, OPPONENT_TEAM):
            players = env._team_players(team)
            want, got = hand.grenade_reading(players), env._grenade_reading(players)
            # The rows of what lies somewhere have no host twin (`test_level1known`).
            assert want.keys() <= got.keys()
            for name, by_hand in want.items():
                have, value = np.asarray(got[name]), np.asarray(by_hand)
                assert have.shape == value.shape, name
                assert have.dtype == value.dtype, name
                if have.dtype.kind == "f":
                    gap = float(np.abs(have - value).max(initial=0.0))
                    worst[name] = max(worst.get(name, 0.0), gap)
                    assert gap <= 1e-3 + 1e-5 * float(np.abs(value).max(initial=0.0)), (step, team, name)
                else:
                    assert np.array_equal(have, value), (step, team, name)
                if value.any():
                    seen.add(name)
    print("largest differences:", {k: f"{v:.2g}" for k, v in sorted(worst.items())})
    assert seen >= set(want), set(want) - seen
