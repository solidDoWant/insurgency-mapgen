"""Enemy players block each other in the nav-edge mover; teammates and floors do not."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.hullfield import HULL_HALF_WIDTH
from mapgen.sim.jaxbatch import JaxBatch
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

WIDTH = 2 * HULL_HALF_WIDTH
STEPS = 400


def _walk(
    routes: Sequence[tuple[int, int, tuple[int, ...]]],
    *,
    block: bool,
    steps: int = STEPS,
    start: Callable[[JaxBatch], None] | None = None,
) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
    """The positions (steps x agents x 3) of agents `(team, _, route)` walking their routes in one round."""
    agents = [AgentSpec(team, (route,)) for team, _, route in routes]
    batch = JaxBatch(
        corridor_map(), agents, seed=3, rounds=1, time_limit=120.0, ends_on_arrival=False, block_enemies=block
    )
    if start is not None:
        start(batch)
    frames = []
    for _ in range(steps):
        batch.step()
        frames.append(batch.positions[0].copy())
    return np.stack(frames)


def _gaps(frames: np.ndarray[tuple[int, ...], np.dtype[np.float32]], a: int, b: int) -> np.ndarray[Any, Any]:
    return np.asarray(np.linalg.norm(frames[:, a, :2] - frames[:, b, :2], axis=-1))


HEAD_ON = [(ATTACK, 0, (1, 10)), (DEFEND, 0, (10, 1))]


def test_enemies_walking_at_each_other_on_one_corridor_stop_at_contact_and_never_swap_sides() -> None:
    frames = _walk(HEAD_ON, block=True)
    assert (frames[:, 0, 0] < frames[:, 1, 0]).all()
    gaps = _gaps(frames, 0, 1)
    assert gaps.min() >= WIDTH
    assert gaps[-1] < WIDTH + 3.0  # stopped at the contact point, not far short of it


def test_without_the_switch_enemies_walk_through_each_other() -> None:
    frames = _walk(HEAD_ON, block=False)
    assert _gaps(frames, 0, 1).min() < WIDTH
    assert frames[-1, 0, 0] > frames[-1, 1, 0]


def test_enemies_arriving_at_one_node_from_different_edges_do_not_overlap() -> None:
    frames = _walk([(ATTACK, 0, (1, 2)), (DEFEND, 0, (3, 2))], block=True)
    assert _gaps(frames, 0, 1).min() >= WIDTH


def test_teammates_pass_through_each_other() -> None:
    frames = _walk([(ATTACK, 0, (1, 10)), (ATTACK, 0, (10, 1))], block=True)
    assert _gaps(frames, 0, 1).min() < WIDTH
    assert frames[-1, 0, 0] > frames[-1, 1, 0]


def test_a_teammate_behind_an_enemy_does_not_let_the_other_enemy_through() -> None:
    frames = _walk([(ATTACK, 0, (1, 10)), (DEFEND, 0, (10, 1)), (ATTACK, 0, (1, 10))], block=True)
    assert (frames[:, 0, 0] < frames[:, 1, 0]).all()
    assert _gaps(frames, 0, 1).min() >= WIDTH


def test_enemies_far_apart_move_exactly_as_with_the_switch_off() -> None:
    far = [(ATTACK, 0, (1, 3)), (DEFEND, 0, (10, 8))]
    assert np.array_equal(_walk(far, block=True, steps=100), _walk(far, block=False, steps=100))


@pytest.mark.parametrize("block", [True, False])
def test_the_same_seed_gives_the_same_bytes_twice(block: bool) -> None:
    assert _walk(HEAD_ON, block=block, steps=150).tobytes() == _walk(HEAD_ON, block=block, steps=150).tobytes()


def _partway(*seconds: float) -> Callable[[JaxBatch], None]:
    """Put each agent that many seconds along its first edge."""

    def start(batch: JaxBatch) -> None:
        state = dict(batch.state)
        state["progress"] = np.array([seconds], dtype=np.float32)
        batch.state = batch._host(batch._jit_place(state))

    return start


# The attacker 10 units west of the defender, on edges that lead through each other.
_stand_close = _partway(0.0909, 0.318)


def test_enemies_that_start_overlapping_cannot_swap_sides() -> None:
    routes = [(ATTACK, 0, (5, 10)), (DEFEND, 0, (6, 1))]
    frames = _walk(routes, block=True, steps=80, start=_stand_close)
    assert _gaps(frames, 0, 1)[0] < WIDTH
    assert (frames[:, 0, 0] < frames[:, 1, 0]).all()
    assert (np.diff(_gaps(frames, 0, 1)) >= -1e-4).all()
    swapped = _walk(routes, block=False, steps=80, start=_stand_close)
    assert swapped[-1, 0, 0] > swapped[-1, 1, 0]


def test_an_enemy_walks_through_a_player_standing_in_its_own_spawn_zone() -> None:
    # Area 10 is the defenders' spawn zone on every stage of the corridor map.
    frames = _walk([(ATTACK, 0, (8, 10)), (DEFEND, 0, (10,))], block=True, steps=150)
    assert _gaps(frames, 0, 1).min() < 1.0


def test_an_enemy_is_stopped_by_the_same_player_standing_outside_its_spawn_zone() -> None:
    frames = _walk([(ATTACK, 0, (3, 7)), (DEFEND, 0, (5,))], block=True, steps=200)
    assert _gaps(frames, 0, 1).min() >= WIDTH
    assert frames[-1, 0, 0] < frames[-1, 1, 0]


def test_enemies_that_start_overlapping_can_walk_apart() -> None:
    routes = [(ATTACK, 0, (5, 10)), (DEFEND, 0, (5,))]
    frames = _walk(routes, block=True, steps=80, start=_partway(0.02, 0.0))
    gaps = _gaps(frames, 0, 1)
    assert gaps[0] < WIDTH
    assert gaps[-1] > 4 * WIDTH


def _dead_defender_partway(batch: JaxBatch) -> None:
    state = dict(batch.state)
    state["progress"] = np.array([[0.0, 0.2]], dtype=np.float32)
    alive = np.array(state["alive"])
    alive[0, 1] = False
    state["alive"] = alive
    batch.state = batch._host(batch._jit_place(state))


def test_a_corpse_stays_where_it_fell_while_an_enemy_walks_into_it() -> None:
    # The corpse's own edge leads away from the attacker, so it could slide out of the way if it were moved.
    routes = [(ATTACK, 0, (8, 1)), (DEFEND, 0, (6, 1))]
    frames = _walk(routes, block=True, steps=60, start=_dead_defender_partway)
    assert (frames[:, 1] == frames[0, 1]).all()
    assert frames[-1, 0, 0] < frames[0, 1, 0]
