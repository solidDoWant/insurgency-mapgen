"""Where a player believes its teammates are: in sight, called out, or read off the tactical map."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.sim.areafeatures import FEATURES
from mapgen.sim.constants import TICK
from mapgen.sim.level1mates import SQUAD_SIZE, Callout, MatePlaces
from mapgen.sim.settings import PositionNoise
from mapgen.sim.skillknobs import TeamSkills
from tests.sim.test_level1env import _env
from tests.sim.test_live_grenades import _stand

TEAM = np.array([2, 2, 2, 3, 3])
ROUNDS = 2
NO_MAP = TeamSkills(map_period=0.0)
PERIOD, LOOK = 5.0, 1.0
MAP = TeamSkills(map_period=PERIOD, map_look=LOOK)


def _places(skills: TeamSkills, noise: PositionNoise | None = None, team: Any = TEAM) -> MatePlaces:
    return MatePlaces(ROUNDS, team, 7, skills, noise)


def _world(tick: int, count: int = 5) -> dict[str, Any]:
    """Everybody alive, each at its own place, moving 10 units a tick along x and seeing nobody."""
    place = np.zeros((ROUNDS, count, 3), np.float32)
    place[..., 0] = 10.0 * tick
    place[..., 1] = 100.0 * np.arange(count)
    velocity = np.zeros_like(place)
    velocity[..., 0] = 10.0 / TICK
    return {
        "alive": np.ones((ROUNDS, count), bool),
        "positions": place,
        "velocity": velocity,
        "sees_enemy": np.zeros((ROUNDS, count), bool),
    }


def _sight(reader: int, mate: int, count: int = 5) -> np.ndarray[Any, Any]:
    sees = np.zeros((ROUNDS, count, count), bool)
    sees[:, reader, mate] = True
    return sees


def _callout(tick: int, error: float = 50.0) -> Callout:
    world = _world(tick)
    place = np.broadcast_to(world["positions"][:, None], (ROUNDS, 5, 5, 3)) + error
    return Callout(tick, world["alive"], place, world["velocity"])


def test_a_teammate_in_sight_reads_where_it_is_now_and_the_rest_know_nothing() -> None:
    mates = _places(NO_MAP)
    for tick in range(3):
        mates.update(tick, **_world(tick), sees_mate=_sight(0, 1))
        assert np.array_equal(mates.place[:, 0, 1], _world(tick)["positions"][:, 1])
        assert np.array_equal(mates.velocity[:, 0, 1], _world(tick)["velocity"][:, 1])
        assert mates.in_sight[:, 0, 1].all()
    known = mates.tick >= 0
    assert known[:, 0, 1].all()
    assert known.sum() == ROUNDS


def test_a_teammate_in_sight_carries_the_error_of_a_seen_enemy() -> None:
    noise = PositionNoise(near=4.0, per_range=0.02)
    mates = _places(NO_MAP, noise)
    errors = []
    for tick in range(400):
        mates.update(tick, **_world(tick), sees_mate=_sight(0, 1))
        errors.append(mates.place[:, 0, 1] - _world(tick)["positions"][:, 1])
    expected = noise.near + noise.per_range * 100.0  # the two stand 100 units apart
    assert np.std(errors) == pytest.approx(expected, rel=0.1)
    assert mates.error[:, 0, 1] == pytest.approx(expected)


def test_out_of_sight_the_last_known_place_stays_until_the_next_callout() -> None:
    mates = _places(NO_MAP)
    mates.update(0, **_world(0), sees_mate=_sight(0, 1))
    mates.update(1, **_world(1))
    assert np.array_equal(mates.place[:, 0, 1], _world(0)["positions"][:, 1])
    assert (mates.tick[:, 0, 1] == 0).all()
    assert not mates.in_sight.any()
    mates.update(8, **_world(8), callout=_callout(5))
    assert np.array_equal(mates.place[:, 0, 1], _world(5)["positions"][:, 1] + 50.0)
    assert (mates.tick[:, 0, 1] == 5).all()
    assert (mates.error[:, 0, 1] == NO_MAP.mark_noise).all()
    # A callout reaches the teammates only, never the other team or the teller.
    assert np.array_equal(mates.tick[0] >= 0, (TEAM[:, None] == TEAM[None]) & ~np.eye(5, dtype=bool))


def test_a_callout_reaches_the_whole_team_at_any_distance_as_a_voice_does_on_our_server() -> None:
    golden = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())
    reads = {read["name"]: read["expected"] for read in golden["static_reads"]}
    assert reads["voice.heard_by"] == "own team"
    assert reads["voice.fades_with_distance_without_3d_voip"] == "no"
    mates = _places(NO_MAP)
    world = _world(8)
    world["positions"][..., 1] *= 200.0  # 20,000 units from one player to the next: past the 6,000 of a radio
    mates.update(8, **world, callout=_callout(5))
    assert np.array_equal(mates.tick[0] >= 0, (TEAM[:, None] == TEAM[None]) & ~np.eye(5, dtype=bool))


def test_an_old_callout_does_not_replace_a_newer_sighting() -> None:
    mates = _places(NO_MAP)
    mates.update(6, **_world(6), sees_mate=_sight(0, 1))
    mates.update(7, **_world(7), callout=_callout(2))
    assert np.array_equal(mates.place[:, 0, 1], _world(6)["positions"][:, 1])


def _reads(mates: MatePlaces, ticks: int, **changes: Any) -> np.ndarray[Any, Any]:
    """R x P x ticks: whether each player read the map at each tick (then its first teammate's place is that new)."""
    first = [int(np.flatnonzero(row)[0]) for row in mates.mates]
    out = []
    for tick in range(ticks):
        mates.update(tick, **{**_world(tick, len(first)), **changes})
        out.append(np.stack([mates.tick[:, i, j] == tick for i, j in enumerate(first)], axis=-1))
    return np.stack(out, axis=-1)


def test_a_look_at_the_map_gives_the_exact_places_and_comes_once_a_period_plus_the_look() -> None:
    mates = _places(MAP)
    reads = _reads(mates, 400)
    gaps = [np.diff(np.flatnonzero(row)) for row in reads.reshape(-1, 400)]
    assert {int(g) for row in gaps for g in row} == {round((PERIOD + LOOK) / TICK)}
    assert (mates.error == 0.0).all()
    assert (mates.velocity == 0.0).all()  # the map shows a place, no motion
    last = mates.tick[0, 0, 1]
    assert np.array_equal(mates.place[0, 0, 1], _world(int(last))["positions"][0, 1])


def test_a_player_that_sees_an_enemy_does_not_look_at_the_map() -> None:
    assert not _reads(_places(MAP), 200, sees_enemy=np.ones((ROUNDS, 5), bool)).any()


def test_a_dead_teammate_is_not_on_the_map() -> None:
    alive = np.ones((ROUNDS, 5), bool)
    alive[:, 1] = False
    mates = _places(MAP)
    _reads(mates, 200, alive=alive)
    assert (mates.tick[:, 0, 1] < 0).all()
    assert (mates.tick[:, 0, 2] >= 0).all()


@pytest.mark.parametrize("shows", ["squad", "team"])
def test_the_map_shows_the_squad_or_the_whole_team(shows: Any) -> None:
    team = np.full(SQUAD_SIZE + 1, 2)
    mates = _places(TeamSkills(map_period=PERIOD, map_look=LOOK, map_shows=shows), team=team)
    _reads(mates, 200)
    assert (mates.tick[:, 0, SQUAD_SIZE - 1] >= 0).all()
    assert (mates.tick[:, 0, SQUAD_SIZE] >= 0).all() == (shows == "team")


def test_the_map_shows_the_whole_team_by_default() -> None:
    """The game's map draws every living teammate; the squad changes only the colour."""
    mates = _places(TeamSkills(map_period=PERIOD, map_look=LOOK), team=np.full(SQUAD_SIZE + 1, 2))
    _reads(mates, 200)
    assert (mates.tick[:, 0, 1:] >= 0).all()


def test_the_area_rows_mark_where_the_bot_knows_its_teammates_to_be() -> None:
    env = _env(1, area_rows=6)
    centers = np.asarray([a.center for a in env.sim_map.areas], np.float32)
    ids = [a.id for a in env.sim_map.areas]
    here, first, second = 0, 1, 2

    def marked() -> set[int]:
        obs = env.observation()
        column = np.asarray(obs.area_features)[0, 0, :, FEATURES.index("mate_here")]
        return {int(i) for i in np.asarray(obs.area_ids)[0, 0][column == 1.0]}

    def told(area: int) -> None:
        """Learner 1 stands in `area`, and learner 0 learns of it now."""
        _stand(env, 1, centers[area], 0.0, area)
        alive, positions = (np.asarray(env.batch.state[k]) for k in ("alive", "positions"))
        sees = np.zeros((*alive.shape, alive.shape[1]), bool)
        sees[:, 0, 1] = True
        env.batch.tick += 1
        env._mates.update(
            env.batch.tick,
            alive=alive,
            positions=positions,
            velocity=np.zeros_like(positions),
            sees_enemy=np.zeros(alive.shape, bool),
            sees_mate=sees,
        )

    _stand(env, 0, centers[here], 0.0, here)
    assert marked() == set()
    told(first)
    assert marked() == {ids[first]}
    _stand(env, 1, centers[second], 0.0, second)  # out of sight, it walks on
    assert marked() == {ids[first]}
    told(second)
    assert marked() == {ids[second]}
    told(here)  # beside the bot
    assert marked() == {ids[here]}


def test_a_teammate_in_the_open_is_read_live_and_behind_a_wall_it_is_not() -> None:
    env = _env(1, team_skills=NO_MAP)
    env.step(None)
    sees = np.asarray(env.mate_sight(env.batch.state, env.batch.tick))[:, 0, 1]
    env._record(np.asarray(env.mate_sight(env.batch.state, env.batch.tick)))
    obs = env.observation()
    assert np.array_equal(np.asarray(obs.ally_in_sight)[:, 0, 1], sees)
    exact = np.asarray(obs.position)[:, 1] - np.asarray(obs.position)[:, 0]
    read = np.asarray(obs.ally_position)[:, 0, 1]
    assert np.allclose(read, np.where(sees[:, None], exact, 0.0), atol=1e-3)
