"""A simulated stock bot fires at one attacker, as the game's own bot did in the engine runs of `stock_fire.*`.

The simulated bot differs from the game's in some cells, for a reason nobody knows yet (ledger row `stock_bot.aim`).
`KNOWN_GAPS` holds their size. A gap that closes, that changes its side or that grows fails here, as a new one does."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level2env
from mapgen.sim.constants import TICK
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.kits import kit_guns
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env, scripted_commander
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from tests.sim.support import with_rays_like_nav

ROUNDS = 128
WATCH = 10.0
# The game's bot fired one magazine at most in a try, and the simulated bot reloads and fires on.
MAGAZINE = 30
# (light, units): the simulated bot's hits for each shot over those of the game's bot, measured over 256 tries.
KNOWN_GAPS = {("dark", 300): 1.29, ("bright", 1000): 0.58}
GOLDEN = Path("tests/fixtures/engine_golden.json")


def _two_errors(hits: np.ndarray[Any, Any], shots: np.ndarray[Any, Any]) -> float:
    """Two standard errors of the hits for each shot over the tries, as the golden values have them: the shots of one
    try are not independent."""
    off, tries = hits - hits.sum() / shots.sum() * shots, len(shots)
    return float(2.0 * np.sqrt((off**2).sum() / (tries * (tries - 1))) / shots.mean())


def _line(distance: float, light: float) -> SimMap:
    """The bot and the attacker on ground with nav light `light`, `distance` apart with a free line."""

    def area(number: int, x: float) -> SimArea:
        corners = ((x - 40, -40.0, 0.0), (x + 40, -40.0, 0.0), (x + 40, 40.0, 0.0), (x - 40, 40.0, 0.0))
        return SimArea(number, (x, 0.0, 0.0), 0, corners, None, corner_light=(light, light, light, light))

    seconds = distance / 220
    stage = SimStage(
        0,
        SimObjective("capture_zone", (0.0, 0.0, 0.0), (1,)),
        SimZone("a", 2, ((distance, 0.0, 0.0),), (2,)),
        SimZone("d", 3, ((0.0, 0.0, 0.0),), (1,)),
    )
    edges = (SimEdge(1, 2, distance, seconds, "walk"), SimEdge(2, 1, distance, seconds, "walk"))
    sees = visibility_matrix([1, 2], {1: [2], 2: [1]})
    return with_rays_like_nav(SimMap("line", 2, (area(1, 0.0), area(2, distance)), edges, sees, (stage,)))


@pytest.mark.parametrize("light", ["bright", "dark"])
@pytest.mark.parametrize("distance", [300, 1000, 2500])
def test_a_stock_bot_hits_as_often_as_the_games_bot_outside_the_known_gaps(
    monkeypatch: pytest.MonkeyPatch, distance: int, light: str
) -> None:
    rows = {v["name"]: v for v in json.loads(GOLDEN.read_text())["values"]}
    golden = rows[f"stock_fire.{light}.{distance}.hits_per_shot"]
    monkeypatch.setattr(level2env, "defender_weapons", lambda count: ["weapon_aks74u"] * count)
    config = Level2Config(
        stage=LEVEL2_STAGES[1], attackers=1, defenders=1, rounds=ROUNDS, stock_defenders=True, time_limit=60.0
    )
    env = Level2Env(_line(float(distance), float(light == "bright")), config, 5)
    batch = env.batch
    engagement = next(i for i, hook in enumerate(batch.hooks) if isinstance(hook, JaxEngagement))
    # The attacker outlives every hit, has no rounds and stays where it is.
    batch.state["health"] = np.full_like(np.asarray(batch.state["health"]), 1e6)
    places = np.asarray(batch.state["positions"]).copy()
    health = np.asarray(batch.state["health"])[:, 0]
    env.play(scripted_commander(env.sim_map), seconds=1 / 64)
    # The game's bot had its gun in hand when it saw the attacker.
    guns = batch.hook_state[engagement]
    guns["gun_wait"] = np.zeros_like(np.asarray(guns["gun_wait"]))
    guns["gun_racked"] = np.ones_like(np.asarray(guns["gun_racked"]))
    fired, shots, hits = (np.zeros(ROUNDS, dtype=int) for _ in range(3))
    punch = np.zeros(2)
    for _ in range(round(WATCH / TICK)):
        guns = batch.hook_state[engagement]
        for name in ("gun_clip", "gun_estimate"):
            rounds = np.array(guns[name])
            rounds[:, 0] = 0
            guns[name] = rounds
        batch.state["positions"] = places.copy()
        # Nor does the attacker's spawn protect it.
        batch.state["protected"] = np.zeros_like(np.asarray(batch.state["protected"]))
        batch.step()
        now = np.asarray(batch.state["health"])[:, 0]
        counts = fired < MAGAZINE
        leave = np.asarray(batch.hook_state[engagement]["gun_shots"])[:, 1]
        fired += leave
        hits += (health - now > 0.5) & counts
        health = now
        shots += np.where(counts, leave, 0)
        punch = np.maximum(punch, np.asarray(batch.state["aim_punch"]).max(axis=0))
    assert shots.sum() > 25 * ROUNDS
    rate, game = hits.sum() / shots.sum(), golden["expected"]
    agrees = abs(rate - game) <= golden["tolerance"]
    known = KNOWN_GAPS.get((light, distance))
    if known is None:
        assert agrees, (rate, game, golden["tolerance"])
    else:
        assert not agrees, f"the gap is closed ({rate} against {game}): take it off the list"
        assert (rate > game) == (known > 1.0), (rate, game)
        worse = (rate / game - known) * (1.0 if known > 1.0 else -1.0)
        assert worse <= _two_errors(hits, shots) / game, (rate / game, known)
    # Only the stock bot's bullets climb.
    assert punch[0] == 0.0
    assert punch[1] > 2.0


def test_the_aim_of_a_stock_bot_climbs_with_the_gun_in_its_hand() -> None:
    def climb(guns: tuple[str, str], row: int) -> float:
        """The aim punch of a bot with these two guns after one round of the gun of catalogue row `row`."""
        first, second = guns
        engagement = JaxEngagement(
            ["rifle"],
            guns=kit_guns([first]),
            bullet_weapons=[first],
            secondaries=kit_guns([second]),
            secondary_weapons=[second],
            aim_punch=[True],
        )
        own = {name: value[0] for name, value in engagement._punch_state(1, 1).items()}
        core = {"alive": jnp.ones(1, bool), "shots_fired": jnp.ones(1, jnp.int32), "gun_row": jnp.asarray([row])}
        return float(engagement._punch(core, own, {}, jax.random.key(0))["aim_punch"][0])

    smg, machine_gun = (climb(("weapon_mp5", "weapon_rpk"), row) for row in (0, 1))
    assert smg != pytest.approx(machine_gun, rel=0.05)
    assert climb(("weapon_rpk", "weapon_mp5"), 0) == pytest.approx(machine_gun)
