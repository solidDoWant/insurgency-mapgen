"""The supply points that players earn: the assist, the payment and what a choice of kits may spend. The numbers are
those of the game's server library (ledger row `round.supply`)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import kit_draw, supply
from mapgen.sim.constants import TICK
from mapgen.sim.level2commanders import SECOND_TICKS, play_whole
from mapgen.sim.level2kits import KitCommander
from mapgen.sim.settings import ROUND_SERVER, GameSettings, sample_settings
from tests.sim.test_level2_kit_choice import CONFIG, _commander, _env, _names, _policy

# Player 0 is the victim, 1 its mate, the others are its enemies.
TEAM = jnp.asarray([3, 3, 2, 2, 2, 2, 2, 2])
COUNT = len(TEAM)
VICTIM, MATE, KILLER, A, B, C, D, E = range(COUNT)
SECOND = round(1 / TICK)


def _core() -> dict[str, Any]:
    return {
        "alive": jnp.ones(COUNT, bool),
        "supply_dealt": jnp.zeros((COUNT, COUNT)),
        "supply_hit_at": jnp.full((COUNT, COUNT), -1, jnp.int32),
        "supply_killer": jnp.full(COUNT, -1, jnp.int32),
        "supply_lit_by": jnp.full(COUNT, -1, jnp.int32),
        "supply_score": jnp.zeros(COUNT, jnp.int32),
        "supply_captures": jnp.zeros(COUNT, jnp.int32),
        "supply_cache": jnp.zeros(COUNT),
    }


def _scores(*hits: tuple[int, int, float], killer: int = KILLER, died: float = 30.0, alone: bool = False) -> list[int]:
    """The kills and assists of each player after the `hits` on the victim (who, at which second, how much damage) and
    its death by `killer`."""
    core = _core()
    is_victim = jnp.arange(COUNT) == VICTIM
    for who, second, damage in hits:
        bill = supply.note(supply.owed(core), who, jnp.where(is_victim, damage, 0.0), jnp.zeros(COUNT, bool))
        core = supply.hit(core, TEAM, bill, jnp.int32(second * SECOND))
    bill = supply.note(supply.owed(core), killer, jnp.where(is_victim, 5.0, 0.0), is_victim, alone=alone)
    return supply.hit(core, TEAM, bill, jnp.int32(round(died * SECOND)))["supply_score"].tolist()


def _of(*who: int) -> list[int]:
    return [int(i in who) for i in range(COUNT)]


@pytest.mark.parametrize(
    ("hits", "options", "scored"),
    [
        pytest.param([], {}, (KILLER,), id="no helper"),
        pytest.param([(A, 28, 20.0), (B, 27, 30.0)], {}, (KILLER, B), id="the most damage, not the last hit"),
        pytest.param([(A, 20, 20.0), (B, 27, 30.0), (A, 28, 20.0)], {}, (KILLER, A), id="all hits of one count"),
        pytest.param([(A, 27, 20.0), (B, 28, 20.0)], {}, (KILLER, B), id="of equal ones the later"),
        pytest.param([(A, 5, 90.0)], {}, (KILLER, A), id="25 s old"),
        pytest.param([(A, 5, 90.0)], {"died": 30.0 + TICK}, (KILLER,), id="over 25 s old"),
        pytest.param([(MATE, 28, 90.0)], {}, (KILLER,), id="a teammate of the victim is no helper"),
        pytest.param([(KILLER, 28, 90.0), (A, 28, 1.0)], {}, (KILLER, A), id="the killer is no helper"),
        pytest.param([(A, 28, 9.0)], {"killer": MATE}, (A,), id="killed by its mate"),
        pytest.param([(A, 28, 9.0)], {"killer": VICTIM}, (), id="killed by itself"),
        pytest.param([(A, 28, 9.0)], {"killer": -1}, (), id="killed by nobody"),
        pytest.param([(A, 28, 9.0)], {"alone": True}, (KILLER,), id="a dropped grenade"),
        # The killer is the fifth attacker, so the first one is forgotten.
        pytest.param([(A, 20, 90.0), (B, 21, 9.0), (C, 22, 8.0), (D, 23, 7.0)], {}, (KILLER, B), id="the four latest"),
        pytest.param(
            [(A, 20, 90.0), (B, 21, 9.0), (C, 22, 8.0), (D, 23, 7.0), (E, 24, 6.0), (A, 25, 1.0)],
            {},
            (KILLER, D),
            id="a forgotten one starts again",
        ),
    ],
)
def test_the_assist_is_the_games(hits: list[Any], options: dict[str, Any], scored: tuple[int, ...]) -> None:
    assert _scores(*hits, **options) == _of(*scored)


@pytest.mark.parametrize(
    ("base", "score", "captures", "changed", "now"),
    [
        (120, 50, 9, {}, 120),  # the owner's servers: the start is over the maximum
        (10, 4, 0, {}, 10),
        (10, 5, 0, {}, 11),
        (10, 14, 3, {}, 15),
        (28, 14, 3, {}, 30),
        (10, 14, 3, {"supply_gain": False}, 10),
        (10, 14, 3, {"supply_kill_threshold": 7, "supply_kill_amount": 2, "supply_capture_amount": 0}, 14),
        (10, 100, 40, {"supply_token_max": 45}, 45),
    ],
)
def test_the_points_are_those_of_the_games_settings(
    base: int, score: int, captures: int, changed: dict[str, Any], now: int
) -> None:
    played = replace(GameSettings(), **changed)
    assert int(supply.points(jnp.int32(base), jnp.int32(score), jnp.int32(captures), supply.rules(played))) == now
    assert now in supply.most_points(np.asarray([base]), played)


def test_a_dropped_grenade_belongs_to_the_killer_of_its_holder_where_it_hurts_the_holders_mates() -> None:
    core = {**_core(), "supply_killer": jnp.full(COUNT, -1, jnp.int32).at[VICTIM].set(KILLER)}
    owner, other = supply.grenade_owner(core, TEAM, VICTIM, jnp.bool_(True))
    assert owner.tolist() == [KILLER, KILLER] + [VICTIM] * 6
    assert other.tolist() == [True, True] + [False] * 6
    assert supply.grenade_owner(core, TEAM, VICTIM, jnp.bool_(False))[0].tolist() == [VICTIM] * COUNT


def test_a_cache_pays_its_destroyer_and_the_best_helper() -> None:
    core = supply.cache_gone(
        _core(), jnp.bool_(False), 0, jnp.zeros(COUNT).at[A].set(5.0).at[B].set(9.0).at[C].set(20.0)
    )
    core = supply.cache_gone(core, jnp.bool_(True), C, jnp.zeros(COUNT))
    assert core["supply_captures"].tolist() == _of(B, C)
    assert not core["supply_cache"].any()


@pytest.mark.drawn_server
def test_training_keeps_the_games_values_in_half_of_the_episodes() -> None:
    drawn = [sample_settings(seed) for seed in range(400)]
    for name, values in {
        "supply_token_max": range(15, 46),
        "supply_kill_threshold": range(3, 8),
        "supply_kill_amount": range(3),
        "supply_capture_amount": range(3),
    }.items():
        found = [getattr(d, name) for d in drawn]
        assert set(found) == set(values)
        kept = np.mean([f == getattr(ROUND_SERVER, name) for f in found])
        # Half of them, and the share of the range's draws that hits the value too.
        assert kept == pytest.approx(0.5 + 0.5 / len(values), abs=0.08)


def test_a_choice_of_kits_may_spend_what_the_bot_earned() -> None:
    env = _env(replace(CONFIG, kit_budget=20))
    choose = _policy(env)
    asked: list[Any] = []

    def kits(request: Any) -> Any:
        asked.append(request)
        return choose(request)

    commander = KitCommander(lambda _: env.standing_orders(), kits)
    env.step(commander)
    assert (asked[0].budget == 20).all()
    state = env.batch.state
    state["supply_score"] = np.array(state["supply_score"])
    state["supply_score"][:, 0] = 11
    state["alive"] = np.array(state["alive"])
    state["alive"][:, 0] = False
    env.step(commander)
    assert asked[1].ask[:, 0].all()
    drawn = env.settings
    earned = 11 // drawn.supply_kill_threshold * drawn.supply_kill_amount
    assert earned > 0
    assert drawn.supply_token_max >= 20 + earned
    assert (asked[1].budget[:, 0] == 20 + earned).all()
    assert (asked[1].budget[:, 1:] == 20).all()


def test_the_kills_of_a_played_round_are_counted() -> None:
    env = _env()
    play_whole(env, _commander(env, _names()[1]), count=60 * SECOND_TICKS)
    state = env.batch.state
    thrown = next(own for own in env.batch.hook_state if "blast_kills" in own)
    engaged = next(own for own in env.batch.hook_state if "killer" in own and "kills" in own)
    kills, score = np.asarray(engaged["kills"]), np.asarray(state["supply_score"])
    assert kills.sum() > 0
    assert (score >= kills).all()
    # At most one assist for each kill.
    assert (score.sum(axis=1) <= 2 * (kills.sum(axis=1) + np.asarray(thrown["blast_kills"]))).all()
    assert (np.asarray(state["supply_dealt"]) > 0).any()


@pytest.mark.parametrize("most", [15, 30, 45])
def test_in_half_of_the_drawn_rounds_points_can_be_earned(most: int) -> None:
    rounds = [kit_draw.draw_budgets(np.random.default_rng(seed), None, most) for seed in range(8000)]
    assert all(first == second for first, second in rounds)
    points = np.array([first for first, _ in rounds])
    under = points < most
    assert abs(under.mean() - 0.5) < 0.02
    # No start is left out: the two halves together still run from 2 to 200.
    assert set(points[under]) == set(range(kit_draw.BUDGET_RANGE[0], most))
    assert points[~under].min() == most
    assert (points.min(), points.max()) == kit_draw.BUDGET_RANGE
