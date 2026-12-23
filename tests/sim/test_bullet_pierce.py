"""One round goes through bodies and hits several players, with the power left after each."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bullet_damage, bullet_hits, bullet_pierce, jaxstock
from mapgen.sim.jaxbullets import BulletHits

pytestmark = pytest.mark.xdist_group("heavy-sim-files")

STRONG = "weapon_m14"
WEAK = "weapon_ak74"


def _fire(weapon: str, *, switch: bool, side: float = 0.0) -> np.ndarray[Any, Any]:
    """The health lost by three agents when agent 0 fires one round at agent 1, with agent 2 `side` units to the side
    of the line, twice as far."""
    bullets = BulletHits([weapon] * 3, [0.1] * 3, aim_spread=[0.0] * 3)
    positions = jnp.asarray([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [200.0, side, 0.0]], jnp.float32)
    opponents = jnp.asarray([[False, True, True], [False] * 3, [False] * 3])
    lost, *_ = bullets.tick(
        key=jax.random.key(0),
        shots=jnp.asarray([1, 0, 0], jnp.int32),
        target=jnp.asarray([1, 0, 0], jnp.int32),
        distance=jnp.asarray([100.0, 1.0, 1.0]),
        stance=jnp.zeros(3, jnp.int32),
        aim_group=jnp.asarray(bullets.initial_aim(1, 3)[0]),
        spread_tan=jnp.zeros(3),
        positions=positions if switch else None,
        bodies=opponents if switch else None,
    )
    return np.asarray(lost)


def test_a_strong_round_hits_the_second_player_with_less_damage() -> None:
    lost = _fire(STRONG, switch=True)
    assert lost[1] > 0
    assert 0 < lost[2] < lost[1]


def test_a_body_does_not_stop_a_round_of_little_power() -> None:
    # Measured on the game server: some rounds of an AK-74 and of an M9 hurt the second of two players in line. Every
    # round here keeps the mean share.
    lost = _fire(WEAK, switch=True)
    assert 0 < lost[2] < lost[1]


@pytest.mark.parametrize(
    ("group", "side", "share"), [("chest", False, 0.13), ("chest", True, 0.7), ("leftarm", True, 0.9)]
)
def test_a_body_leaves_the_measured_share_of_the_damage(group: str, side: bool, share: float) -> None:
    found = bullet_pierce.body_share(jnp.asarray([bullet_damage.HIT_GROUPS.index(group)]), side)
    assert float(found[0]) == pytest.approx(share)


def test_a_player_off_the_line_is_not_hit() -> None:
    assert _fire(STRONG, switch=True, side=60.0)[2] == 0


def test_without_body_positions_a_round_hits_only_its_target() -> None:
    lost = _fire(STRONG, switch=False)
    assert lost[1] > 0
    assert lost[2] == 0


def test_the_first_body_takes_the_same_damage_with_and_without_body_positions() -> None:
    assert _fire(STRONG, switch=True)[1] == _fire(STRONG, switch=False)[1]


def test_the_chain_stops_after_the_hit_that_the_power_cannot_pay_for() -> None:
    # Power 700 flat, a use of 560 a hit: the first passes the round on with 140 left, the second takes it.
    flat = np.asarray([[0.0, 1000.0]]), np.asarray([[700.0, 700.0]])
    scale = np.asarray([[0.0, 1000.0]]), np.asarray([[1.0, 1.0]])
    factors = bullet_pierce.chain_factors(
        power_x=flat[0],
        power_y=flat[1],
        scale_x=scale[0],
        scale_y=scale[1],
        distance=jnp.asarray([[300.0, 100.0, 200.0]]),
        hit=jnp.asarray([[True, True, True]]),
        use=560.0,
    )
    # Taken nearest first: 100 passes, 200 gets 140 power and a use of 560: hit, stops, 300 is never reached.
    assert np.asarray(factors).tolist() == [[0.0, 1.0, 1.0]]


def test_the_bullet_model_gives_the_factors_of_the_shared_chain_for_two_bodies() -> None:
    table = bullet_pierce.pierce_table([STRONG])
    factors = np.asarray(
        bullet_pierce.chain_factors(
            power_x=jnp.asarray(table.power_x, jnp.float32),
            power_y=jnp.asarray(table.power_y, jnp.float32),
            scale_x=jnp.asarray(table.scale_x, jnp.float32),
            scale_y=jnp.asarray(table.scale_y, jnp.float32),
            distance=jnp.asarray([[100.0, 200.0]]),
            hit=jnp.asarray([[True, True]]),
            share=bullet_pierce.BODY_SHARE_FRONT,
        )
    )[0]
    lost = _fire(STRONG, switch=True)
    assert factors.tolist() == [1.0, pytest.approx(bullet_pierce.BODY_SHARE_FRONT)]
    # Both bodies are hit in the chest. The factor scales the whole damage of the round, before the cap at full health.
    table = bullet_hits.damage_table([STRONG])
    chest = table.factors[0, bullet_damage.HIT_GROUPS.index("chest")]
    whole = np.interp(200.0, table.distances[0], table.damages[0]) * chest
    assert lost[1] == 100.0 < whole
    assert lost[2] == bullet_damage.health_taken(whole * factors[1])


def test_a_batch_round_hits_two_opponents_in_line() -> None:
    from types import SimpleNamespace  # noqa: PLC0415

    from mapgen.sim.agentspec import AgentSpec  # noqa: PLC0415
    from mapgen.sim.guns import GUNS  # noqa: PLC0415
    from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement  # noqa: PLC0415
    from tests.sim.jax_support import ATTACK, DEFEND, corridor_map  # noqa: PLC0415

    weapon = "weapon_m14"
    engagement = JaxEngagement(
        ["rifle"] * 3, guns=[GUNS[weapon]] * 3, bullet_weapons=[weapon] * 3, reactions=[0.1] * 3, rate_scales=[0.0] * 3
    )
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),)), AgentSpec(DEFEND, ((10,),))]
    batch = JaxBatch(corridor_map(), agents, seed=1, rounds=1, time_limit=5.0, hooks=(engagement,))
    core = {name: leaf[0] for name, leaf in batch.state.items()}
    start = np.asarray(core["positions"][0])
    axis = np.asarray([1.0, 0.0, 0.0], np.float32)
    positions = np.stack([start, start + np.float32(100.0) * axis, start + np.float32(200.0) * axis]).astype(np.float32)
    core["positions"] = jnp.asarray(positions)
    core["shot_from"] = jnp.asarray(positions)
    core["view"] = jnp.zeros((3, 2), jnp.float32)
    core["health"] = jnp.full(3, 100.0, jnp.float32)
    core["alive"] = jnp.ones(3, jnp.bool_)
    core["round_over"] = jnp.zeros((), jnp.bool_)
    own = {"aim_group": jnp.full(3, 0, jnp.int32)}
    after, *_ = engagement._bullet_hits(
        core,
        own,
        key=jax.random.key(0),
        guns={"shots": jnp.asarray([1, 0, 0], jnp.int32), "shot_at": jnp.zeros(3), "kit": jnp.arange(3)},
        tables=cast(
            Any,
            SimpleNamespace(
                melee=None,
                spread_tan=jnp.zeros(3, jnp.float32),
                spread_pitch=1.0,
                pellets=jnp.ones(3, jnp.int32),
                cycle=jnp.full(3, 0.1),
            ),
        ),
        has=jnp.asarray([True, False, False]),
        target=jnp.asarray([1, 0, 0], jnp.int32),
        distance=jnp.full(3, 100.0, jnp.float32),
        walls=jnp.where(jnp.eye(3, dtype=jnp.bool_), jnp.inf, 0.0),
    )
    health = np.asarray(after["health"])
    assert health[0] == 100.0
    assert health[1] < 100.0
    assert health[2] < 100.0


GOLDEN = {
    row["name"]: row
    for row in json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))[
        "values"
    ]
}


@pytest.mark.parametrize(
    ("name", "group"),
    [
        ("body_share.arm", "leftarm"),
        ("body_share.weapon_ak74.chest", "chest"),
        ("body_share.weapon_fal.chest", "chest"),
        ("body_share.weapon_m4a1.chest", "chest"),
        ("body_share.weapon_m9.chest", "chest"),
    ],
)
def test_a_body_seen_from_its_side_leaves_the_share_the_engine_measured(name: str, group: str) -> None:
    index = bullet_damage.HIT_GROUPS.index(group)
    share = float(bullet_pierce.body_share(jnp.int32(index), jnp.bool_(True)))
    assert share == pytest.approx(GOLDEN[name]["expected"], abs=GOLDEN[name]["tolerance"])


@pytest.mark.parametrize(("name", "through"), [("body_share.weapon_ak74.front", 9), ("body_share.weapon_m9.front", 14)])
def test_a_body_seen_from_the_front_leaves_the_mean_share_of_all_rounds_that_hit_it(name: str, through: int) -> None:
    """The measured share is the mean of the rounds that came through, `through` of 30. The simulator plays no round
    that stops: each keeps the mean of all 30."""
    index = bullet_damage.HIT_GROUPS.index("chest")
    share = float(bullet_pierce.body_share(jnp.int32(index), jnp.bool_(False)))
    of_all = through / 30
    assert share == pytest.approx(GOLDEN[name]["expected"] * of_all, abs=GOLDEN[name]["tolerance"] * of_all)


@pytest.mark.parametrize("stance", bullet_hits.STANCES)
def test_the_head_of_the_silhouette_is_at_the_height_of_the_head_bone(stance: str) -> None:
    shapes = bullet_hits.committed_map()
    height = GOLDEN[f"bone_height.{stance}.hitbox_11"]["expected"]
    cells = shapes.cells[shapes.shape_index(stance)]
    rows = np.flatnonzero((cells == bullet_damage.HIT_GROUPS.index("head")).any(axis=1))
    # A cell reaches half a step above and below its ray.
    low, high = (shapes.bottom + shapes.step * (row + half) for row, half in ((rows.min(), -0.5), (rows.max(), 0.5)))
    assert low <= height <= high


@pytest.mark.parametrize("stance", bullet_hits.STANCES)
def test_the_bone_a_stock_bot_aims_at_is_as_high_as_the_game_measured(stance: str) -> None:
    measured = GOLDEN[f"bone_height.{stance}.hitbox_8"]
    height = jaxstock.BONE[bullet_hits.STANCES.index(stance)][2]
    assert height == pytest.approx(measured["expected"], abs=measured["tolerance"])
