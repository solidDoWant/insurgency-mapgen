"""The bot team of a co-op round, the side that defends, draws a weapon and pulls a grenade's pin three times as fast;
it puts a weapon away as fast as anyone, and the attackers, who stand for players, keep their own times."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import guns, thrown, weapon_stats
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import ExplosiveCommand
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxdrops import PICKUP_SECONDS, pickup_tick
from mapgen.sim.jaxexplosives import item_times
from tests.sim import parity_world as world
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_drops import DRAWS, RIFLE, _aim, _picker
from tests.sim.test_grenade_fuse_timing import _near, _run
from tests.sim.test_level0_switch_order import PISTOL
from tests.sim.test_level0_switch_order import RIFLE as CARBINE

# The team of agent 0 and of agent 1: the map's attackers are `ATTACK`.
SIDES = (1.0, guns.BOT_DRAW_RATE)
GOLDEN = json.loads((Path(__file__).parent.parent / "fixtures" / "engine_golden.json").read_text())
READS = {r["name"]: r["expected"] for r in GOLDEN["static_reads"]}


def test_the_bot_team_rates_are_the_ones_read_in_the_server_library() -> None:
    read = (READS["coop_bot.draw_speed"], READS["coop_bot.grenade_prime_rate"])
    assert read == (guns.BOT_DRAW_RATE, guns.BOT_PRIME_RATE)


def test_the_times_of_the_bot_team_come_from_each_items_own_pulls() -> None:
    kinds = ["frag", "smoke", "fire", "c4"]
    times = item_times(kinds)
    player, bot = times.release[:, 0, 0], times.release[:, 1, 0]
    # In steps of 0.1 s: a frag's release goes from 1.80 s to 0.69 s overhand and from 1.47 s to 0.58 s underhand, a
    # molotov's from 2.13 s to 0.80 s, and the fuse that the pin starts from 1.38 s to 0.47 s.
    assert (player - bot)[0].tolist() == [18 - 7, 15 - 6]
    assert (times.fuse[0, 0] - times.fuse[0, 1]) == 14 - 5
    assert (player - bot)[2].tolist() == [21 - 8, 21 - 8]
    assert (player - bot)[3].tolist() == [0, 0], "a charge has no pin"
    start = len(kinds) + 1
    end = start + len(thrown.thrown_names())
    rows = dict(zip(thrown.thrown_names(), (player - bot)[start:end].tolist(), strict=True))
    assert rows["weapon_m67"] == (player - bot)[0].tolist()
    assert rows["weapon_m18_us"] == (player - bot)[1].tolist(), "no view model: the times of the usual smoke"
    assert all(row[0] > 0 for name, row in rows.items() if not name.startswith("weapon_c4"))


@pytest.mark.parametrize(("underhand", "attacker", "defender"), [(False, 54, 54 - 9), (True, 55, 55 - 9)])
def test_the_fuse_of_a_bot_team_throw_starts_sooner(underhand: bool, attacker: int, defender: int) -> None:
    for agent, expected in enumerate((attacker, defender)):
        command = ExplosiveCommand(0, 1, agent, "frag", 9 if agent else 2, underhand=underhand)
        counts = [{"frag": 1}, {}] if agent == 0 else [{}, {"frag": 1}]
        gone = _run([command], counts, defender=10)[0]
        assert _near(gone[0], 1 + expected), (agent, gone)


def _engagement(orders: dict[int, str], ticks: int, agent: int, *, stock: bool = False) -> list[dict[str, Any]]:
    """The gun of `agent` (0 attacks, 1 defends) in the engagement, after each tick. `stock`: the defender is one of the
    game's own bots."""
    doc = weapon_stats.load()
    rifle, pistol = (weapon_stats.gun(doc, weapon_stats.configure(doc, w)) for w in (CARBINE, PISTOL))
    hook = JaxEngagement(["rifle"] * 2, reactions=[0.1] * 2, guns=[rifle] * 2, secondaries=[pistol] * 2)
    if stock:
        setattr(hook, "movements", {DEFEND: "stock_bot"})  # noqa: B010 - only a policy has the field
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    batch = JaxBatch(corridor_map(), agents, seed=3, rounds=1, time_limit=60.0, hooks=(hook,), ends_on_arrival=False)
    batch.state["fire_hold"] = np.ones((1, 2), bool)
    out = []
    for tick in range(ticks):
        for name, order in (("switch_weapon", "switch"), ("resupplied", "kit"), ("hands_free_at", "throw")):
            if order != "throw":
                asked = np.zeros((1, 2), bool)
                asked[0, agent] = orders.get(tick) == order
                batch.state[name] = asked
            elif orders.get(tick) == order:
                # A grenade in the hand until the end of this tick: then the gun is drawn again.
                free = np.full((1, 2), -np.inf, np.float32)
                free[0, agent] = (tick + 1) * TICK
                batch.state[name] = free
        batch.step()
        out.append({k[4:]: np.asarray(v)[0, agent] for k, v in batch.hook_state[0].items() if k.startswith("gun_")})
    return out


@pytest.mark.parametrize("agent", [0, 1])
def test_spawn_throw_and_switch_draw_at_the_rate_of_the_side(agent: int) -> None:
    doc = weapon_stats.load()
    rifle, pistol = (weapon_stats.gun(doc, weapon_stats.configure(doc, w)) for w in (CARBINE, PISTOL))
    rate = SIDES[agent]
    assert rifle.rack is not None
    assert rifle.draw is not None
    assert pistol.draw is not None
    out = _engagement({30: "throw", 60: "switch"}, 62, agent)
    assert float(out[0]["wait"]) == pytest.approx(rifle.rack / rate - TICK, abs=1e-4)
    # The hands are free a tick after the press, and the draw starts then.
    assert float(out[30]["wait"]) == pytest.approx(TICK + rifle.draw / rate - TICK, abs=1e-4)
    holster = rifle.draw if rifle.holster is None else rifle.holster
    # Out of a spawn zone the second gun is drawn, not racked; the put-away before it takes anyone as long.
    assert float(out[60]["wait"]) == pytest.approx(holster + pistol.draw / rate - TICK, abs=1e-4)


def test_a_stock_bot_draws_the_gun_of_a_new_kit_without_the_rack() -> None:
    doc = weapon_stats.load()
    rifle = weapon_stats.gun(doc, weapon_stats.configure(doc, CARBINE))
    assert rifle.draw is not None
    assert rifle.draw != rifle.rack
    out = _engagement({30: "kit"}, 31, 1, stock=True)
    for tick in (0, 30):
        assert float(out[tick]["wait"]) == pytest.approx(rifle.draw / guns.BOT_DRAW_RATE - TICK, abs=1e-4)


@pytest.mark.parametrize("rate", SIDES)
def test_a_picked_up_gun_is_drawn_at_the_rate_of_the_side(rate: float) -> None:
    items, g, nades, pos = _picker(10.0, [RIFLE, RIFLE])
    g["deploy"] = jnp.asarray([1.0, rate], jnp.float32)
    want = jnp.asarray([False, True])
    _, g, _ = pickup_tick(items, g, nades, pos, **_aim(pos), alive=want, want=want, draw=DRAWS)
    assert float(g["wait"][1]) == pytest.approx(PICKUP_SECONDS + 0.7 / rate)


def test_level_2_gives_its_defenders_the_bot_team_rate() -> None:
    env = world.level2_env(world.yard(sees=True), (0.0, 0.0, 0.0), (200.0, 0.0, 0.0), side="defend")
    state = next(own for own in env.batch.hook_state if "gun_deploy" in own)
    expected = np.where(env.batch.team == env.batch.sim_map.attacking_team, 1.0, guns.BOT_DRAW_RATE)
    assert set(expected.tolist()) == set(SIDES)
    np.testing.assert_array_equal(np.asarray(state["gun_deploy"])[0], expected)
