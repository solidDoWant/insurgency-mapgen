"""Each agent's observation holds its loadout, in the one-round form, the batch form and the JAX array form."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.sim import jaxplay, loadout
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxPolicies, JaxTeam
from mapgen.sim.jaxplay import ATTACK, DEFEND, play, prepare
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.map import SimMap
from mapgen.sim.policy import (
    ENGAGEMENT_CLASSES,
    Observation,
    TeamObservations,
    TeamOrders,
    read_observations,
    write_observations,
)
from mapgen.sim.screen import load_sim_map
from tests.sim import jax_support

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
KIT_ITEMS = {
    "primary",
    "engagement_class",
    "rate_of_fire",
    "recoil",
    "spread",
    "effective_range",
    "magazine",
    "optic",
    "secondary",
    "explosives",
    "explosive_count",
    "armour",
}


def _full_kit() -> loadout.Loadout:
    """A stock class kit with an optic, a secondary, explosives and armour."""
    for template in loadout.stock_classes("security"):
        kit = loadout.kit(template)
        if "none" not in (kit.optic, kit.secondary, kit.armour) and kit.explosives:
            return kit
    raise AssertionError("no stock class carries every kind of item")


def _observation(kit: loadout.Loadout | None) -> Observation:
    view = None if kit is None else kit.view()
    return Observation(
        time=0.0, player=1, position=(0.0, 0.0, 0.0), nav_area=1, view=(0.0, 0.0), health=100, loadout=view
    )


def test_the_observation_holds_every_item_of_the_agents_kit() -> None:
    kit = _full_kit()
    held = _observation(kit).to_dict()["loadout"]
    assert isinstance(held, dict)
    assert set(held) == KIT_ITEMS
    assert held["primary"] == kit.primary
    assert held["engagement_class"] == kit.engagement_class
    assert held["rate_of_fire"] == kit.rate_of_fire
    assert kit.effective_range is not None
    assert held["effective_range"] == kit.effective_range.value
    assert kit.spread is not None
    assert held["spread"] == list(kit.spread.value)  # ty: ignore[invalid-argument-type]
    recoil = {entry["key"]: entry["values"] for entry in held["recoil"]}
    assert recoil
    assert len(recoil) == len(kit.recoil)
    for key, value in kit.recoil:
        expected = value.value if isinstance(value.value, list) else [value.value]
        assert recoil[key.removeprefix("recoil/")] == expected
    assert held["magazine"] == kit.magazine
    assert held["optic"] == kit.optic
    assert held["secondary"] == kit.secondary
    assert held["explosives"] == list(kit.explosives)
    assert held["explosive_count"] == kit.explosive_count > 0
    assert held["armour"] == kit.armour


def test_an_observation_with_a_loadout_reads_back_to_the_same_bytes() -> None:
    steps = [[_observation(_full_kit()), _observation(None)]]
    written = write_observations(steps)
    assert b'"schema_version": 4' in written
    read = read_observations(written)
    assert read[0][0].loadout is not None
    assert read[0][1].loadout is None
    assert read[0][0].loadout.recoil == steps[0][0].loadout.recoil  # ty: ignore[missing-union-attribute]
    assert write_observations(read) == written


def test_a_fixed_weapon_kit_holds_that_weapon_and_nothing_else() -> None:
    view = loadout.fixed("weapon_m590")
    kit = loadout.kit(next(t for t in loadout.stock_classes("security") if loadout.kit(t).primary == "weapon_m590"))
    assert (view.primary, view.magazine, view.rate_of_fire, view.spread) == (
        "weapon_m590",
        kit.magazine,
        kit.rate_of_fire,
        kit.view().spread,
    )
    assert (view.optic, view.secondary, view.explosives, view.explosive_count, view.armour) == (
        "none",
        "none",
        (),
        0,
        "none",
    )


WEAPONS = ("weapon_mp5", "weapon_m590", "weapon_rpk")


# The JAX core.


def _keep_magazines(obs: TeamObservations, state: Any, params: Any, key: Any) -> tuple[TeamOrders, Any]:
    count = obs.alive.shape[0]
    orders = TeamOrders(
        jnp.full(count, -1, jnp.int32),
        jnp.zeros(count, jnp.int32),
        jnp.full(count, -1, jnp.int32),
        jnp.zeros(count, bool),
    )
    assert obs.loadout is not None
    return orders, jnp.stack([obs.loadout.magazine, obs.loadout.engagement_class])


def test_the_jax_observation_holds_the_players_kits() -> None:
    sim = jax_support.corridor_map()
    agents = [
        AgentSpec(jax_support.ATTACK, ((1,),), loadout=loadout.fixed(WEAPONS[0])),
        AgentSpec(jax_support.ATTACK, ((1,),), loadout=loadout.fixed(WEAPONS[1])),
        AgentSpec(jax_support.DEFEND, ((10,),), loadout=loadout.fixed(WEAPONS[2])),
    ]
    teams = {jax_support.ATTACK: JaxTeam(_keep_magazines, lambda players: jnp.zeros((2, players), jnp.int32), 0)}
    batch = JaxBatch(
        sim,
        agents,
        seed=3,
        rounds=2,
        time_limit=30.0,
        hooks=(JaxPolicies(sim, teams, [1]),),
        ends_on_arrival=False,
    )
    for _ in range(10):
        batch.step()
    seen = np.asarray(batch.hook_state[0][f"state.{jax_support.ATTACK}.0"])  # R x 2 x P
    kits = [loadout.fixed(w) for w in WEAPONS[:2]]
    assert seen[:, 0].tolist() == [[k.magazine for k in kits]] * 2
    assert seen[:, 1].tolist() == [[ENGAGEMENT_CLASSES.index(k.engagement_class) for k in kits]] * 2


# Played rounds: the fixed kit of the baselines, which the scripted agents observe and do not act on.


def _policies(sim: SimMap) -> Any:
    return lambda agents: scripted_policies(sim, attackers=ATTACK, defenders=DEFEND)


def test_played_rounds_give_each_agent_the_fixed_kit_of_its_weapon() -> None:
    sim = load_sim_map(BSP)
    prepared = prepare(sim, _policies(sim), attackers=3, defenders=2, seed=1, rounds=1, time_limit=30.0)
    expected = ["weapon_mp5", "weapon_mk18", "weapon_m16a4", "weapon_rpk", "weapon_akm"]
    assert [spec.loadout for spec in prepared.batch.agents] == [loadout.fixed(w) for w in expected]


def test_the_observed_loadout_does_not_change_the_rounds_of_the_scripted_agents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sim = load_sim_map(BSP)
    observed = {"weapon_mp5": "weapon_rpk", "weapon_mk18": "weapon_m590"}

    def rounds_with(weapons: list[str] | None = None) -> tuple[bytes, list[str]]:
        """The rounds, with the attackers' guns `weapons`, and the primary each agent observes."""
        with monkeypatch.context() as patch:
            if weapons is not None:
                patch.setattr(jaxplay, "attacker_weapons", lambda _: weapons)
            played = play(sim, _policies(sim), attackers=3, defenders=3, seed=7, rounds=4, time_limit=60.0)
        kits = [spec.loadout for spec in played.batch.agents]
        return dumps(played.rules.document(played.batch)), [kit.primary for kit in kits if kit is not None]

    rounds, seen = rounds_with()
    # The same guns played with other observed kits: the same bytes. Those other guns played: other bytes.
    with monkeypatch.context() as patch:
        patch.setattr(jaxplay, "fixed", lambda weapon: loadout.fixed(observed.get(weapon, weapon)))
        misled, seen_misled = rounds_with()
    assert seen_misled == [observed.get(weapon, weapon) for weapon in seen] != seen
    assert misled == rounds
    assert rounds_with([observed.get(weapon, weapon) for weapon in seen[:3]])[0] != rounds


def test_played_rounds_are_the_same_bytes_for_a_seed_and_differ_for_another() -> None:
    sim = load_sim_map(BSP)

    def document(seed: int) -> bytes:
        played = play(sim, _policies(sim), attackers=3, defenders=3, seed=seed, rounds=4, time_limit=60.0)
        return dumps(played.rules.document(played.batch))

    first = document(7)
    assert first == document(7)
    assert first != document(8)
