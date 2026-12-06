"""The probes the simulator commands read: the defenders' tally of alive and near ticks."""

from __future__ import annotations

from pathlib import Path

from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.jaxplay import ATTACK, DEFEND, DefenderTally, play, prepare
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.kits import kit_guns
from mapgen.sim.screen import load_sim_map

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"


def _tallies(*radii: float) -> list[tuple[list[int], list[int]]]:
    """One play with a tally per radius, so the loop compiles once."""
    sim = load_sim_map(BSP)
    tallies = [DefenderTally(sim, 2, near) for near in radii]
    played = play(
        sim,
        lambda agents: scripted_policies(sim, attackers=ATTACK, defenders=DEFEND),
        attackers=2,
        defenders=2,
        seed=1,
        rounds=2,
        time_limit=30.0,
        probes=tuple(tallies),
    )
    owns = [played.own(t) for t in tallies]
    return [([int(v) for v in own["alive"]], [int(v) for v in own["near"]]) for own in owns]


def test_every_living_defender_is_near_with_a_huge_radius_and_none_with_a_negative_one() -> None:
    (alive, near), (_, none_near) = _tallies(1e9, -1.0)
    assert all(a > 0 for a in alive)
    assert near == alive
    assert none_near == [0, 0]


def test_played_rounds_give_each_side_the_guns_of_its_baseline_kits() -> None:
    sim = load_sim_map(BSP)
    prepared = prepare(
        sim,
        lambda agents: scripted_policies(sim, attackers=ATTACK, defenders=DEFEND),
        attackers=3,
        defenders=2,
        seed=1,
        rounds=1,
        time_limit=30.0,
    )
    (engage,) = [h for h in prepared.batch.hooks if isinstance(h, JaxEngagement)]
    expected = ["weapon_mp5", "weapon_mk18", "weapon_m16a4", "weapon_rpk", "weapon_akm"]
    assert engage.guns == tuple(kit_guns(expected))
    assert all(not gun.missing() for gun in engage.guns)
