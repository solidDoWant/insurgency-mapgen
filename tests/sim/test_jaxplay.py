"""The probes the simulator commands read: the defenders' tally of alive and near ticks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim.guns import stock_spreads
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.jaxplay import ATTACK, DEFEND, DefenderTally, KillLog, play, prepare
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
    # Calibration rounds play the stock theater's guns, with no spread.
    assert engage.guns == tuple(kit_guns(expected, stock_spreads(False)))
    assert all(not gun.missing() for gun in engage.guns)


FAR = 100000.0


class _WaveInstantly:
    """A probe that runs before the kill log and, in tick 3, kills agent 0 and has a respawn wave bring it back."""

    def trace_key(self) -> str:
        return "wave-instantly"

    def setup(self, batch: Any) -> dict[str, Any]:
        return {"stood": np.zeros((batch.alive.shape[0], 2), np.float32)}

    def tick(self, batch: Any, core: Any, own: Any, *, sight: Any, key: Any, tick: Any) -> Any:
        now = tick == 3
        stood = jnp.where(now, core["positions"][0, :2], own["stood"])
        moved = core["positions"].at[0, 0].add(jnp.where(now, FAR, 0.0))
        core = {**core, "respawns": core["respawns"].at[0].add(now.astype(jnp.int32)), "positions": moved}
        return core, {"stood": stood}


def test_the_kill_log_counts_a_death_that_a_respawn_wave_undid_in_the_same_tick() -> None:
    sim = load_sim_map(BSP)
    log, wave = KillLog(), _WaveInstantly()
    played = play(
        sim,
        lambda agents: scripted_policies(sim, attackers=ATTACK, defenders=DEFEND),
        attackers=2,
        defenders=2,
        seed=1,
        rounds=2,
        time_limit=2.0,
        probes=(wave, log),
    )
    own = played.own(log)
    for r in range(2):
        count = int(own["count"][r])
        logged = list(zip(own["victim"][r][:count].tolist(), own["tick"][r][:count].tolist(), strict=True))
        assert (0, 3) in logged
        # The wave moved the victim far away; the log keeps where it stood.
        xy = own["xy"][r][logged.index((0, 3))]
        stood = played.own(wave)["stood"][r]
        assert np.abs(xy - stood).max() < 200.0
        assert xy[0] < FAR / 2
