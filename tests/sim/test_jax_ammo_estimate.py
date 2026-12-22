"""The ammo count the policies see is a noisy estimate of the rounds in the gun, not the true count."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.guns import Gun
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, JaxPolicies, JaxTeam
from mapgen.sim.policy import TeamObservations, TeamOrders
from mapgen.sim.settings import AmmoNoise
from tests.sim.jax_support import ATTACK, DEFEND, ReloadOrders, corridor_map

# A gun that never has to reload inside the test, so only the shots move the count.
DEEP = Gun(cycle=0.1, magazine=500, spares=0, chamber=False, tactical=2.0, empty=3.0, rack=0.0)
# A gun with ten rounds and no spare magazine.
SMALL = Gun(cycle=0.1, magazine=10, spares=0, chamber=False, tactical=2.0, empty=3.0, rack=0.0)


def _duel(gun: Gun, noise: AmmoNoise, *, rounds: int, seconds: float = 20.0, hooks: tuple[Any, ...] = ()) -> JaxBatch:
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    engagement = JaxEngagement(
        ["rifle", "rifle"], reactions=[0.1, 0.1], rate_scales=[0.0, 0.0], guns=[gun, gun], ammo_noise=noise
    )
    return JaxBatch(
        corridor_map(),
        agents,
        seed=7,
        rounds=rounds,
        time_limit=seconds,
        hooks=(*hooks, engagement) if hooks else (ReloadOrders(), engagement),
        ends_on_arrival=False,
    )


def _own(batch: JaxBatch) -> dict[str, np.ndarray[Any, Any]]:
    own = batch.hook_state[-1]
    return {k.removeprefix("gun_"): np.asarray(v) for k, v in own.items() if k.startswith("gun_")}


def test_the_estimate_is_exact_without_noise_and_off_by_the_configured_noise_with_it() -> None:
    quiet = _duel(DEEP, AmmoNoise(0.0, 0.0, 0.0), rounds=64)
    for _ in range(100):
        quiet.step()
    own = _own(quiet)
    assert np.all(own["clip"] < 500)
    assert np.all(own["estimate"] == own["clip"])

    sigma = 0.5
    noisy = _duel(DEEP, AmmoNoise(sigma, 0.0, 0.0), rounds=64)
    for _ in range(100):
        noisy.step()
    own = _own(noisy)
    fired = 500 - own["clip"].astype(np.float64)
    error = (own["estimate"] - own["clip"]).ravel()
    assert np.all(fired > 20)
    # Each round fired adds an independent error with a standard deviation of sigma.
    expected = sigma * np.sqrt(fired.ravel())
    assert np.all(error != 0)
    assert abs(np.mean(error / expected)) < 0.35  # about 4 standard errors for 128 samples
    assert 0.7 < np.sqrt(np.mean((error / expected) ** 2)) < 1.3


def test_a_gun_can_run_dry_while_the_agent_still_believes_it_has_rounds() -> None:
    batch = _duel(SMALL, AmmoNoise(1.0, 0.0, 0.0), rounds=32)
    surprises = clicks = 0
    for _ in range(150):
        before = _own(batch)
        batch.step()
        after = _own(batch)
        dry = (before["clip"] == 0) & (before["estimate"] > 0.5)
        surprises += int(dry.sum())
        # The gun fires nothing, and the agent learns it is empty.
        assert np.all(after["shots"][dry] == 0)
        assert np.all(after["estimate"][dry] == 0)
        clicks += int(((before["clip"] == 0) & (after["shots"] == 0)).sum())
    assert surprises > 0
    assert clicks >= surprises


def test_the_estimate_is_set_to_the_true_count_by_a_reload() -> None:
    rifle = Gun(cycle=0.1, magazine=30, spares=3, chamber=False, tactical=2.0, empty=3.0, rack=0.0)
    batch = _duel(rifle, AmmoNoise(1.0, 0.0, 0.0), rounds=1, seconds=60.0)
    seen = False
    for _ in range(400):
        before = _own(batch)
        batch.step()
        after = _own(batch)
        done = (before["kind"] != 0) & (after["kind"] == 0)
        if done.any():
            seen = True
            assert np.all(after["estimate"][done] == after["clip"][done])
    assert seen


def test_the_error_grows_when_the_agent_is_shot_at_and_in_long_bursts() -> None:
    def spread(noise: AmmoNoise) -> float:
        batch = _duel(DEEP, noise, rounds=64)
        for _ in range(100):
            batch.step()
        own = _own(batch)
        return float(np.std(own["estimate"] - own["clip"]))

    base = spread(AmmoNoise(0.1, 0.0, 0.0))
    assert spread(AmmoNoise(0.1, 0.4, 0.0)) > 2 * base
    assert spread(AmmoNoise(0.1, 0.0, 0.05)) > 2 * base


def test_policies_observe_the_estimate_and_the_magazines_not_the_true_count() -> None:
    seen: dict[str, Any] = {}

    def watch(obs: TeamObservations, state: Any, params: Any, key: Any) -> tuple[TeamOrders, Any]:
        count = obs.alive.shape[0]
        orders = TeamOrders(
            jnp.full(count, -1, jnp.int32),
            jnp.zeros(count, jnp.int32),
            jnp.full(count, -1, jnp.int32),
            jnp.zeros(count, bool),
        )
        return orders, jnp.stack([obs.ammo_estimate, obs.magazines.astype(jnp.float32)])

    rifle = Gun(cycle=0.1, magazine=30, spares=3, chamber=False, tactical=2.0, empty=3.0, rack=0.0)
    teams = {ATTACK: JaxTeam(watch, lambda players: jnp.zeros((2, players)), jnp.float32(0))}
    batch = _duel(
        rifle, AmmoNoise(1.0, 0.0, 0.0), rounds=2, seconds=6.0, hooks=(JaxPolicies(corridor_map(), teams, [1]),)
    )
    published = np.asarray(batch.state["ammo_estimate"])
    for _ in range(30):
        batch.step()
        recorded = np.asarray(batch.hook_state[0][f"state.{ATTACK}.0"])  # R x 2 x P
        assert np.array_equal(recorded[:, 0, 0], published[:, 0])
        published = np.asarray(batch.state["ammo_estimate"])
        seen["magazines"] = recorded[:, 1, 0]
    own = _own(batch)
    assert np.any(published[:, 0] != own["clip"][:, 0])
    assert np.all(seen["magazines"] == 3)


def test_rounds_with_a_noisy_estimate_give_the_same_bytes_for_the_same_seed() -> None:
    def play() -> bytes:
        batch = _duel(SMALL, AmmoNoise(1.0, 0.5, 0.1), rounds=4, seconds=10.0)
        batch.run()
        state = {k: np.asarray(v).tolist() for k, v in batch.hook_state[-1].items()}
        return dumps({"rounds": batch.document()["rounds"], "guns": state})

    assert play() == play()


def test_the_error_grows_with_time_without_shots_and_a_default_noise_has_no_time_term() -> None:
    assert AmmoNoise().per_second == 0.0
    idle = Gun(cycle=0.1, magazine=500, spares=0, chamber=False, tactical=2.0, empty=3.0, rack=0.0)

    def spread(per_second: float, seconds: float) -> float:
        batch = _duel(idle, AmmoNoise(0.0, 0.0, 0.0, per_second), rounds=64, seconds=seconds)
        for _ in range(100):
            batch.step()
        own = _own(batch)
        return float(np.std(own["estimate"] - own["clip"]))

    assert spread(0.0, 20.0) == 0.0
    assert spread(0.5, 20.0) > 0.5
    assert spread(1.0, 20.0) > 1.5 * spread(0.5, 20.0)
