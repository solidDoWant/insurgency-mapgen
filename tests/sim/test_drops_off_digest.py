"""With the drops switch off, the engine and the level-1 environment play the runs they played before drops existed."""

from __future__ import annotations

import hashlib
from typing import Any

import jax
import numpy as np

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.guns import Gun
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.level1env import Level1Config, Level1Env
from mapgen.sim.skillknobs import TeamSkills
from mapgen.sim.teamchannels import CHANNELS
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_level1env import _goto, _region_map, _tables

RIFLE = Gun(cycle=0.08, magazine=30, spares=3, chamber=True, tactical=2.0, empty=3.0)

# The digests of the same runs before the drops switch was played by any engine path.
# The contract digest was re-pinned after the contract dropped its ally kit columns and the own kit gained a
# secondary-weapon block, and again when the utility kind row gained the launcher: each changes the observation,
# none touches the drops-off run. Both level-1 digests were re-pinned when every bot of both teams began to move
# through the motor and to block its enemies: the opponents' positions change, the drops-off rules do not.
# Both were re-pinned again when the scripted bots stopped drifting while holding and held fire when passive:
# the opponents move differently, the drops-off rules do not.
# Both were re-pinned again when a bot that owns its view began to walk at the side and back speed fractions:
# the bots aiming at an enemy move less, the drops-off rules do not.
# The engine digest was re-pinned when the engagement began to write recoil punch back to the view:
# the shooters aim differently, the drops-off rules do not.
# The contract digest was re-pinned when the weapon stat vector gained the melee class, reach and damage: each
# enemy kit block is wider by those columns, which are zero in this run. Every other value is unchanged.
# The engine digest was re-pinned when a fire cycle began to play in whole game ticks: the 0.08 s rifle fires every
# 6 ticks. With `RIFLE` marked `cycle_measured` (not rounded) the run still gives the digest it had before.
# Both level-1 digests were re-pinned when the training waves got a random draw of their own: the wave values in the
# observation's settings differ. Every other value of the observation, and every position, is unchanged.
ENGINE_DIGEST = "9f3aef70efa77b5c795544ad4dd059fc6582c0c8454d602b638916bd0e88abb7"
LEVEL1_DIGEST = "a328f251edd2fb0c07e002519b2694917c6439d301e5bb4ac20c97507dbe738c"
LEVEL1_CONTRACT_DIGEST = "097e9f89e9d1c8edced71ace196c85d0cbed6808680a099394a8f8ca65f95690"

# The exact callout channel these digests were taken with: every sighting is called out, after one fixed delay.
EXACT_CALLOUTS = TeamSkills(callout_chance=1.0, callout_delay=CHANNELS.sighting_delay, callout_jitter=0.0)


def _digest(leaves: list[Any]) -> str:
    """Floats rounded to 4 places (two compiled programs may differ in the last bits); ints and bools raw."""
    sha = hashlib.sha256()
    for leaf in leaves:
        value = np.asarray(leaf)
        if np.issubdtype(value.dtype, np.floating):
            value = np.round(value.astype(np.float64), 4)
        sha.update(str(value.dtype).encode())
        sha.update(value.tobytes())
    return sha.hexdigest()


def _engine_run() -> str:
    """Two rifles a side in a corridor, shooting until the time limit: kills, reloads and the end state."""
    agents = [AgentSpec(ATTACK, ((1, 10),))] * 2 + [AgentSpec(DEFEND, ((10, 1),))] * 2
    engagement = JaxEngagement(["rifle"] * 4, reactions=[0.2] * 4, guns=[RIFLE] * 4)
    batch = JaxBatch(corridor_map(), agents, seed=5, rounds=3, time_limit=20.0, hooks=(engagement,))
    batch.run()
    state = {k: batch.state[k] for k in sorted(batch.state)}
    own = {k: batch.hook_state[0][k] for k in sorted(batch.hook_state[0])}
    return _digest([*state.values(), *own.values()])


def _level1_run(*, contract: bool) -> str:
    """A second of the level-1 stage with teammates, every learner sent to the farthest area."""
    config = Level1Config(
        stage=LEVEL1[1].stage,
        learners=2,
        opponents_count=2,
        rounds=2,
        episode_seconds=3.0,
        contract=contract,
        area_rows=6,
        team_skills=EXACT_CALLOUTS,
    )
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables())
    target = max(a.id for a in env.sim_map.areas)
    env.play(lambda obs: _goto(env, target), seconds=1.0)
    obs = env.observation()
    return _digest([*jax.tree_util.tree_leaves(obs), env.batch.positions])


def test_with_drops_off_the_engine_plays_the_run_it_played_before() -> None:
    assert _engine_run() == ENGINE_DIGEST


def test_with_drops_off_the_level1_environment_plays_the_run_it_played_before() -> None:
    assert _level1_run(contract=False) == LEVEL1_DIGEST
    assert _level1_run(contract=True) == LEVEL1_CONTRACT_DIGEST
