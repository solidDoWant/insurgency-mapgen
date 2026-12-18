"""Helpers for simulator tests on maps built in code."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.checkpoint import CheckpointRules
from mapgen.sim.core import Batch
from mapgen.sim.engagement import Engagement
from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules, JaxEngagement
from mapgen.sim.map import SimMap
from mapgen.sim.settings import GameSettings

# A world with nothing in it: no ray is ever blocked.
OPEN_AIR = CollisionMesh([], [])


def with_rays_like_nav(sim: SimMap) -> SimMap:
    """The map with a ray matrix equal to its nav matrix, for tests that only need some sight filter."""
    return replace(sim, ray_visibility=sim.visibility.copy())


# The simulator cores the core and rule tests run on.
BACKENDS = ("numpy", "jax")


def new_batch(backend: str, sim: SimMap, agents: Sequence[AgentSpec], **settings: Any) -> Any:
    """A batch of the backend; the NumPy core casts its rays in open air, the JAX core uses the ray matrix."""
    if backend == "jax":
        return JaxBatch(sim, agents, **settings)
    return Batch(sim, agents, mesh=OPEN_AIR, **settings)


def batch_bytes(backend: str, sim: SimMap, agents: Sequence[AgentSpec], **settings: Any) -> bytes:
    batch = new_batch(backend, sim, agents, **settings)
    batch.run()
    return dumps(batch.document())


def checkpoint_rules(backend: str, sim: SimMap, settings: GameSettings) -> Any:
    return JaxCheckpointRules(sim, settings) if backend == "jax" else CheckpointRules(sim, settings)


def engagement(backend: str, weapons: Sequence[str]) -> Any:
    return JaxEngagement(weapons) if backend == "jax" else Engagement(weapons)
