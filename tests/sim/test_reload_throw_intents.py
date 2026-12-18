"""Reload and throw intents: the JSON form, the array form and how level 0 carries them out."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, motor
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import KINDS, ExplosiveFeatures, Explosives
from mapgen.sim.guns import Gun
from mapgen.sim.intent import Intent
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.jaxguns import EMPTY, NONE, TACTICAL, gun_state, gun_tables, gun_tick
from mapgen.sim.jaxmotor import allowed_throws, idle_intents
from mapgen.sim.policy import PolicyFormatError
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.support import BACKENDS, new_batch

RIFLE = Gun(cycle=0.08, magazine=30, spares=3, chamber=True, tactical=2.0, empty=3.0)
# The stock fuse of a frag (grenade_m67), in ticks.
FRAG_FUSE = 40


def _intent_dict(**fields: Any) -> dict[str, object]:
    return {**Intent().to_dict(), **fields}


def test_an_intent_without_reload_or_throw_keeps_its_old_bytes() -> None:
    assert set(Intent().to_dict()) == {
        "aim_at",
        "aim_point",
        "crouch",
        "fire",
        "move_point",
        "move_to",
        "primitive",
        "schema_version",
        "speed",
    }


def test_reload_and_throw_survive_the_json_form() -> None:
    intent = Intent(reload=True, throw_kind="smoke", throw_area=7)
    again = Intent.from_dict(intent.to_dict())
    assert again == intent
    assert dumps(again.to_dict()) == dumps(intent.to_dict())


@pytest.mark.parametrize(
    "bad",
    [
        {"throw_kind": "frag"},
        {"throw_area": 3},
        {"throw_kind": "rock", "throw_area": 3},
        {"reload": 1},
    ],
)
def test_a_reload_or_throw_that_makes_no_sense_is_refused(bad: dict[str, object]) -> None:
    with pytest.raises(PolicyFormatError):
        Intent.from_dict(_intent_dict(**bad))


def test_idle_intents_reload_nothing_and_throw_nothing() -> None:
    idle = idle_intents(3)
    assert not np.asarray(idle.reload).any()
    assert np.asarray(idle.throw_kind).tolist() == [-1, -1, -1]
    assert np.asarray(idle.throw_area).tolist() == [-1, -1, -1]


def test_a_throw_of_a_kind_the_bot_does_not_hold_is_taken_out() -> None:
    # Bot 0 holds a frag, bot 1 holds none, bot 2 asks for a smoke it holds, bot 3 names no area.
    intents = idle_intents(4)._replace(
        throw_kind=jnp.asarray([0, 0, 1, 1], jnp.int32), throw_area=jnp.asarray([5, 5, 6, -1], jnp.int32)
    )
    counts = jnp.asarray([[1, 0, 0], [0, 5, 0], [0, 1, 0], [0, 1, 0]], jnp.int32)
    allowed = allowed_throws(intents, counts)
    assert np.asarray(allowed.throw_kind).tolist() == [0, -1, 1, -1]
    assert np.asarray(allowed.throw_area).tolist() == [5, -1, 6, -1]


def test_level_zero_turns_a_throw_into_an_explosive_command() -> None:
    command = motor.explosive_command(Intent(throw_kind="smoke", throw_area=4), 2, 17, 1)
    assert command is not None
    assert (command.round, command.tick, command.agent, command.kind, command.target) == (2, 17, 1, "smoke", 4)
    assert command.kind in KINDS
    assert motor.explosive_command(Intent(), 0, 1, 0) is None


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_throw_intent_lands_a_frag_that_kills_in_the_target_area(backend: str) -> None:
    sim = corridor_map()
    tables = explosives.build_tables(sim, CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
    command = motor.explosive_command(Intent(throw_kind="frag", throw_area=6), 0, 1, 0)
    assert command is not None
    cls = JaxExplosives if backend == "jax" else Explosives
    hook = cls(tables, [{"frag": 1}, {}], [command], features=ExplosiveFeatures(frag=True))
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((6,),))]
    batch = new_batch(backend, sim, agents, seed=1, rounds=1, time_limit=30.0, hooks=(hook,), ends_on_arrival=False)
    alive = []
    for _ in range(FRAG_FUSE + 2):
        batch.step()
        alive.append([bool(v) for v in np.asarray(batch.alive)[0]])
    assert alive[FRAG_FUSE - 1] == [True, True]
    assert alive[FRAG_FUSE] == [True, False]


class _Gun:
    """One agent's gun played tick by tick through `gun_tick`, out of sight of any enemy."""

    def __init__(self, gun: Gun, clip: int, believed: int | None = None) -> None:
        self.tables = gun_tables([gun])
        state = {k: jnp.asarray(v[0]) for k, v in gun_state([gun], self.tables, 1).items()}
        state["clip"] = jnp.asarray([clip], jnp.int32)
        state["estimate"] = jnp.asarray([float(clip if believed is None else believed)], jnp.float32)
        self.state = state
        self.tick = 0

    def step(self, **kwargs: Any) -> dict[str, Any]:
        self.tick += 1
        yes, no = jnp.ones(1, jnp.bool_), jnp.zeros(1, jnp.bool_)
        self.state = gun_tick(
            self.tables,
            self.state,
            alive=yes,
            aiming=no,
            sees=no,
            live=yes,
            tick=self.tick,
            target=jnp.zeros(1, jnp.int32),
            key=jax.random.PRNGKey(0),
            **kwargs,
        )
        return self.state

    def ticks_to_finish(self, limit: int = 200, **first: Any) -> int:
        """Ticks from the first step until the reload under way ends."""
        self.step(**first)
        for n in range(1, limit):
            if int(self.state["kind"][0]) == NONE:
                return n
            self.step()
        raise AssertionError("the reload never ended")


def test_a_reload_intent_reloads_with_the_guns_tactical_time() -> None:
    gun = _Gun(RIFLE, 12)
    gun.step(reload_request=jnp.ones(1, jnp.bool_), auto_reload=jnp.zeros(1, jnp.bool_))
    assert int(gun.state["kind"][0]) == TACTICAL
    ticks = gun.ticks_to_finish() + 1
    assert abs((ticks - 1) * TICK - float(RIFLE.tactical or 0)) <= TICK / 2  # starts at the end of the asking tick
    assert int(gun.state["clip"][0]) == 31  # the closed-bolt gun keeps the chambered round


def test_a_reload_intent_on_a_dry_gun_takes_the_empty_time() -> None:
    gun = _Gun(RIFLE, 0, believed=5)
    gun.step(reload_request=jnp.ones(1, jnp.bool_), auto_reload=jnp.zeros(1, jnp.bool_))
    assert int(gun.state["kind"][0]) == EMPTY
    ticks = gun.ticks_to_finish() + 1
    assert abs((ticks - 1) * TICK - float(RIFLE.empty or 0)) <= TICK / 2


def test_a_reload_intent_is_masked_when_the_magazine_is_full() -> None:
    gun = _Gun(RIFLE, 30)
    for _ in range(5):
        gun.step(reload_request=jnp.ones(1, jnp.bool_), auto_reload=jnp.zeros(1, jnp.bool_))
        assert int(gun.state["kind"][0]) == NONE


def test_a_reload_intent_is_masked_when_no_spare_magazine_is_left() -> None:
    gun = _Gun(RIFLE, 12)
    gun.state["mags"] = jnp.zeros_like(gun.state["mags"])
    for _ in range(5):
        gun.step(reload_request=jnp.ones(1, jnp.bool_), auto_reload=jnp.zeros(1, jnp.bool_))
        assert int(gun.state["kind"][0]) == NONE


def test_the_automatic_tactical_reload_runs_only_for_a_bot_that_allows_it() -> None:
    scripted = _Gun(RIFLE, 12)
    scripted.step()
    assert int(scripted.state["kind"][0]) == TACTICAL
    learned = _Gun(RIFLE, 12)
    for _ in range(5):
        learned.step(auto_reload=jnp.zeros(1, jnp.bool_))
        assert int(learned.state["kind"][0]) == NONE
