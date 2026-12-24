"""Thrown grenades with `ExplosiveFeatures.fuse_timing`: the fuse from the press, cooking, cancelling and the drop."""

from __future__ import annotations

from typing import Any, Final

import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, thrown
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.explosive_use import GONE_OFF, ExplosiveCommand, ExplosiveFeatures
from mapgen.sim.jaxexplosives import JaxExplosives
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.support import new_batch

NO_WALL = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
TIMED = ExplosiveFeatures(frag=True, fuse_timing=True)
# Measured, in ticks of 0.1 s: a frag goes off 5.39 s after the press of an overhand throw, and 4.0 s after a drop.
FROM_PRESS = 54
FROM_DROP = 40
# The defender is on the bot team, which pulls a pin faster: its overhand frag goes off 4.5 s after the press.
DEFENDER_FROM_PRESS = 45

# The frag that plays where no kit says which one is thrown.
USUAL_FRAG: Final = thrown.default_definitions()["frag"]


def _facts(cookable: float | None = None) -> dict[str, Any]:
    facts = explosives.explosive_facts()
    if cookable is None:
        return facts
    frag = facts[USUAL_FRAG]
    return {**facts, USUAL_FRAG: {**frag, "cookable": explosives.Fact(cookable, "test", "cookable")}}


def _run(
    commands: list[ExplosiveCommand],
    counts: list[dict[str, int]],
    *,
    features: ExplosiveFeatures = TIMED,
    defender: int = 6,
    **kw: Any,
) -> tuple[list[int], list[list[bool]], Any, Any]:
    """Per command slot the tick it went off (-1: never); who is alive after each tick; the hook state; the batch."""
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((defender,),))]
    hook = JaxExplosives(explosives.build_tables(sim, NO_WALL), counts, commands, features=features, **kw)
    batch = new_batch("jax", sim, agents, seed=1, rounds=1, time_limit=30.0, hooks=(hook,), ends_on_arrival=False)
    gone = [-1] * len(commands)
    alive = []
    for tick in range(1, 130):
        batch.step()
        alive.append([bool(v) for v in np.asarray(batch.alive)[0]])
        state = np.asarray(batch.hook_state[0]["command_state"])[0]
        for i in range(len(commands)):
            if gone[i] < 0 and state[i] == GONE_OFF:
                gone[i] = tick
    return gone, alive, batch.hook_state[0], batch


def _near(tick: int, expected: int) -> bool:
    return abs(tick - expected) <= 1


def test_a_thrown_frag_goes_off_after_its_fuse_counted_from_the_press() -> None:
    gone, alive, _, _ = _run([ExplosiveCommand(0, 1, 0, "frag", 6)], [{"frag": 1}, {}])
    assert _near(gone[0], 1 + FROM_PRESS)
    assert alive[gone[0] - 1] == [True, False]


def test_an_underhand_throw_starts_its_fuse_at_the_release() -> None:
    gone, _, _, _ = _run([ExplosiveCommand(0, 1, 0, "frag", 6, underhand=True)], [{"frag": 1}, {}])
    assert _near(gone[0], 1 + 15 + FROM_DROP)


def test_a_cooked_throw_goes_off_at_the_same_time_from_the_press_as_an_uncooked_one() -> None:
    gone, alive, _, _ = _run([ExplosiveCommand(0, 1, 0, "frag", 6, cook=2.5)], [{"frag": 1}, {}])
    assert _near(gone[0], 1 + FROM_PRESS)
    assert alive[gone[0] - 1] == [True, False]


def test_a_grenade_cooked_past_its_fuse_goes_off_in_the_hand() -> None:
    gone, alive, _, _ = _run([ExplosiveCommand(0, 1, 0, "frag", 6, cook=6.0)], [{"frag": 1}, {}])
    assert _near(gone[0], 1 + FROM_PRESS)
    assert alive[gone[0] - 1] == [False, True], "the holder dies and the target is not hit"


def test_a_cancel_of_a_cookable_grenade_leaves_it_to_go_off_in_the_hand() -> None:
    gone, alive, _, _ = _run([ExplosiveCommand(0, 1, 0, "frag", 6, cook=1.0, cancel=True)], [{"frag": 1}, {}])
    assert _near(gone[0], 1 + FROM_PRESS)
    assert alive[gone[0] - 1] == [False, True]


def test_a_cancel_of_a_grenade_that_is_not_cookable_keeps_it() -> None:
    cancel = ExplosiveCommand(0, 1, 0, "frag", 6, cook=1.0, cancel=True)
    gone, alive, state, _ = _run([cancel], [{"frag": 1}, {}], facts=_facts(cookable=0.0))
    assert gone == [-1]
    assert alive[-1] == [True, True]
    assert int(np.asarray(state["count"])[0, 0, 0]) == 1, "the player keeps the grenade"


def test_a_holder_killed_with_an_armed_grenade_drops_it_and_it_goes_off_on_its_remaining_fuse() -> None:
    # The defender's frag kills the attacker at tick 46; the attacker pressed its own throw at the defender's area
    # at tick 36 and has not released it yet, so it falls where the attacker died (area 1), not on the defender.
    commands = [ExplosiveCommand(0, 1, 1, "frag", 1), ExplosiveCommand(0, 36, 0, "frag", 10)]
    gone, alive, _, batch = _run(commands, [{"frag": 1}, {"frag": 1}], defender=10)
    assert _near(gone[0], 1 + DEFENDER_FROM_PRESS)
    assert alive[gone[0] - 1] == [False, True]
    assert _near(gone[1], gone[0] + FROM_DROP)
    # The defender stands 900 units from where the holder died, out of the blast radius (750), and in it at the target.
    assert float(np.asarray(batch.health)[0, 1]) == 100.0, "the dropped grenade did not go off at the target area"


def test_a_grenade_released_before_the_death_still_goes_off_at_its_target() -> None:
    commands = [ExplosiveCommand(0, 1, 1, "frag", 1), ExplosiveCommand(0, 21, 0, "frag", 6)]
    gone, alive, _, _ = _run(commands, [{"frag": 1}, {"frag": 1}])
    assert _near(gone[1], 21 + FROM_PRESS)
    assert alive[-1] == [False, False]


def test_with_the_switch_off_a_grenade_goes_off_a_fuse_after_the_command() -> None:
    gone, _, _, _ = _run(
        [ExplosiveCommand(0, 1, 0, "frag", 6, cook=2.5)], [{"frag": 1}, {}], features=ExplosiveFeatures(frag=True)
    )
    assert gone[0] == 1 + FROM_DROP


def test_a_holder_killed_while_keeping_a_cooked_grenade_records_the_drop_and_keeps_the_fuse() -> None:
    kept = ExplosiveCommand(0, 20, 0, "frag", 10, cook=1.0, cancel=True)
    commands = [ExplosiveCommand(0, 1, 1, "frag", 1), kept]
    gone, alive, state, _ = _run(commands, [{"frag": 1}, {"frag": 1}], defender=10)
    assert alive[gone[0] - 1] == [False, True]
    assert _near(int(np.asarray(state["drop_tick"])[0, 1]), gone[0])
    assert _near(int(np.asarray(state["blast_tick"])[0, 1]), 20 + FROM_PRESS), "the cooked fuse keeps running"
    assert _near(gone[1], 20 + FROM_PRESS)


def test_a_holder_killed_by_its_own_cooked_grenade_never_drops_it() -> None:
    _, _, state, _ = _run([ExplosiveCommand(0, 1, 0, "frag", 6, cook=6.0)], [{"frag": 1}, {}])
    assert int(np.asarray(state["drop_tick"])[0, 0]) == -1
