"""After a switch, a learned level 0 sees and feels the gun in its hand, not the one it spawned with."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0order, level0recoil, weapon_stats
from mapgen.sim.level0hook import Level0Switches
from mapgen.sim.level1env import no_action
from tests.sim import parity_world

RIFLE, SMG = "weapon_m4a1", "weapon_mp5"
# The step in which the trigger goes down: long after the rack, and after the switch.
FIRES_AT = 40


class Seen(NamedTuple):
    """What the level 0 keeps: its steps so far and the weapon input of the last one."""

    steps: Any
    weapon: Any


def _hold(params: Any, carry: Seen, own: Any, order: Any) -> tuple[Any, Seen]:
    """Stand still, look ahead, and hold the trigger from step `FIRES_AT` on."""
    del params
    intents = level0order.to_intents(order)._replace(
        fire=carry.steps >= FIRES_AT,
        view_change=jnp.zeros(2, jnp.float32),
        move_to=jnp.int32(-1),
        has_move_point=jnp.bool_(False),
    )
    return intents, Seen(carry.steps + 1, own.own_weapon)


def _played(monkeypatch: pytest.MonkeyPatch, guns: tuple[str, str], *, switch: bool) -> tuple[Any, list[float]]:
    """The weapon input when the learner starts to fire, and its view pitch after each of the next ticks."""
    primary, secondary = guns
    monkeypatch.setattr("mapgen.sim.level1env.attacker_weapons", lambda count: [primary] * count)
    for where in ("mapgen.sim.kits.secondary_of", "mapgen.sim.level1env.secondary_of"):
        monkeypatch.setattr(where, lambda weapon, doc=None: secondary)
    source = parity_world.yard(sees=True)
    env = parity_world.level1_env(
        source,
        parity_world.FLOOR_START,
        _hold,
        switches=Level0Switches(loadout_guns="full"),
        carry=Seen(jnp.int32(0), jnp.zeros(len(weapon_stats.LAYOUT), jnp.float32)),
        secondary_gun=True,
        ahead=True,
    )
    stay = parity_world.move_to_area(env, parity_world.nearest_area(source, parity_world.FLOOR_START))
    orders = jax.tree.map(lambda x: jnp.broadcast_to(x, (1, *x.shape)), no_action(1, heads=True).orders)
    hook: Any = env.batch.hooks[0]
    weapon, pitch = None, []
    for k in range(FIRES_AT + 6):
        asks = jnp.full((1, 1), 1 if switch and k == 0 else -1, jnp.int32)
        env.step(stay._replace(orders=orders._replace(active=jnp.ones((1, 1), bool), switch_to=asks)))
        if k == FIRES_AT:
            own = env.batch.hook_state[0]
            tree = jax.tree.unflatten(hook._tree, [own[name] for name in hook._names])
            weapon = np.asarray(tree["carry"].net.weapon)[0, 0]
        if k >= FIRES_AT:
            pitch.append(float(np.asarray(env.batch.state["view"])[0, 0, 1]))
    return weapon, pitch


def test_after_a_switch_the_weapon_input_and_the_recoil_are_those_of_the_gun_in_hand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    switched, climb = _played(monkeypatch, (RIFLE, SMG), switch=True)
    spawned, spawned_climb = _played(monkeypatch, (SMG, RIFLE), switch=False)
    kept, kept_climb = _played(monkeypatch, (RIFLE, SMG), switch=False)
    assert switched.tolist() == spawned.tolist()
    assert climb == spawned_climb
    # The two guns differ in both, and the trigger was held.
    assert switched.tolist() != kept.tolist()
    assert climb != kept_climb
    assert climb[-1] != climb[0]


def test_the_gun_of_a_class_kit_kicks_with_the_grip_that_its_class_buys(monkeypatch: pytest.MonkeyPatch) -> None:
    source = parity_world.yard(sees=True)

    def climb(weapon: str) -> Any:
        monkeypatch.setattr("mapgen.sim.level1env.attacker_weapons", lambda count: [weapon] * count)
        carry = Seen(jnp.int32(0), jnp.zeros(len(weapon_stats.LAYOUT), jnp.float32))
        env = parity_world.level1_env(source, parity_world.FLOOR_START, _hold, carry=carry)
        hook: Any = env.batch.hooks[0]
        bare = level0recoil.table_of(weapon)
        return np.asarray(hook.recoil_tables.vertical)[0] / np.asarray(bare.vertical)

    # The specialist's rifle has a foregrip, the marksman's has none. The theater's fraction for the climb is 0.70.
    np.testing.assert_allclose(climb("weapon_mk18"), 0.70, rtol=1e-5)
    np.testing.assert_allclose(climb("weapon_m14"), 1.0, rtol=1e-5)
