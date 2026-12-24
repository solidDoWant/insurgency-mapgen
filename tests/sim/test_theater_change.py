"""A changed value and a new item in the theater's files play as they are written, with no change of code: the text goes
through the reader of `mapgen.sim.items`, and the item that a kit holds plays it."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.build import theater as theater_files
from mapgen.sim import explosives, grenadeenv, kit_values, theater_reads, thrown
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import (
    C4,
    FIRE,
    FLASH,
    GONE_OFF,
    PENDING,
    SMOKE,
    ExplosiveCommand,
    ExplosiveFeatures,
)
from mapgen.sim.jaxbatch import JaxBatch, JaxPolicies
from mapgen.sim.jaxexplosives import LYING, NO_CHARGE, JaxExplosives
from mapgen.sim.jaxkits import JaxKits
from mapgen.sim.kit_draw import DrawnKit
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_batch_reload_throw import _team
from tests.sim.test_contact_frag import _own
from tests.sim.test_explosive_use import NO_WALL
from tests.sim.test_hull_clip import _box_mesh
from tests.sim.test_one_sight import FLOOR
from tests.sim.test_kit_table import RIFLEMAN, _table

SMOKE_FUSE, BURN_SECONDS, C4_RADIUS = 6.0, 5.0, 600.0
FLASH_DURATION, FLASH_REACH = 5.0, 800.0


def _text(name: str, block: Mapping[str, Any], depth: int = 0) -> str:
    """The theater file's text of `block`: one key on a line."""
    pad = "    " * depth
    lines = [
        _text(key, value, depth + 1) if isinstance(value, Mapping) else f'{pad}    "{key}" "{value}"'
        for key, value in block.items()
    ]
    return "\n".join([f'{pad}"{name}"', pad + "{", *lines, pad + "}"])


# The changed entries as a theater file holds them: three values of the server's theater, and an item of its own.
THEATER: Final = _text(
    "theater",
    {
        "explosives": {
            "grenade_m18": {"entity_class": "grenade_smoke", "FuseTime": SMOKE_FUSE},
            "grenade_molotov": {
                "entity_class": "grenade_aoe",
                "DetonateDamage": 100,
                "DetonateDamageRadius": 240,
                "FuseTime": 0,
                "ImpactDetonation": 1,
                "Cookable": 0,
                "AreaDamageTime": BURN_SECONDS,
                "AreaDamageFrequency": 0.44,
                "AreaDamageMinRadius": 240,
                "AreaDamageMaxRadius": 260,
                "AreaDamageGrowSpeed": 9,
                "AreaDamageAmount": 18,
            },
            "grenade_c4": {
                "entity_class": "remote",
                "DetonateDamage": 380,
                "DetonateDamageRadius": C4_RADIUS,
                "DetonatePenetrationRadius": 240,
                "FuseTime": 0.5,
            },
            "grenade_made_up": {
                "entity_class": "grenade_flash",
                "DetonateDamage": 6,
                "DetonateDamageRadius": FLASH_REACH,
                "DetonateFlashDuration": FLASH_DURATION,
                "FuseTime": 2,
            },
        },
        "weapons": {
            "weapon_made_up": {
                "weapon_class": "grenade_flash",
                "weapon_type": "grenade",
                "weapon_slot": "explosive",
                "import": "weapon_grenade_base",
                "explosives": {"entity": "grenade_made_up", **thrown.throw_speeds()},
            }
        },
    },
)


@pytest.fixture
def changed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Mapping[str, Any]:
    """The server's items with those of `THEATER` in place of their old entries."""
    path = tmp_path / "changed.theater"
    path.write_text(THEATER)
    read = theater_reads.items(theater_files.load_path(path))
    old = theater_reads.load_items()
    items = {**old, **{part: {**old[part], **read[part]} for part in ("weapons", "explosives")}}
    monkeypatch.setattr(theater_reads, "load_items", lambda: items)
    # The kit values of a new weapon are made from the theater by the same command.
    weight = kit_values.weapon_weight
    monkeypatch.setattr(kit_values, "weapon_weight", lambda n: weight("weapon_m84" if n == "weapon_made_up" else n))
    return items


def _batch(weapon: str, kind: int) -> JaxBatch:
    """An attacker whose kit holds `weapon` asks for a throw of `kind` at the sixth area, where a defender stands (`kind`
    -1: nobody asks)."""
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((6,),))]
    kit = DrawnKit(RIFLEMAN, "security", explosives=((weapon, 1),))
    none = DrawnKit(RIFLEMAN, "security")
    hooks = (
        *([JaxPolicies(sim, {ATTACK: _team(kind=kind, area=6)}, [1])] if kind >= 0 else []),
        JaxKits(_table([[kit], [none]])),
        JaxExplosives(
            explosives.build_tables(sim, _box_mesh([FLOOR])),
            [{}, {}],
            features=ExplosiveFeatures(frag=True, smoke=True, flash=True, c4=True, fire=True, fuse_timing=True),
            policy_throws=True,
        ),
    )
    return JaxBatch(sim, agents, seed=3, rounds=1, time_limit=40.0, hooks=hooks, ends_on_arrival=False)


def _slot(batch: JaxBatch) -> int:
    (slots,) = np.nonzero(_own(batch, "land_release") >= 0)
    return int(slots[0])


def _until_gone_off(batch: JaxBatch) -> int:
    for _ in range(900):
        batch.step()
        if (_own(batch, "land_release") >= 0).any() and _own(batch, "command_state")[_slot(batch)] == GONE_OFF:
            return _slot(batch)
    raise AssertionError("nothing went off")


def test_a_smoke_with_another_fuse_goes_off_at_that_fuse(changed: Mapping[str, Any]) -> None:
    batch = _batch("weapon_m18", SMOKE)
    for _ in range(3):
        batch.step()
    slot = _slot(batch)
    assert _own(batch, "command_state")[slot] == PENDING
    held = (_own(batch, "blast_tick")[slot] - _own(batch, "command_tick")[slot]) * TICK
    assert held == pytest.approx(grenadeenv.FUSE_START[0] + SMOKE_FUSE, abs=2 * TICK)


def test_a_molotov_with_another_burn_time_burns_that_long(changed: Mapping[str, Any]) -> None:
    # A throw that is ordered, not asked for by a policy: it lands at its target area.
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((6,),))]
    kit = DrawnKit(RIFLEMAN, "security", explosives=(("weapon_molotov", 1),))
    hooks = (
        JaxKits(_table([[kit], [DrawnKit(RIFLEMAN, "security")]])),
        JaxExplosives(
            explosives.build_tables(sim, NO_WALL),
            [{"fire": 1}, {}],
            [ExplosiveCommand(0, 1, 0, "fire", 6)],
            features=ExplosiveFeatures(fire=True),
        ),
    )
    batch = JaxBatch(sim, agents, seed=3, rounds=1, time_limit=40.0, hooks=hooks, ends_on_arrival=False)
    for _ in range(300):
        batch.step()
        if (np.asarray(batch.state["fire_start"]) >= 0).any():
            break
    burnt = []
    for _ in range(round(15.0 / TICK)):
        batch.state["health"] = jnp.full((1, 2), 100.0, jnp.float32)
        batch.step()
        if float(np.asarray(batch.state["health"])[0, 1]) < 100.0:
            burnt.append(int(batch.tick))
    start = int(np.asarray(batch.state["fire_start"]).max())
    assert (burnt[-1] - start) * TICK == pytest.approx(BURN_SECONDS, abs=0.5)


def test_a_made_up_flash_blinds_by_its_own_numbers(changed: Mapping[str, Any]) -> None:
    batch = _batch("weapon_made_up", FLASH)
    slot = _until_gone_off(batch)
    lasts = int(np.asarray(batch.state["blind_ticks"])[0, 1]) * TICK
    held = (_own(batch, "blast_tick")[slot] - _own(batch, "command_tick")[slot]) * TICK
    assert held == pytest.approx(grenadeenv.FUSE_STARTS[2][0] + 2.0, abs=2 * TICK)
    # The defender stands where it lands: in front, beside or behind, and within a few units of it.
    full = FLASH_DURATION / 1.4
    assert any(lasts == pytest.approx(full * side, rel=0.1) for side in (1.0, 0.75, 0.6)), lasts


def test_a_c4_with_another_radius_reaches_that_far(changed: Mapping[str, Any]) -> None:
    batch = _batch("weapon_c4_clicker", -1)
    for name in ("throw_request_kind", "throw_request_area"):
        batch.state[name] = jnp.full((1, 2), -1, jnp.int32)
    batch.state["detonate_request"] = jnp.zeros((1, 2), jnp.bool_)
    batch.step()
    defender = np.asarray(batch.state["positions"])[0, 1]
    gap = 500.0
    own = batch.hook_state[1]
    for name, value in (("charge_state", LYING), ("charge_at", np.add(defender, (gap, 0.0, 0.0))), ("charge_area", 5)):
        column = np.array(own[name])
        column[0, 0] = value
        own[name] = jnp.asarray(column)
    eye = np.asarray(batch._eyes({k: v[0] for k, v in batch.state.items()}))[1]
    hook = batch.hooks[1]
    assert isinstance(hook, JaxExplosives)
    away = float(np.linalg.norm(eye - np.asarray(own["charge_at"])[0, 0] - np.asarray(hook._rise)[C4]))
    batch.state["detonate_request"] = jnp.asarray([[True, False]])
    for _ in range(200):
        batch.step()
        batch.state["detonate_request"] = jnp.zeros((1, 2), jnp.bool_)
    own = batch.hook_state[1]
    assert int(np.asarray(own["charge_state"])[0, 0]) == NO_CHARGE
    lost = 100.0 - float(np.asarray(batch.state["health"])[0, 1])
    # By the old radius of 1200 units this would kill.
    assert lost == pytest.approx(380.0 * (1.0 - away / C4_RADIUS), rel=0.02)
