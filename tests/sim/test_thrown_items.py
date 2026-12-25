"""A kit's frag plays the theater entry of its item (`mapgen.sim.thrown`), whatever the item is called."""

from __future__ import annotations

import copy
import math
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import explosives, grenadeenv, kit_draw, kit_values, theater_reads, thrown
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import FRAG, GONE_OFF, PENDING
from mapgen.sim.jaxexplosives import JaxExplosives
from tests.sim.test_contact_frag import _kit, _own, _slot, _throw, _until
from tests.sim.test_kit_table import _table

NEW, ENTITY = "weapon_made_up", "grenade_made_up"


def _made_up(monkeypatch: pytest.MonkeyPatch, **changes: float | None) -> None:
    """Adds a grenade that no list of the simulator names: the M67's entry with another name and `changes` to its
    explosive (a key with None is gone)."""
    items = copy.deepcopy(theater_reads.load_items())
    items["weapons"][NEW] = {**items["weapons"]["weapon_m67"], "entity": ENTITY}
    cells = copy.deepcopy(items["explosives"]["grenade_m67"])
    for key, value in changes.items():
        if value is None:
            del cells[key]
        else:
            cells[key] = {"value": value, "source": "a test"}
    items["explosives"][ENTITY] = cells
    monkeypatch.setattr(theater_reads, "load_items", lambda: items)
    weight = kit_values.weapon_weight
    monkeypatch.setattr(kit_values, "weapon_weight", lambda name: weight("weapon_m67" if name == NEW else name))


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("weapon_m67", (160.0, 750.0, 40.0, 4.0, False)),
        ("weapon_f1", (160.0, 750.0, 40.0, 4.0, False)),
        ("weapon_m26a2", (160.0, 750.0, 50.0, 0.0, True)),
    ],
)
def test_the_frags_of_the_server_play_as_its_theater_has_them(name: str, expected: tuple[Any, ...]) -> None:
    assert tuple(thrown.check(name))[:5] == expected
    assert set(thrown.thrown_names()) == {n for n, kind in thrown.kinds().items() if kind != "launcher"}


def test_the_kinds_that_the_theater_entries_give_are_those_of_the_server_items() -> None:
    assert thrown.kinds() == {
        "weapon_anm14": "incendiary",
        "weapon_at4": "launcher",
        "weapon_c4_clicker": "c4",
        "weapon_c4_ied": "c4",
        "weapon_f1": "frag",
        "weapon_geballteladung": "bundle",
        "weapon_law": "launcher",
        "weapon_m18": "smoke",
        "weapon_m18_ins": "smoke",
        "weapon_m18_us": "smoke",
        "weapon_m26a2": "frag",
        "weapon_m67": "frag",
        "weapon_m79": "launcher",
        "weapon_m79_napalm": "launcher",
        "weapon_m79_smoke": "launcher",
        "weapon_m84": "flash",
        "weapon_molotov": "fire",
        "weapon_rpg7": "launcher",
    }
    assert set(thrown.launchers()) == {
        "weapon_at4",
        "weapon_law",
        "weapon_m79",
        "weapon_m79_napalm",
        "weapon_m79_smoke",
        "weapon_rpg7",
    }


def test_an_item_of_no_known_kind_is_an_error_that_names_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _made_up(monkeypatch)
    theater_reads.load_items()["weapons"][NEW]["weapon_class"] = "grenade_glue"
    assert thrown.kind_of(NEW) is None
    with pytest.raises(kit_draw.KitDrawError, match=NEW):
        _table([[_kit(NEW)]])


def test_every_thrown_item_of_the_server_can_be_played() -> None:
    for name in thrown.thrown_names():
        thrown.check(name)


@pytest.mark.parametrize(
    ("item", "changes", "why"),
    [
        ("weapon_m18", {"ImpactDetonation": 1.0, "FuseTime": None}, "ImpactDetonation on a smoke"),
        ("weapon_m84", {"DetonateFlashDuration": None}, "no flash"),
        ("weapon_molotov", {"AreaDamageAmount": None}, "burning area"),
        ("weapon_molotov", {"Cookable": 1.0}, "Cookable"),
        ("weapon_c4_clicker", {"DetonateDamageRadius": None}, "no blast"),
    ],
)
def test_a_combination_that_no_kind_plays_is_an_error_that_names_it(
    monkeypatch: pytest.MonkeyPatch, item: str, changes: dict[str, float | None], why: str
) -> None:
    items = copy.deepcopy(theater_reads.load_items())
    cells = items["explosives"][items["weapons"][item]["entity"]]
    for key, value in changes.items():
        if value is None:
            del cells[key]
        else:
            cells[key] = {"value": value, "source": "a test"}
    monkeypatch.setattr(theater_reads, "load_items", lambda: items)
    with pytest.raises(thrown.ThrownError, match=f"{item}.*{why}"):
        thrown.check(item)


def test_the_throw_tables_fly_the_speed_of_the_server_grenades() -> None:
    assert explosives.throw_speed().value == 1000.0
    assert (explosives.PRONE_THROW_SPEED, explosives.ROLL_SPEED, explosives.ROLL_UP_SPEED) == (620.0, 425.0, 250.0)
    assert (explosives.PRONE_ROLL_SPEED, explosives.PRONE_ROLL_UP_SPEED) == (350.0, 200.0)


def test_a_made_up_frag_goes_off_at_its_own_fuse_and_hurts_by_its_own_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    damage, radius, fuse = 90.0, 600.0, 3.0
    _made_up(monkeypatch, DetonateDamage=damage, DetonateDamageRadius=radius, FuseTime=fuse)
    batch = _throw(_kit(NEW), defender=7)
    _until(batch, PENDING)
    slot = _slot(batch)
    held = (_own(batch, "blast_tick")[slot] - _own(batch, "command_tick")[slot]) * TICK
    assert held == pytest.approx(grenadeenv.FUSE_START[0] + fuse, abs=2 * TICK)
    while _own(batch, "command_state")[slot] != GONE_OFF:
        before = float(np.asarray(batch.state["health"])[0, 1])
        eye = np.asarray(batch._eyes({k: v[0] for k, v in batch.state.items()}))[1]
        batch.step()
    point = _own(batch, "land_point")[slot]
    hook = batch.hooks[2]
    assert isinstance(hook, JaxExplosives)
    rise = np.asarray(hook._rise)[FRAG]
    away = float(np.linalg.norm(eye - point - rise))
    assert away < radius
    lost = before - float(np.asarray(batch.state["health"])[0, 1])
    # In the open the whole share reaches the eye and the body.
    assert lost == pytest.approx(damage * (1.0 - away / radius), rel=0.02)


def test_a_made_up_frag_with_no_fuse_goes_off_where_it_first_touches(monkeypatch: pytest.MonkeyPatch) -> None:
    _made_up(monkeypatch, FuseTime=None, ImpactDetonation=1.0, DetonatePenetrationRadius=70.0)
    batch = _throw(_kit(NEW))
    _until(batch, PENDING)
    slot = _slot(batch)
    release = _own(batch, "land_release")[slot]
    air = (_own(batch, "blast_tick")[slot] - release) * TICK
    assert air == pytest.approx(float(_own(batch, "land_air")[slot]), abs=2 * TICK)
    assert release - _own(batch, "command_tick")[slot] == round(grenadeenv.RELEASE[0] / TICK)


def test_the_item_rows_are_read_on_the_device(monkeypatch: pytest.MonkeyPatch) -> None:
    _made_up(monkeypatch, DetonateDamage=90.0, DetonatePenetrationRadius=70.0)
    batch = _throw(_kit(NEW))
    batch.step()
    hook = batch.hooks[2]
    assert isinstance(hook, JaxExplosives)
    names = thrown.thrown_names()
    items = jnp.asarray([names.index(NEW), names.index("weapon_m26a2"), -1])
    found = hook.item_values(jnp.full(3, FRAG), items)
    assert [float(v) for v in found.damage] == [90.0, 160.0, 160.0]
    assert [float(v) for v in found.penetration_radius] == [70.0, 50.0, 40.0]
    assert [bool(v) for v in found.contact] == [False, True, False]
    assert [int(v) for v in found.fuse_ticks] == [round(4.0 / TICK), 0, round(4.0 / TICK)]
    assert np.asarray(found.throw_speed).tolist() == [[1000.0] * 3, [620.0] * 3]
    assert [float(v) for v in found.radius] == [750.0] * 3
    assert not math.isnan(float(found.arm_ticks.sum()))


@pytest.mark.parametrize(
    ("changes", "why"),
    [
        ({"ImpactDetonation": 1.0}, "together with a FuseTime"),
        ({"FuseTime": None}, "neither"),
        ({"ArmDelay": 0.1}, "ArmDelay"),
        ({"Cookable": 0.0}, "Cookable"),
        ({"Gravity": 1.0}, "Gravity"),
        ({"DetonateDamage": None}, "no blast"),
    ],
)
def test_a_frag_the_simulator_cannot_play_is_an_error_that_names_it(
    monkeypatch: pytest.MonkeyPatch, changes: dict[str, float | None], why: str
) -> None:
    _made_up(monkeypatch, **changes)
    with pytest.raises(kit_draw.KitDrawError, match=f"{NEW}.*{why}"):
        _table([[_kit(NEW)]])


def test_a_throw_speed_of_its_own_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _made_up(monkeypatch)
    theater_reads.load_items()["weapons"][NEW] = copy.deepcopy(theater_reads.load_items()["weapons"][NEW])
    theater_reads.load_items()["weapons"][NEW]["throw"]["GrenadeThrowSpeed"]["value"] = 1200.0
    with pytest.raises(kit_draw.KitDrawError, match=f"{NEW}.*GrenadeThrowSpeed"):
        _table([[_kit(NEW)]])
