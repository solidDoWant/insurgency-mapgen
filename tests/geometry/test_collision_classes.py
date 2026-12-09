"""Which brush entity classes go into the collision mesh, which are left out, and which the exporter does not know."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from srctools.bsp import BSP

from mapgen.geometry.collision import collision_brushes, mesh_from_brushes, unknown_brush_classes

BOX = Path(__file__).parent.parent / "fixtures" / "fixture_box" / "fixture_box.bsp"


def _as_entity(classname: str, **keys: str) -> Any:
    """The fixture room's world brushes, handed to one brush entity of `classname` instead of the world."""
    bsp = BSP(BOX)
    world_entity, world_model = next((e, m) for e, m in bsp.bmodels.items() if e["classname"] == "worldspawn")
    entity = bsp.ents.create_ent(classname=classname, **keys)
    return SimpleNamespace(
        ents=SimpleNamespace(by_class={"worldspawn": [bsp.ents.create_ent(classname="worldspawn")]}),
        bmodels={entity: world_model},
        brushes=bsp.brushes,
        world=world_entity,
    )


def _faces(classname: str, **keys: str) -> int:
    return len(mesh_from_brushes(collision_brushes(_as_entity(classname, **keys))).faces)


@pytest.mark.parametrize(
    ("classname", "keys"),
    [
        ("func_brush", {}),
        ("func_BRUSH", {}),
        ("FUNC_WALL", {}),
        ("func_lod", {}),
        ("func_lod", {"Solid": "0"}),
    ],
)
def test_solid_brush_entities_are_kept_whatever_the_case_of_their_class(classname: str, keys: dict[str, str]) -> None:
    assert _faces(classname, **keys) > 0


@pytest.mark.parametrize(
    ("classname", "keys"),
    [
        ("func_lod", {"Solid": "1"}),
        ("func_brush", {"Solidity": "1"}),
        ("func_door", {}),
        ("func_illusionary", {}),
    ],
)
def test_brush_entities_a_player_passes_or_that_move_are_left_out(classname: str, keys: dict[str, str]) -> None:
    assert _faces(classname, **keys) == 0


def test_a_brush_class_the_exporter_does_not_know_is_named_with_its_count() -> None:
    bsp = _as_entity("func_mystery_wall")
    bsp.bmodels[bsp.world] = None
    assert unknown_brush_classes(bsp) == {"func_mystery_wall": 1}


@pytest.mark.parametrize("classname", ["func_lod", "FUNC_BRUSH", "func_door", "trigger_hurt", "ins_spawnzone"])
def test_known_brush_classes_are_not_reported(classname: str) -> None:
    assert unknown_brush_classes(_as_entity(classname)) == {}
