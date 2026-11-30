"""Shared check of wall and doorway facts against a collision mesh."""

from typing import Any

from mapgen.geometry import CollisionMesh


def assert_walls_block_and_doorways_do_not(mesh: CollisionMesh, map_name: str, facts: dict[str, Any]) -> None:
    """Every ``blocked`` pair is hidden from each other and every ``open`` pair sees each other."""
    for pair in facts.get("blocked", []):
        assert not mesh.visible(pair["a"], pair["b"]), f"{map_name}: {pair.get('note', '')} should block"
    for pair in facts.get("open", []):
        assert mesh.visible(pair["a"], pair["b"]), f"{map_name}: {pair.get('note', '')} should be open"
