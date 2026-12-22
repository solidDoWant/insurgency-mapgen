"""The compiled resets of two weapons whose tables have the same sizes are the same program text, so the disk cache
compiles it once."""

from typing import Any

import jax
import pytest

from mapgen.sim import level0env
from mapgen.sim.level0env import Level0Config


def _text(**changes: Any) -> str:
    """The program that `reset` compiles for a small batch with these config values, not compiled."""
    config = Level0Config(batch=2, episode_seconds=1.0, map_seeds=1, guns="full", **changes)
    program: Any = level0env._compiled_reset(config)
    arguments = level0env.map_tables(config), level0env.knob_range_array(config), level0env.weapon_tables(config)
    return program.lower(jax.random.key(0), *arguments).as_text()


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ({"weapon": "weapon_m4a1"}, {"weapon": "weapon_m16a4"}),
        ({"launcher": "weapon_rpg7"}, {"launcher": "weapon_at4"}),
        ({"weapon": "weapon_mp5", "target_health": True}, {"weapon": "weapon_akm", "target_health": True}),
    ],
)
def test_the_resets_of_two_weapons_are_one_program(one: dict[str, Any], other: dict[str, Any]) -> None:
    assert _text(**one) == _text(**other)
