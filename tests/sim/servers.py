"""Which server an environment of a test plays: the one of its configuration, or a draw as in training.

Levels 1 and 2 draw the server's settings from the seed. A value that training starts to draw would so change what every
scene with a seed plays. `tests/sim/conftest.py` puts `sample` in the place of `settings.sample_settings`: a test plays
the server it names, and only one with the marker `drawn_server`, or code inside `drawn_servers`, a drawn one."""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Generator

from mapgen.sim import settings
from mapgen.sim.settings import GameSettings

_draw = settings.sample_settings
_draws = False


def sample(seed: int, base: GameSettings = settings.ROUND_SERVER) -> GameSettings:
    """`base`, or a draw for `seed` where the test asks for one."""
    return _draw(seed, base) if _draws else base


@contextlib.contextmanager
def drawn_servers(draws: bool = True) -> Generator[None]:
    """Inside it environments play drawn servers (or, without `draws`, their own)."""
    global _draws  # noqa: PLW0603 - one switch for the process
    before, _draws = _draws, draws
    try:
        yield
    finally:
        _draws = before


def install() -> None:
    """Put `sample` where `sample_settings` is, also in modules that have it already."""
    for name, module in list(sys.modules.items()):
        if name.startswith("mapgen.") and getattr(module, "sample_settings", None) is _draw:
            vars(module)["sample_settings"] = sample
