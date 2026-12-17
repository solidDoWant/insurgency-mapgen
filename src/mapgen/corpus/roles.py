"""The corpus roles by map name. Light on purpose: tests and tools read it without loading the simulator."""

from collections.abc import Iterable
from typing import Final

# The thirteen stock checkpoint maps.
STOCK_MAPS: Final = (
    "buhriz_coop",
    "contact_coop",
    "district_coop",
    "drycanal_coop",
    "embassy_coop",
    "heights_coop",
    "market_coop",
    "ministry_coop",
    "revolt_coop",
    "siege_coop",
    "sinjar_coop",
    "tell_coop",
    "verticality_coop",
)
# The workshop ladder maps. They are a training-only role: they never join the calibration's fit or its held-out
# set, and the generator does not learn from them. Their game modes and scale differ from the stock coop maps.
WORKSHOP_MAPS: Final = (
    "crash_course",
    "cs_assault",
    "hard_rain",
    "iron_express",
    "karkar_b11",
    "the_sacrifice",
)

# Maps the project's generator writes are named `mg_<name>_coop`. They are for evaluation only: bot training never
# plays them, so the bots stay a human-grounded judge of the generator.
GENERATED_MAP_PREFIX: Final = "mg_"


def generated_maps(names: Iterable[str]) -> list[str]:
    """The names among `names` that are the generator's maps, sorted."""
    return sorted(n for n in set(names) if n.startswith(GENERATED_MAP_PREFIX))


def refuse_generated_maps(names: Iterable[str], what: str) -> None:
    """Raise ValueError when any of `names` is a generated map; `what` says which setting holds them."""
    found = generated_maps(names)
    if found:
        raise ValueError(f"{what} names generated maps, which are for evaluation only, never training: {found}")
