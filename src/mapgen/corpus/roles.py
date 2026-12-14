"""The corpus roles by map name. Light on purpose: tests and tools read it without loading the simulator."""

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
