"""When a thrown item leaves the hand and when its fuse starts are data of the item: a release comes
``max(pull / rate, hold) + delay`` after the press (`mapgen.sim.throwtimes`)."""

from __future__ import annotations

import numpy as np
import pytest

from mapgen.sim import grenadeenv, guns, jaxexplosives, throwtimes, weapon_timings
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import GONE_OFF, PENDING, ticks
from tests.sim.test_contact_frag import _kit, _own, _slot, _throw, _until
from tests.sim.test_thrown_items import NEW, _made_up

BOT = guns.BOT_PRIME_RATE
STOCK = 0.85
FRAG, BUNDLE = "weapon_m67", "weapon_geballteladung"
# Seconds from the press to the release in the engine, by item: overhand, underhand. The attackers who let go at once
# are the measured rows; these are the throws of the defenders' bots, which the rows do not hold.
TAPPED = {
    FRAG: (0.687, 0.578),
    "weapon_m26a2": (0.687, 0.578),
    "weapon_molotov": (0.796, 0.796),
    BUNDLE: (0.796, 1.437),
}
HELD = {FRAG: (0.984, 0.984), "weapon_molotov": (0.984, 0.984), BUNDLE: (1.062, 1.781)}


@pytest.mark.parametrize(("measured", "hold"), [(TAPPED, 0.0), (HELD, STOCK)])
def test_the_pull_plays_faster_and_the_delay_of_the_throw_does_not(
    measured: dict[str, tuple[float, float]], hold: float
) -> None:
    for item, seconds in measured.items():
        kind = "bundle" if item == BUNDLE else "fire" if item == "weapon_molotov" else "frag"
        times = throwtimes.of(item, kind)
        assert times is not None
        for underhand, value in enumerate(seconds):
            assert times.release(underhand, BOT, hold) == pytest.approx(value, abs=weapon_timings.TICK), (
                item,
                underhand,
            )


def test_each_item_has_its_own_fuse_start_and_the_bot_teams_is_the_events_saving_sooner() -> None:
    frag, bundle = throwtimes.of(FRAG, "frag"), throwtimes.of(BUNDLE, "bundle")
    assert frag is not None
    assert bundle is not None
    assert (frag.fuse_start(), bundle.fuse_start()) == (1.375, 1.5625)
    # The event of the pull comes at tick 88 (frag) and 111 (bundle), and three times as soon in the bot team's.
    assert frag.fuse_start(BOT) == (88 - 58) / 64
    assert bundle.fuse_start(BOT) == (100 - 74) / 64


def test_a_hold_past_the_pull_leaves_the_delay_after_it() -> None:
    frag, bundle = list(grenadeenv.ENTITIES).index("frag"), list(grenadeenv.ENTITIES).index("bundle")
    kinds = np.asarray([frag, bundle, bundle])
    underhand = np.asarray([False, False, True])
    got = grenadeenv.press_seconds(kinds, underhand, np.full(3, 3.0))
    np.testing.assert_allclose(got - 3.0, [8 / 64, 13 / 64, 59 / 64])


@pytest.mark.parametrize(("contact", "fuse_start", "release"), [(False, 2.0, 2.6), (True, 2.0, 2.6)])
def test_a_new_item_with_rows_of_its_own_plays_them(
    contact: bool, fuse_start: float, release: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    fuse = 4.0
    _made_up(monkeypatch, **({"FuseTime": None, "ImpactDetonation": 1.0} if contact else {"FuseTime": fuse}))
    rows = dict(throwtimes.measurements())
    rows[NEW] = {"release": [release, release], "pulls": ["bake", "low"], "fuse_start": fuse_start}
    monkeypatch.setattr(throwtimes, "measurements", lambda: rows)
    batch = _throw(_kit(NEW))
    _until(batch, PENDING)
    slot = _slot(batch)
    pressed = _own(batch, "command_tick")[slot]
    if contact:
        assert _own(batch, "land_release")[slot] - pressed == ticks(release)
    else:
        assert (_own(batch, "blast_tick")[slot] - pressed) * TICK == pytest.approx(fuse_start + fuse, abs=TICK)
        assert _own(batch, "command_state")[slot] != GONE_OFF


def test_a_stock_bot_of_the_bot_team_holds_its_button() -> None:
    times = jaxexplosives.item_times(["frag", "bundle"])
    frag, bundle = times.release[0], times.release[1]
    # rows: bot team x stock bot x (overhand, underhand), in steps of 0.1 s.
    assert frag.tolist() == [[[18, 15], [18, 15]], [[7, 6], [10, 10]]]
    assert bundle.tolist() == [[[20, 25], [20, 25]], [[8, 14], [11, 18]]]
    assert times.fuse[:2].tolist() == [[14, 5], [16, 4]]
