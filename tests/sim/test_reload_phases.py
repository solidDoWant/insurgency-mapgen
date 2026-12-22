"""What the gun does around a reload: the phases of a round-by-round load, the wait after a magazine is in, one reload
per press, and the reloads of a dry gun. The expected times are the engine check's (`tests/fixtures/engine_golden.json`
and the ammunition run of the TUG checkpoint theater), never this package's own constants."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import guns, weapon_stats
from mapgen.sim.constants import TICK
from mapgen.sim.guns import Gun, with_rates
from mapgen.sim.jaxguns import EMPTY, NONE, TACTICAL, gun_state, gun_tables, gun_tick
from mapgen.sim.settings import AmmoNoise

GOLDEN = json.loads((Path(__file__).parent.parent / "fixtures" / "engine_golden.json").read_text())
VALUES = {v["name"]: v.get("expected") for v in GOLDEN["values"]}
# Ammunition run: a gun with nothing in the clip or the chamber, reloaded: when the magazine is in, when it can fire.
DRY = {
    "weapon_uzi": (4.203, 5.718),
    "weapon_m16a1": (2.843, 4.640),
    "weapon_rpk": (5.312, 6.031),
    "weapon_mp5": (3.140, 4.531),
    "weapon_scar": (2.843, 4.578),
}
# The gap from the magazine in the gun to the first shot after a tactical reload, with fire held.
GAPS = {"weapon_m4a1": 1.03, "weapon_ak74": 0.92, "weapon_mp5": 0.86}
QUIET = AmmoNoise(shot=0.0, under_fire=0.0, per_burst_round=0.0, per_second=0.0)
EXACT = 1e-3


def _gun(weapon: str) -> Gun:
    doc = weapon_stats.load()
    return weapon_stats.gun(doc, weapon_stats.configure(doc, weapon))


def _magazine_guns() -> list[str]:
    return sorted(w for w, g in guns.GUNS.items() if not g.round_by_round)


@cache
def _program(loop: Any) -> Any:
    return jax.jit(loop)


def _loop(tables: Any, state: Any, fire: Any, press: Any, key: Any) -> Any:
    count = fire.shape[1]
    yes = jnp.ones(count, bool)

    def one(g: Any, inputs: Any) -> Any:
        held, asked, k = inputs
        g = gun_tick(
            tables,
            g,
            alive=yes,
            aiming=held,
            live=yes,
            tick=jnp.int32(1),
            target=jnp.zeros(count, jnp.int32),
            key=k,
            noise=QUIET,
            reload_request=asked,
        )
        return g, {name: g[name] for name in ("clip", "kind", "shots", "shot_at", "estimate", "mags")}

    return jax.lax.scan(one, state, (fire, press, jax.random.split(key, fire.shape[0])))[1]


def _play(
    played: list[Gun], clips: list[int], seconds: float, *, fire: Any = None, press_at: float = 0.0
) -> dict[str, np.ndarray[Any, Any]]:
    """Every gun after each tick of `seconds`, from `clips` rounds, with one reload press at `press_at` and the trigger
    held where `fire(time)` says so. ``shot_time`` is each round's time from the press, NaN with none."""
    ticks = round(seconds / TICK)
    tables = gun_tables(played)
    state = {k: jnp.asarray(v[0]) for k, v in gun_state(played, tables, 1).items()}
    state |= {"clip": jnp.asarray(clips, jnp.int32), "estimate": jnp.asarray(clips, jnp.float32)}
    times = np.arange(ticks) * TICK
    held = np.zeros((ticks, len(played)), bool) if fire is None else np.stack([[fire(t)] * len(played) for t in times])
    press = np.tile((np.arange(ticks) == round(press_at / TICK))[:, None], (1, len(played)))
    out = _program(_loop)(tables, state, jnp.asarray(held, bool), jnp.asarray(press), jax.random.key(0))
    seen = {k: np.asarray(v) for k, v in out.items()}
    # The press acts at the end of its tick.
    start = (round(press_at / TICK) + 1) * TICK
    seen["shot_time"] = np.where(seen["shots"] > 0, times[:, None] + seen["shot_at"] - start, np.nan)
    return seen


def _ends(seen: dict[str, Any], agent: int = 0) -> int:
    """The tick, counted from the press, in which the reload ended."""
    kind = seen["kind"][:, agent]
    return int(np.flatnonzero((kind[1:] == NONE) & (kind[:-1] != NONE))[0]) + 1


def _always(_: float) -> bool:
    return True


# --- round by round --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("weapon", "row", "clip", "loads"),
    [
        # The old runs emptied the clip with a round still in the chamber.
        ("weapon_m590", "empty", 1, 8),
        ("weapon_m590", "tactical", 7, 2),
        ("weapon_m40a1", "empty", 0, 5),
        ("weapon_m40a1", "tactical", 3, 3),
    ],
)
def test_a_round_by_round_load_takes_the_measured_time(weapon: str, row: str, clip: int, loads: int) -> None:
    seen = _play([_gun(weapon)], [clip], 12.0)
    assert _ends(seen) * TICK == pytest.approx(float(VALUES[f"reload.{weapon}.{row}.seconds"]), abs=TICK)
    assert seen["clip"][-1, 0] == clip + loads


def test_the_semi_automatic_and_the_long_pump_shotgun_take_their_measured_time() -> None:
    # The end phase: 0.390 s for the m1014 and 0.328 s for the m1897, after the last of the rounds.
    for weapon, start, step, end in (
        ("weapon_m1014", 1.203, 0.875, 0.390),
        ("weapon_doi2ins_m1897", 1.125, 0.7343, 0.328),
    ):
        gun = _gun(weapon)
        assert gun.magazine is not None
        seen = _play([gun], [gun.magazine - 1], 12.0)
        assert seen["clip"][-1, 0] == gun.magazine + 1
        assert _ends(seen) * TICK == pytest.approx(start + step + end, abs=TICK)


@pytest.mark.parametrize(
    ("weapon", "rounds"),
    # The server tick, from the press, in which each round is in after the first. The gun had an empty chamber.
    [("weapon_m1014", (248, 304, 360, 416)), ("weapon_doi2ins_m1897", (212, 259, 306, 353, 400))],
)
def test_a_dry_shotgun_fills_its_tube_at_the_measured_times(weapon: str, rounds: tuple[int, ...]) -> None:
    seen = _play([_gun(weapon)], [0], 12.0)
    clips = seen["clip"][:, 0]
    got = [int(np.flatnonzero(clips == count)[0]) for count in range(2, len(rounds) + 2)]
    np.testing.assert_allclose(np.asarray(got) * TICK * 64, rounds, atol=TICK * 64)
    assert clips[-1] == len(rounds) + 1


# Weapon, press: rounds loaded, reload end, first shot (None: no shot). Engine check, 3 of 3 tries each.
HOLDS = [
    ("weapon_m40a1", False, 5, 4.953, 6.015),
    ("weapon_m40a1", True, 0, 0.890, None),
    ("weapon_m590", False, 9, 8.781, 9.406),
    ("weapon_m590", True, 1, 2.906, 3.531),
]


@pytest.mark.parametrize(("weapon", "early", "loaded", "end", "shot"), HOLDS)
def test_a_dry_load_ends_and_fires_as_measured(
    weapon: str, early: bool, loaded: int, end: float, shot: float | None
) -> None:
    pressed = 2 * TICK if early else end - TICK
    seen = _play([_gun(weapon)], [0], 12.0, fire=lambda t: t >= pressed)
    fired = seen["shot_time"][:, 0]
    assert seen["clip"][: _ends(seen) + 1, 0].max() == loaded
    assert _ends(seen) * TICK == pytest.approx(end, abs=TICK)
    if shot is None:
        assert np.isnan(fired).all()
        assert seen["clip"][-1, 0] == 0
    else:
        assert np.nanmin(fired) == pytest.approx(shot, abs=0.05)


def test_a_trigger_held_since_before_the_load_does_not_stop_a_dry_bolt_rifle() -> None:
    seen = _play([_gun("weapon_m40a1")], [0], 8.0, fire=_always)
    # With a round in the gun the bot taps again, which ends the load after the round then under way.
    assert np.nanmin(seen["shot_time"]) == pytest.approx(1.25 + 0.8125 + 1.515, abs=0.05)


def test_a_fire_press_lets_the_round_under_way_go_in() -> None:
    # Pressed 0.3 s into the second round (the first is in at 1.125 s, the second at 1.859 s).
    seen = _play([_gun("weapon_m590")], [4], 5.0, fire=lambda t: t >= 1.125 + 0.4)
    before = np.flatnonzero(seen["shots"][:, 0])[0] - 1
    assert seen["clip"][before, 0] == 6
    assert np.nanmin(seen["shot_time"]) == pytest.approx(1.125 + 0.7343 + 0.953, abs=0.05)


def test_the_enfield_loads_to_its_end_whatever_the_trigger_does() -> None:
    seen = _play([_gun("weapon_enfield")], [0], 16.0, fire=_always)
    first = np.flatnonzero(seen["shots"][:, 0])[0]
    assert seen["clip"][first - 1, 0] == 10


# --- magazines -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("weapon", sorted(GAPS))
@pytest.mark.parametrize("held", [True, False])
def test_a_gun_waits_the_measured_gap_after_a_tactical_reload_whatever_the_trigger_does(
    weapon: str, held: bool
) -> None:
    gun = _gun(weapon)
    assert gun.tactical is not None
    loaded = gun.tactical
    ready = loaded + GAPS[weapon]
    seen = _play([gun], [5], 6.0, fire=lambda t: held or t >= loaded + TICK, press_at=0.0)
    # The held trigger fires in the tick of the press; count from the reload on.
    after = seen["shot_time"][2:, 0]
    assert np.nanmin(after) == pytest.approx(ready, abs=0.02)


@pytest.mark.parametrize("weapon", sorted(DRY))
def test_a_dry_gun_reloads_and_fires_at_the_measured_times(weapon: str) -> None:
    loaded, ready = DRY[weapon]
    gun = _gun(weapon)
    seen = _play([gun], [0], 8.0, fire=_always)
    assert seen["kind"][0, 0] == EMPTY
    assert _ends(seen) == int(np.ceil(loaded / TICK - 1e-2))
    assert np.nanmin(seen["shot_time"]) == pytest.approx(ready, abs=0.02)
    assert seen["clip"][_ends(seen), 0] == guns.GUNS[weapon].magazine


def test_a_round_left_in_the_chamber_makes_the_reload_a_tactical_one() -> None:
    weapon = "weapon_rpk"
    seen = _play([_gun(weapon)] * 2, [1, 0], 8.0)
    assert seen["kind"][0].tolist() == [TACTICAL, EMPTY]
    # The engine's old empty runs left the round in the chamber: 3.546 s for the rpk, and 5.312 s when dry.
    assert _ends(seen, 0) * TICK == pytest.approx(3.546, abs=TICK)
    assert _ends(seen, 1) * TICK == pytest.approx(5.312, abs=TICK)
    assert seen["clip"][-1].tolist() == [76, 75]


def test_every_magazine_weapon_has_a_gap_and_a_faster_reload_shortens_it() -> None:
    for weapon in _magazine_guns():
        gun = guns.GUNS[weapon]
        assert gun.reload_fire_gap, weapon
        assert gun.empty_fire_gap, weapon
    fast = with_rates(guns.GUNS["weapon_m4a1"], reload=1.5)
    assert fast.reload_fire_gap == pytest.approx(1.03 / 1.5)
    assert fast.empty_fire_gap == pytest.approx((guns.GUNS["weapon_m4a1"].empty_fire_gap or 0.0) / 1.5)


@pytest.mark.parametrize("gap", [True, False])
def test_one_press_gives_one_reload_for_every_gun_with_the_trigger_held(gap: bool) -> None:
    weapons = sorted(guns.GUNS)
    played = [_gun(w) for w in weapons]
    if not gap:
        played = [replace(g, reload_fire_gap=0.0, empty_fire_gap=0.0) for g in played]
    # A long cycle, so that no gun runs dry and nothing but the press can start a reload.
    played = [replace(g, cycle=1.5, spares=max(g.spares or 0, 40 if g.round_by_round else 2)) for g in played]
    clips = [(g.magazine or 0) // 2 for g in played]

    # The order's reload stays on until the reload is over (`mapgen.sim.level0order`).
    ticks = round(30.0 / TICK)
    tables = gun_tables(played)
    state = {k: jnp.asarray(v[0]) for k, v in gun_state(played, tables, 1).items()}
    state |= {"clip": jnp.asarray(clips, jnp.int32), "estimate": jnp.asarray(clips, jnp.float32)}
    count = len(played)

    def one(carry: Any, tick: Any) -> Any:
        g, starts = carry
        yes = jnp.ones(count, bool)
        before, left = g["kind"], g["reload"]
        g = gun_tick(
            tables,
            g,
            alive=yes,
            aiming=yes,
            live=yes,
            tick=jnp.int32(1),
            target=jnp.zeros(count, jnp.int32),
            key=jax.random.key(0),
            noise=QUIET,
            reload_request=(tick == 0) | (before != NONE),
        )
        # A magazine reload only counts down, so more time left is a new one that began in the tick the old one ended.
        again = (g["kind"] != NONE) & ((before == NONE) | (~tables.by_round & (g["reload"] > left)))
        return (g, starts + again), None

    (_, starts), _ = jax.lax.scan(one, (state, jnp.zeros(count, jnp.int32)), jnp.arange(ticks))
    assert dict(zip(weapons, np.asarray(starts).tolist(), strict=True)) == dict.fromkeys(weapons, 1)


# --- the count, the size and the trigger ----------------------------------------------------------------


def test_a_bots_round_count_is_wrong_but_never_below_none() -> None:
    gun = replace(_gun("weapon_m4a1"), spares=0, rack=0.0)
    count = 64
    tables = gun_tables([gun] * count)
    state = {k: jnp.asarray(v[0]) for k, v in gun_state([gun] * count, tables, 1).items()}
    yes = jnp.ones(count, bool)

    def one(g: Any, key: Any) -> Any:
        g = gun_tick(
            tables,
            g,
            alive=yes,
            aiming=yes,
            live=yes,
            tick=jnp.int32(1),
            target=jnp.zeros(count, jnp.int32),
            key=key,
            noise=AmmoNoise(),
        )
        return g, (g["clip"], g["estimate"])

    _, (clips, estimates) = jax.lax.scan(one, state, jax.random.split(jax.random.key(1), round(4.0 / TICK)))
    clips, estimates = np.asarray(clips), np.asarray(estimates)
    assert clips.min() == 0
    assert estimates.min() == 0.0
    assert np.abs(estimates - clips).max() > 0.25


@pytest.mark.parametrize(
    ("weapon", "rounds"),
    # The uzi and the m16a1 are counted in the engine check, the m1014 and the m1897 in the recorded fire runs.
    [
        ("weapon_uzi", 30),
        ("weapon_m16a1", 30),
        ("weapon_car15", 30),
        ("weapon_galil_sar", 35),
        ("weapon_ppsh41", 30),
        ("weapon_sten", 30),
        ("weapon_enfield", 10),
        ("weapon_m1014", 4),
        ("weapon_doi2ins_m1897", 5),
    ],
)
def test_the_magazine_holds_what_the_game_gives(weapon: str, rounds: int) -> None:
    assert _gun(weapon).magazine == guns.stat_row(weapon).magazine == rounds


def test_a_semi_only_gun_fires_at_its_cycle_while_fire_is_on() -> None:
    weapons = sorted(w for w, g in guns.GUNS.items() if g.semi_only and not g.round_by_round)
    assert weapons
    played = [replace(_gun(w), magazine=200, spares=0, rack=0.0) for w in weapons]
    seen = _play(played, [200] * len(weapons), 5.0, fire=_always, press_at=99.0)
    for i, gun in enumerate(played):
        assert gun.played_cycle is not None
        # A press and a release take a tick each.
        cycle = max(gun.played_cycle, 2 / 64)
        assert abs(int(seen["shots"][:, i].sum()) - 5.0 / cycle) <= 1.0, weapons[i]
