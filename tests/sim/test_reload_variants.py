"""The reload times of one gun in its other states: a drum, a deployed bipod, the last rounds of a belt, a speedloader
or a stripper clip. The expected times were measured in the game (the magazine in the gun, and
the gun ready to fire, from the press of reload); they do not come from this package's tables."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0draw, level0weapons, weapon_stats
from mapgen.sim.constants import TICK
from mapgen.sim.guns import Gun
from mapgen.sim.jaxguns import NONE, gun_state, gun_tables, gun_tick
from mapgen.sim.settings import AmmoNoise

QUIET = AmmoNoise(shot=0.0, under_fire=0.0, per_burst_round=0.0, per_second=0.0)


def _gun(weapon: str, *upgrades: str) -> Gun:
    doc = weapon_stats.load()
    return weapon_stats.gun(doc, weapon_stats.configure(doc, weapon, upgrades))


@jax.jit
def _loop(tables: Any, state: Any, down: Any, changed: Any, fire: Any) -> Any:
    count = down.shape[1]
    yes = jnp.ones(count, bool)

    def one(g: Any, now: Any) -> Any:
        i, bipod, change = now
        g = gun_tick(
            tables,
            g,
            alive=yes,
            aiming=jnp.broadcast_to(i > fire, (count,)),
            live=yes,
            tick=jnp.int32(1),
            target=jnp.zeros(count, jnp.int32),
            key=jax.random.key(0),
            noise=QUIET,
            reload_request=jnp.broadcast_to(i == 0, (count,)),
            bipod_down=bipod,
            bipod_changed=change,
        )
        return g, {name: g[name] for name in ("clip", "kind", "shots", "mags")}

    return jax.lax.scan(one, state, (jnp.arange(down.shape[0]), down, changed))[1]


def _play(
    cases: list[tuple[Gun, int, bool]],
    *,
    loose: int | None = None,
    fold_at: float | None = None,
    fire_from: float = 0.0,
) -> Any:
    """What each case (its gun, the rounds in it, whether its bipod is down) does for 14 s after a press of reload in
    the first tick, with the trigger held from then on, or from `fire_from`. `loose`: the loose rounds carried.
    `fold_at`: every bipod comes up at that time."""
    ticks = round(14.0 / TICK)
    tables = gun_tables([gun for gun, _, _ in cases])
    state = {k: jnp.asarray(v[0]) for k, v in gun_state([gun for gun, _, _ in cases], tables, 1).items()}
    clips = [clip for _, clip, _ in cases]
    state |= {"clip": jnp.asarray(clips, jnp.int32), "wait": jnp.zeros(len(cases), jnp.float32)}
    if loose is not None:
        state["mags"] = state["mags"].at[:, 0].set(loose)
    # The trigger of a dry gun has to be a new press.
    state["trigger"] = jnp.zeros(len(cases), bool)
    down = np.tile([deployed for _, _, deployed in cases], (ticks, 1))
    changed = np.zeros_like(down)
    if fold_at is not None:
        at = round(fold_at / TICK)
        changed[at] = down[at]
        down[at:] = False
    out = _loop(tables, state, jnp.asarray(down), jnp.asarray(changed), round(fire_from / TICK))
    return {k: np.asarray(v) for k, v in out.items()}


def _loaded(seen: Any, case: int) -> list[float]:
    """The times from the press at which rounds went in."""
    clip = seen["clip"][:, case]
    return [float(i) * TICK for i in np.flatnonzero(np.diff(clip) > 0) + 1]


def _fires(seen: Any, case: int) -> float:
    return float(np.flatnonzero(seen["shots"][:, case] > 0)[0]) * TICK


# weapon, upgrades, rounds in the gun, bipod down: when the magazine is in and when its sequence ends.
_MAGAZINES = {
    "galil": ("weapon_galil_sar", (), 5, False, 2.19, 3.58),
    "galil drum": ("weapon_galil_sar", ("magazine_drum_75rd",), 5, False, 3.66, 5.55),
    "galil drum dry": ("weapon_galil_sar", ("magazine_drum_75rd",), 0, False, 3.66, 7.59),
    "thompson drum": ("weapon_thompson", ("magazine_extended_thompson_50rd",), 5, False, 4.34, 5.52),
    "ppsh41 drum": ("weapon_ppsh41", ("magazine_extended_ppsh41",), 5, False, 4.64, 5.70),
    "m14 bipod": ("weapon_m14", ("underbarrel_bipod",), 5, True, 2.17, 3.38),
    "rpk bipod": ("weapon_rpk", (), 5, True, 4.08, 4.88),
    "m249 at 16": ("weapon_m249", (), 16, False, 7.19, 9.09),
    "m249 at 15": ("weapon_m249", (), 15, False, 7.97, 9.88),
    "m249 at 15, bipod": ("weapon_m249", (), 15, True, 7.73, 9.58),
}


def test_a_magazine_reload_takes_the_time_of_the_guns_state_and_drum() -> None:
    cases = [(_gun(weapon, *upgrades), clip, down) for weapon, upgrades, clip, down, _, _ in _MAGAZINES.values()]
    seen = _play(cases)
    for i, (name, (*_, loaded, ends)) in enumerate(_MAGAZINES.items()):
        assert _loaded(seen, i)[0] == pytest.approx(loaded, abs=2 * TICK), name
        assert _fires(seen, i) == pytest.approx(ends, abs=3 * TICK), name


def test_the_inputs_hold_the_reload_times_that_are_played() -> None:
    doc = weapon_stats.load()

    def raw(weapon: str, *upgrades: str) -> dict[str, float]:
        return weapon_stats.raw_values(doc, weapon_stats.configure(doc, weapon, upgrades))

    drum, belt, rifle = raw("weapon_galil_sar", "magazine_drum_75rd"), raw("weapon_m249"), raw("weapon_m4a1")
    assert drum["reload_tactical"] == pytest.approx(3.66, abs=0.02)
    assert (belt["low_ammo"], rifle["low_ammo"]) == (15.0, 0.0)
    assert belt["reload_low_ammo"] == pytest.approx(7.97, abs=0.02)
    assert belt["reload_low_ammo_bipod"] == pytest.approx(7.72, abs=0.02)
    assert belt["reload_empty_bipod"] == pytest.approx(8.98, abs=0.02)
    assert rifle["reload_low_ammo"] == rifle["reload_tactical"]
    assert rifle["reload_tactical_bipod"] == 0.0


def test_a_stripper_clip_rifle_fires_at_the_measured_times() -> None:
    gun = _gun("weapon_enfield", "magazine_stripper_clips")
    seen = _play([(gun, 5, False), (gun, 0, False)], loose=30)
    assert [_fires(seen, i) for i in (0, 1)] == pytest.approx([4.19, 7.25], abs=3 * TICK)


def test_a_bipod_that_changes_stops_the_reload() -> None:
    seen = _play([(_gun("weapon_m14", "underbarrel_bipod"), 5, True)], fold_at=1.0)
    assert seen["kind"][round(1.0 / TICK) + 1, 0] == NONE
    assert _loaded(seen, 0) == []


def test_a_speedloader_loads_all_rounds_at_once_and_the_bare_revolver_drops_its_rounds() -> None:
    fast, slow = _gun("weapon_cobra", "magazine_speedloader"), _gun("weapon_cobra")
    seen = _play([(fast, 2, False), (slow, 2, False)], loose=30)
    # The rounds go in 1.94 s after the press, and the sequence ends at 4.28 s.
    assert _loaded(seen, 0)[0] == pytest.approx(1.94, abs=2 * TICK)
    assert seen["clip"][round(2.1 / TICK), 0] == 6
    assert seen["mags"][round(2.1 / TICK), 0, 0] == 24
    assert _fires(seen, 0) == pytest.approx(4.28, abs=3 * TICK)
    # Round by round: the two rounds fall out at the end of the start (2.39 s).
    assert seen["clip"][round(2.42 / TICK), 1] <= 1


@pytest.mark.parametrize(
    ("clip", "loose", "times", "left"),
    [
        # A dry rifle takes two clips, or one clip and then the loose rounds after the clips' sequence.
        (0, 30, [2.5, 4.89], (10, 20)),
        (0, 5, [2.5], (5, 0)),
        (0, 7, [2.5, 7.78, 8.70], (7, 0)),
        # Five rounds have to fit: one clip.
        (4, 30, [2.5], (9, 25)),
    ],
)
def test_a_stripper_clip_loads_five_rounds_at_once(clip: int, loose: int, times: list[float], left: Any) -> None:
    gun = _gun("weapon_enfield", "magazine_stripper_clips")
    assert (gun.clip_load, gun.magazine) == (5, 10)
    seen = _play([(gun, clip, False)], loose=loose)
    until = round(times[-1] / TICK) + 6
    clips = seen["clip"][:until, 0]
    # The held trigger may fire a round before the press acts.
    assert [i * TICK for i in np.flatnonzero(np.diff(clips) > 0) + 1] == pytest.approx(times, abs=3 * TICK)
    assert (clips[-1], seen["mags"][until - 1, 0, 0]) == left


def test_rounds_that_a_clip_does_not_fit_go_in_one_by_one() -> None:
    gun = _gun("weapon_enfield", "magazine_stripper_clips")
    seen = _play([(gun, 7, False)], loose=30)
    assert np.diff(seen["clip"][:, 0]).max() == 1


def test_a_dry_ksg_loads_and_fires_at_the_measured_times() -> None:
    seen = _play([(_gun("weapon_ksg"), 0, False)], loose=30, fire_from=11.2)
    # Measured: the first shell after 0.72 s, one each 0.734 s, and the gun fires 0.62 s after the fifteenth.
    times = _loaded(seen, 0)
    assert len(times[:15]) == 15
    assert (times[0], times[14]) == pytest.approx((0.72, 11.0), abs=2 * TICK)
    assert _fires(seen, 0) == pytest.approx(11.63, abs=3 * TICK)


def test_a_perturbed_gun_plays_the_other_reloads_that_its_inputs_show() -> None:
    doc = weapon_stats.load()
    index = level0weapons.catalogue_index("weapon_m249")
    factors = jnp.ones(len(level0draw.FACTOR_NAMES)).at[level0draw.FACTOR_NAMES.index("reload_tactical")].set(1.1)
    row = level0weapons.episode_guns(index, factors)
    raw = weapon_stats.raw_values(doc, weapon_stats.configure(doc, "weapon_m249"))
    assert float(row.near_empty[0]) == pytest.approx(1.1 * raw["reload_low_ammo"], rel=1e-5)
    assert float(row.bipod[0, 0]) == pytest.approx(1.1 * raw["reload_tactical_bipod"], rel=1e-5)
    assert int(row.low_ammo[0]) == 15
