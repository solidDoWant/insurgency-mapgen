"""Where a person's gun points beside the view (`mapgen.sim.gunaim`)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import gunaim, level0recoil

GUN = "weapon_m4a1"


def _still(table: gunaim.GunAimTable, sights: float, seconds: float, **how: object) -> tuple[np.ndarray, np.ndarray]:
    """The free-aim angles and the view after each step of a bot that does not move its mouse."""
    said = {"stance": 0, "speed": 0.0, "stamina": 100.0, "suppression": 0.0, "lean": 0.0, "deployed": False} | how

    def step(
        carry: tuple[gunaim.GunAim, jax.Array], _: None
    ) -> tuple[tuple[gunaim.GunAim, jax.Array], tuple[jax.Array, jax.Array]]:
        aim, view = carry
        far = gunaim.reach(table, sights)
        radius, wander = gunaim.sway(table, sights=sights, **said)  # type: ignore[arg-type]
        aim, turn = gunaim.swayed(table, aim, radius, wander, sights, far, 0.1)
        return (aim, view + turn), (aim.free, view + turn)

    start = (gunaim.initial()._replace(phase=jnp.float32(3.0)), jnp.zeros(2))
    _, (free, view) = jax.lax.scan(step, start, None, length=round(seconds * 10))
    return np.asarray(free), np.asarray(view)


def test_the_gun_moves_first_and_the_view_follows_at_the_edge() -> None:
    table = gunaim.table_of(GUN)
    far = gunaim.reach(table, 0.0)
    free, view = gunaim.mouse(table, jnp.zeros(2), jnp.asarray([2.0, 0.0]), far)
    assert free[0] == pytest.approx(2.0)
    assert 0.0 < view[0] < 0.4
    free, view = gunaim.mouse(table, jnp.asarray([10.25, 0.0]), jnp.asarray([5.0, 0.0]), far)
    assert free[0] == pytest.approx(10.25, abs=1e-4)
    assert view[0] == pytest.approx(5.0)


def test_with_the_sights_up_or_the_bipod_down_the_view_gets_the_whole_move() -> None:
    table = gunaim.table_of(GUN)
    for far in (gunaim.reach(table, 0.5), gunaim.reach(table, 0.0, True)):
        free, view = gunaim.mouse(table, jnp.asarray([4.0, 1.0]), jnp.asarray([3.0, -2.0]), far)
        assert free.tolist() == [0.0, 0.0]
        assert view.tolist() == [3.0, -2.0]


def test_a_gun_at_the_edge_points_as_far_off_the_view_as_its_drawing_shows() -> None:
    table = gunaim.table_of(GUN)
    turned = math.tan(math.radians(0.4 * 10.25)) / math.tan(math.radians(68.0 / 2))
    off = gunaim.offset(table, jnp.asarray([10.25, 0.0]), 0.0)
    assert off[0] == pytest.approx(math.degrees(math.atan(turned)), abs=1e-3)
    assert gunaim.offset(table, jnp.asarray([10.25, 0.0]), 1.0)[0] == 0.0


def test_sway_turns_the_gun_from_the_hip_and_the_view_in_the_sights() -> None:
    table = gunaim.table_of(GUN)
    free, view = _still(table, 0.0, 20.0)
    assert np.abs(free).max() > 0.5
    assert np.abs(view).max() == 0.0
    free, view = _still(table, 1.0, 20.0)
    assert np.abs(free).max() == 0.0
    # Up to 0.8 degrees a second, half of it with the sights up.
    speed = np.linalg.norm(np.diff(view[20:], axis=0), axis=1) / 0.1
    assert speed == pytest.approx(np.full(len(speed), 0.4), abs=0.01)


@pytest.mark.parametrize(
    ("how", "factor"),
    [
        ({"stamina": 0.0}, 3.5),
        ({"suppression": 100.0}, 3.0),
        ({"stance": 1}, 0.4),
        ({"stance": 2}, 0.2),
        ({"speed": 100.0}, 1.25),
        ({"lean": 1.0}, 1.2),
        ({"deployed": True}, 0.25),
    ],
)
def test_what_changes_the_size_of_the_sway(how: dict[str, object], factor: float) -> None:
    table = gunaim.table_of(GUN)
    said = {"stance": 0, "speed": 0.0, "stamina": 100.0, "suppression": 0.0, "sights": 0.0, "lean": 0.0}
    still = gunaim.sway(table, **said, deployed=False)[0]  # type: ignore[arg-type]
    changed = gunaim.sway(table, **({**said, "deployed": False} | how))[0]  # type: ignore[arg-type]
    assert still == pytest.approx(0.8)
    assert changed / still == pytest.approx(factor, rel=1e-4)


def test_upgrades_and_weapons_change_the_numbers_by_their_own_values() -> None:
    plain, scoped = gunaim.table_of(GUN), gunaim.table_of(GUN, ["optic_scope_4x"])
    assert scoped.upgrades.tolist() == pytest.approx([1.8, 1.9])
    assert gunaim.table_of(GUN, ["underbarrel_foregrip_sec1"]).distance[0] == pytest.approx(plain.distance[0] * 0.8)
    knife = gunaim.table_of("weapon_no_such_thing")
    assert gunaim.sway(knife, 0, 0.0, 100.0, 0.0, 0.0, 0.0, False)[0] == 0.0
    assert gunaim.reach(knife, 0.0) == 0.0


def test_the_noise_is_the_engines() -> None:
    def whole(i: int) -> float:
        i &= 0xFFFFFFFF
        return 1.0 - ((i * (i * i * 15731 + 789221) + 1376312589) & 0x7FFFFFFF) / 2.0**30

    def smooth(i: int) -> float:
        return whole(i) / 2 + (whole(i - 1) + whole(i + 1)) / 4

    for x in (0.0, 3.25, 811.5):
        i, part = int(x), x - int(x)
        assert gunaim.noise(jnp.float32(x)) == pytest.approx(smooth(i) * (1 - part) + smooth(i + 1) * part, abs=1e-5)


def test_a_round_kicks_the_free_aim_on_top_and_not_past_the_edge() -> None:
    table = gunaim.table_of(GUN)
    aim = gunaim.initial()
    up = jnp.asarray([0.0, 1.0])
    assert gunaim.kicked(table, aim, up, 0.0).free.tolist() == pytest.approx([0.0, 0.3])
    assert gunaim.kicked(table, aim, up, 1.0).free.tolist() == [0.0, 0.0]
    assert gunaim.kicked(table, aim, up, 0.0, True).free.tolist() == [0.0, 0.0]
    out = aim._replace(free=jnp.asarray([0.0, 10.2]))
    assert gunaim.kicked(table, out, up * 5.0, 0.0).free[1] == pytest.approx(10.25)


def test_the_rounds_between_two_steps_leave_by_the_kicks_before_them() -> None:
    table = gunaim.table_of(GUN)
    aim = gunaim.initial()
    kicks = jnp.asarray([[0.0, 0.0], [0.5, 1.0]])
    each = gunaim.rounds(table, aim, kicks, 0.0)
    assert each[0].tolist() == [0.0, 0.0]
    assert each[1].tolist() == pytest.approx(gunaim.offset(table, kicks[1] * 0.3, 0.0).tolist(), abs=1e-5)
    assert np.asarray(gunaim.rounds(table, aim, kicks, 1.0)).tolist() == [[0.0, 0.0], [0.0, 0.0]]


def test_the_settings_change_the_gun() -> None:
    plain = gunaim.table_of(GUN)
    still = gunaim.table_of(GUN, values={"sv_simulatebreathing": 0.0})
    assert gunaim.sway(plain, 0, 0.0, 100.0, 0.0, 0.0, 0.0, False)[0] > 0.0
    assert gunaim.sway(still, 0, 0.0, 100.0, 0.0, 0.0, 0.0, False)[0] == 0.0
    assert gunaim.table_of(GUN, values={"fov_desired": 75.0}).widening < plain.widening
    # The m4a1 names a field of view of its own; a weapon without one takes the setting.
    assert gunaim.table_of(GUN, values={"viewmodel_fov": 70.0}).widening == plain.widening
    bare = gunaim.table_of("weapon_no_such_thing", values={"viewmodel_fov": 70.0}).widening
    assert bare < gunaim.table_of("weapon_no_such_thing").widening


def test_the_numbers_of_the_rule_are_those_that_the_client_library_gives() -> None:
    golden = json.loads(Path("tests/fixtures/engine_golden.json").read_text(encoding="utf-8"))
    read = next(r["expected"] for r in golden["static_reads"] if r["name"] == "gun.drawn_aim")
    # A weapon that names no field of view of its own, 10 degrees of free aim to the side.
    turned = math.tan(math.radians(read["drawn_fraction"] * 10.0))
    wider = math.tan(math.radians(read["fov_desired"] / 2)) / math.tan(math.radians(read["viewmodel_fov"] / 2))
    plain = {k: read[k] for k in ("fov_desired", "viewmodel_fov")}
    table = gunaim.table_of("weapon_no_such_thing", values=plain)
    off = gunaim.offset(table, jnp.asarray([10.0, 0.0]), 0.0)
    assert off[0] == pytest.approx(math.degrees(math.atan(turned * wider)), abs=1e-3)
    assert read["most_radius"] == gunaim.MOST_RADIUS
    assert list(gunaim._OCTAVES) == read["octaves"]
    assert {k: gunaim.SETTINGS[k] for k in plain} == plain


def _breathes(table: gunaim.GunAimTable, keys: str, stamina: float = 100.0, can: str = "") -> list[tuple[bool, float]]:
    """Whether the breath is held and the seconds left after each step of 0.5 s in which the key is down (`#`) or not
    (`.`), and may be held unless `can` says not (`.`)."""
    aim, out = gunaim.initial(), []
    step = jax.jit(gunaim.breathed)
    for at, key in enumerate(keys):
        aim = step(table, aim, key == "#", (can or "#" * len(keys))[at] == "#", stamina, 0.5)
        out.append((bool(aim.held), round(float(aim.left), 3)))
    return out


def test_a_breath_is_held_for_a_time_and_then_cools_down() -> None:
    golden = json.loads(Path("tests/fixtures/engine_golden.json").read_text(encoding="utf-8"))
    read = next(r["expected"] for r in golden["static_reads"] if r["name"] == "gun.breath")
    assert (read["fading_share"], read["fade"]) == (gunaim._FADING, gunaim._FADE)
    table = gunaim.table_of(GUN)
    # Rested: 5 s, then 1.5 s of cooldown. A key that stays down starts no second hold.
    held = _breathes(table, "#" * 16)
    assert [h for h, _ in held] == [True] * 10 + [False] * 6
    assert held[0] == (True, 5.0)
    assert held[10] == (False, 1.5)
    # Spent: 2 s, then 2.5 s.
    assert _breathes(table, "#" * 5, stamina=0.0)[3:] == [(True, 0.5), (False, 2.5)]
    # Let go after 3.5 s of 5: 0.7 of the cooldown, 1.05 s. A press within it starts nothing, a later one does.
    assert [h for h, _ in _breathes(table, "#######.#.#")] == [True] * 7 + [False] * 3 + [True]
    assert _breathes(table, "##.")[2] == (False, 0.3)
    # Nothing without the sights or with a movement key, and a hold ends with them.
    assert [h for h, _ in _breathes(table, "####", can="..##")] == [False] * 4
    assert [h for h, _ in _breathes(table, "####", can="##..")] == [True, True, False, False]


def test_a_held_breath_calms_the_sway_and_the_kick() -> None:
    table = gunaim.table_of(GUN)
    start = gunaim.initial()

    def factors(held: bool, left: float, stamina: float = 100.0) -> list[float]:
        aim = start._replace(held=jnp.bool_(held), left=jnp.float32(left), span=jnp.float32(5.0))
        return gunaim.breath_factors(table, aim, stamina).tolist()

    assert factors(False, 0.0) == [1.0, 1.0]
    assert factors(True, 5.0) == pytest.approx([0.5, 0.3])
    # Half as much in the last tenth of the time, and less well for a tired player.
    assert factors(True, 0.5) == pytest.approx([1.0 - 0.5 * 0.4, 1.0 - 0.7 * 0.4])
    assert factors(True, 5.0, stamina=0.0) == pytest.approx([1.0 - 0.5 * 0.3, 1.0 - 0.7 * 0.3])
    # Right after it, the theater's penalty factors, then back to 1.
    assert factors(False, 5.0) == pytest.approx([0.5, 0.1])
    assert factors(False, 2.5) == pytest.approx([0.75, 0.55])
    kicks = level0recoil.kick_between(
        level0recoil.table_of(GUN, gun_aim=True), jax.random.key(1), 2, aimed=1.0, holds=jnp.bool_(True)
    )
    free = level0recoil.kick_between(
        level0recoil.table_of(GUN, gun_aim=True), jax.random.key(1), 2, aimed=1.0, holds=jnp.bool_(False)
    )
    assert np.asarray(kicks[1]) == pytest.approx(0.88 * np.asarray(free[1]), rel=1e-4)
