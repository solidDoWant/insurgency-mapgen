"""The round in the chamber: a tactical reload keeps it, a tube can be topped up past its size, and shotguns spawn
with one. The magazines that come back are the ones the engine check read off the m4a1 and the m9."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import guns, level0draw, level0guns, level0weapons, weapon_stats
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.guns import Gun
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxguns import EMPTY, NONE, TACTICAL
from mapgen.sim.level0env import Level0Config, reset, scripted_policy, step
from mapgen.sim.level1env import LEARNER_TEAM, Level1Env
from mapgen.sim.level1heads import Choices, head_masks, orders_from_choices
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_level1env import _config, _goto, _region_map, _tables

# The weapons whose theater entry sets ``closed_bolt`` to 0.
NO_CHAMBER = {
    "weapon_beretta93r",
    "weapon_cobra",
    "weapon_enfield",
    "weapon_m1918bar",
    "weapon_m1garand",
    "weapon_m240",
    "weapon_m249",
    "weapon_m60",
    "weapon_mac10",
    "weapon_mg42",
    "weapon_mk46",
    "weapon_mp40",
    "weapon_ots33",
    "weapon_pecheneg",
    "weapon_ppsh41",
    "weapon_sten",
    "weapon_sterling",
    "weapon_thompson",
    "weapon_uzi",
}
# The shotguns that load round by round, with the size of the tube.
TUBES = {
    "weapon_doi2ins_m1897": 5,
    "weapon_ksg": 14,
    "weapon_m1014": 4,
    "weapon_m500": 8,
    "weapon_m590": 8,
    "weapon_nova": 8,
    "weapon_spas12": 8,
    "weapon_toz": 6,
}
NO_ERROR = {
    "reaction_time": (0.0, 0.0),
    "aim_spread": (0.0, 0.0),
    "tracking_lag": (0.0, 0.0),
    "decision_noise": (0.0, 0.0),
}


def _gun(weapon: str) -> Gun:
    """The gun the simulator plays for `weapon`, a stand-in's times filled in."""
    doc = weapon_stats.load()
    return weapon_stats.gun(doc, weapon_stats.configure(doc, weapon))


class _Range:
    """One gun on level 0's step, fired and reloaded on demand."""

    def __init__(self, gun: Gun) -> None:
        # At most one round in a tick, so that the range can count them.
        self.tables, batch = level0guns.initial(replace(gun, cycle=max(gun.cycle or 0.2, 0.2)), 1)
        self.g = {k: v[0] for k, v in batch.items()}
        self.ticks = 0

        def tick(g: Any, fire: Any, reload: Any, key: Any) -> Any:
            return level0guns.tick(
                self.tables,
                g,
                unlimited=jnp.bool_(False),
                firing=fire,
                reload=reload,
                key=key,
            )

        self._tick = jax.jit(tick)

    @property
    def clip(self) -> int:
        return int(self.g["clip"][0])

    @property
    def kind(self) -> int:
        return int(self.g["kind"][0])

    @property
    def mags(self) -> list[int]:
        return [int(m) for m in self.g["mags"][0]]

    def play(self, *, fire: bool = False, reload: bool = False) -> int:
        self.g, shots = self._tick(self.g, jnp.bool_(fire), jnp.bool_(reload), jax.random.key(self.ticks))
        self.ticks += 1
        return int(shots)

    def holds(self, rounds: int) -> None:
        """The gun holds `rounds` rounds and the bot knows it."""
        self.g = {
            **self.g,
            "clip": jnp.full_like(self.g["clip"], rounds),
            "estimate": jnp.full_like(self.g["estimate"], rounds),
        }

    def fire(self, rounds: int) -> None:
        """Presses the trigger until at least `rounds` rounds have left."""
        fired = 0
        for k in range(600):
            fired += self.play(fire=k % 2 == 0)
            if fired >= rounds:
                return
        raise AssertionError("the gun did not fire")

    def reload(self) -> int:
        """Asks once for a reload, waits for its end and gives the kind that started (`NONE`: refused)."""
        self.play(reload=True)
        kind = self.kind
        for _ in range(600):
            if self.kind == NONE:
                return kind
            self.play()
        raise AssertionError("the reload did not end")


@pytest.mark.parametrize(("weapon", "size", "returned"), [("weapon_m4a1", 30, (24, 20)), ("weapon_m9", 15, (9, 5))])
def test_fire_5_reload_fire_10_reload_returns_the_measured_magazines(
    weapon: str, size: int, returned: tuple[int, int]
) -> None:
    gun = _Range(_gun(weapon))
    assert gun.clip == size
    gun.fire(5)
    assert gun.reload() == TACTICAL
    assert (gun.clip, gun.mags[-1]) == (size + 1, returned[0])
    gun.fire(10)
    assert gun.reload() == TACTICAL
    assert (gun.clip, gun.mags[-1]) == (size + 1, returned[1])
    assert gun.mags[-2] == returned[0]


def test_an_open_bolt_gun_gets_no_extra_round() -> None:
    gun = _Range(_gun("weapon_m249"))
    assert gun.reload() == NONE  # full
    gun.fire(5)
    left = gun.clip
    assert left < 200
    assert gun.reload() == TACTICAL
    assert (gun.clip, gun.mags[-1]) == (200, left)


def test_a_closed_bolt_gun_reloads_at_the_magazine_size_and_not_one_round_above() -> None:
    gun = _Range(_gun("weapon_m4a1"))
    assert gun.clip == 30
    assert gun.reload() == TACTICAL
    # One of the 30 rounds was in the chamber, so a magazine of 29 comes back.
    assert (gun.clip, gun.mags[-1]) == (31, 29)
    assert gun.reload() == NONE
    # The gun is full even when the bot has lost count.
    gun.g["estimate"] = jnp.full_like(gun.g["estimate"], 12.0)
    assert gun.reload() == NONE


def test_an_empty_reload_keeps_no_round() -> None:
    gun = _Range(_gun("weapon_m4a1"))
    gun.holds(0)
    assert gun.reload() == EMPTY
    assert (gun.clip, gun.mags[-1]) == (30, 0)


def test_a_reload_request_loads_a_magazine_with_fewer_rounds_than_the_gun() -> None:
    gun = _Range(_gun("weapon_m4a1"))
    gun.holds(21)
    gun.g["mags"] = jnp.zeros_like(gun.g["mags"]).at[0, 0].set(5)
    assert gun.reload() == TACTICAL
    assert gun.clip == 6
    assert gun.mags[-1] == 20


@pytest.mark.parametrize(
    ("weapon", "size", "most"),
    [("weapon_m590", 8, 9), ("weapon_mosin", 5, 6), ("weapon_enfield", 10, 10), ("weapon_cobra", 6, 6)],
)
def test_a_round_by_round_gun_tops_up_past_the_tube_only_with_a_round_in_the_chamber(
    weapon: str, size: int, most: int
) -> None:
    gun = _Range(_gun(weapon))
    loose = gun.mags[0]
    gun.holds(size - 2)
    assert gun.reload() != NONE
    assert gun.clip == most
    # A gun that loses its rounds in a reload (the cobra) drops them at the end of the start and loads them all anew.
    assert gun.mags[0] == loose - (most if _gun(weapon).drop_partial else most - size + 2)
    assert gun.reload() == NONE
    gun.g["mags"] = gun.g["mags"].at[0, 0].set(40)
    gun.holds(0)
    assert gun.reload() != NONE
    # A dry tube shotgun chambers a round in the start of its load. Another gun chambers one of the rounds it loaded, so
    # it ends at the size and a second load adds the last one.
    full = most if weapon == "weapon_m590" else size
    assert gun.clip == full
    assert (gun.reload() != NONE) == (most > full)
    assert gun.clip == most


def test_a_gun_has_a_chamber_unless_its_theater_entry_turns_the_closed_bolt_off() -> None:
    doc = weapon_stats.load()
    ballistic = {w for w, row in doc["weapons"].items() if row["type"] == "ballistic"}
    assert {w for w in ballistic if not _gun(w).chamber} == NO_CHAMBER
    # Launchers and knives have no chamber.
    assert not any(_gun(w).chamber for w in set(doc["weapons"]) - ballistic)
    assert {w for w, gun in guns.GUNS.items() if not gun.chamber} == NO_CHAMBER & set(guns.GUNS)


def test_only_the_shotguns_that_load_round_by_round_spawn_with_a_round_above_the_tube() -> None:
    above = {}
    for weapon in weapon_stats.load()["weapons"]:
        gun = _gun(weapon)
        if _Range(gun).clip != gun.magazine:
            above[weapon] = _Range(gun).clip
    assert above == {weapon: size + 1 for weapon, size in TUBES.items()}


def test_a_drawn_level_0_gun_starts_with_its_chambered_round() -> None:
    names = level0weapons.pool().weapons
    ones = jnp.ones(len(level0draw.FACTOR_NAMES), jnp.float32)
    for weapon, rounds in {"weapon_toz": 7, "weapon_m4a1": 30, "weapon_mosin": 5}.items():
        start = level0weapons.gun_start(level0weapons.episode_guns(names.index(weapon), ones))
        assert (int(start["clip"][0]), float(start["estimate"][0])) == (rounds, rounds), weapon


def _batch(weapons: list[str], secondary: str) -> JaxBatch:
    """Two agents out of each other's sight, with the guns of `weapons` and `secondary` as the second gun: levels 1
    and 2 play this engagement."""
    engagement = JaxEngagement(
        ["rifle", "rifle"],
        rate_scales=[0.0, 0.0],
        guns=[_gun(w) for w in weapons],
        secondaries=[_gun(secondary)] * 2,
    )
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((6,),))]
    batch = JaxBatch(
        corridor_map(sight=0), agents, seed=3, rounds=1, time_limit=60.0, hooks=(engagement,), ends_on_arrival=False
    )
    batch.state["switch_weapon"] = np.zeros((1, 2), bool)
    return batch


def _own(batch: JaxBatch) -> Mapping[str, np.ndarray[Any, Any]]:
    return {k.removeprefix("gun_"): np.asarray(v)[0] for k, v in batch.hook_state[0].items() if k.startswith("gun_")}


def test_the_shared_engagement_reloads_the_real_guns_with_the_chambered_round() -> None:
    batch = _batch(["weapon_m4a1", "weapon_m249"], "weapon_m9")
    own = batch.hook_state[0]
    own["gun_clip"][0] = own["gun_estimate"][0] = [25, 195]
    # Both guns are racked, and both bots order a reload in the first tick.
    own["gun_wait"][:], own["gun_racked"][:] = 0.0, True
    kinds = []
    for tick in range(120):
        batch.state["reload_request"] = np.full((1, 2), tick == 0)
        batch.step()
        kinds.append(_own(batch)["kind"].tolist())
    assert kinds[0] == [TACTICAL, TACTICAL]
    assert kinds[-1] == [NONE, NONE]
    after = _own(batch)
    assert after["clip"].tolist() == [31, 200]
    assert after["mags"][0].tolist()[-1] == 24
    assert 195 in after["mags"][1].tolist()


def test_a_shotgun_has_its_chambered_round_at_the_start_after_a_respawn_and_as_the_second_gun() -> None:
    batch = _batch(["weapon_m590", "weapon_m4a1"], "weapon_toz")
    assert _own(batch)["clip"].tolist() == [9, 30]
    assert _own(batch)["list_clip"][:, 1].tolist() == [7, 7]
    own = batch.hook_state[0]
    own["gun_clip"][0] = own["gun_estimate"][0] = 1
    own["gun_list_clip"][0, :, 1] = 1
    batch.state["respawns"][0] += 1  # died and came back since the last tick
    batch.step()
    after = _own(batch)
    assert after["clip"].tolist() == [9, 30]
    assert after["estimate"].tolist() == [9.0, 30.0]
    assert after["list_clip"][:, 1].tolist() == [7, 7]
    assert after["list_estimate"][:, 1].tolist() == [7.0, 7.0]


def test_the_level_0_environment_plays_the_measured_reload() -> None:
    config = Level0Config(
        batch=2, episode_seconds=8.0, knob_ranges=NO_ERROR, guns="full", weapon="weapon_m4a1", map_seeds=1
    )
    state, obs = reset(jax.random.key(0), config)
    gun = {
        **state.gun,
        "clip": jnp.full_like(state.gun["clip"], 25),
        "estimate": jnp.full_like(state.gun["estimate"], 25.0),
    }
    state = state._replace(gun=gun)
    play = jax.jit(step)
    for k in range(40):
        action = scripted_policy(obs, jax.random.key(k))
        still = action._replace(fire=jnp.zeros_like(action.fire), reload=jnp.full_like(action.reload, k == 0))
        result = play(state, still)
        state, obs = result.state, result.observation
        if k == 0:
            assert (np.asarray(state.gun["kind"]) == TACTICAL).all()
    assert (np.asarray(state.gun["clip"]) == 31).all()
    assert (np.asarray(state.gun["mags"])[:, 0, -1] == 24).all()
    np.testing.assert_allclose(np.asarray(obs.ammo_estimate), 31.0, rtol=1e-6)


def _reload_choice(shape: tuple[int, ...]) -> Choices:
    """Every level-1 head at its first choice, but the reload head, which asks for a reload."""
    first = {name: jnp.zeros(shape, jnp.int32) for name in Choices._fields}
    return Choices(**{**first, "reload": jnp.ones(shape, jnp.int32)})


def test_a_reload_order_at_the_magazine_size_puts_the_chambered_round_on_top() -> None:
    env = Level1Env(_region_map(), _config(1, heads=True, area_rows=6), 3, explosive_tables=_tables())
    obs = env.observation()
    shape = np.asarray(obs.alive).shape
    closed = np.asarray([guns.GUNS[w].chamber for w in env._weapons])[env._team_players(LEARNER_TEAM)]
    assert closed.any()
    ammo = np.asarray(obs.ammo)
    np.testing.assert_array_equal(np.asarray(obs.magazine_capacity) - ammo, np.broadcast_to(closed, shape))
    np.testing.assert_array_equal(np.asarray(head_masks(obs)["reload"])[..., 1], np.broadcast_to(closed, shape))
    orders = orders_from_choices(obs, _reload_choice(shape), jnp.zeros(shape, jnp.int32))
    env.step(_goto(env, 0)._replace(orders=orders))
    gun = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
    players = env._team_players(LEARNER_TEAM)
    np.testing.assert_array_equal(
        np.asarray(gun["gun_kind"])[:, players], np.where(np.broadcast_to(closed, shape), TACTICAL, NONE)
    )
