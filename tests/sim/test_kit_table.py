"""Drawn kits as arrays, and a bot that gets the kit of each new life (`mapgen.sim.kit_table`, `mapgen.sim.jaxkits`)."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import (
    bullet_damage,
    explosives,
    kit_draw,
    kit_table,
    level0recoil,
    live_classes,
    sights,
    weapon_stats,
    weightmotion,
)
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.explosive_use import ALL_KINDS, ExplosiveFeatures
from mapgen.sim.guns import GUNS as GUN_STATS
from mapgen.sim.jaxbatch import DeviceState, JaxBatch, JaxEngagement, peek
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.jaxkits import JaxKits
from mapgen.sim.kit_draw import DrawnGun, DrawnKit, Pool
from mapgen.sim.kit_table import KitTable, plan, table
from mapgen.sim.kits import kit_guns
from mapgen.sim.level0hook import gun_recoils
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

POOL = Pool.live()
RIFLEMAN = "template_rifleman_security_coop"
RIFLE = DrawnKit(
    RIFLEMAN,
    "security",
    guns=(DrawnGun("weapon_m4a1", ("ammo_ap_m4", "magazine_extended_stanag")), DrawnGun("weapon_m9")),
    explosives=(("weapon_c4_clicker", 1), ("weapon_f1", 1), ("weapon_m67", 1)),
    gear=("sec_heavy_armor", "sec_tactical_carrier"),
)
SHOTGUN = DrawnKit(RIFLEMAN, "security", guns=(DrawnGun("weapon_toz"),), explosives=(("weapon_m18", 2),))
NOTHING = DrawnKit(RIFLEMAN, "security")
KITS, NADES, GUNS = 0, 1, 2


def _table(lives: list[list[DrawnKit]]) -> KitTable:
    """One round with the kits of each bot's lives."""
    kits = [k for bot in lives for k in bot]
    rows = np.arange(len(kits)).reshape(1, len(lives), -1)
    return table(POOL, kits, rows, np.zeros((1, len(lives))))


def _batch(kits: KitTable) -> JaxBatch:
    """An attacker and a defender in sight of each other."""
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((6,),))]
    tables = explosives.build_tables(sim, CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
    hooks = (
        JaxKits(kits),
        JaxExplosives(tables, [{}] * 2, features=ExplosiveFeatures(frag=True, smoke=True)),
        JaxEngagement(["rifle"] * 2, reactions=[0.1] * 2, kit_table=kits, suppression=True),
    )
    return JaxBatch(sim, agents, seed=3, rounds=1, time_limit=60.0, hooks=hooks, ends_on_arrival=False)


def _carried(batch: JaxBatch, kits: KitTable, bot: int) -> dict[str, Any]:
    gun = {k: np.asarray(v)[0, bot] for k, v in batch.hook_state[GUNS].items() if k.startswith("gun_")}
    second = int(gun["gun_list_kit"][1])
    return {
        "gun": kits.names[int(gun["gun_kit"])].weapon,
        "clip": int(gun["gun_clip"]),
        "magazines": int((gun["gun_mags"] > 0).sum()),
        "second": None if second < 0 else kits.names[second].weapon,
        "grenades": np.asarray(batch.hook_state[NADES]["count"])[0, bot].tolist(),
        "shown": np.asarray(batch.state["explosive_count"])[0, bot].tolist(),
        "chest": round(float(np.asarray(batch.hook_state[GUNS]["armour_groups"])[0, bot, 1]), 3),
    }


def test_a_bot_keeps_its_kit_until_its_next_life_and_then_has_the_next_one() -> None:
    kits = _table([[NOTHING, NOTHING], [RIFLE, SHOTGUN]])
    batch = _batch(kits)
    first = {
        "gun": "weapon_m4a1",
        "clip": kits.guns[kits.kit_guns[2, 0]].start_rounds,
        "magazines": kits.guns[kits.kit_guns[2, 0]].spares,
        "second": "weapon_m9",
        # Two kinds of fragmentation grenade are one kind here.
        "grenades": [2, 0, 0, 0, 1, 0],
        "shown": [2, 0, 0, 0, 1, 0],
        "chest": 0.1,
    }
    batch.step()
    assert _carried(batch, kits, 1) == first
    batch.step()
    assert _carried(batch, kits, 1) == first
    batch.state["respawns"][0, 1] += 1
    batch.step()
    assert _carried(batch, kits, 1) == {
        "gun": "weapon_toz",
        "clip": kits.guns[kits.kit_guns[3, 0]].start_rounds,
        "magazines": 1,
        "second": None,
        "grenades": [0, 2, 0, 0, 0, 0],
        "shown": [0, 2, 0, 0, 0, 0],
        "chest": 1.0,
    }


def test_the_kits_play_the_same_in_the_call_of_the_next_hook_and_stay_on_the_device() -> None:
    kits = _table([[NOTHING, NOTHING], [RIFLE, SHOTGUN]])
    joined, alone = _batch(kits), _batch(kits)
    assert list(joined._jit_joined) == [KITS]
    alone._jit_joined = {}
    for batch in (joined, alone):
        batch.step()
        batch.state["respawns"][0, 1] += 1
        batch.step()
        batch.step()
    row = peek(joined.state, "kit_row")
    assert row.tolist() == [[0, 3]]
    assert isinstance(joined.state, DeviceState)
    assert "kit_row" in joined.state.on_device()
    for one, other in zip((joined.state, *joined.hook_state), (alone.state, *alone.hook_state), strict=True):
        assert one.keys() == other.keys()
        for name in one:
            np.testing.assert_array_equal(np.asarray(one[name]), np.asarray(other[name]), err_msg=name)


def test_each_life_has_the_weight_and_the_goggles_of_its_kit() -> None:
    # The m1014 weighs 160 and counts twice, and a barrel compensator weighs 2.
    heavy = DrawnKit(
        RIFLEMAN,
        "security",
        guns=(DrawnGun("weapon_m1014"), DrawnGun("weapon_hkusp", ("barrel_compensator",))),
        gear=("sec_nightvision",),
    )
    kits = _table([[NOTHING, NOTHING], [heavy, RIFLE]])
    assert kits.weights.tolist() == [0.0, 0.0, 322.0, 0.0]
    batch = _batch(kits)
    for weight, goggles in ((322.0, True), (0.0, False)):
        batch.step()
        np.testing.assert_allclose(np.asarray(batch.state["kit_motion"])[0, 1], weightmotion.curves_at(weight))
        assert np.asarray(batch.state["kit_weight"])[0].tolist() == [0.0, weight]
        assert np.asarray(batch.state["night_vision_gear"])[0].tolist() == [False, goggles]
        batch.state["respawns"][0, 1] += 1


def test_the_rounds_follow_the_gun_of_the_life_and_an_empty_hand_fires_none() -> None:
    batch = _batch(_table([[NOTHING, RIFLE], [NOTHING, NOTHING]]))
    for _ in range(15):
        batch.step()
    assert np.asarray(batch.state["health"]).min() == bullet_damage.FULL_HEALTH
    batch.state["respawns"][0, 0] += 1
    for _ in range(40):
        batch.step()
    assert np.asarray(batch.state["health"])[0, 1] < bullet_damage.FULL_HEALTH


def _damage(own: str, other: str, *, takes: bool) -> list[float]:
    """What the attacker of each round deals in 2 s to a defender that outlives it. The attacker has `own` and the
    defender `other`; with `takes` the attacker has picked `other` up. Without the kit table: with drops on, the gun
    state says which gun of the batch is in hand. The guns have no cone. The hit draws depend on the guns of the batch
    (the most pellets, the rounds of one tick), so only batches with the same two guns compare."""
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((3,),))]
    names = [own, other]
    guns = [replace(g, spread=0.0) for g in kit_guns(names)]
    engage = JaxEngagement(["rifle"] * 2, reactions=[0.1, 99.0], guns=guns, bullet_weapons=names, drops=True)
    batch = JaxBatch(sim, agents, seed=3, rounds=8, time_limit=60.0, hooks=(engage,), ends_on_arrival=False)
    batch.hook_state[0]["gun_kit"][:, 0] = int(takes)
    batch.hook_state[0]["gun_clip"][:, 0] = guns[int(takes)].magazine
    # A gun from the ground needs no rack.
    batch.hook_state[0]["gun_racked"][:, 0] = True
    batch.hook_state[0]["gun_wait"][:, 0] = 0.0
    full = 1e5
    batch.state["health"][:, 1] = full
    for _ in range(20):
        batch.step()
    return (full - np.asarray(batch.state["health"])[:, 1]).tolist()


def test_a_gun_picked_up_does_its_own_damage_with_all_its_pellets() -> None:
    shotgun = _damage("weapon_m590", "weapon_m4a1", takes=False)
    rifle = _damage("weapon_m4a1", "weapon_m590", takes=False)
    assert max(shotgun) > 0
    assert max(rifle) > 0
    assert shotgun != rifle
    assert _damage("weapon_m4a1", "weapon_m590", takes=True) == shotgun
    assert _damage("weapon_m590", "weapon_m4a1", takes=True) == rifle


@pytest.mark.parametrize("group", ["head", "chest", "leftleg"])
def test_the_damage_of_a_gun_is_that_of_its_ammunition_in_the_live_theater(group: str) -> None:
    ball = DrawnKit(RIFLEMAN, "security", guns=(DrawnGun("weapon_m4a1"),))
    kits = _table([[RIFLE, ball]])
    rows = kits.kit_guns[:, 0]
    assert kits.ammo[rows[0]] != kits.ammo[rows[1]]
    g = bullet_damage.HIT_GROUPS.index(group)
    for row in rows:
        for distance in (100.0, 1500.0, 5000.0):
            damage = kits.bullets.damage
            curve = np.interp(distance, damage.distances[row], damage.damages[row]) * damage.factors[row, g]
            cells = POOL.stats["ammo"][kits.ammo[row]]
            wanted = bullet_damage.health_lost_cells(cells, POOL.stats["player"], group, distance)
            assert int(min(curve, 100) + 0.5) == wanted
    assert min(kits.bullets.suppression) > 0


def test_a_shotgun_fires_the_pellets_and_the_cone_of_its_loaded_ammunition() -> None:
    kits = _table([[SHOTGUN, RIFLE]])
    shot, single = (kits.guns[r] for r in kits.kit_guns[:, 0])
    assert (shot.pellets, single.pellets) == (POOL.stats["ammo"]["4buckshot"]["bulletcount"], 1)
    assert np.degrees(shot.spread) == pytest.approx(
        POOL.stats["weapons"]["weapon_toz"]["values"]["ballistics/spread"][0]
    )
    assert kits.pellet_slots() == (shot.pellets,)


def test_a_choke_makes_the_cone_of_a_drawn_shotgun_smaller() -> None:
    choke = DrawnKit(RIFLEMAN, "security", guns=(DrawnGun("weapon_toz", ("shotgun_choke_full",)),))
    kits = _table([[SHOTGUN, choke]])
    bare, choked = (kits.guns[r].spread for r in kits.kit_guns[:, 0])
    assert choked == pytest.approx(0.55 * bare)


def test_the_vest_of_the_kit_gives_the_magazines() -> None:
    bare = DrawnKit(RIFLEMAN, "security", guns=(DrawnGun("weapon_m4a1"),))
    worn = DrawnKit(RIFLEMAN, "security", guns=(DrawnGun("weapon_m4a1"),), gear=("sec_tactical_carrier",))
    kits = _table([[bare, worn]])
    without, with_vest = (kits.guns[r].spares for r in kits.kit_guns[:, 0])
    assert without is not None
    assert with_vest == without + 8


def test_a_plan_is_the_same_again_and_no_kit_costs_more_than_its_round_gives() -> None:
    first, again = (plan(POOL, 5, 6, (0, 0, 1, 1), lives=3) for _ in range(2))
    assert first.kits == again.kits
    assert np.array_equal(first.lives, again.lives)
    costs = np.asarray([k.cost for k in first.kits])[first.lives]
    assert (costs <= first.budgets[..., None]).all()
    assert (first.budgets[:, 0] == first.budgets[:, 2]).all()
    # A bot keeps its class through its lives, and its kits differ.
    classes = np.asarray([k.template for k in first.kits])[first.lives]
    assert (classes == classes[..., :1]).all()
    assert (first.lives[..., 0] != first.lives[..., 1]).any()
    fixed = plan(POOL, 5, 2, (0, 1), budget=35, stock_sides=(1,), lives=2)
    assert (fixed.budgets == [35, 0]).all()
    assert all(k in {kit_draw.stock_kit(POOL, c) for c in kit_draw.stock_classes(POOL)} for k in fixed.kits[:8])
    assert (fixed.lives[:, 1] < 8).all()


def _holds(kits: KitTable, kinds: set[str]) -> np.ndarray[Any, Any]:
    """R x A x L: whether each kit holds an explosive of `kinds`."""
    held = kits.explosives[:, [ALL_KINDS.index(k) for k in sorted(kinds)]].any(axis=1)
    out: np.ndarray[Any, Any] = held[kits.lives]
    return out


@pytest.mark.parametrize("budget", [2, None])
def test_one_bot_of_a_side_that_needs_an_explosive_holds_one_in_all_its_lives(budget: int | None) -> None:
    kinds, sides = {"frag", "launcher"}, [0, 0, 1, 1]
    free = plan(POOL, 7, 40, sides, budget=budget)
    bound = plan(POOL, 7, 40, sides, budget=budget, needs={0: kinds})
    lacking = ~_holds(free, kinds)[:, :2].all(axis=2).any(axis=1)
    assert lacking.any()
    assert _holds(bound, kinds)[:, :2].all(axis=2).any(axis=1).all()
    for r in range(40):
        kits = [[[t.kits[k] for k in t.lives[r, i]] for i in range(4)] for t in (free, bound)]
        changed = [i for i in range(4) if kits[0][i] != kits[1][i]]
        assert len(changed) == lacking[r]
        assert all(i < 2 for i in changed)
        for i in range(4):
            for kit in kits[1][i]:
                assert kit_draw.problems(POOL, kit, int(bound.budgets[r, i])) == []


def test_a_round_with_too_few_points_for_the_explosive_gives_both_sides_enough() -> None:
    settings = kit_draw.DrawSettings(budgets=((0, 0), (0, 0)))
    kits = plan(POOL, 7, 2, [0, 1], settings=settings, needs={0: {"frag"}})
    assert (kits.budgets == 2).all()
    assert (plan(POOL, 7, 2, [0, 1], settings=settings, needs={0: {"frag"}}, stock_sides=[1]).budgets == [2, 0]).all()
    with pytest.raises(kit_draw.KitDrawError, match="the lowest is 2"):
        plan(POOL, 7, 2, [0, 1], budget=1, needs={0: {"frag"}})


def test_a_medic_holds_a_grenade_only_with_the_carrier_that_gives_it_a_place() -> None:
    who = ("security", "template_combat_medic")
    assert kit_draw.holding_cost(POOL, *who, ["weapon_m67"]) == 5
    for seed in range(20):
        rng = np.random.default_rng(seed)
        kit = kit_draw.draw_kit(POOL, *who, 5 + seed, rng, measured=bool(seed % 2), needs=["weapon_m67"])
        assert "weapon_m67" in dict(kit.explosives)
        assert kit_draw.problems(POOL, kit, 5 + seed) == []


def test_the_servers_bots_get_each_class_as_often_as_on_the_server_and_keep_it() -> None:
    bots = plan(POOL, 5, 300, (1,) * 12, stock_sides=(1,), lives=2)
    assert (bots.lives[..., 0] == bots.lives[..., 1]).all()
    names = live_classes.names(POOL.classes)
    drawn = bots.kit_class[bots.lives[..., 0]]
    shares = {name: row["share"] / 100.0 for name, row in POOL.shares["stock_bots"].items()}
    assert {n: float((drawn == names.index(n)).mean()) for n in shares} == pytest.approx(shares, abs=0.03)
    rows = [names[c] if c >= 0 else None for c in bots.kit_class]
    assert rows == [*(k.template for k in bots.kits), *([None] * (len(rows) - len(bots.kits)))]


def test_every_gun_the_draw_can_give_has_its_values() -> None:
    names = [n for n, w in POOL.stats["weapons"].items() if w["class"] != weapon_stats.MELEE_CLASS]
    guns = [n for n in names if POOL.slots["weapons"].get(n, {}).get("gun")]
    kits = [DrawnKit(RIFLEMAN, "security", guns=(DrawnGun(n),)) for n in guns]
    built = table(POOL, kits, np.arange(len(kits)).reshape(1, 1, -1), np.zeros((1, 1)))
    assert len(built.guns) == len(guns) + 1
    assert all(not g.missing() and g.rack is not None for g in built.guns)
    assert np.isfinite(built.bullets.damage.damages).all()


def test_every_gun_of_the_simulator_has_its_recoil() -> None:
    # The sterling is a gun of the class kits' defenders, and the stock kit values have no row for it.
    recoils = gun_recoils(sorted(GUN_STATS))
    kicks = dict(zip(sorted(GUN_STATS), np.asarray(jax.tree.leaves(recoils)[0]).tolist(), strict=True))
    assert min(min(kick) for kick in kicks.values()) > 0
    assert kicks["weapon_sterling"] != kicks["weapon_m4a1"]


def test_a_grip_lowers_the_kick_of_a_drawn_gun() -> None:
    bare, grip = (DrawnGun("weapon_m4a1", fitted) for fitted in ((), ("underbarrel_foregrip_sec1",)))
    bare_kick, grip_kick = np.asarray(gun_recoils([bare, grip]).vertical)
    np.testing.assert_allclose(grip_kick, 0.7 * bare_kick, rtol=1e-5)


def test_the_stats_of_another_gun_read_no_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """An environment with drawn kits asks for the stats of more than a thousand guns, and the theater's files are
    large."""
    first, *others = [DrawnGun(w, ()) for w in ("weapon_m16a4", "weapon_ak74", "weapon_mosin", "weapon_m9")]
    kit_table._stats_of.cache_clear()
    kit_table._stats_of(first)
    read: list[str] = []
    real = json.loads

    def loads(text: str) -> Any:
        read.append(text[:80])
        return real(text)

    # These two read a file once for each weapon, not for each gun.
    for gun in others:
        sights.of(gun.weapon, level0recoil.carried_weight(gun.weapon))
    monkeypatch.setattr(json, "loads", loads)
    rows = [kit_table._stats_of(gun) for gun in others]
    assert not read
    assert len({row.tobytes() for row in rows}) == len(others)
