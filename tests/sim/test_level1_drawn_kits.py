"""Level 1 with drawn kits: the environment, its inputs and its reports follow the kit of the life that is played."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import kit_table, level1exam, level1guns, weapon_stats, weaponlights
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosive_use import ALL_KINDS, GONE_OFF
from mapgen.sim.jaxdrops import GRENADE, ITEM
from mapgen.sim.kit_draw import EXAM_BUDGETS, Pool, kit_cost
from mapgen.sim.level1cache import cache_round, cache_sites
from mapgen.sim.level1env import (
    LEARNER_TEAM,
    OPPONENT_TEAM,
    Action,
    Level1Config,
    Level1Env,
    Level1EnvError,
    no_action,
)
from mapgen.sim.level1exam import Task
from mapgen.sim.level1heads import head_masks, orders_from_choices
from mapgen.sim.level1run import settings_of
from mapgen.sim.weaponlights import OWN_FIELDS
from tests.sim.test_level1_combat import _tables
from tests.sim.test_level1_heads import _choices
from tests.sim.test_level1env import _region_map

STAGE = next(s.stage for s in LEVEL1 if s.stage.features.teammates)
FIRE_STAGE = next(s.stage for s in LEVEL1 if s.stage.features.explosives.fire)
CONFIG = Level1Config(
    stage=STAGE,
    learners=2,
    opponents_count=2,
    rounds=2,
    episode_seconds=5.0,
    combat=True,
    kit_stats=True,
    armour_classes=True,
    drawn_kits=True,
)


def _env(seed: int = 3, **kw: Any) -> Level1Env:
    return Level1Env(_region_map(), replace(CONFIG, **kw), seed, explosive_tables=_tables())


def _sizes(env: Level1Env) -> tuple[int, int]:
    assert env.kits is not None
    return len(env.kits.guns), len(env.kits.kit_guns)


def _sized(seed: int) -> Level1Env | None:
    """The environment of `seed`, or None when its table has another size than that of seed 3."""
    env = _env(seed=seed)
    return env if _sizes(env) == _sizes(_env(seed=3)) else None


def _check_life(env: Level1Env) -> None:
    """The gun rows, the armour and the kit reports are those of the kit that each learner plays now."""
    dealt = env.kits
    assert dealt is not None
    state = env.batch.state
    obs = env.observation()
    rows, mask = np.asarray(obs.gun_rows), np.asarray(obs.gun_mask)
    stats = weapon_stats.LAYOUT.index("magazine")
    for r in range(CONFIG.rounds):
        for k, agent in enumerate(np.flatnonzero(env.batch.team == LEARNER_TEAM)):
            life = int(np.asarray(state["respawns"])[r, agent])
            row = int(dealt.lives[r, agent, life])
            assert int(np.asarray(state["kit_row"])[r, agent]) == row
            catalogue = [int(c) for c in dealt.kit_guns[row] if c > 0]
            table = kit_table.gun_stats(dealt)
            assert sorted(rows[r, k, mask[r, k], stats]) == sorted(table[catalogue, stats])
            assert int(np.asarray(obs.own_armour)[r, k].argmax()) == int(kit_table.armour_classes(dealt)[row])


def test_the_inputs_follow_the_kit_of_each_life() -> None:
    env = _env()
    _check_life(env)
    before = np.asarray(env.batch.state["kit_row"]).copy()
    env.batch.state["respawns"] = np.asarray(env.batch.state["respawns"]) + 1
    env.play(None, seconds=0.1)
    assert (np.asarray(env.batch.state["kit_row"]) != before).any()
    _check_life(env)


def test_a_kit_report_names_the_first_gun_and_the_armour_of_the_life() -> None:
    env = _env(contract=True)
    dealt = env.kits
    assert dealt is not None
    name = f"kit.{LEARNER_TEAM}."
    env.remembers[name + "respawns"] = np.full_like(env.remembers[name + "respawns"], -1)
    env._send_kit_reports()
    gun, worn = np.asarray(env.remembers[name + "gun"]), np.asarray(env.remembers[name + "armour"])
    rows = np.asarray(env.batch.state["kit_row"])[:, np.flatnonzero(env.batch.team == LEARNER_TEAM)]
    first = level1guns.first_gun(env._gun_state())[:, np.flatnonzero(env.batch.team == LEARNER_TEAM)]
    assert (first == dealt.kit_guns[rows, 0]).all()
    assert (gun == env._gun_classes[first]).all()
    assert (worn == kit_table.armour_classes(dealt)[rows]).all()


def test_a_bought_light_and_bought_goggles_go_on_by_an_order_and_no_other_does() -> None:
    """The kits of this configuration really carry lights, lasers and goggles: the heads open for their bearers
    alone, and an order to everybody switches on theirs alone."""
    env = _env(contract=True, heads=True, area_rows=4, rounds=16)
    env.play(None, seconds=0.1)
    obs = env.observation()
    shape = np.asarray(obs.alive).shape
    masks = head_masks(obs)
    may = {name: np.asarray(masks[name])[..., 1] for name in ("siderail", "night_vision")}
    state = env.batch.state
    mine = np.flatnonzero(env.batch.team == LEARNER_TEAM)
    kinds = np.asarray(state["siderail_kind"])[:, mine]
    assert {weaponlights.LASER, weaponlights.FLASHLIGHT} <= set(np.unique(kinds).tolist())
    np.testing.assert_array_equal(may["siderail"], kinds > 0)
    np.testing.assert_array_equal(may["night_vision"], np.asarray(state["night_vision_gear"])[:, mine])
    for bearers in may.values():
        assert 0.0 < bearers.mean() < 1.0
    assert not np.asarray(state["siderail_on"]).any()
    ones = jnp.ones(shape, jnp.int32)
    asked = _choices(shape)._replace(siderail=ones, night_vision=ones)
    still = no_action(env.learners)
    action = Action(*(jnp.broadcast_to(x, (env.config.rounds, *x.shape)) for x in still if x is not None))
    env.step(action._replace(orders=orders_from_choices(obs, asked, jnp.zeros(shape, jnp.int32))))
    env.step()
    own = np.asarray(env.observation().own_lights)
    alive = np.asarray(env.batch.state["alive"])[:, mine]
    assert alive.any()
    for name, head in (("siderail_on", "siderail"), ("goggles_on", "night_vision")):
        np.testing.assert_array_equal(own[..., OWN_FIELDS.index(name)][alive] > 0.0, may[head][alive])


def test_two_environments_of_one_seed_play_the_same_kits_and_another_seed_shares_their_step() -> None:
    one, two = _env(seed=3), _env(seed=3)
    # A table is filled up to a power of two, so there are few sizes: take the next seed with the size of this one.
    other = next(e for e in map(_sized, range(4, 12)) if e is not None)
    assert one.kits is not None
    assert two.kits is not None
    assert other.kits is not None
    assert one.kits.kits == two.kits.kits
    assert (one.kits.lives == two.kits.lives).all()
    assert (one.kits.budgets == two.kits.budgets).all()
    assert (one.kits.budgets != other.kits.budgets).any()
    # The same shapes and the same trace, so a new episode with new kits compiles nothing.
    keys = [e.batch._loop_key(None, False, e.batch._loop_args()) for e in (one, other)]
    assert keys[0] is not None
    assert keys[0] == keys[1]


def test_both_teams_have_one_budget_and_the_stock_team_has_the_kits_of_the_server() -> None:
    pool = Pool.live()
    env = _env(kit_budget=35)
    assert env.kits is not None
    assert (env.kits.budgets == 35).all()
    assert all(kit_cost(pool, env.kits.kits[k]) <= 35 for k in np.unique(env.kits.lives))
    drawn = _env()
    assert drawn.kits is not None
    assert (drawn.kits.budgets == drawn.kits.budgets[:, :1]).all()
    assert len(np.unique(drawn.kits.budgets[:, 0])) == CONFIG.rounds
    stock = _env(kit_budget=120, stock_team=OPPONENT_TEAM)
    assert stock.kits is not None
    theirs = stock.batch.team == OPPONENT_TEAM
    assert (stock.kits.budgets[:, theirs] == 0).all()
    assert (stock.kits.budgets[:, ~theirs] == 120).all()
    # The server gives a bot the same kit in each life.
    assert (stock.kits.lives[:, theirs] == stock.kits.lives[:, theirs, :1]).all()


def test_the_scripted_fire_comes_from_an_opponent_that_holds_the_grenade() -> None:
    env = _env(stage=FIRE_STAGE, rounds=8, opponents_count=4)
    assert env.kits is not None
    assert env._explosives is not None
    held = env.kits.explosives[env.kits.lives[:, :, 0]]  # R x A x kinds
    opponents = np.flatnonzero(env.batch.team == OPPONENT_TEAM)
    commands = env._explosives.commands
    # A molotov, an incendiary and a launcher round.
    assert len(commands) == 3 * 8
    threw = 0
    for c in commands:
        kind = ALL_KINDS.index(c.kind)
        assert c.agent in opponents
        assert (held[c.round, c.agent, kind] > 0) == (held[c.round, opponents, kind] > 0).any()
        threw += int(held[c.round, c.agent, kind] > 0)
    assert threw > 0


def test_an_opponent_with_a_launcher_in_its_kit_fires_it_and_a_learner_sees_the_round() -> None:
    # The round has to last past the launch, which comes 8 s into it.
    play: dict[str, Any] = {"live_grenades": True, "scripted_fire": False, "episode_seconds": 12.0}
    env = _env(stage=FIRE_STAGE, rounds=8, opponents_count=4, **play)
    assert env.kits is not None
    hook = env._explosives
    assert hook is not None
    launcher = ALL_KINDS.index("launcher")
    assert [(c.round, c.kind) for c in hook.commands] == [(r, "launcher") for r in range(8)]
    held = env.kits.explosives[env.kits.lives[:, :, 0], launcher]  # R x A
    holds = np.asarray([held[c.round, c.agent] > 0 for c in hook.commands], np.bool_)
    assert holds.any()
    assert not holds.all()
    seen, fired, lies = np.zeros(8, bool), np.zeros(8, bool), np.zeros(8, bool)
    for _ in range(20):
        env.play(None, seconds=0.5)
        # A round that ends starts anew, with a command that has not gone off.
        fired |= np.asarray(env.batch.hook_state[env.batch.hooks.index(hook)]["command_state"])[:, 0] == GONE_OFF
        # A dead bot drops a launcher round as it drops a grenade, and a learner sees that one lie.
        items = next(state for state in env.batch.hook_state if ITEM + "kind" in state)
        dropped = (np.asarray(items[ITEM + "kind"]) == GRENADE) & (np.asarray(items[ITEM + "grenade_kind"]) == launcher)
        lies |= dropped.any(axis=1)
        obs = env.observation()
        rows = np.asarray(obs.grenade_known) & (np.asarray(obs.grenade_kind) == launcher)
        seen |= rows.any(axis=(1, 2))
    assert fired.any()
    assert not (fired & ~holds).any()
    assert seen.any()
    assert not (seen & ~fired & ~lies).any()


def test_the_drawn_kits_refuse_what_they_cannot_play() -> None:
    for wrong in (
        {"combat": False, "kit_stats": False, "armour_classes": False},
        {"drawn_kits": False, "kit_budget": 35},
        {"drawn_kits": False, "stock_team": OPPONENT_TEAM},
        {"stock_team": 7},
    ):
        with pytest.raises(Level1EnvError):
            replace(CONFIG, **wrong)


def test_the_exam_plays_each_budget_apart_and_the_stock_kits_follow_the_other_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    played: list[tuple[int | None, int | None, int]] = []

    def cell(_regions: Any, config: Level1Config, *_policies: Any, seed: int, **_kw: Any) -> dict[str, float]:
        played.append((config.kit_budget, config.stock_team, seed))
        return {"win_rate": 0.5}

    monkeypatch.setattr(level1exam, "play_cell", cell)
    none: Any = None
    cells = level1exam.kit_cells([], CONFIG, none, none, settings=none, games=2, seed=9)
    assert list(cells) == [*(str(b) for b in EXAM_BUDGETS), level1exam.STOCK_KEY]
    assert played == [*((b, None, 9) for b in EXAM_BUDGETS), (level1exam.EXAM_BUDGET, OPPONENT_TEAM, 9)]

    seats: list[int | None] = []

    def env(_map: Any, config: Level1Config, *_a: Any, **_kw: Any) -> None:
        seats.append(config.stock_team)
        raise Level1EnvError("seen")

    monkeypatch.setattr(level1exam, "Level1Env", env)
    # The fixture has no walls, and nothing is played here.
    monkeypatch.setattr(level1exam, "require_walls", lambda _map: None)
    task = level1exam.Task("move", 1)
    for swapped in (False, True):
        with pytest.raises(Level1EnvError, match="seen"):
            level1exam._simulate(
                _region_map(),
                replace(CONFIG, kit_budget=120, stock_team=OPPONENT_TEAM),
                none,
                none,
                (task, task),
                none,
                1,
                None,
                None,
                swapped,
            )
    assert seats == [OPPONENT_TEAM, LEARNER_TEAM]


def test_a_combat_run_of_the_trainer_plays_drawn_kits() -> None:
    assert settings_of({"kit_stats": True})[0].drawn_kits
    assert settings_of({"kit_stats": True, "stage": FIRE_STAGE.name})[0].drawn_kits
    assert not settings_of({"combat": False})[0].drawn_kits


@pytest.mark.parametrize("attacks", [LEARNER_TEAM, OPPONENT_TEAM])
def test_no_team_that_must_destroy_a_cache_is_made_to_hold_an_explosive(attacks: int) -> None:
    region = _region_map()
    site = cache_sites(region)[-1]
    tasks = Task("take", site, 0.5, cache=True), Task("hold", site, 0.5, cache=True)
    config = replace(CONFIG, heads=True, contract=True, area_rows=6, rounds=16, kit_budget=2)
    sim, config = cache_round(region, config, tasks if attacks == LEARNER_TEAM else tasks[::-1])
    env = Level1Env(sim, config, 3, explosive_tables=_tables())
    assert env.kits is not None
    kinds = [ALL_KINDS.index(k) for k in ("frag", "launcher", "fire", "incendiary")]
    held = env.kits.explosives[env.kits.lives][..., kinds].any(axis=-1)  # R x A x L
    assert not held[:, env.batch.team == attacks].any(axis=(1, 2)).all()
