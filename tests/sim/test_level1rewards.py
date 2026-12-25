"""The per-bot reward terms of level 1: what the environment reports for each bot and how the trainer pays it."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosive_use import WAITING
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.kits import attacker_weapons, kit_guns
from mapgen.sim.level1env import Level1Config, Level1Env, sample_episode
from mapgen.sim.level1learn import Rewards, advantages, bot_rewards
from mapgen.sim.level1run import settings_of
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_level1env import _region_map, _tables

pytestmark = pytest.mark.xdist_group("heavy-sim-files")


def _info(dealt: Any, taken: Any, mates: Any, alive: Any = None) -> Any:
    taken = np.asarray(taken, np.float32)
    return SimpleNamespace(
        dealt=np.asarray(dealt, np.float32),
        taken=taken,
        to_teammates=np.asarray(mates, np.float32),
        alive=np.ones(taken.shape, bool) if alive is None else np.asarray(alive),
    )


def test_each_bot_is_paid_its_own_damage_terms_at_the_weights() -> None:
    info = _info([[100.0, 0.0, 50.0]], [[0.0, 100.0, 25.0]], [[0.0, 0.0, 100.0]])
    rewards = Rewards(dealt=2.0, taken=-3.0, teammates=-5.0, time=-0.5)
    got = bot_rewards(info, rewards, many=False)
    # Each step is 0.1 s long, so the time term is -0.05.
    np.testing.assert_allclose(got, [[2.0 - 0.05, -3.0 - 0.05, 1.0 - 0.75 - 5.0 - 0.05]], atol=1e-6)


def test_the_team_share_mixes_in_exactly_the_configured_fraction_of_the_living_teammates_mean() -> None:
    info = _info([[100.0, 0.0, 0.0, 0.0]], np.zeros((1, 4)), np.zeros((1, 4)))
    rewards = Rewards(time=0.0, team_share=0.5, share_mode="team")
    np.testing.assert_allclose(bot_rewards(info, rewards, many=False), [[1.0, 0.0, 0.0, 0.0]])
    # The bot itself is not in its own mean: the others get half of its 1.0 over their three living mates.
    np.testing.assert_allclose(bot_rewards(info, rewards, many=True), [[1.0, 0.5 / 3 * 1.0, 0.5 / 3, 0.5 / 3]])
    none = bot_rewards(info, Rewards(time=0.0, team_share=0.0, share_mode="team"), many=True)
    np.testing.assert_allclose(none, [[1.0, 0.0, 0.0, 0.0]])


def test_a_dead_teammate_is_left_out_of_the_share() -> None:
    info = _info([[0.0, 100.0, 0.0]], np.zeros((1, 3)), np.zeros((1, 3)), alive=[[True, True, False]])
    got = bot_rewards(info, Rewards(time=0.0, team_share=0.5, share_mode="team"), many=True)
    # Bot 0 has one living mate (bot 1: 1.0); bot 1 has one (bot 0: 0.0); bot 2 has two (mean 0.5).
    np.testing.assert_allclose(got, [[0.5, 1.0, 0.25]], atol=1e-6)


def test_the_time_term_is_the_same_for_every_bot_with_the_share_on() -> None:
    info = _info(np.zeros((1, 3)), np.zeros((1, 3)), np.zeros((1, 3)))
    got = bot_rewards(info, Rewards(time=-0.4, team_share=0.5, share_mode="team"), many=True)
    # 0.1 s a step: -0.04 each, and not 1.5 times that.
    np.testing.assert_allclose(got, [[-0.04, -0.04, -0.04]], atol=1e-6)


def _returns(reward: Any, gamma: float, ends: Any = None) -> np.ndarray[Any, Any]:
    """The return targets of decisions whose value is 0 and whose rewards are looked at to the end."""
    reward = np.asarray(reward, np.float32)
    ends = np.zeros(reward.shape, bool) if ends is None else ends
    return np.asarray(advantages(np.zeros_like(reward), np.ones(reward.shape, bool), reward, ends, gamma, 1.0)[1])


def test_a_death_cuts_the_return_between_two_lives() -> None:
    reward = np.array([[[1.0]], [[2.0]], [[4.0]]], np.float32)
    ends = np.array([[[False]], [[True]], [[False]]])
    got = _returns(reward, 0.5, ends)
    np.testing.assert_allclose(got[:, 0, 0], [1.0 + 0.5 * 2.0, 2.0, 4.0])
    assert got.shape == (3, 1, 1)


def test_two_shooters_that_hit_a_dying_player_get_the_kill_equally_often() -> None:
    # Players 0 and 1 both hit 2 and 3; only 2 dies.
    reached = jnp.zeros((4, 4), bool).at[:2, 2:].set(True)
    died = jnp.array([False, False, True, False])
    keys = jax.random.split(jax.random.key(0), 2000)
    killed = np.asarray(jax.vmap(lambda key: JaxEngagement._killers(reached, died, key))(keys))
    assert (killed.sum(axis=1) == [0, 0, 1, 0]).all()
    share = killed[:, :, 2].mean(axis=0)
    assert share[0] == pytest.approx(0.5, abs=0.05)
    assert share[1] == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize("credit", [False, True])
def test_only_with_the_credit_the_engagement_state_counts_teammates(credit: bool) -> None:
    engagement = JaxEngagement(["rifle"] * 2, guns=kit_guns(attacker_weapons(2)), team_kill_credit=credit)
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    batch = JaxBatch(corridor_map(), agents, seed=1, rounds=1, time_limit=5.0, hooks=(engagement,))
    batch.step()
    assert ("team_kills" in batch.hook_state[0]) == credit


def _env(**kw: Any) -> Level1Env:
    kw = {"opponents": "shooting", **kw}
    config = Level1Config(stage=LEVEL1[1].stage, learners=4, opponents_count=2, rounds=3, episode_seconds=20.0, **kw)
    # An episode draws the settings of its server: a test that names them gives the episode its own.
    episode = None
    if "settings" in kw:
        episode = replace(sample_episode(config, 5, config.learners + config.opponents_count), settings=config.settings)
    return Level1Env(_region_map(), config, 5, explosive_tables=_tables(), episode=episode)


def test_the_per_bot_terms_of_a_scripted_round_add_up_to_the_round_totals() -> None:
    env = _env()
    kills = np.zeros(3)
    deaths = np.zeros(3)
    dealt = np.zeros(3)
    taken = np.zeros(3)
    lost = np.zeros(3)
    mates = np.zeros(3)
    for _ in range(150):
        if env.done:
            break
        info = env.step(None)
        kills += info.kills
        deaths += info.deaths
        dealt += info.dealt.sum(axis=1)
        taken += info.taken.sum(axis=1)
        lost += info.died.sum(axis=1)
        mates += info.to_teammates.sum(axis=1)
        # Every bot's teammate damage is whole kills, and in one step the learners together never hurt more
        # teammates than died in that step.
        assert (info.to_teammates % 100.0 == 0).all()
        assert (info.to_teammates.sum(axis=1) <= 100.0 * info.died.sum(axis=1)).all()
    assert info.dealt.shape == (3, 4)
    # A round's totals are the health that was lost: all of a dead bot's, and of a living one what its wounds took (a
    # shot need not kill).
    health, alive = np.asarray(env.batch.state["health"]), np.asarray(env.batch.state["alive"])
    wounds = np.where(alive, 100.0 - health, 0.0)
    learners = np.arange(wounds.shape[1]) < env.config.learners
    np.testing.assert_allclose(dealt, 100.0 * kills + wounds[:, ~learners].sum(axis=1), rtol=1e-6)
    np.testing.assert_allclose(taken, 100.0 * deaths + wounds[:, learners].sum(axis=1), rtol=1e-6)
    np.testing.assert_array_equal(lost, deaths)
    # A learner's teammate kills are among the learners' deaths and never more.
    assert (mates <= 100.0 * deaths).all()
    assert (mates % 100.0 == 0).all()
    assert deaths.sum() > 0


def _blasts(env: Level1Env, victims: dict[int, list[int]], throwers: dict[int, int]) -> None:
    """Put the blast victims of explosive commands (slot -> agents) and their throwers (slot -> agent) in round 0."""
    hook = next(h for h in env.batch.hook_state if "command_victims" in h)
    record = np.zeros_like(np.asarray(hook["command_victims"]))
    agents = np.asarray(hook["command_agent"]).copy()
    for slot, who in victims.items():
        record[0, slot, who] = True
    for slot, agent in throwers.items():
        agents[0, slot] = agent
    hook["command_victims"], hook["command_agent"] = record, agents


def _credit(env: Level1Env) -> np.ndarray[Any, Any]:
    """The credit of one tick's kills since the guns' counts stood at nothing."""
    shape = np.asarray(env.batch.state["alive"]).shape
    zeros = np.zeros(shape, np.int32)
    env._credit_tick(zeros, zeros, np.zeros(shape, bool))
    return env.step_record()[0]


def test_each_blast_kill_is_credited_to_the_thrower_of_its_own_command() -> None:
    env = _env()
    # Agents 0 to 3 are learners and 4 and 5 enemies. Two frags go off in one tick: agent 1's kills enemy 4 and
    # teammate 2 (and itself); agent 3's kills enemy 5.
    _blasts(env, {0: [4, 2, 1], 1: [5]}, {0: 1, 1: 3})
    credit = _credit(env)
    assert credit[0, 0].tolist() == [0, 1, 0, 1, 0, 0]
    assert credit[1, 0].tolist() == [0, 1, 0, 0, 0, 0]
    assert credit[:, 1:].sum() == 0


def test_a_smoke_going_off_beside_an_enemy_gun_kill_credits_the_thrower_nothing() -> None:
    env = _env()
    _blasts(env, {}, {0: 1})
    gun = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
    kills = np.zeros(np.asarray(gun["kills"]).shape, np.int32)
    kills[0, 4] = 1  # the enemy shot a learner
    gun["kills"] = kills
    credit = _credit(env)
    assert credit[0, 0].tolist() == [0, 0, 0, 0, 1, 0]
    assert credit[1].sum() == 0


def test_a_bot_hit_for_sixty_and_then_killed_loses_a_hundred_in_all() -> None:
    env = _env()
    env._ticks = 1
    phase = {"now": "hit"}

    def fake_tick() -> None:
        h = np.asarray(env.batch.state["health"]).copy()
        alive = np.asarray(env.batch.state["alive"]).copy()
        if phase["now"] == "hit":
            h[0, 0] = 40.0
        else:
            h[0, 0], alive[0, 0] = 0.0, False
        env.batch.state["health"], env.batch.state["alive"] = h, alive

    env.batch.step = fake_tick  # type: ignore[method-assign]
    first = env.step(None)
    phase["now"] = "kill"
    second = env.step(None)
    assert first.taken[0, 0] == 60.0
    assert second.taken[0, 0] == 40.0
    assert first.taken[0, 0] + second.taken[0, 0] == 100.0
    assert second.died[0].tolist() == [True, False, False, False]


FRAG, SMOKE_KIND = 0, 1
# A frag that kills teammates too, so that one throw gives a teammate kill to credit.
FULL_FRIENDLY_FIRE = replace(ROUND_SERVER, friendly_fire_damage=1.0)


def _blast_round(
    env: Level1Env, throws: list[tuple[int, int, int]], *, as_enemy: int | None = None
) -> np.ndarray[Any, Any]:
    """Queue (thrower, kind, target area index) commands in round 0 of the real explosives hook, play ticks until
    they have gone off and return the credit (kind x round x player) the environment gave for them."""
    batch = env.batch
    index = next(i for i, h in enumerate(batch.hooks) if isinstance(h, JaxExplosives))
    own = dict(batch.hook_state[index])
    for agent, kind, target in throws:
        slot = own["command_state"].shape[1] - len(batch.team) + agent  # the players' slots come last
        for key, value in (
            ("command_tick", batch.tick + 1),
            ("command_kind", kind),
            ("command_target", target),
            ("command_state", WAITING),
        ):
            column = np.array(own[key])
            column[0, slot] = value
            own[key] = column
    batch.hook_state[index] = own
    if as_enemy is not None:
        # The credit reads the batch's teams now, and the blast read them at the start: this learner counts as an
        # opponent, and the blast still treats it as a teammate.
        team = np.array(batch.team)
        team[as_enemy] = team[4]
        batch.team = team
    died = np.zeros(np.asarray(batch.state["alive"]).shape, bool)
    for _ in range(70):
        kills, mates = env._credit_counts()
        batch.step()
        env._credit_tick(kills, mates, died)
    return env.step_record()[0]


def test_a_frag_and_a_smoke_in_one_tick_credit_only_the_frags_thrower_with_the_real_record() -> None:
    # Passive opponents: nothing else kills the victims in the seconds the grenades take to land.
    env = _env(combat=False, opponents="passive", settings=FULL_FRIENDLY_FIRE)
    # Agent 0's frag on area 2 kills agent 3, who counts as an enemy here; agent 1's smoke kills nobody.
    credit = _blast_round(env, [(0, FRAG, 2), (1, SMOKE_KIND, 3)], as_enemy=3)
    assert credit[0, 0].tolist() == [1, 0, 0, 0, 0, 0]
    assert credit[1, 0].sum() == 0
    assert credit[:, 1:].sum() == 0


def test_two_frags_in_one_tick_each_credit_their_own_thrower_with_the_real_record() -> None:
    # Passive opponents: nothing else kills the victims in the seconds the grenades take to land.
    env = _env(combat=False, opponents="passive", settings=FULL_FRIENDLY_FIRE)
    # Agent 0's frag kills teammate 3; agent 2's frag kills teammates 0 and 1 (agent 0 included).
    credit = _blast_round(env, [(0, FRAG, 2), (2, FRAG, 0)])
    assert credit[1, 0].tolist() == [1, 0, 2, 0, 0, 0]
    assert credit[0, 0].sum() == 0


def _fight(positions: Any, mates: Any = None, foes: Any = None, alive: Any = None) -> Any:
    count = len(positions)
    info = _info([[100.0] + [0.0] * (count - 1)], np.zeros((1, count)), np.zeros((1, count)), alive=alive)
    pos = np.zeros((1, count, 3), np.float32)
    pos[0, :, 0] = positions
    info.positions = pos
    info.sees_mate = np.zeros((1, count, count), bool) if mates is None else np.asarray(mates, bool)[None]
    info.sees_enemy = np.zeros((1, count, 2), bool) if foes is None else np.asarray(foes, bool)[None]
    return info


def _local(info: Any, radius: float = 1500.0) -> Any:
    return bot_rewards(info, Rewards(time=0.0, share_mode="local", share_radius=radius), many=True)[0]


def test_local_share_pays_nothing_for_a_far_blind_teammate_and_the_mean_of_those_that_qualify() -> None:
    # Bot 0 deals 1.0. Bot 1 is at the radius, bot 2 one unit past it, bot 3 is far but dead.
    info = _fight([0.0, 1500.0, -1501.0, 5000.0], alive=[[True, True, True, False]])
    got = _local(info)
    assert got[1] == pytest.approx(0.5 * 1.0)  # its only qualifying mate is bot 0
    assert got[2] == 0.0
    assert got[3] == 0.0
    # Bot 0's qualifying mates: bot 1 only (0.0), so its own 1.0 stays.
    assert got[0] == pytest.approx(1.0)


def test_local_share_counts_a_teammate_in_sight_either_way() -> None:
    far = [0.0, 9000.0, 18000.0]
    sees = [[0, 1, 0], [0, 0, 0], [0, 0, 0]]
    got = _local(_fight(far, mates=sees))
    assert got[1] == pytest.approx(0.5)
    assert got[2] == 0.0
    mutual = _local(_fight(far, mates=np.asarray(sees).T))
    assert mutual[1] == pytest.approx(0.5)


def test_local_share_counts_a_common_enemy_but_not_two_different_ones() -> None:
    far = [0.0, 9000.0]
    assert _local(_fight(far, foes=[[1, 0], [1, 0]]))[1] == pytest.approx(0.5)
    assert _local(_fight(far, foes=[[1, 0], [0, 1]]))[1] == 0.0


def test_team_mode_is_the_whole_team_mean_wherever_the_bots_are() -> None:
    info = _fight([0.0, 9000.0, 18000.0])
    got = bot_rewards(info, Rewards(time=0.0, share_mode="team"), many=True)[0]
    np.testing.assert_allclose(got, [1.0, 0.25, 0.25])


def test_none_mode_pays_only_the_own_terms() -> None:
    info = _fight([0.0, 1.0, 2.0])
    got = bot_rewards(info, Rewards(time=0.0, share_mode="none"), many=True)[0]
    np.testing.assert_allclose(got, [1.0, 0.0, 0.0])


def test_the_rewards_read_no_round_result() -> None:
    info = _fight([0.0, 9000.0])
    base = bot_rewards(info, Rewards(share_mode="local"), many=True)
    info.kills, info.deaths, info.done = np.array([5]), np.array([0]), np.array([True])
    np.testing.assert_array_equal(bot_rewards(info, Rewards(share_mode="local"), many=True), base)


def test_the_step_reports_where_the_learners_are_and_who_sees_whom() -> None:
    env = _env()
    seen_pairs = 0
    for _ in range(150):
        if env.done:
            break
        info = env.step(None)
        expected = np.asarray(env.batch.state["positions"])[:, env._players]
        np.testing.assert_allclose(info.positions, expected)
        assert info.sees_mate.shape == (3, 4, 4)
        assert info.sees_enemy.shape == (3, 4, 2)
        raw = np.asarray(env.mate_sight(env.batch.state, env.batch.tick))
        alive = np.asarray(env.batch.state["alive"])
        raw = (raw & alive[:, :, None] & alive[:, None, :])[:, env._players][:, :, env._players]
        np.testing.assert_array_equal(info.sees_mate, raw)
        assert not np.diagonal(info.sees_mate, axis1=1, axis2=2).any()
        seen_pairs += int(info.sees_mate.sum())
    assert seen_pairs > 0


def test_a_dead_teammate_in_range_gets_nothing_and_a_dead_bot_receives_nothing() -> None:
    # Bot 0 deals 1.0; bot 1 is dead beside it, bot 2 lives beside it.
    info = _fight([0.0, 10.0, 20.0], alive=[[True, False, True]])
    got = _local(info)
    assert got[1] == 0.0
    assert got[2] == pytest.approx(0.5)
    # Bot 0's only living mate is bot 2 (0.0), so the dead bot 1 adds nothing to it.
    assert got[0] == pytest.approx(1.0)
    # A dead bot's damage is its own and is not paid to the living beside it.
    got = _local(_fight([0.0, 10.0, 20.0], alive=[[False, True, True]]))
    assert got[0] == pytest.approx(1.0)
    assert got[1] == 0.0
    assert got[2] == 0.0


def test_rewards_reject_an_unknown_share_mode_and_a_negative_radius() -> None:
    with pytest.raises(ValueError, match="share_mode"):
        Rewards(share_mode="nearby")
    with pytest.raises(ValueError, match="share_radius"):
        Rewards(share_radius=-1.0)
    assert Rewards(share_radius=0.0).share_radius == 0.0


def _targets(mode: str, info: Any) -> np.ndarray[Any, Any]:
    """The return targets the update trains on for two steps in which bot 0 deals damage, under `mode`."""
    step = bot_rewards(info, Rewards(time=0.0, share_mode=mode, share_radius=1500.0), many=True)
    reward = np.stack([step, step])
    return _returns(reward, 1.0)[:, 0, :]


def test_the_three_share_modes_give_the_update_different_targets_when_one_teammate_is_out_of_the_fight() -> None:
    # Bot 0 deals damage; bot 1 stands beside it; bot 2 is far away and sees nobody.
    info = _fight([0.0, 100.0, 9000.0])
    none, local, team = (_targets(m, info) for m in ("none", "local", "team"))
    np.testing.assert_allclose(none[0], [2.0, 0.0, 0.0])
    np.testing.assert_allclose(local[0], [2.0, 1.0, 0.0])
    np.testing.assert_allclose(team[0], [2.0, 0.25 * 2.0, 0.25 * 2.0])
    assert not np.allclose(none, local)
    assert not np.allclose(local, team)


def test_the_default_share_mode_is_local() -> None:
    assert Rewards().share_mode == "local"
    _, train = settings_of({"kit_stats": True})
    assert train.rewards.share_mode == "local"


def test_the_run_config_passes_the_share_mode_to_the_rewards() -> None:
    for mode in ("none", "local", "team"):
        _, train = settings_of({"kit_stats": True, "rewards": {"share_mode": mode}})
        assert train.rewards.share_mode == mode
