"""The blast diagnostics of the level-1 exam, on scripted scenes: damage from grenades a bot had been told of at an
earlier decision step against damage from ones it had not, and friendly blast damage per throw."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from mapgen.sim import explosive_use, level1exam
from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosive_use import FIRE, FRAG, INCENDIARY, SMOKE, ExplosiveFeatures
from mapgen.sim.fire import FireValues
from mapgen.sim.fireperception import RECENT_SECONDS
from mapgen.sim.jaxexplosives import SET_OFF
from mapgen.sim.level1blast import BlastTally
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Config, Level1Env
from mapgen.sim.teamchannels import CHANNELS
from tests.sim.blasts_by_steps import follow
from tests.sim.test_level1env import _config, _no_habits, _region_map, _region_world, _tables
from tests.sim.test_live_grenades import _facing, _listen, _stand, _throw

OLD = int(RECENT_SECONDS / TICK) + 20
CALLOUT_TICKS = round(CHANNELS.sighting_delay / TICK)


def _env(*, fuse_timing: bool = False, c4: bool = False) -> Level1Env:
    stage = LEVEL1[1].stage
    explosives = ExplosiveFeatures(frag=True, smoke=True, fire=True, fuse_timing=fuse_timing, c4=c4)
    features = replace(stage.features, explosives=explosives)
    config = _config(1, live_grenades=True)
    config = replace(config, stage=replace(stage, features=features))
    return Level1Env(
        _region_map(),
        config,
        3,
        explosive_tables=_tables(),
        record_blast_damage=True,
        episode=_no_habits(config, 3),
    )


def _scene(
    *,
    landed_ago: int,
    fuse_left: int = 2,
    kind: int = FRAG,
    learner0_sees: bool = True,
    crowd: bool = True,
    fuse_timing: bool = False,
) -> Level1Env:
    """Opponent 2 has thrown a grenade on area 0 that goes off `fuse_left` ticks later (one tick a step). Learner 0
    looks at it (or away from it); learner 1 stands next to it with its back to it; opponent 3 stands on it."""
    env = _env(fuse_timing=fuse_timing)
    spot = _throw(env, thrower=2, target=0, kind=kind, landed_ago=landed_ago, fuse_left=fuse_left)
    _facing(env, 0, spot, area=0, back=40.0 if learner0_sees else -30.0)
    _facing(env, 1, spot, area=0, back=-30.0)
    # With no one in the area, the learners have no enemy to turn toward.
    _stand(env, 3, spot if crowd else np.asarray(spot) + np.array([3000.0, 500.0, 0.0]), 0.0, 0 if crowd else 1)
    _stand(env, 2, np.asarray(spot) + np.array([3000.0, 0.0, 0.0]), 0.0, 1)
    _listen(env, landed_ago)
    return env


def _play(env: Level1Env, team: int, steps: int) -> dict[str, float | int | None]:
    blasts = follow(env, team)
    for _ in range(steps):
        env.step()
    return blasts.report()


def _lost(env: Level1Env, agent: int) -> float:
    return float((100.0 - np.asarray(env.batch.state["health"])[:, agent]).sum())


def test_the_blast_of_a_charge_is_split_by_whether_the_bot_had_seen_it() -> None:
    env = _env(c4=True)
    hook, own = env._grenade_hook()
    spot = np.asarray(hook._centers)[0]
    for key, value in (
        ("charge_state", SET_OFF),
        ("charge_at", spot),
        ("charge_area", 0),
        ("charge_tick", int(env.batch.tick) + 2),
    ):
        own[key][:, 2] = value
    # The charge of opponent 2: learner 0 looks at it, learner 1 has its back to it.
    _facing(env, 0, spot, area=0, back=40.0)
    _facing(env, 1, spot, area=0, back=-30.0)
    for opponent in (2, 3):
        _stand(env, opponent, np.asarray(spot) + np.array([3000.0, 500.0 * opponent, 0.0]), 0.0, 1)
    report = _play(env, LEARNER_TEAM, 3)
    seen_loss, unseen_loss = _lost(env, 0), _lost(env, 1)
    assert seen_loss > 0.0
    assert unseen_loss > 0.0
    assert report["damage_from_perceived_grenades"] == pytest.approx(seen_loss, abs=0.01)
    assert report["damage_from_unperceived_grenades"] == pytest.approx(unseen_loss, abs=0.01)


def test_blast_damage_is_split_by_whether_the_bot_was_told_of_the_grenade_at_an_earlier_decision() -> None:
    env = _scene(landed_ago=OLD)
    report = _play(env, LEARNER_TEAM, 3)
    seen_loss, unseen_loss = _lost(env, 0), _lost(env, 1)
    # Learner 0 saw the grenade at the first decision; learner 1 had its back to it and the landing was too old to hear.
    assert seen_loss > 0.0
    assert unseen_loss > 0.0
    assert report["damage_from_perceived_grenades"] == pytest.approx(seen_loss, abs=1e-2)
    assert report["damage_from_unperceived_grenades"] == pytest.approx(unseen_loss, abs=1e-2)
    assert report["perceived_share"] == pytest.approx(seen_loss / (seen_loss + unseen_loss), abs=1e-5)


def test_a_grenade_first_perceived_in_the_step_it_goes_off_is_unperceived() -> None:
    env = _scene(landed_ago=OLD, fuse_left=1)
    report = _play(env, LEARNER_TEAM, 2)
    assert _lost(env, 0) > 0.0
    assert report["damage_from_perceived_grenades"] == 0.0
    assert report["damage_from_unperceived_grenades"] == pytest.approx(_lost(env, 0) + _lost(env, 1), abs=1e-2)


def test_a_landing_heard_at_an_earlier_decision_counts_even_with_the_back_turned() -> None:
    env = _scene(landed_ago=2)
    report = _play(env, LEARNER_TEAM, 3)
    assert _lost(env, 1) > 0.0
    assert report["damage_from_unperceived_grenades"] == 0.0
    assert report["damage_from_perceived_grenades"] == pytest.approx(_lost(env, 0) + _lost(env, 1), abs=1e-2)


def _throw_spot(env: Level1Env) -> Any:
    return np.asarray(next(h for h in env.batch.hooks if hasattr(h, "_centers"))._centers)[0]


def _pinned(
    env: Level1Env, team: int, steps: int, *, learner0_sees: bool, calls: bool = True
) -> dict[str, float | int | None]:
    """Play with the learners put back before each step where the scene had them, so that the bots keep their
    backs turned (a bot turns toward a grenade it knows of)."""
    blasts = follow(env, team, calls=calls)
    spot = np.asarray(_throw_spot(env))
    for _ in range(steps):
        _facing(env, 0, spot, area=0, back=40.0 if learner0_sees else -30.0)
        _facing(env, 1, spot, area=0, back=-30.0)
        env.step()
    return blasts.report()


def test_a_teammates_callout_counts_for_a_bot_that_neither_saw_nor_heard_the_grenade() -> None:
    fuse = CALLOUT_TICKS + 4
    called = _scene(landed_ago=OLD, fuse_left=fuse, crowd=False)
    report = _pinned(called, LEARNER_TEAM, fuse + 2, learner0_sees=True)
    assert _lost(called, 1) > 0.0
    assert report["damage_from_unperceived_grenades"] == 0.0
    assert (report["damage_from_perceived_grenades"] or 0.0) > 0.0
    # Without the callout, the same bots (put back facing away at each decision) had no word of it.
    silent = _scene(landed_ago=OLD, fuse_left=fuse, crowd=False)
    control = _pinned(silent, LEARNER_TEAM, fuse + 2, learner0_sees=True, calls=False)
    assert (control["damage_from_unperceived_grenades"] or 0.0) > 0.0


def test_friendly_damage_per_throw_counts_teammates_of_the_thrower_but_not_the_thrower() -> None:
    env = _scene(landed_ago=2)
    _stand(env, 2, np.asarray(env.batch.state["positions"])[0, 3], 0.0, 0)  # the thrower stands on its blast too
    report = _play(env, OPPONENT_TEAM, 3)
    taken = _lost(env, 3)
    assert taken > 0.0
    assert report["friendly_damage"] == pytest.approx(taken, abs=1e-2)
    assert report["throws"] == env.config.rounds
    assert report["friendly_damage_per_throw"] == pytest.approx(taken / env.config.rounds, abs=1e-2)


def test_the_blasts_of_the_other_team_are_no_friendly_damage() -> None:
    assert _play(_scene(landed_ago=2), LEARNER_TEAM, 3)["friendly_damage"] == 0.0


def test_a_smoke_throw_is_no_blast_throw() -> None:
    report = _play(_scene(landed_ago=2, kind=SMOKE), OPPONENT_TEAM, 3)
    assert report["throws"] == 0
    assert report["friendly_damage"] == 0.0
    assert report["friendly_damage_per_throw"] is None


@pytest.mark.parametrize("kind", [FIRE, INCENDIARY])
def test_a_fire_throw_is_a_blast_throw_by_the_hit_it_does_as_it_goes_off(kind: int) -> None:
    env = _scene(landed_ago=2, kind=kind)
    report = _play(env, OPPONENT_TEAM, 3)
    assert report["throws"] == env.config.rounds
    # Opponent 3 stands on it. The fire that burns after the hit is no friendly damage.
    assert report["friendly_damage"] is not None
    assert 0.0 < report["friendly_damage"] <= _lost(env, 3) + 1e-2


def _burn_scene(
    monkeypatch: pytest.MonkeyPatch, kind: int, damage: float, victim: int
) -> tuple[Level1Env, dict[str, Any]]:
    """Opponent 2's fire lands on area 0 and starts at once. `victim` (learner 0, or opponent 3, the thrower's
    teammate) stands in it alone, so that no gunfire hurts it. The fire does `damage` per burn tick."""
    values = FireValues(
        radius=240.0,
        start_radius=240.0,
        spread_seconds=1.0,
        lifetime=7.0,
        tick_seconds=0.5,
        damage=damage,
        sound_db=70.0,
    )
    monkeypatch.setattr(explosive_use, "fire_values_of", lambda *_facts, **_kw: values)
    env = _scene(landed_ago=0, fuse_left=1, kind=kind)
    blasts = follow(env, OPPONENT_TEAM)
    # Stand the victim still in the fire's area (a bot with a route would walk off), and tick the batch itself.
    mask = np.zeros(np.asarray(env.batch.state["alive"]).shape, bool)
    mask[:, victim] = True
    env.batch.place(mask, np.full(mask.shape, env.batch.geometry.ids[0]))
    # Nobody else shoots at the victim.
    alive = np.array(env.batch.state["alive"])
    alive[:, np.arange(alive.shape[1]) != victim] = False
    env.batch.state["alive"] = alive
    for _ in range(14):
        blasts.decide()
        for _ in range(env._ticks):
            env.batch.step()
            blasts.after_tick()
    return env, blasts.report()


@pytest.mark.parametrize("victim", [0, 3])
@pytest.mark.parametrize("kind", [FIRE, INCENDIARY])
def test_fire_throws_burn_their_victims_but_are_no_throw_and_no_friendly_damage(
    kind: int, victim: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    burnt, report = _burn_scene(monkeypatch, kind, 10.0, victim)
    control, _ = _burn_scene(monkeypatch, kind, 0.0, victim)
    # With a fire that does no damage the victim loses nothing, so its loss is the burn. Victim 3 is a teammate of
    # the thrower: its burn is no friendly damage.
    assert _lost(control, victim) == 0.0
    assert _lost(burnt, victim) > 0.0
    assert report["friendly_damage"] == 0.0
    assert report["throws"] == 0


def test_the_damage_a_thrower_does_to_itself_is_unperceived_even_when_it_sees_the_grenade() -> None:
    env = _scene(landed_ago=OLD, crowd=False)
    fuse = 6
    spot = _throw(env, thrower=2, target=0, landed_ago=OLD, fuse_left=fuse)
    # The others are out of the scene, so the thrower is the only one the blast hurts. The learners live, far away and
    # with empty guns: with their guns ready they shot the thrower before its grenade went off.
    alive = np.array(env.batch.state["alive"])
    alive[:, 3] = False
    env.batch.state["alive"] = alive
    for learner in (0, 1):
        _stand(env, learner, np.asarray(spot) + np.array([3000.0, 500.0 * learner, 0.0]), 0.0, 1)
    guns = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
    for name in ("gun_clip", "gun_mags"):
        guns[name] = np.zeros_like(np.asarray(guns[name]))
    blasts = follow(env, OPPONENT_TEAM)
    blast_tick = int(env.batch.tick) + fuse
    for _ in range(fuse + 2):
        _facing(env, 2, spot, area=0, back=40.0)  # the thrower keeps looking at its grenade
        env.step()
    # The premise: the thrower saw the grenade at a decision step before the blast's.
    assert np.asarray(blasts.watch.first)[:, 2, :].min() < blast_tick
    report = blasts.report()
    lost = _lost(env, 2)
    assert lost > 0.0
    assert report["damage_from_perceived_grenades"] == 0.0
    assert report["damage_from_unperceived_grenades"] == pytest.approx(lost, abs=1e-2)


def test_a_grenade_that_goes_off_in_the_hand_adds_no_friendly_damage() -> None:
    env = _scene(landed_ago=2, fuse_timing=True)
    _stand(env, 2, np.asarray(env.batch.state["positions"])[0, 3], 0.0, 0)
    own: Any = env._grenade_hook()[1]
    # The thrower still holds it (it has not been released) when the fuse runs out, so it goes off at the thrower.
    assert "local" in own
    own["local"][:] = True
    own["release"][:] = int(env.batch.tick) + 100
    report = _play(env, OPPONENT_TEAM, 3)
    assert report["throws"] == 0
    assert report["friendly_damage"] == 0.0


def test_the_shares_are_none_without_damage_or_throws() -> None:
    report = BlastTally().report()
    assert report["perceived_share"] is None
    assert report["friendly_damage_per_throw"] is None
    assert report["throws"] == 0


def test_a_new_grenade_in_a_used_slot_is_not_credited_with_the_sight_of_the_old_one() -> None:
    env = _scene(landed_ago=OLD)
    blasts = follow(env, LEARNER_TEAM)
    for _ in range(3):
        env.step()
    seen_first = blasts.report()["damage_from_perceived_grenades"]
    assert seen_first is not None
    assert seen_first > 0.0
    # The same slot throws again, too long ago to be heard; the learners now look away from it.
    spot = _throw(env, thrower=2, target=0, landed_ago=OLD + 5, fuse_left=2)
    for learner in (0, 1):
        _facing(env, learner, spot, area=0, back=-30.0)
    for _ in range(3):
        env.step()
    report = blasts.report()
    assert report["damage_from_perceived_grenades"] == seen_first
    assert (report["damage_from_unperceived_grenades"] or 0.0) > 0.0


def test_the_tally_is_the_same_bytes_in_two_runs() -> None:
    assert _play(_scene(landed_ago=OLD), LEARNER_TEAM, 3) == _play(_scene(landed_ago=OLD), LEARNER_TEAM, 3)


def test_training_envs_keep_no_blast_damage() -> None:
    env = Level1Env(_region_map(), _config(1, live_grenades=True), 3, explosive_tables=_tables())
    own: Any = env._grenade_hook()[1]
    assert "command_damage" not in own


def test_the_exam_reports_both_blast_numbers_for_the_policy_in_both_seatings(monkeypatch: pytest.MonkeyPatch) -> None:
    reached: list[tuple[bool, bool]] = []
    real = level1exam._simulate

    def spy(*args: Any, **kwargs: Any) -> Any:
        # (sim_map, config, learner, other, tasks, episode, seed, tables, observed, swapped, ...)
        blasts = kwargs.get("blasts")
        if blasts is not None:
            reached.append((args[9], True))
        return real(*args, **kwargs)

    monkeypatch.setattr(level1exam, "_simulate", spy)
    config = Level1Config(stage=LEVEL1[1].stage, rounds=2, episode_seconds=2.0, live_grenades=True)
    report = level1exam.run(
        level1exam.scripted_benchmark,
        warm_start=level1exam.scripted_benchmark,
        regions=[_region_world()],
        inference_p99_ms=0.5,
        config=config,
        episodes=4,
        elo_games=4,
        tables_for=lambda _m: _tables(),
    )
    assert report["schema_version"] == level1exam.SCHEMA_VERSION == 11
    # Four skill settings, each played by the policy once in each seating.
    assert sorted(reached) == [(False, True)] * 4 + [(True, True)] * 4
    for entry in report["observations"].values():
        assert {"perceived_share", "friendly_damage_per_throw", "throws"} <= entry["blast_damage"].keys()
