"""A model of the simulator's core plays puppets: their memories, its pace, and the replay of a recording."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mapgen.build import core_players
from mapgen.build.brain import PuppetBrain, attacker_brain, recorded_answers, replay_recording
from mapgen.build.core_players import CorePlayers, load_players
from mapgen.build.core_policy import CoreModelError, core_intents, input_vectors, load_core_model
from mapgen.build.puppet_level0 import AimKnobs
from mapgen.build.puppet_protocol import PuppetStep, WireCommand, read_response, write_request
from mapgen.sim.core.state import TEAM_INSURGENT, TEAM_SECURITY
from mapgen.sim.map import SimMap
from mapgen.sim.policy import Contact, GunCount, ObjectiveState, Observation, PolicyFormatError
from tests.sim.test_core_map_bridge import _corridor_simmap
from tests.sim.test_core_policy import save_model

SEED = 7
STRIDE = 2


@pytest.fixture(scope="module")
def sim() -> SimMap:
    return replace(_corridor_simmap(), doors=())


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save_model(tmp_path_factory.mktemp("model") / "latest", {"dt": 0.1, "stride": STRIDE, "max_ticks": 900})


@pytest.fixture(scope="module")
def players(saved: Path, sim: SimMap) -> Iterator[CorePlayers]:
    # Two rows compile faster than 32, and a third puppet has to take the place of another one.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(core_players, "ROWS", 2)
        yield load_players(saved, sim)


def report(sim: SimMap, player: int, time: float, *, stage: int = 0, x: float = 60.0) -> Observation:
    """A puppet in the first area, an enemy ahead of it."""
    objective = sim.stages[stage].objective
    assert objective is not None
    return Observation(
        time=time,
        player=player,
        position=(-512.0 + x + 30.0 * time, -256.0 + 10.0 * player, 0.0),
        nav_area=100,
        view=(20.0 * time, -5.0),
        health=100,
        enemies=(Contact(40, (-100.0, -180.0, 0.0)),),
        objective=ObjectiveState(stage, objective.position, 0.0, False),
        gun=GunCount(20, 3, 30, False),
    )


def turns(brain: PuppetBrain, time: float, observations: Sequence[Observation]) -> dict[int, tuple[float, ...]]:
    """The turn that each puppet is told, which is another number for each input and each memory."""
    return {
        c.player: c.intent.view_change
        for c in answers(brain, time, observations)
        if c.intent is not None and c.intent.view_change is not None
    }


def answers(brain: PuppetBrain, time: float, observations: Sequence[Observation]) -> list[WireCommand]:
    body = write_request(PuppetStep(TEAM_SECURITY, time, tuple(observations)))
    return list(read_response(brain.handle(body)))


def by_hand(players: CorePlayers, reports: Sequence[Observation]) -> tuple[float, ...]:
    """The last turn of a model that gets these reports of one puppet, one after the other."""
    model = players.model
    hidden, action = None, None
    for o in reports:
        vectors = input_vectors([o, o], TEAM_SECURITY, players.spec, model)
        action, hidden, _ = model.policy.act_fn(vectors, hidden)
    assert action is not None
    turn = core_intents(action, [reports[-1]])[0].view_change
    assert turn is not None
    return turn


def test_a_death_and_a_new_stage_keep_the_memory_and_a_new_round_clears_it(players: CorePlayers, sim: SimMap) -> None:
    brain = attacker_brain(sim, SEED, model=players)
    decided = []
    for step in range(9):
        now = 0.1 * step
        # Puppet 5 is dead at the steps 2 to 5 and comes back in the next stage.
        reports = [report(sim, 6, now, stage=int(step >= 5))]
        if step < 2 or step > 5:
            reports.append(report(sim, 5, now, stage=int(step >= 5)))
        elif step % STRIDE == 0:
            # In the training a dead player stands where it fell, with no health and nobody in sight.
            decided.append(replace(report(sim, 5, 0.1), time=now, health=0, enemies=()))
        got = turns(brain, now, reports)
        if step % STRIDE == 0 and 5 in got:
            decided.append(reports[-1])
            np.testing.assert_allclose(got[5], by_hand(players, decided), atol=1e-4)
    first = [report(sim, 5, 0.0)]
    # The memory of the round is not nothing, so a brain that forgets at a death would give another answer.
    assert np.abs(np.subtract(by_hand(players, decided), by_hand(players, decided[-1:]))).max() > 1e-3
    np.testing.assert_allclose(turns(brain, 0.0, first)[5], by_hand(players, first), atol=1e-4)


def test_the_model_decides_every_stride_and_the_puppet_repeats_it(
    players: CorePlayers, sim: SimMap, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = []
    decide = CorePlayers.decide

    def counted(self: CorePlayers, *arguments: object) -> object:
        asked.append(now)
        return decide(self, *arguments)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(CorePlayers, "decide", counted)
    brain = attacker_brain(sim, SEED, model=players)
    told = []
    # The server's ticks make a step a little longer than 0.1 s, and one request comes late.
    for now in (0.0, 0.106, 0.212, 0.318, 0.424, 0.742, 0.848):
        told.append(turns(brain, now, [report(sim, 5, now)])[5])
    assert asked == [0.0, 0.212, 0.424, 0.742]
    assert told[0] == told[1] != told[2] == told[3] != told[4]
    # A puppet that joins between two decisions gets its own at once. The other one still repeats its own.
    now = 0.88
    both = turns(brain, now, [report(sim, 5, now), report(sim, 6, now)])
    assert asked[-1] == now
    assert both[5] == told[-1] != both[6]


def test_another_player_in_a_place_starts_with_no_memory(players: CorePlayers, sim: SimMap) -> None:
    brain = attacker_brain(sim, SEED, model=players)
    for step in range(4):
        turns(brain, 0.1 * step, [report(sim, 5, 0.1 * step), report(sim, 6, 0.1 * step)])
    new = report(sim, 9, 0.4)
    got = turns(brain, 0.4, [report(sim, 6, 0.4), new])
    np.testing.assert_allclose(got[9], by_hand(players, [new]), atol=1e-4)
    with pytest.raises(PolicyFormatError, match="more than 2 puppets"):
        turns(brain, 0.5, [report(sim, p, 0.5) for p in (5, 6, 9)])


def test_a_recording_replays_to_the_same_bytes(players: CorePlayers, sim: SimMap, tmp_path: Path) -> None:
    brain = attacker_brain(sim, SEED, model=players, knobs=AimKnobs(aim_spread=1.5))
    for _ in range(2):
        for step in range(6):
            now = 0.1 * step
            turns(brain, now, [report(sim, p, now) for p in ((5, 6) if step < 3 else (6,))])
    recording = brain.recording()
    assert recording == brain.recording()
    replayed = replay_recording(recording, sim, CorePlayers(players.model, sim))
    assert [len(r) for r in replayed] == [6, 6]
    assert replayed == recorded_answers(recording)
    other = load_core_model(save_model(tmp_path / "other", {"dt": 0.1, "stride": 3}))
    with pytest.raises(PolicyFormatError, match="model"):
        replay_recording(recording, sim, CorePlayers(other, sim))


@pytest.mark.parametrize("spread", [0.0, 2.0])
def test_the_aim_error_is_that_of_the_setting(
    players: CorePlayers, sim: SimMap, monkeypatch: pytest.MonkeyPatch, spread: float
) -> None:
    fire = np.zeros((2, 14), np.float32)
    fire[:, 9] = 1.0
    monkeypatch.setattr(players, "decide", lambda seen, hidden, fresh: (fire, hidden))
    brain = attacker_brain(sim, SEED, model=players, knobs=AimKnobs(aim_spread=spread))
    command = answers(brain, 0.0, [report(sim, 5, 0.0)])[0]
    assert command.intent is not None
    assert (command.intent.aim_at, command.intent.fire) == (40, True)
    assert (command.aim_error == (0.0, 0.0)) == (spread == 0.0)
    assert not brain.movement_helpers
    recording = brain.recording()
    assert replay_recording(recording, sim, players) == recorded_answers(recording)


def test_an_objective_at_another_stage_of_the_map_is_logged(
    players: CorePlayers, sim: SimMap, caplog: pytest.LogCaptureFixture
) -> None:
    brain = attacker_brain(sim, SEED, model=players)
    right = report(sim, 5, 0.0)
    assert right.objective is not None
    players._checked.clear()
    with caplog.at_level(logging.WARNING):
        turns(brain, 0.0, [right])
        assert not caplog.records
        turns(brain, 0.1, [replace(right, time=0.1, objective=replace(right.objective, index=1))])
    assert "objective 1 stands at stage 0" in caplog.text


def test_a_model_that_can_not_play_the_puppets_is_refused(players: CorePlayers, sim: SimMap) -> None:
    with pytest.raises(CoreModelError, match=r"every 0\.017 s"):
        CorePlayers(replace(players.model, dt=1 / 60, stride=1), sim)
    with pytest.raises(CoreModelError, match="Security"):
        CorePlayers(replace(players.model, team=TEAM_INSURGENT), sim)
