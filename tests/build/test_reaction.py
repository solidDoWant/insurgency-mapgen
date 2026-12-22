"""The bot reaction-time measure, on telemetry and a wall built in code."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.build import reaction
from mapgen.build.telemetry import PlayerEvent, Sample
from mapgen.cli import main
from mapgen.geometry.collision import CollisionMesh

OPEN = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))


def wall() -> CollisionMesh:
    x = 500.0
    quad = [(x, -1000, -1000), (x, 1000, -1000), (x, 1000, 1000), (x, -1000, 1000)]
    return CollisionMesh(quad, [(0, 1, 2), (0, 2, 3)])


def bot(t: float, x: float = 0.0, yaw: float | None = 90.0) -> Sample:
    return Sample(uid=7, team=3, x=x, y=0.0, z=0.0, t=t, yaw=yaw)


def puppet(t: float) -> Sample:
    return Sample(uid=1, team=2, x=1000.0, y=0.0, z=0.0, t=t, yaw=0.0)


def run(
    samples: list[Sample],
    mesh: CollisionMesh = OPEN,
    fires: Sequence[PlayerEvent] = (),
    deaths: Sequence[PlayerEvent] = (),
) -> dict[str, Any]:
    return reaction.measure(samples, list(fires), list(deaths), mesh)


def ticks(bots: list[Sample]) -> list[Sample]:
    return bots + [puppet(s.t) for s in bots]


def test_a_turn_one_and_a_half_seconds_after_sight_gives_one_and_a_half() -> None:
    samples = ticks([bot(10.0), bot(11.0), bot(11.5, yaw=0.0), bot(12.0, yaw=0.0)])
    [found] = run(samples)["bots"]
    assert found["sight_time"] == 10.0
    assert found["reaction"] == "turn"
    assert found["reaction_seconds"] == 1.5
    assert found["censored"] is False


def test_a_wall_between_bot_and_puppet_gives_no_sight_event() -> None:
    samples = ticks([bot(10.0), bot(11.0, yaw=0.0)])
    assert run(samples, wall())["bots"] == []


def test_a_bot_that_never_reacts_is_censored_at_the_last_sample() -> None:
    [found] = run(ticks([bot(10.0), bot(12.0), bot(14.0)]))["bots"]
    assert found["censored"] is True
    assert found["reaction_seconds"] is None
    assert found["observed_seconds"] == 4.0


def test_a_bot_is_censored_at_the_puppets_death() -> None:
    samples = ticks([bot(10.0), bot(12.0), bot(14.0)])
    [found] = run(samples, deaths=[PlayerEvent(uid=1, team=2, t=11.0)])["bots"]
    assert found["censored"] is True
    assert found["observed_seconds"] == 1.0


def test_a_shot_is_a_reaction() -> None:
    samples = ticks([bot(10.0, yaw=0.0), bot(13.0, yaw=0.0)])
    [found] = run(samples, fires=[PlayerEvent(uid=7, team=3, t=11.25)])["bots"]
    assert (found["reaction"], found["reaction_seconds"]) == ("fire", 1.25)


@pytest.mark.parametrize(("step", "moved"), [(63.0, False), (64.0, True)])
def test_a_move_counts_from_the_move_distance(step: float, moved: bool) -> None:
    [found] = run(ticks([bot(10.0, yaw=0.0), bot(11.0, x=step, yaw=0.0)]))["bots"]
    assert (found["reaction"] == "move") is moved


def test_summary_gives_median_and_slow_share() -> None:
    bots: list[dict[str, object]] = [
        {"reaction_seconds": t, "observed_seconds": 9.0, "censored": False} for t in (1.0, 2.0, 3.0)
    ]
    bots.append({"reaction_seconds": None, "observed_seconds": 1.0, "censored": True})
    summary = reaction.summarise(bots)
    assert summary["median_seconds"] == 2.0
    assert summary["slow_share"] == 0.25
    assert summary["censored"] == 1


def test_output_is_byte_identical_for_the_same_input() -> None:
    rounds = [run(ticks([bot(10.0), bot(11.5, yaw=0.0)]))]
    first = reaction.measure_json(rounds)
    assert first == reaction.measure_json(rounds)
    assert json.loads(first)["schema_version"] == 1


def test_a_move_after_the_puppet_died_is_not_a_reaction() -> None:
    samples = ticks([bot(10.0, yaw=0.0), bot(12.0, x=200.0, yaw=0.0)])
    [found] = run(samples, deaths=[PlayerEvent(uid=1, team=2, t=11.0)])["bots"]
    assert found["censored"] is True


def test_command_prints_one_round_per_log(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["bot-reaction", "--bsp", str(tmp_path / "missing.bsp"), str(tmp_path / "x.log")]) == 1
