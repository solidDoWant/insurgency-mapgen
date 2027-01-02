"""A round of the game and one of the simulator give the same numbers for the same events."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from mapgen.build.core_policy import load_core_model
from mapgen.sim import livematch
from mapgen.sim.core.hierarchy import L1_DIRECTIVE_DIM
from mapgen.sim.core.map_bridge import MapSpec, map_spec_from_simmap
from mapgen.sim.livematch import METRICS, LiveMatchError, Round, compare, game_round, game_rounds, simulate, table_text
from mapgen_trace.record import SAMPLE_SECONDS
from tests.sim.test_core_map_bridge import _corridor_simmap
from tests.sim.test_core_policy import PICKUP, PLAIN, RAYS, save_model

HEAD = "L 12/26/2026 - 22:00:00: "


def _log(*events: str) -> list[str]:
    return [HEAD + e for e in events]


def _position(uid: int, team: int, t: float) -> str:
    return f"mapgen_telemetry pos uid={uid} team={team} x=1.0 y=2.0 z=3.0 t={t:.2f}"


def _full_round() -> list[str]:
    """Two attackers against one defender: the first attacker dies, comes back with the objective, and dies again.
    In the first 15 seconds nobody can move."""
    return _log(
        "mapgen_telemetry stage_start i=0",
        _position(4, 2, 5.0),  # the players still stand in the time before the round
        *(_position(uid, team, 16.0) for uid, team in ((4, 2), (5, 2), (9, 3))),
        "mapgen_puppet shot uid=4 weapon=weapon_m4a1 clip_before=30 clip_after=27 sprint=0 t=16.5",
        "mapgen_telemetry death uid=4 team=2 t=17.00",
        "mapgen_telemetry captured i=0 team=2 t=25.00",
        "mapgen_telemetry stage_start i=1",
        *(_position(uid, team, 26.0) for uid, team in ((4, 2), (5, 2), (9, 3))),
        "mapgen_telemetry death uid=9 team=3 t=27.00",
        "mapgen_telemetry death uid=4 team=2 t=28.00",
        _position(5, 2, 34.0),
        "mapgen_telemetry captured i=1 team=2 t=35.00",
        'Team "#Team_Security" triggered "Round_Win"',
    )


def test_a_log_gives_the_numbers_of_its_first_full_round() -> None:
    # A round that began before the log did, and one after the first, don't count.
    before = _log("mapgen_telemetry stage_start i=1", 'Team "#Team_Insurgent" triggered "Round_Win"')
    after = _log("mapgen_telemetry stage_start i=0", _position(4, 2, 1.0), "mapgen_telemetry death uid=4 team=2 t=3.00")
    read = game_round([*before, *_full_round(), *after], stages=2)
    assert read is not None
    numbers, attackers, defenders = read
    assert (attackers, defenders) == (2, 1)
    assert numbers == {
        "seconds": 20.0,
        "attackers_won": 1.0,
        "objectives": 1.0,
        "defender_deaths": 1.0,
        "attacker_deaths": 2.0,
        "attackers_alive": 0.5,
        "first_death": 2.0,
        "rounds_fired": pytest.approx(3 / (5 * SAMPLE_SECONDS / 60.0)),
    }


def test_a_round_that_was_cut_off_is_no_round() -> None:
    assert game_round(_full_round()[:-1], stages=2) is None


def test_a_run_of_another_map_is_refused(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text(json.dumps({"map_name": "one", "rounds": [{}]}))
    (tmp_path / "server-logs.log").write_text("\n".join(_full_round()))
    assert game_rounds([tmp_path], "one", 2).attackers == 2
    with pytest.raises(LiveMatchError, match="run of one"):
        game_rounds([tmp_path], "two", 2)


def _rounds(deaths: list[float]) -> list[Round]:
    return [{**dict.fromkeys(METRICS), "defender_deaths": d} for d in deaths]


def test_only_a_mean_outside_the_band_of_chance_is_a_difference() -> None:
    sim = _rounds([float(d) for d in range(11)] * 20)
    row = compare(_rounds([3.0, 8.0]), sim)["defender_deaths"]
    assert row["outside"] is False
    assert row["band"][0] < 1.0, "two rounds say little"
    assert row["band"][1] > 9.0, "two rounds say little"
    assert compare(_rounds([20.0, 21.0]), sim)["defender_deaths"]["outside"] is True
    # The same distance from the mean is chance in two rounds and a difference in forty.
    assert compare(_rounds([8.0] * 2), sim)["defender_deaths"]["outside"] is False
    assert compare(_rounds([8.0] * 40), sim)["defender_deaths"]["outside"] is True
    assert compare(_rounds([1.0]), sim)["seconds"]["outside"] is None
    assert "| defender_deaths | model | 5.50 (2) | 5.00 |" in table_text({"model": compare(_rounds([3.0, 8.0]), sim)})


@pytest.fixture(scope="module")
def spec() -> MapSpec:
    corridor = map_spec_from_simmap(replace(_corridor_simmap(), doors=()), num_agents=4, num_rays=RAYS)
    return corridor._replace(rules=replace(corridor.rules, round_time_ticks=60))


# The inputs and outputs of the level-0 model under level 1.
LOWER = {
    "level1 above level0": PLAIN,
    "level1 above level0 with pick-up orders": PICKUP,
    "level1 above level0 with a directive": (PLAIN[0] + L1_DIRECTIVE_DIM, PLAIN[1]),
    "level1 above level0 with pick-up orders and a directive": (PICKUP[0] + L1_DIRECTIVE_DIM, PICKUP[1]),
}


@pytest.mark.parametrize("player", ["scripted", "level0", *LOWER])
def test_the_simulator_plays_rounds_to_their_end(
    spec: MapSpec, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, player: str
) -> None:
    project, directed = livematch.project_l1_directive_obs, []

    def spy(*arguments: Any, **kwargs: Any) -> Any:
        directed.append(True)
        return project(*arguments, **kwargs)

    monkeypatch.setattr(livematch, "project_l1_directive_obs", spy)
    model = None
    if player == "level0":
        model = load_core_model(save_model(tmp_path / "m", {"stride": 1}, level="level0"))
    elif player != "scripted":
        save_model(tmp_path / "m", {"stride": 6, "lower_checkpoint": "l0"})
        save_model(tmp_path / "m" / "lower", {"stride": 1}, level="level0", seed=1, sizes=LOWER[player])
        model = load_core_model(tmp_path / "m")
        assert model.lower is not None
    played = simulate(spec, model, attackers=1, defenders=2, rounds=3)
    assert bool(directed) == ("a directive" in player), "level 0 gets the directive that it reads"
    assert len(played.rounds) == 3
    assert (played.attackers, played.defenders) == (1, 2)
    longest = spec.rules.round_time_ticks * spec.rules.num_stages * spec.config.dt
    for numbers in played.rounds:
        assert numbers.keys() == METRICS.keys()
        seconds, alive, fallen = numbers["seconds"], numbers["attackers_alive"], numbers["attacker_deaths"]
        assert seconds is not None
        assert 0 < seconds <= longest + 1e-3
        assert alive is not None
        assert alive in {0.0, 1.0}
        if numbers["objectives"] == 0.0:
            assert fallen == 1.0 - alive, "nobody comes back before the first objective"


def test_a_team_too_large_for_the_map_is_refused(spec: MapSpec) -> None:
    with pytest.raises(LiveMatchError, match="no room for 3 defenders"):
        simulate(spec, None, attackers=1, defenders=3, rounds=1)
