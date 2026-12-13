"""`mapgen sim infer-bench` times a 16-bot team's decisions per level and per tick and checks a budget."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from mapgen.cli import main
from mapgen.sim.map import write_sim_map
from tests.sim.jax_support import corridor_map


@pytest.fixture(scope="module")
def sim_map_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_sim_map(corridor_map(), tmp_path_factory.mktemp("simmap"))


def test_the_scripted_team_is_timed_per_level_and_per_tick_on_two_threads(
    sim_map_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "bench.json"
    code = main(
        ["sim", "infer-bench", str(sim_map_file), "--repetitions", "5", "--budget-ms", "100000", "--out", str(out)]
    )
    report = json.loads(out.read_bytes())
    assert code == 0
    assert (report["schema"], report["schema_version"]) == ("sim_infer_bench", 2)
    assert (report["team_size"], report["threads"], report["policy"]) == (16, 2, "scripted")
    assert report["repetitions"] == 5
    assert sorted(report["levels"]) == ["L0", "L1", "L2"]
    for level in report["levels"].values():
        assert 0 < level["p50_ms"] <= level["p99_ms"]
    rates = report["level_rates_hz"]
    for key in ("p50_ms", "p99_ms"):
        expected = sum(report["levels"][n][key] * rates[n] / 64.0 for n in ("L0", "L1", "L2"))
        assert report["tick"][key] == pytest.approx(expected, abs=1e-4)
    learned = report["learned"]
    assert sorted(learned["levels"]) == ["L0", "L1", "L1_design", "L2", "L2_design"]
    for level in learned["levels"].values():
        assert level["parameters"] > 0
        assert 0 < level["network"]["p50_ms"] <= level["network"]["p99_ms"] <= level["network"]["max_ms"]
        assert level["inputs"]["p99_ms"] > 0
        assert level["total"]["p99_ms"] >= level["network"]["p99_ms"]
    assert 120_000 <= learned["levels"]["L1_design"]["parameters"] <= 300_000
    assert learned["schedule_sizes"] == {"L1": "L1_design", "L2": "L2_design"}
    assert learned["levels"]["L2_design"]["parameters"] > 4_000_000 > learned["levels"]["L2"]["parameters"]
    assert sorted(learned["schedules"]) == [
        "all_in_one_tick",
        "l1_staggered_2_bots",
        "l1_staggered_3_bots",
        "levels_1_and_2_on_a_second_thread",
    ]
    worst = {k: v["worst_tick"] for k, v in learned["schedules"].items() if "worst_tick" in v}
    assert all(w["p99_ms"] <= w["max_ms"] for w in worst.values())
    assert learned["schedules"]["l1_staggered_3_bots"]["ticks_per_cycle"] == 6
    background = learned["schedules"]["levels_1_and_2_on_a_second_thread"]
    assert background["order_delay_ticks"] >= 2
    assert report["best_schedule_worst_tick_p99_ms"] == min(
        worst["l1_staggered_2_bots"]["p99_ms"],
        worst["l1_staggered_3_bots"]["p99_ms"],
        background["game_thread_tick"]["p99_ms"],
    )
    assert "2" in os.environ["XLA_FLAGS"]
    assert "intra_op_parallelism_threads=2" in os.environ["XLA_FLAGS"]
    printed = capsys.readouterr().out
    assert all(name in printed for name in ("L0", "L1", "L2", "tick"))


def test_a_tick_over_the_budget_exits_non_zero(sim_map_file: Path) -> None:
    assert main(["sim", "infer-bench", str(sim_map_file), "--repetitions", "3", "--budget-ms", "0.000001"]) == 1


def test_the_team_size_option_times_a_larger_team_and_stops_at_the_servers_maximum(
    sim_map_file: Path, tmp_path: Path
) -> None:
    out = tmp_path / "bench25.json"
    args = ["sim", "infer-bench", str(sim_map_file), "--repetitions", "2", "--budget-ms", "100000"]
    assert main([*args, "--team-size", "25", "--out", str(out)]) == 0
    assert json.loads(out.read_bytes())["team_size"] == 25
    assert main([*args, "--team-size", "26"]) == 1
