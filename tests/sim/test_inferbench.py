"""`mapgen sim infer-bench` times a 16-bot team's decisions per level and per tick and checks a budget."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from unittest import mock

import pytest

from mapgen.cli import main
from mapgen.sim.inferbench import InferBenchError
from mapgen.sim.inferlearned import _Level0, _level0_report, _run_loops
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
        [
            "sim",
            "infer-bench",
            str(sim_map_file),
            "--repetitions",
            "5",
            "--budget-ms",
            "100000",
            "--loop-seconds",
            "2",
            "--out",
            str(out),
        ]
    )
    report = json.loads(out.read_bytes())
    assert code == (0 if report["within_budget"] else 1)
    assert (report["schema"], report["schema_version"]) == ("sim_infer_bench", 4)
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
    assert learned["loop_sizes"] == {"L1": "L1_design", "L2": "L2_design"}
    assert learned["levels"]["L2_design"]["parameters"] > 4_000_000 > learned["levels"]["L2"]["parameters"]
    loops = learned["loops"]
    assert sorted(loops) == ["level0", "level1", "level2"]
    zero = loops["level0"]
    assert zero["ticks"] == math.ceil(2 * 64)
    assert zero["miss_rate"] == zero["missed_ticks"] / zero["ticks"]
    assert zero["budget_ms"] == 100000.0
    # 4 of 32 rays refresh per decision, at 10 Hz; each costs the standing hull and the floor sample.
    assert zero["engine_traces_per_refresh"] == 4 * 2 * 16
    assert zero["engine_traces_per_second"] == 4 * 2 * 16 * 10
    stress = learned["stress_back_to_back"]
    assert sorted(stress) == ["level0", "level1", "level2"]
    assert stress["level0"]["ticks"] == math.ceil(0.5 * 64)
    assert zero["simulator_ray_cast"]["p99_ms"] > 0
    assert (loops["level1"]["budget_ms"], loops["level2"]["budget_ms"]) == (100.0, 1000.0)
    # Paced at 100 ms and 1 s over the 2 s run: no more cycles than the intervals allow (back to back gives more).
    for name, most in (("level1", math.ceil(2 * 1000 / 100) + 1), ("level2", 3)):
        assert 1 <= loops[name]["cycles"] <= most
        assert loops[name]["order_delay_ticks"] == math.ceil(loops[name]["cycle"]["p99_ms"] / (1000 / 64)) + 1
    assert report["within_budget"] == all(loop["within_budget"] for loop in loops.values())
    assert learned["baseline_all_in_one_tick"]["worst_tick"]["p99_ms"] > 0
    profile = learned["profile"]
    for name in ("L0_network", "L1_design_network", "L2_design_network"):
        assert profile[name]["hlo_ops"] > 0
        assert profile[name]["multiply_adds"] > 0
        assert profile[name]["achieved_gflops"] > 0
    assert profile["L2_design_network"]["multiply_adds"] > 10 * profile["L1_design_network"]["multiply_adds"]
    assert all(v >= 0 for v in profile["L1_design_split"].values())
    for name in ("L1_inputs", "L2_inputs"):
        assert profile[name]["function_calls_per_call"] > 0
        assert profile[name]["top_functions_ms_per_call"]
    assert "2" in os.environ["XLA_FLAGS"]
    assert "intra_op_parallelism_threads=2" in os.environ["XLA_FLAGS"]
    printed = capsys.readouterr().out
    assert all(name in printed for name in ("L0", "L1", "L2", "tick"))


def test_a_tick_over_the_budget_exits_non_zero(sim_map_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "over.json"
    args = ["sim", "infer-bench", str(sim_map_file), "--repetitions", "3", "--loop-seconds", "1", "--out", str(out)]
    assert main([*args, "--budget-ms", "0.000001"]) == 1
    zero = json.loads(out.read_bytes())["learned"]["loops"]["level0"]
    assert zero["miss_rate"] == 1.0
    assert zero["missed_ticks"] == zero["ticks"] == 64
    assert zero["within_budget"] is False


def test_a_paced_loop_that_cannot_keep_its_interval_fails_the_run() -> None:
    # A worker whose call takes 50 ms on a 10 ms interval finishes far fewer cycles than the interval allows.
    stub = mock.Mock(spec=_Level0, **{"live.return_value": None})
    slow = [lambda: time.sleep(0.05)]
    with pytest.raises(InferBenchError, match="cycles"):
        _run_loops(stub, {"level1": (slow, 10.0)}, 0.2, 0, paced=True)


def test_a_tick_exactly_at_the_budget_is_not_a_miss() -> None:
    report = _level0_report([1.0, 2.0, 2.0, 2.5], 2.0)
    assert (report["missed_ticks"], report["miss_rate"]) == (1, 0.25)
    assert _level0_report([1.0, 2.0], 2.0)["missed_ticks"] == 0


def test_the_team_size_option_times_a_larger_team_and_stops_at_the_servers_maximum(
    sim_map_file: Path, tmp_path: Path
) -> None:
    out = tmp_path / "bench25.json"
    args = [
        "sim",
        "infer-bench",
        str(sim_map_file),
        "--repetitions",
        "2",
        "--budget-ms",
        "100000",
        "--loop-seconds",
        "1",
    ]
    assert main([*args, "--team-size", "25", "--out", str(out)]) == 0
    assert json.loads(out.read_bytes())["team_size"] == 25
    assert main([*args, "--team-size", "26"]) == 1
