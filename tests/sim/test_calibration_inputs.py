"""A calibration report records its inputs and `--status` names the ones that changed."""

from __future__ import annotations

import json
from pathlib import Path

from mapgen.cli import main
from mapgen.sim import calibration_inputs as ci
from mapgen.sim.calibrate import PARAMETERS, SCHEMA_VERSION, played_rules_block


def _summary(tag: str = "tag-a", theater: str = "t1") -> dict[str, object]:
    return {
        "builder_tag": tag,
        "plugin_sha256": "p1",
        "theater": {"merged_sha256": theater},
        "rules": {"profile": "round-server", "rules": {"bots_per_team": {"value": 6, "source": "sent"}}},
    }


def _engine(root: Path, theater: str = "t1", tag: str = "tag-a") -> Path:
    run = root / "market_coop" / "build-1"
    run.mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps(_summary(tag, theater)), encoding="utf-8")
    return root


def _report(path: Path, engine: Path, simulator: str | None = None) -> Path:
    block = ci.inputs_block(ci.read_baselines(engine), played_rules_block())
    if simulator is not None:
        block["simulator_model_version"] = simulator
    path.write_text(json.dumps({"inputs": block}), encoding="utf-8")
    return path


def test_summary_inputs_read_the_recorded_values() -> None:
    assert ci.summary_inputs(_summary()) == {
        "builder_tag": "tag-a",
        "plugin_sha256": "p1",
        "theater_merged_sha256": "t1",
        "rules": {"profile": "round-server", "values": {"bots_per_team": 6}},
    }


def test_schema_version_covers_the_inputs_block() -> None:
    assert SCHEMA_VERSION == 9


def test_unchanged_inputs_are_not_stale(tmp_path: Path) -> None:
    engine = _engine(tmp_path / "e")
    report = json.loads(_report(tmp_path / "r.json", engine).read_text())
    current = {**ci.current_simulator_inputs(), "baselines": ci.read_baselines(engine), "maps": ["market_coop"]}
    assert ci.stale_inputs(report["inputs"], current) == []


def test_changed_simulator_hash_is_named(tmp_path: Path) -> None:
    engine = _engine(tmp_path / "e")
    report = _report(tmp_path / "r.json", engine, simulator="0" * 64)
    status = json.loads(report.read_text())["inputs"]
    changed = ci.stale_inputs(status, ci.current_simulator_inputs())
    assert [c["input"] for c in changed] == ["simulator_model_version"]
    assert changed[0]["recorded"] == "0" * 64


def test_status_exits_non_zero_and_names_a_changed_theater_hash(tmp_path: Path, capsys: object) -> None:
    report = _report(tmp_path / "r.json", _engine(tmp_path / "old", theater="t1"))
    code = main(["sim", "calibrate", str(_engine(tmp_path / "new", theater="t2")), "--status", str(report)])
    out = json.loads(capsys.readouterr().out)  # ty: ignore[missing-attribute]
    assert code == 1
    assert out["stale"] is True
    assert [c["input"] for c in out["changed"]] == ["baselines.market_coop.build-1.theater_merged_sha256"]


def test_status_exits_zero_when_nothing_changed(tmp_path: Path, capsys: object) -> None:
    engine = _engine(tmp_path / "e")
    code = main(["sim", "calibrate", str(engine), "--status", str(_report(tmp_path / "r.json", engine))])
    out = json.loads(capsys.readouterr().out)  # ty: ignore[missing-attribute]
    assert (code, out["stale"], out["changed"]) == (0, False, [])


def test_status_names_a_changed_simulator_hash(tmp_path: Path, capsys: object) -> None:
    report = _report(tmp_path / "r.json", _engine(tmp_path / "e"), simulator="f" * 64)
    assert main(["sim", "calibrate", "--status", str(report)]) == 1
    out = json.loads(capsys.readouterr().out)  # ty: ignore[missing-attribute]
    assert [c["input"] for c in out["changed"]] == ["simulator_model_version"]


def test_a_changed_builder_tag_and_a_new_run_are_named() -> None:
    old = {"baselines": {"m": {"r1": {"builder_tag": "a"}}}}
    new = {"baselines": {"m": {"r1": {"builder_tag": "b"}, "r2": {"builder_tag": "a"}}}}
    assert [c["input"] for c in ci.stale_inputs(old, new)] == [
        "baselines.m.r1.builder_tag",
        "baselines.m.r2.builder_tag",
    ]


def test_model_version_follows_the_source(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    first = ci.simulator_model_version(tmp_path)
    assert first == ci.simulator_model_version(tmp_path)
    (tmp_path / "a.py").write_text("x = 2\n")
    assert ci.simulator_model_version(tmp_path) != first


def test_generate_warns_that_the_thresholds_calibration_is_stale(tmp_path: Path, capsys: object) -> None:
    import argparse  # noqa: PLC0415

    from mapgen.cli import _sim_choice  # noqa: PLC0415
    from mapgen.sim.screen import SIM_VERSION, parameters_sha256  # noqa: PLC0415

    vector = [0.0] * len(PARAMETERS)
    stale = {**ci.current_simulator_inputs(), "simulator_model_version": "0" * 64}
    document = {
        "schema": {"name": "sim-thresholds", "version": 1},
        "simulator_version": SIM_VERSION,
        "parameters": vector,
        "parameters_sha256": parameters_sha256(vector),
        "rounds": 1,
        "seed": 1,
        "ranges": {},
        "calibration_inputs": stale,
    }
    path = tmp_path / "t.json"
    path.write_text(json.dumps(document))
    mode, screen = _sim_choice(argparse.Namespace(sim=True, sim_shadow=False, sim_thresholds=path))
    assert mode == "screen"
    assert screen is not None
    assert "simulator_model_version" in capsys.readouterr().err  # ty: ignore[missing-attribute]


def _two_maps(root: Path, changed: dict[str, str] | None = None) -> Path:
    for name in ("alpha", "bravo"):
        run = root / name / "build-1"
        run.mkdir(parents=True)
        theater = (changed or {}).get(name, "t1")
        (run / "summary.json").write_text(json.dumps(_summary(theater=theater)), encoding="utf-8")
    return root


def test_a_simulator_only_change_leaves_no_map_to_rebaseline(tmp_path: Path) -> None:
    engine = _two_maps(tmp_path / "e")
    report = json.loads(_report(tmp_path / "r.json", engine, simulator="0" * 64).read_text())
    assert [c["input"] for c in ci.stale_inputs(report["inputs"], ci.current_simulator_inputs())] == [
        "simulator_model_version"
    ]
    assert ci.mismatched_maps(report["inputs"], ci.read_baselines(engine)) == []


def test_a_changed_input_of_one_map_names_that_map_only(tmp_path: Path) -> None:
    report = json.loads(_report(tmp_path / "r.json", _two_maps(tmp_path / "old")).read_text())
    found = ci.read_baselines(_two_maps(tmp_path / "new", {"bravo": "t2"}))
    assert ci.mismatched_maps(report["inputs"], found) == ["bravo"]


def test_a_changed_builder_tag_or_rule_or_run_set_names_the_map(tmp_path: Path) -> None:
    old = {"baselines": {"m": {"r1": ci.summary_inputs(_summary())}, "n": {"r1": ci.summary_inputs(_summary())}}}
    tag = ci.summary_inputs(_summary(tag="tag-b"))
    rules = ci.summary_inputs({**_summary(), "rules": {"profile": "other", "rules": {}}})
    found = {"m": {"r1": tag}, "n": {"r1": rules}, "o": {"r1": tag}}
    assert ci.mismatched_maps(old, found) == ["m", "n", "o"]
    assert ci.mismatched_maps(old, {"m": old["baselines"]["m"], "n": {}}) == ["n"]


def test_refit_with_a_changed_baseline_lists_the_map_and_fits_nothing(tmp_path: Path, capsys: object) -> None:
    report = _report(tmp_path / "r.json", _two_maps(tmp_path / "old"))
    new = _two_maps(tmp_path / "new", {"alpha": "t9"})
    out = tmp_path / "calibration.json"
    code = main(["sim", "calibrate", str(new), "--refit", str(report), "--out", str(out)])
    document = json.loads(capsys.readouterr().out)  # ty: ignore[missing-attribute]
    assert code == 1
    assert document == {"schema": ci.REFIT_SCHEMA, "refit": False, "rebaseline": ["alpha"]}
    assert not out.exists()
