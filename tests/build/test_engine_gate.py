"""The engine check's pull request gate against a stand-in build service."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from mapgen.build import engine_gate
from mapgen.build.engine_check import AIM_RANGE_DISTANCES, AIM_RANGE_SEED, aim_range_document, draw_aim_offsets
from mapgen.build.engine_gate import EXIT_QUEUED, QUEUED_MARK, is_renovate, main, pack_check, run_gate
from mapgen.build.gateway import UploadError, read_engine_check_upload
from mapgen.build.plugin_source import source_sha256
from mapgen.build.puppet_level0 import AimErrors
from mapgen.build.remote import BuildQueuedError, Gateway, RemoteBuildError, TransientGatewayError

REPO = Path(__file__).resolve().parents[2]
BUILD = "build-" + "0" * 26
PLUGIN = {"mapgen_puppet.sp": b"// puppet\n", "mapgen_bullet.inc": b"// bullet\n"}
GOLDEN = {
    "schema_version": 1,
    "weapons": {"weapon_m4a1": "rifle"},
    "values": [
        {"name": "aim", "status": "known_failure"},
        {"name": "jump_apex", "status": "measured", "expected": 49.75, "tolerance": 0.5},
        {"name": "reload.weapon_m4a1.tactical.seconds", "status": "pending"},
    ],
}
GOLDEN_VALUES: list[dict[str, Any]] = GOLDEN["values"]  # type: ignore[assignment]
WRONG_AIM = {
    "schema_version": 3,
    "missing": [],
    "pass": False,
    "views": [{"weapon": "weapon_m4a1", "view_pitch": 0.0, "view_yaw": 90.0, "impacts": 5, "pass": False}],
}


NAV = b"\xce\xfa\xed\xfe nav"
VMF_HASH = hashlib.sha256(b"versioninfo {}\n").hexdigest()


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "tests" / "fixtures" / "src").mkdir(parents=True)
    (repo / "tests" / "fixtures" / "src" / "fixture_measure.vmf").write_text("versioninfo {}\n")
    (repo / "tests" / "fixtures" / "src" / "fixture_measure.txt").write_text('"theaters" {}\n')
    nav = repo / "tests" / "fixtures" / "fixture_measure"
    nav.mkdir()
    (nav / "fixture_measure.nav").write_bytes(NAV)
    (nav / "fixture_measure.vmf.sha256").write_text(f"{VMF_HASH}  fixture_measure.vmf\n")
    (repo / "tests" / "fixtures" / "engine_golden.json").write_text(json.dumps(GOLDEN))
    plugin = repo / "images" / "builder" / "sourcemod"
    plugin.mkdir(parents=True)
    for name, data in PLUGIN.items():
        (plugin / name).write_bytes(data)
    (plugin / "README.md").write_text("not plugin source\n")
    (plugin / "SHA256SUMS").write_text("0  x\n")
    return repo


class Service(Gateway):
    """A build service that answers one engine check with the given state and files."""

    def __init__(self, state: str = "succeeded", **files: Any) -> None:
        super().__init__("http://service", "token")
        self.state = state
        self.files = files
        self.sent: list[tuple[str, bytes]] = []

    def json(self, path: str, data: bytes | None = None) -> dict[str, Any]:
        if data is not None:
            self.sent.append((path, data))
            return {"build_id": BUILD}
        return {"state": self.state, "files": sorted(self.files), "builder_tag": "sha-0123456789ab"}

    def download(self, path: str, target: Path) -> None:
        target.write_text(json.dumps(self.files[path.rsplit("/", 1)[1]]))


def _summary(plugin: str = "tar", sha: str | None = None, **fields: Any) -> dict[str, Any]:
    return {"plugin": plugin, "plugin_sha256": source_sha256(PLUGIN) if sha is None else sha, **fields}


def _gate(tmp_path: Path, service: Service) -> tuple[bool, list[str]]:
    said: list[str] = []
    passed = run_gate(service, _repo(tmp_path), tmp_path / "out", sleep=lambda _s: None, say=said.append)
    return passed, said


def _files(apex: float = 49.75, summary: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "summary.json": _summary() if summary is None else summary,
        "measure.json": {"jump_apex": {"value": apex, "tries": 3}},
        "aim.json": WRONG_AIM,
    }


def test_a_check_that_matches_the_golden_values_passes_the_gate(tmp_path: Path) -> None:
    service = Service(**_files())
    passed, said = _gate(tmp_path, service)
    assert passed, said
    assert [path for path, _ in service.sent] == ["/engine-checks"]
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert {row["name"]: row["result"] for row in report["values"]} == {
        "aim": "known_failure",
        "jump_apex": "ok",
        "reload.weapon_m4a1.tactical.seconds": "pending",
    }
    assert f"result files: http://service/builds/{BUILD}" in said


def test_a_value_outside_its_tolerance_fails_the_gate_and_is_named(tmp_path: Path) -> None:
    passed, said = _gate(tmp_path, Service(**_files(apex=40.0)))
    assert not passed
    assert "FAIL jump_apex: mismatch (expected 49.75, got 40.0)" in said


def test_a_planned_aim_view_without_data_fails_the_gate(tmp_path: Path) -> None:
    files = _files()
    files["aim.json"] = {**WRONG_AIM, "missing": [{"weapon": "weapon_m4a1", "view_pitch": 0.0, "view_yaw": 0.0}]}
    passed, said = _gate(tmp_path, Service(**files))
    assert not passed
    assert any(line.startswith("FAIL aim: no_data") for line in said)


@pytest.mark.parametrize("summary", [_summary(plugin="baked", sha=None), _summary(sha="ab" * 32)])
def test_a_check_that_did_not_run_this_branch_s_plugin_fails_the_gate(tmp_path: Path, summary: dict[str, Any]) -> None:
    if summary["plugin"] == "baked":
        summary["plugin_sha256"] = None
    passed, said = _gate(tmp_path, Service(**_files(summary=summary)))
    assert not passed
    assert any("did not run this branch's plugin source" in line for line in said)


def test_a_failed_check_fails_the_gate_and_shows_its_errors(tmp_path: Path) -> None:
    summary = _summary(errors=["the plugin source did not compile (spcomp exit 1): error 017"])
    service = Service("failed", **{**_files(summary=summary)})
    passed, said = _gate(tmp_path, service)
    assert not passed
    assert "  the plugin source did not compile (spcomp exit 1): error 017" in said


def test_a_step_with_failed_tries_is_shown_by_a_gate_that_passes(tmp_path: Path) -> None:
    step = "stock_fire none: 2 of 60 tries failed, first reason died"
    passed, said = _gate(tmp_path, Service(**_files(summary=_summary() | {"engine_failed_steps": [step]})))
    assert passed
    assert f"step with failed tries: {step}" in said


def test_the_upload_holds_the_fixture_its_nav_the_golden_weapons_and_only_the_plugin_source(tmp_path: Path) -> None:
    options, members, plugin = read_engine_check_upload(pack_check(_repo(tmp_path)))
    assert options.weapons == GOLDEN["weapons"]
    assert members == {
        "fixture_measure.vmf": b"versioninfo {}\n",
        "fixture_measure.txt": b'"theaters" {}\n',
        "fixture_measure.nav": NAV,
        "fixture_measure.vmf.sha256": f"{VMF_HASH}  fixture_measure.vmf\n".encode(),
    }
    assert plugin == PLUGIN


def test_the_repository_s_own_check_is_an_upload_the_service_accepts() -> None:
    _, members, plugin = read_engine_check_upload(pack_check(REPO))
    # The light run's stock bot needs the committed nav mesh, made from the committed VMF.
    assert {"fixture_measure.nav", "fixture_measure.vmf.sha256"} <= set(members)
    assert "mapgen_puppet.sp" in plugin
    sources = REPO / "images" / "builder" / "sourcemod"
    assert set(plugin) == {
        p.name for p in sources.iterdir() if p.suffix in {".sp", ".inc"} or p.name.endswith(".games.txt")
    }


@pytest.mark.parametrize("sender", ["renovate[bot]", "infra-mk3-renovate-operator[bot]", "Renovate"])
def test_a_pull_request_from_renovate_skips_the_gate_without_reading_the_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], sender: str
) -> None:
    monkeypatch.delenv("MAPGEN_BUILD_URL", raising=False)
    monkeypatch.delenv("MAPGEN_BUILD_TOKEN", raising=False)
    assert is_renovate(sender)
    assert main(["--repo", str(_repo(tmp_path)), "--out", str(tmp_path / "out"), "--sender", sender]) == 0
    assert "engine check skipped" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("sender", ["ghgate[bot]", "solidDoWant", ""])
def test_any_other_sender_runs_the_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sender: str) -> None:
    monkeypatch.delenv("MAPGEN_BUILD_URL", raising=False)
    monkeypatch.delenv("MAPGEN_BUILD_TOKEN", raising=False)
    assert not is_renovate(sender)
    # Without the service's variables the gate cannot run, and it fails instead of passing.
    assert main(["--repo", str(_repo(tmp_path)), "--out", str(tmp_path / "out"), "--sender", sender]) == 2


def _trigger_globs() -> list[str]:
    text = (REPO / ".tekton" / "engine-check.yaml").read_text()
    return re.findall(r'"([^"]+)"\.pathChanged\(\)', text)


def _triggers(path: str) -> bool:
    # Pipelines-as-Code globs: "***" spans folders, "*" stays inside one.
    def pattern(glob: str) -> str:
        return "".join(
            ".*" if part == "***" else "[^/]*" if part == "*" else re.escape(part)
            for part in re.split(r"(\*\*\*|\*)", glob)
        )

    return any(re.fullmatch(pattern(glob), path) for glob in _trigger_globs())


def test_the_stage_runs_for_every_file_the_gate_sends_or_reads() -> None:
    sent = [p.relative_to(REPO).as_posix() for p in (REPO / "images" / "builder" / "sourcemod").iterdir()]
    gate = ["src/mapgen/build/" + name for name in ("engine_gate.py", "golden.py", "plugin_source.py", "remote.py")]
    fixtures = ["tests/fixtures/src/fixture_measure.vmf", "tests/fixtures/src/fixture_measure.txt"]
    for path in [*sent, *gate, *fixtures, "tests/fixtures/engine_golden.json", ".tekton/engine-check.yaml"]:
        assert _triggers(path), path


@pytest.mark.parametrize(
    "path", ["docs/dev/engine-check.md", "README.md", "src/mapgen/build/vmf.py", "tests/fixtures/src/fixture_box.vmf"]
)
def test_the_stage_does_not_run_for_other_files(path: str) -> None:
    assert not _triggers(path)


def _pipeline_tasks() -> dict[str, dict[str, Any]]:
    run = yaml.safe_load((REPO / ".tekton" / "engine-check.yaml").read_text())
    return {task["name"]: task for task in run["spec"]["pipelineSpec"]["tasks"]}


@pytest.mark.parametrize("code", [0, 1, 3])
def test_the_gate_task_saves_the_exit_code_and_does_not_fail_with_it(tmp_path: Path, code: int) -> None:
    fake = tmp_path / "python3"
    fake.write_text(f"#!/bin/sh\nexit {code}\n")
    fake.chmod(0o755)
    result = tmp_path / "exit-code"
    script = _pipeline_tasks()["run-gate"]["taskSpec"]["steps"][0]["script"]
    script = script.replace("$(results.exit-code.path)", str(result))
    given = {"SENDER": "somebody", "PULL_REQUEST": "4075", "REVISION": COMMIT}
    env = os.environ | {"PATH": f"{tmp_path}:{os.environ['PATH']}"} | given
    assert subprocess.run(["sh", "-c", script], env=env, check=False).returncode == 0
    assert result.read_text() == str(code)


def test_a_gate_that_did_not_pass_fails_the_engine_check_task() -> None:
    task = _pipeline_tasks()["engine-check"]
    saved = "$(tasks.run-gate.results.exit-code)"
    assert task["when"] == [{"input": saved, "operator": "notin", "values": ["0"]}]
    script = task["taskSpec"]["steps"][0]["script"]
    assert subprocess.run(["sh", "-c", script], env=os.environ | {"EXIT_CODE": "1"}, check=False).returncode == 1


def test_the_gate_imports_only_what_its_stage_triggers_on() -> None:
    # The stage runs the gate from the source tree with a plain Python, so the gate's mapgen imports
    # must be stdlib-only modules, and a change to any of them must start the stage.
    source = (REPO / "src" / "mapgen" / "build" / "engine_gate.py").read_text()
    for module in re.findall(r"^from mapgen\.build(?:\.(\w+))? import (\w+)", source, re.MULTILINE):
        name = module[0] or module[1]
        assert _triggers(f"src/mapgen/build/{name}.py"), name


def test_the_gate_runs_without_any_installed_package() -> None:
    # -S leaves site-packages out, as in the stage's plain Python image.
    code = f"import sys; sys.path.insert(0, {str(REPO / 'src')!r}); import mapgen.build.engine_gate"
    subprocess.run([sys.executable, "-S", "-c", code], check=True, cwd=REPO)


def test_the_log_shows_the_seconds_after_submit_at_each_state_and_the_phase_times(tmp_path: Path) -> None:
    summary = _summary(
        compile_seconds=41.5,
        plugin_compile_seconds=7.25,
        engine_setup_seconds=12.0,
        engine_finish_seconds=3.5,
        engine_runs=[
            {
                "name": "aim",
                "seconds": 100.0,
                "start_seconds": 30.5,
                "lead_seconds": 20.0,
                "tail_seconds": 40.0,
                "stop_seconds": 60.5,
                "status": "ok",
            },
            {"name": "measure-1", "seconds": 90.0, "status": "ok"},
        ],
    )
    ticks = iter(range(0, 1000, 12))
    said: list[str] = []
    run_gate(
        Service(**_files(summary=summary)),
        _repo(tmp_path),
        tmp_path / "out",
        sleep=lambda _s: None,
        clock=lambda: float(next(ticks)),
        say=said.append,
    )
    assert any(re.fullmatch(rf"{BUILD}: succeeded after \d+ s", line) for line in said), said
    assert "phase fixture compile: 41.5 s" in said
    assert "phase plugin compile: 7.2 s" in said or "phase plugin compile: 7.3 s" in said
    assert "phase run aim: server start 30.5 s, play 69.5 s, total 100.0 s" in said
    assert "phase run measure-1: 90.0 s" in said
    assert "phase run aim: 60.5 s from the end of the run until the server is gone" in said
    assert "phase engine setup before the first server: 12.0 s" in said
    assert "phase engine finish after the last server: 3.5 s" in said
    assert (
        "phase run aim: 20.0 s from the start commands to the plugin's first line, 40.0 s from the last step to the end"
        in said
    )
    assert any(line.startswith("downloaded 3 files in ") for line in said), said


def test_a_cached_fixture_is_said_to_be_cached_and_missing_fields_print_no_phase(tmp_path: Path) -> None:
    _, said = _gate(tmp_path, Service(**_files(summary=_summary(bsp_cached=True))))
    assert [line for line in said if line.startswith("phase")] == ["phase fixture compile: cached"]


def _queued_gate(monkeypatch: pytest.MonkeyPatch, cancel_error: Exception | None) -> list[str]:
    cancelled: list[str] = []

    def stuck(*_args: Any, **_kwargs: Any) -> bool:
        raise BuildQueuedError(BUILD, 420)

    def cancel(_self: Gateway, build_id: str) -> None:
        cancelled.append(build_id)
        if cancel_error is not None:
            raise cancel_error

    monkeypatch.setenv("MAPGEN_BUILD_URL", "http://service.invalid")
    monkeypatch.setenv("MAPGEN_BUILD_TOKEN", "t")
    monkeypatch.setattr(engine_gate, "run_gate", stuck)
    monkeypatch.setattr(Gateway, "cancel", cancel)
    return cancelled


def test_a_build_stuck_in_the_queue_is_cancelled_and_has_its_own_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cancelled = _queued_gate(monkeypatch, None)
    assert main(["--repo", str(_repo(tmp_path)), "--out", str(tmp_path / "out")]) == EXIT_QUEUED == 3
    assert cancelled == [BUILD]
    assert f"{QUEUED_MARK}: {BUILD} waited 420 s" in capsys.readouterr().err


def test_a_queue_timeout_still_has_its_exit_code_when_the_cancel_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _queued_gate(monkeypatch, RemoteBuildError("HTTP 404"))
    assert main(["--repo", str(_repo(tmp_path)), "--out", str(tmp_path / "out")]) == EXIT_QUEUED
    assert "could not cancel" in capsys.readouterr().err


def test_the_queue_wait_in_the_summary_is_printed_and_an_older_summary_prints_none() -> None:
    assert engine_gate.phase_lines({"queue_seconds": 12.34}) == ["phase queue: 12.3 s"]
    assert engine_gate.phase_lines({"queue_seconds": 0.0}) == ["phase queue: 0.0 s"]
    assert engine_gate.phase_lines({"compile_seconds": 1.0}) == ["phase fixture compile: 1.0 s"]
    assert engine_gate.phase_lines({"queue_seconds": None}) == []


def _theater_gate(tmp_path: Path, capacity: int) -> tuple[bool, list[str]]:
    theater = tmp_path / "theater.json"
    value = {"file": "f", "key": "k", "value": capacity}
    theater.write_text(
        json.dumps({"records": {"weapons": [{"name": "weapon_m4a1", "values": {"ammo_clip/clip_max_rounds": value}}]}})
    )
    files = _files()
    files["measure.json"]["fire"] = [{"weapon": "weapon_m4a1", "cycle_seconds": 0.09, "magazine": 30}]
    said: list[str] = []
    passed = run_gate(
        Service(**files), _repo(tmp_path), tmp_path / "out", sleep=lambda _s: None, say=said.append, theater=theater
    )
    return passed, said


def test_a_measurement_that_matches_the_theater_passes_the_gate(tmp_path: Path) -> None:
    passed, said = _theater_gate(tmp_path, 30)
    assert passed, said
    assert (tmp_path / "out" / "theater_compare.json").is_file()


def test_a_measurement_that_differs_from_the_theater_fails_the_gate_and_is_named(tmp_path: Path) -> None:
    passed, said = _theater_gate(tmp_path, 20)
    assert not passed
    assert any("weapon_m4a1" in line and "theater 20" in line and "measured 30" in line for line in said)


def test_phase_lines_print_each_step_s_game_time() -> None:
    summary = {"engine_runs": [{"name": "measure-2", "seconds": 90.0, "step_seconds": {"slide weapon_m590": 20.0}}]}
    assert "phase step measure-2 slide weapon_m590: 20 game s" in engine_gate.phase_lines(summary)


class _Waiting(Service):
    """A service whose build is in the given state for the whole wait."""

    def __init__(self, state: str) -> None:
        super().__init__(state)


def _wait_ends(monkeypatch: pytest.MonkeyPatch, service: Service) -> list[float]:
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    real = engine_gate.run_gate
    monkeypatch.setenv("MAPGEN_BUILD_URL", "http://service.invalid")
    monkeypatch.setenv("MAPGEN_BUILD_TOKEN", "t")
    monkeypatch.setattr(engine_gate, "Gateway", lambda _url, _token: service)
    monkeypatch.setattr(
        engine_gate,
        "run_gate",
        lambda gateway, repo, out, **kw: real(
            gateway, repo, out, wait_seconds=30, poll_seconds=10, sleep=sleep, clock=lambda: now[0], **kw
        ),
    )
    return now


def test_a_build_still_running_when_the_wait_ends_does_not_fail_the_stage_and_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wait_ends(monkeypatch, _Waiting("running"))
    assert main(["--repo", str(_repo(tmp_path)), "--out", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert f"{engine_gate.TIMEOUT_MARK}: {BUILD} still running after 30 s (neutral)" in out


def test_a_build_that_finishes_failed_fails_the_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _wait_ends(monkeypatch, Service("failed", **_files()))
    assert main(["--repo", str(_repo(tmp_path)), "--out", str(tmp_path / "out")]) == 1


AIM_RANGE_GOLDEN = {
    **GOLDEN,
    "values": [{"name": "aim", "status": "known_failure"}, {"name": "aim_range", "status": "measured"}],
}
# The weapon's own spread on each axis in the synthetic logs, in degrees.
WEAPON_SPREAD = 0.2


def _aim_range_log(
    offsets: list[tuple[int, float, float]],
    seed: int = 7,
    spread: float = WEAPON_SPREAD,
    mode: str = "stance=stand speed=0.0 sights=0",
) -> list[str]:
    """``aim_range`` lines of a stand-in engine: each bullet flies along the view toward the wall, turned
    by the drawn offset plus a normal weapon spread of ``spread``, all shot in the one ``mode``."""
    noise = random.Random(seed)
    lines = []
    for distance, yaw, pitch in offsets:
        drawn_yaw, drawn_pitch = round(yaw, 3), round(pitch, 3)
        bullet_yaw = math.radians(90.0 + drawn_yaw + noise.gauss(0.0, spread))
        bullet_pitch = math.radians(drawn_pitch + noise.gauss(0.0, spread))
        x = distance * math.cos(bullet_pitch) * math.cos(bullet_yaw)
        y = distance * math.cos(bullet_pitch) * math.sin(bullet_yaw)
        z = 64.0 - distance * math.sin(bullet_pitch)
        lines.append(f"L 12/05/2026 - 10:00:00: mapgen_puppet aim_range_mode {mode}")
        lines.append(
            f"L 12/05/2026 - 10:00:00: mapgen_puppet aim_range uid=2 weapon=weapon_m4a1 distance={distance} "
            f"drawn={drawn_yaw:.3f},{drawn_pitch:.3f} pos={x:.2f},{y:.2f},{z:.2f} eye=0.00,0.00,64.00 "
            "view=0.00,90.00 t=1.00"
        )
    return lines


def _without_modes(document: dict[str, Any]) -> dict[str, Any]:
    """``document`` as a reader older than the mode line writes it: its groups have no mode keys."""
    groups = [{k: v for k, v in g.items() if k not in ("stance", "speed_band", "sights")} for g in document["groups"]]
    return {**document, "schema_version": 2, "groups": groups}


def _aim_range_gate(
    tmp_path: Path,
    offsets: list[tuple[int, float, float]],
    lines: list[str] | None = None,
    modes: bool = True,
) -> tuple[bool, list[str]]:
    log = _aim_range_log(offsets) if lines is None else lines
    document = aim_range_document(log)
    files = {**_files(), "aim_range.json": document if modes else _without_modes(document)}
    repo = _repo(tmp_path)
    (repo / "tests" / "fixtures" / "engine_golden.json").write_text(json.dumps(AIM_RANGE_GOLDEN))
    said: list[str] = []
    passed = run_gate(Service(**files), repo, tmp_path / "out", sleep=lambda _s: None, say=said.append)
    return passed, said


def test_offsets_drawn_by_the_brain_s_rule_pass_the_aim_range_gate(tmp_path: Path) -> None:
    passed, said = _aim_range_gate(tmp_path, draw_aim_offsets())
    assert passed, said
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert {row["name"]: row["result"] for row in report["values"]}["aim_range"] == "ok"
    assert len(report["aim_range"]["rows"]) == 2 * 2 * len(AIM_RANGE_DISTANCES)


def test_shots_that_miss_the_wall_do_not_narrow_what_the_gate_expects(tmp_path: Path) -> None:
    # The widest offsets leave the wall in the engine. The pitch has its own scale and its own offsets too.
    # The plugin's log cuts the offsets off after 3 decimals.
    def cut(angle: float) -> float:
        return math.trunc(angle * 1000.0) / 1000.0

    struck = [(d, cut(y), cut(p)) for d, y, p in draw_aim_offsets() if d * math.radians(max(abs(y), abs(p))) < 90.0]
    assert len(struck) < len(draw_aim_offsets())
    passed, said = _aim_range_gate(tmp_path, struck)
    assert passed, said


def _fixed_offsets() -> list[tuple[int, float, float]]:
    return [(distance, 1.5, -1.5) for distance, _, _ in draw_aim_offsets()]


def _fixed_spread_offsets() -> list[tuple[int, float, float]]:
    # The aim error of one angle at every distance: what the brain drew before its error became an
    # offset at the target.
    errors = AimErrors(AIM_RANGE_SEED)
    return [(d, *errors.error_for(0, ("aim_range", (d, i)), None)) for i, (d, _, _) in enumerate(draw_aim_offsets())]


@pytest.mark.parametrize("offsets", [_fixed_offsets, _fixed_spread_offsets], ids=["fixed_angle", "fixed_spread"])
def test_offsets_of_a_fixed_angle_at_every_distance_fail_the_aim_range_gate(tmp_path: Path, offsets: Any) -> None:
    passed, said = _aim_range_gate(tmp_path, offsets())
    assert not passed
    assert any(line.startswith("FAIL aim_range: mismatch") for line in said), said
    assert any(line.startswith("FAIL aim_range weapon_m4a1") for line in said), said


def test_each_stance_speed_and_sights_mode_is_judged_by_its_own_spread(tmp_path: Path) -> None:
    offsets = draw_aim_offsets()
    hip = _aim_range_log(offsets, seed=7, spread=0.4)
    sights = _aim_range_log(offsets, seed=8, spread=0.05, mode="stance=prone speed=180.0 sights=1")
    passed, said = _aim_range_gate(tmp_path, offsets, hip + sights)
    assert passed, said
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    modes = {(row["stance"], row["speed_band"], row["sights"]) for row in report["aim_range"]["rows"]}
    assert modes == {("stand", 0.0, False), ("prone", 175.0, True)}


def _held(lines: list[str], level: float) -> list[str]:
    """``lines`` with an ``aim_range_level`` line before each mode line, as a try held at ``level`` logs."""
    out: list[str] = []
    for line in lines:
        if "aim_range_mode" in line:
            out.append(f"L 12/05/2026 - 10:00:00: mapgen_puppet aim_range_level level={level:.1f}")
        out.append(line)
    return out


def test_each_held_suppression_level_is_judged_by_its_own_spread(tmp_path: Path) -> None:
    offsets = draw_aim_offsets()
    calm = _held(_aim_range_log(offsets, seed=7, spread=0.05), 0.0)
    suppressed = _held(_aim_range_log(offsets, seed=8, spread=0.4), 100.0)
    passed, said = _aim_range_gate(tmp_path, offsets, calm + suppressed)
    assert passed, said
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert {row["suppression_level"] for row in report["aim_range"]["rows"]} == {0.0, 100.0}


@pytest.mark.parametrize(
    ("offsets", "passes"), [(draw_aim_offsets, True), (_fixed_offsets, False)], ids=["drawn", "fixed_angle"]
)
def test_a_document_of_a_reader_without_modes_is_judged_as_one_mode(tmp_path: Path, offsets: Any, passes: bool) -> None:
    passed, said = _aim_range_gate(tmp_path, offsets(), modes=False)
    assert passed is passes, said
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    rows = report["aim_range"]["rows"]
    assert len(rows) == 2 * 2 * len(AIM_RANGE_DISTANCES)
    assert {(row["stance"], row["speed_band"], row["sights"]) for row in rows} == {(None, None, None)}
    if not passes:
        assert any(line.startswith("FAIL aim_range weapon_m4a1 ") for line in said), said


def test_an_aim_range_wall_without_enough_shots_has_no_data(tmp_path: Path) -> None:
    offsets = [o for o in draw_aim_offsets() if o[0] != AIM_RANGE_DISTANCES[-1]]
    passed, said = _aim_range_gate(tmp_path, offsets)
    assert not passed
    assert any(line.startswith("FAIL aim_range: no_data") for line in said), said


def test_the_theater_name_goes_into_the_upload_options_and_is_off_by_default(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    assert read_engine_check_upload(pack_check(repo))[0].theater is None
    assert read_engine_check_upload(pack_check(repo, "tug39"))[0].theater == "tug39"


def test_a_theater_name_that_is_not_a_file_stem_is_refused_by_the_service(tmp_path: Path) -> None:
    with pytest.raises(UploadError):
        read_engine_check_upload(pack_check(_repo(tmp_path), "../x; quit"))


def _cache_gate(tmp_path: Path, runs: list[str]) -> tuple[bool, list[str]]:
    repo = _repo(tmp_path)
    cache_health = {"name": "cache_health", "status": "measured", "expected": 200.0, "tolerance": 0.0}
    golden = {**GOLDEN, "values": [*GOLDEN_VALUES, cache_health]}
    (repo / "tests" / "fixtures" / "engine_golden.json").write_text(json.dumps(golden))
    summary = _summary(engine_runs=[{"name": name} for name in runs])
    said: list[str] = []
    service = Service(**_files(summary=summary))
    passed = run_gate(service, repo, tmp_path / "out", sleep=lambda _s: None, say=said.append)
    return passed, said


def test_a_check_without_the_cache_runs_passes_with_its_cache_values_not_run(tmp_path: Path) -> None:
    passed, said = _cache_gate(tmp_path, ["measure-1", "light"])
    assert passed, said
    assert "     cache_health: not_run (expected 200.0, got None)" in said


def test_a_check_with_a_cache_run_fails_on_a_missing_cache_value(tmp_path: Path) -> None:
    passed, said = _cache_gate(tmp_path, ["measure-1", "cache-attacker"])
    assert not passed
    assert "FAIL cache_health: missing (expected 200.0, got None)" in said


COMMIT = "ab" * 20


class _Recording(_Waiting):
    """A running build on a service that takes timeout records, after the given errors."""

    def __init__(self, *errors: Exception) -> None:
        super().__init__("running")
        self.errors = list(errors)
        self.records: list[tuple[str, dict[str, Any]]] = []

    def json(self, path: str, data: bytes | None = None) -> dict[str, Any]:
        if not path.endswith("/gate-timeout"):
            return super().json(path, data)
        if self.errors:
            raise self.errors.pop(0)
        assert data is not None
        self.records.append((path, json.loads(data)))
        return {}


def _timed_out_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, service: _Recording, *args: str) -> int:
    _wait_ends(monkeypatch, service)
    monkeypatch.setattr(engine_gate, "RECORD_WAIT_SECONDS", 0.0)
    return main(["--repo", str(_repo(tmp_path)), "--out", str(tmp_path / "out"), *args])


def test_a_timeout_is_recorded_on_the_service_with_the_pull_request_and_the_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _Recording(TransientGatewayError("HTTP 503"), TransientGatewayError("HTTP 503"))
    assert _timed_out_main(tmp_path, monkeypatch, service, "--pull-request", "4075", "--commit", COMMIT) == 0
    assert service.records == [(f"/builds/{BUILD}/gate-timeout", {"pull_request": 4075, "commit": COMMIT})]


@pytest.mark.parametrize("error", [RemoteBuildError("HTTP 404"), TransientGatewayError("HTTP 503")])
def test_a_timeout_that_cannot_be_recorded_stays_neutral_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], error: Exception
) -> None:
    service = _Recording(*[error] * engine_gate.RECORD_TRIES)
    assert _timed_out_main(tmp_path, monkeypatch, service, "--pull-request", "4075", "--commit", COMMIT) == 0
    assert service.records == []
    assert f"a late failure of {BUILD} is not reported: {error}" in capsys.readouterr().out


def test_the_stage_gives_the_gate_the_pull_request_and_the_commit_it_checked_out() -> None:
    run = yaml.safe_load((REPO / ".tekton" / "engine-check.yaml").read_text())
    params = {p["name"]: p["value"] for p in run["spec"]["params"]}
    assert (params["pull_request_number"], params["revision"]) == ("{{ pull_request_number }}", "{{ revision }}")
    task = _pipeline_tasks()["run-gate"]
    passed = {p["name"]: p["value"] for p in task["params"]}
    step = task["taskSpec"]["steps"][0]
    env = {e["name"]: e["value"] for e in step["env"]}
    for name, param in (("PULL_REQUEST", "pull_request_number"), ("REVISION", "revision")):
        assert env[name] == passed[param] == f"$(params.{param})"
    assert '--pull-request "$PULL_REQUEST" --commit "$REVISION"' in step["script"]


@pytest.mark.parametrize(("state", "apex"), [("succeeded", 49.75), ("succeeded", 40.0), ("failed", 49.75)])
def test_a_finished_build_is_judged_again_without_sending_a_new_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    state: str,
    apex: float,
) -> None:
    service = Service(state, **_files(apex), **{"engine-aim.log": "not needed"})
    _wait_ends(monkeypatch, service)
    args = ["--repo", str(_repo(tmp_path)), "--out", str(tmp_path / "out"), "--read-build", BUILD]
    assert main(args) == (0 if (state, apex) == ("succeeded", 49.75) else 1)
    assert service.sent == []
    assert not (tmp_path / "out" / "engine-aim.log").exists()
    out = capsys.readouterr().out
    assert ("FAIL jump_apex: mismatch (expected 49.75, got 40.0)" in out) == (apex == 40.0)
    assert ("FAIL: the check failed" in out) == (state == "failed")


def test_a_build_that_still_runs_has_no_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _wait_ends(monkeypatch, _Waiting("running"))
    args = ["--repo", str(_repo(tmp_path)), "--out", str(tmp_path / "out"), "--read-build", BUILD]
    assert main(args) == engine_gate.EXIT_UNFINISHED == 4


def test_a_build_id_that_is_not_one_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _wait_ends(monkeypatch, _Waiting("running"))
    args = ["--repo", str(_repo(tmp_path)), "--out", str(tmp_path / "out"), "--read-build", "../healthz"]
    assert main(args) == 2
