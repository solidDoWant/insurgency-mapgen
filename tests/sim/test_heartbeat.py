import json
import time
from pathlib import Path

from mapgen.cli import main
from mapgen.report import live
from mapgen.sim import heartbeat
from mapgen.sim.heartbeat import Heartbeat, current_phase, phase_text


def _beat(folder: Path, *, time: float, state: str = "running", reason: str | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    document = {"schema": 1, "state": state, "time": time, "pid": 1, "phase": "ppo", "step": 7, "reason": reason}
    (folder / heartbeat.HEARTBEAT_NAME).write_text(json.dumps(document))


def test_a_fresh_heartbeat_is_training(tmp_path: Path) -> None:
    _beat(tmp_path, time=1000.0)
    state = heartbeat.run_state(tmp_path, 1000.0 + heartbeat.FRESH_SECONDS)
    assert state is not None
    assert state["state"] == "training"


def test_a_stale_heartbeat_is_paused(tmp_path: Path) -> None:
    _beat(tmp_path, time=1000.0)
    state = heartbeat.run_state(tmp_path, 1000.0 + heartbeat.FRESH_SECONDS + 1)
    assert state is not None
    assert state["state"] == "paused"
    assert state["stopped_at"] == 1000.0


def test_a_stop_with_a_reason_is_paused_and_finished_is_finished(tmp_path: Path) -> None:
    _beat(tmp_path, time=1000.0, state="stopped", reason="interrupted")
    state = heartbeat.run_state(tmp_path, 1001.0)
    assert state is not None
    assert (state["state"], state["reason"]) == ("paused", "interrupted")
    _beat(tmp_path, time=1000.0, state="stopped", reason=heartbeat.FINISHED)
    state = heartbeat.run_state(tmp_path, 1001.0)
    assert state is not None
    assert state["state"] == "finished"


def test_a_folder_without_a_heartbeat_has_no_state(tmp_path: Path) -> None:
    assert heartbeat.run_state(tmp_path, 1.0) is None


def test_the_trainer_context_beats_then_records_the_stop_and_the_resume(tmp_path: Path) -> None:
    heartbeat.write_pause_note(tmp_path, "GPU measurement")
    with heartbeat.Heartbeat(tmp_path, interval=0.01) as beat:
        beat.update("ppo", 5)
        assert not (tmp_path / heartbeat.PAUSE_NAME).exists()
        running = json.loads((tmp_path / heartbeat.HEARTBEAT_NAME).read_text())
        assert running["state"] == "running"
    stopped = json.loads((tmp_path / heartbeat.HEARTBEAT_NAME).read_text())
    assert (stopped["state"], stopped["reason"], stopped["step"]) == ("stopped", "interrupted", 5)
    with heartbeat.Heartbeat(tmp_path, interval=0.01) as beat:
        beat.stop_reason(heartbeat.FINISHED)
    state = heartbeat.run_state(tmp_path, 0.0)
    assert state is not None
    assert state["state"] == "finished"
    assert len(state["resumes"]) == 1


def test_the_pause_note_and_last_checkpoint_show_on_a_paused_run(tmp_path: Path) -> None:
    _beat(tmp_path, time=1000.0, state="stopped", reason="interrupted")
    (tmp_path / "checkpoints").mkdir()
    for step in (10, 20):
        (tmp_path / "checkpoints" / f"step-{step}.msgpack").write_bytes(b"")
    heartbeat.write_pause_note(tmp_path, "GPU measurement")
    state = heartbeat.run_state(tmp_path, 2000.0)
    assert state is not None
    assert (state["note"], state["last_checkpoint"]) == ("GPU measurement", 20)


def test_the_dashboard_shows_a_stale_run_as_paused_and_a_fresh_one_as_training(tmp_path: Path) -> None:
    name = live.stages_document(tmp_path)["stages"][0]["stage"]
    (tmp_path / "stages.json").write_text(json.dumps({"stages": {name: {"state": "training"}}}))
    _beat(tmp_path, time=1000.0)
    assert live.progress(tmp_path, 5000.0)["state"] == "paused"
    assert live.progress(tmp_path, 5000.0)["text"]["state"].startswith("paused")
    assert live.stages_document(tmp_path)["stages"][0]["state"] == "paused"
    _beat(tmp_path, time=time.time())
    assert live.stages_document(tmp_path)["stages"][0]["state"] == "training"
    assert live.progress(tmp_path, time.time())["state"] == "training"


def test_the_pause_command_writes_and_clears_the_note(tmp_path: Path) -> None:
    assert main(["sim", "pause", str(tmp_path), "--reason", "GPU measurement"]) == 0
    assert json.loads((tmp_path / heartbeat.PAUSE_NAME).read_text())["reason"] == "GPU measurement"
    assert main(["sim", "pause", str(tmp_path), "--clear"]) == 0
    assert not (tmp_path / heartbeat.PAUSE_NAME).exists()


def test_the_phase_file_names_the_stage_and_phase_of_a_running_trainer(tmp_path: Path) -> None:
    with Heartbeat(tmp_path, interval=60) as beat:
        beat.set_phase("stage-a", "setup", 0, "hull links")
        now = time.time()
        found = current_phase(tmp_path, now)
        assert found is not None
        assert (found["stage"], found["phase"], found["part"], found["step"]) == ("stage-a", "setup", "hull links", 0)
        started = found["started_at"]
        beat.set_phase("stage-a", "setup", 0, "regions")
        again = current_phase(tmp_path, now)
        assert again is not None
        assert again["started_at"] == started
        beat.set_phase("stage-a", "exam", 40)
        assert phase_text(current_phase(tmp_path, now) or {}) == "exam at checkpoint 40"
    assert current_phase(tmp_path, time.time()) is None


def test_a_stale_phase_is_not_reported(tmp_path: Path) -> None:
    with Heartbeat(tmp_path, interval=60) as beat:
        beat.set_phase("stage-a", "training", 5)
        assert current_phase(tmp_path, time.time() + 61) is None


def test_a_setup_says_how_long_it_has_run(tmp_path: Path) -> None:
    with Heartbeat(tmp_path, interval=60) as beat:
        beat.set_phase("stage-a", "setup", 0, "regions")
        found = current_phase(tmp_path, time.time())
        assert found is not None
        assert phase_text(found, found["started_at"] + 59) == "setting up (after regions), 59 s"
        assert phase_text(found, found["started_at"] + 125) == "setting up (after regions), 2 min 05 s"
        beat.set_phase("stage-a", "training", 0)
        later = current_phase(tmp_path, time.time())
        assert later is not None
        assert phase_text(later, later["started_at"] + 500) == "training"


def test_a_stop_request_stays_shown_until_the_trainer_exits(tmp_path: Path) -> None:
    with Heartbeat(tmp_path, interval=60) as beat:
        beat.set_phase("stage-a", "training", 30)
        beat.stopping()
        beat.set_phase("stage-a", "exam", 40)
        found = current_phase(tmp_path, time.time())
        assert found is not None
        assert (found["phase"], found["stage"], found["step"]) == ("stopping", "stage-a", 30)
