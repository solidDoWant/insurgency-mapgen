"""Re-simulating exam episodes from the trainer's light records."""

import json
import shutil
from pathlib import Path

import pytest

from mapgen.report.episode_schema import validate_light
from mapgen.sim import episode_record, resim, trainer
from mapgen.sim.curriculum import LEVEL0_MOVE_AND_SHOOT, LEVEL0_MOVEMENT, LEVEL0_STAGE

CONFIG = """seed: 3
hidden: 8
bc_steps: 5
bc_episodes: 4
bc_batch: 32
ppo_iterations: 5
rollout_episodes: 4
ppo_epochs: 2
episode_seconds: 3.0
checkpoint_every: 5
log_every: 5
exam_episodes: 3
"""


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("run")
    (folder / "config.yaml").write_text(CONFIG, encoding="utf-8")
    trainer.train(folder)
    return folder


def _copy(run_dir: Path, tmp_path: Path) -> Path:
    target = tmp_path / "run"
    shutil.copytree(run_dir, target)
    return target


def _edit(path: Path, change) -> None:  # type: ignore[no-untyped-def]
    record = json.loads(path.read_text(encoding="utf-8"))
    change(record)
    path.write_text(json.dumps(record), encoding="utf-8")


def test_trainer_writes_a_valid_light_record_for_each_exam_episode(run_dir: Path) -> None:
    for step in (0, 5, 10):
        for episode in range(3):
            record = json.loads(resim.light_path(run_dir, step, episode).read_text(encoding="utf-8"))
            validate_light(record)
            assert (record["checkpoint_step"], record["episode"], record["seed"]) == (step, episode, 7)
            assert len(record["actions"]) == 30
            assert [k["tick"] for k in record["keyframes"]] == [0, 10, 20]


def test_a_recorded_episode_re_simulates_to_its_keyframes(run_dir: Path) -> None:
    result = resim.resimulate(run_dir, 10, 1)
    assert result.status == "ok"
    assert result.document is not None
    assert result.document["resim"]["max_keyframe_error"] <= resim.TOLERANCE
    assert result.document["fields"] == [
        "position",
        "aim",
        "target",
        "action",
        "policy_value",
        "policy_top_actions",
        "policy_entropy",
    ]
    assert len(result.document["ticks"]) == 30
    assert all(set(bot) == set(result.document["fields"]) for tick in result.document["ticks"] for bot in tick)


def test_a_changed_action_is_reported_as_drift(run_dir: Path, tmp_path: Path) -> None:
    folder = _copy(run_dir, tmp_path)
    far = episode_record.encode([1.5, 1.5, 0.0], [0.0, 0.0], False)

    def tamper(record: dict) -> None:  # type: ignore[type-arg]
        for tick in record["actions"]:
            tick[0] = far

    _edit(resim.light_path(folder, 10, 0), tamper)
    result = resim.resimulate(folder, 10, 0)
    assert result.status == "drifted"
    assert "drifted" in result.message


def test_a_changed_keyframe_is_reported_as_drift(run_dir: Path, tmp_path: Path) -> None:
    folder = _copy(run_dir, tmp_path)

    def tamper(record: dict) -> None:  # type: ignore[type-arg]
        record["keyframes"][1]["positions"][0][0] += 50.0

    _edit(resim.light_path(folder, 10, 0), tamper)
    assert resim.resimulate(folder, 10, 0).status == "drifted"


def test_a_missing_checkpoint_cannot_be_rebuilt(run_dir: Path, tmp_path: Path) -> None:
    folder = _copy(run_dir, tmp_path)
    (folder / "checkpoints" / "step-00000010.msgpack").unlink()
    result = resim.resimulate(folder, 10, 0)
    assert result.status == "cannot-rebuild"
    assert result.document is None
    assert "can't be rebuilt" in result.message
    assert not resim.full_path(folder, 10, 0).exists()


def test_the_second_call_reads_the_cache_and_a_changed_record_does_not(run_dir: Path, tmp_path: Path) -> None:
    folder = _copy(run_dir, tmp_path)
    first = resim.resimulate(folder, 5, 2)
    assert not first.cached
    assert resim.resimulate(folder, 5, 2).cached
    _edit(resim.light_path(folder, 5, 2), lambda r: r["keyframes"][0]["positions"][0].__setitem__(0, 1e4))
    assert resim.resimulate(folder, 5, 2).status == "drifted"


def test_two_re_simulations_give_the_same_bytes(run_dir: Path, tmp_path: Path) -> None:
    folder = _copy(run_dir, tmp_path)
    resim.resimulate(folder, 10, 1)
    first = resim.full_path(folder, 10, 1).read_bytes()
    resim.full_path(folder, 10, 1).unlink()
    resim.resimulate(folder, 10, 1)
    assert resim.full_path(folder, 10, 1).read_bytes() == first


def test_action_codes_round_trip() -> None:
    for offset, view, fire in [
        ([0.0, 0.0, 0.0], [0.0, 0.0], False),
        ([-2.0, 1.99609375, 0.5], [-8.0, 7.96875], False),
        ([0.25, -0.5, 1.0], [0.5, -0.03125], True),
    ]:
        assert episode_record.decode(episode_record.encode(offset, view, fire)) == (offset, view, fire)
    with pytest.raises(ValueError, match="outside the range"):
        episode_record.encode([2.0, 0.0, 0.0], [0.0, 0.0], False)
    with pytest.raises(ValueError, match="outside the range"):
        episode_record.encode([0.0, 0.0, 0.0], [8.0, 0.0], False)


def test_a_movement_run_rebuilds_the_fields_of_the_combined_level0_environment() -> None:
    # The movement stage's trainer environment names its own stage only to pick its exam maps.
    assert resim._declared_fields(LEVEL0_MOVEMENT.name) == LEVEL0_MOVE_AND_SHOOT.fields
    assert resim._declared_fields(LEVEL0_STAGE.name) == LEVEL0_MOVE_AND_SHOOT.fields
    assert "aim" in LEVEL0_MOVE_AND_SHOOT.fields
