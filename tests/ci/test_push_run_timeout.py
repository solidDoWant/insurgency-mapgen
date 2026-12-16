import re
from pathlib import Path

PUSH = Path(__file__).parents[2] / ".tekton" / "push.yaml"


def test_push_run_limit_leaves_room_for_the_node_wait() -> None:
    match = re.search(r"^  timeouts:\n    pipeline: (\S+)$", PUSH.read_text(), re.M)
    assert match is not None
    # A run queued behind a full run (about 90 min of work) still needs its own work time.
    assert _minutes(match.group(1)) >= 90 + 90 + 30


def _minutes(value: str) -> int:
    match = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?", value)
    assert match is not None
    return int(match.group(1) or 0) * 60 + int(match.group(2) or 0)


def test_ci_task_limit_is_not_lower_than_the_pipeline_limit() -> None:
    text = PUSH.read_text()
    pipeline = re.search(r"^  timeouts:\n    pipeline: (\S+)$", text, re.M)
    task = re.search(r"- pipelineTaskName: ci\n(?:.*\n)*?      timeout: (\S+)$", text, re.M)
    assert pipeline is not None
    assert task is not None
    assert _minutes(task.group(1)) >= _minutes(pipeline.group(1))
