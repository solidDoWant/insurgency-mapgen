import re
from pathlib import Path

PUSH = Path(__file__).parents[2] / ".tekton" / "push.yaml"


def test_push_run_limit_leaves_room_for_the_node_wait() -> None:
    match = re.search(r"^  timeouts:\n    pipeline: (\S+)$", PUSH.read_text(), re.M)
    assert match is not None
    assert match.group(1) == "1h30m"
