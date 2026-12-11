import re
from pathlib import Path

import pytest

IMAGES = Path(__file__).parents[2] / ".tekton" / "images"


def _minutes(value: str) -> int:
    match = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?", value)
    assert match is not None
    return int(match.group(1) or 0) * 60 + int(match.group(2) or 0)


@pytest.mark.parametrize("path", sorted(IMAGES.glob("*-p*.yaml")), ids=lambda p: p.name)
def test_image_build_limit_leaves_room_for_the_node_wait(path: Path) -> None:
    text = path.read_text()
    build = re.search(r"- name: build\n(?:.*\n)*?        timeout: (\S+)$", text, re.M)
    assert build is not None
    # The build limit includes the wait for a node; a cold build takes up to 11 minutes.
    assert _minutes(build.group(1)) >= 60
    pipeline = re.search(r"^  timeouts:\n    pipeline: (\S+)$", text, re.M)
    assert pipeline is not None
    assert _minutes(pipeline.group(1)) > _minutes(build.group(1))


@pytest.mark.parametrize("path", sorted(IMAGES.glob("*-p*.yaml")), ids=lambda p: p.name)
def test_image_clone_limit_is_longer_than_the_default_task_limit(path: Path) -> None:
    clone = re.search(r"- name: clone\n        # .*\n        timeout: (\S+)$", path.read_text(), re.M)
    assert clone is not None
    assert _minutes(clone.group(1)) > 60
