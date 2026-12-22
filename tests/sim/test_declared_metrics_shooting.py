"""Every metric of the stages that shoot from a stand and on the move is in its exam and can change
(`tests.sim.declared_metrics`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.sim.declared_metrics import FILES, check_exam

pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")


@pytest.mark.parametrize("name", FILES[Path(__file__).name])
def test_the_exam_gives_every_declared_metric_and_each_can_change(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check_exam(name, tmp_path, monkeypatch)
