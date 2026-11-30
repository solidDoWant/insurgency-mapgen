from pathlib import Path

import pytest

from mapgen.cli import main

pytestmark = pytest.mark.corpus


def _tree(out: Path) -> dict[str, bytes]:
    return {str(p.relative_to(out)): p.read_bytes() for p in sorted(out.rglob("*")) if p.suffix in {".json", ".html"}}


def test_corpus_run_writes_every_output_and_is_byte_identical_across_runs(
    corpus_dir: Path, corpus_maps: list[str], tmp_path: Path
) -> None:
    for name in ("first", "second"):
        argv = ["corpus", "run", "--corpus", str(corpus_dir), "--out", str(tmp_path / name), "--maps", *corpus_maps]
        assert main(argv) == 0
    first = _tree(tmp_path / "first")
    assert first == _tree(tmp_path / "second")
    assert "metrics.json" in first
    assert "report/index.html" in first
    for map_name in corpus_maps:
        assert f"report/{map_name}/report.html" in first
        assert f"analyze/{map_name}/objectives.json" in first
        assert (tmp_path / "first" / "plan" / map_name / "stage-1.png").is_file()
