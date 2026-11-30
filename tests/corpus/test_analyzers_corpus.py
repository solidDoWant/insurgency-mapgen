from pathlib import Path

import pytest

from mapgen.analyze import registered, write

pytestmark = pytest.mark.corpus


def test_every_analyzer_gives_byte_identical_json_on_two_runs(
    corpus_dir: Path, corpus_maps: list[str], tmp_path: Path
) -> None:
    for analyzer in registered():
        for map_name in corpus_maps:
            first = write(analyzer, corpus_dir, map_name, tmp_path / "first").read_bytes()
            second = write(analyzer, corpus_dir, map_name, tmp_path / "second").read_bytes()
            assert first == second, f"{analyzer.name} on {map_name}"
