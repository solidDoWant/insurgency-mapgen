"""No prompt or record of a recorded generate run holds a line of a corpus map script or entity lump."""

from pathlib import Path

import pytest
from srctools.bsp import BSP, BSP_LUMPS

from tests.generate.test_loop import BUILDER, COMPILE_ERROR, DIRECTOR, PASS, run

pytestmark = pytest.mark.corpus

# Shorter lines (`"origin" "0 0 0"`, a brace) are common to any Source map, not copied content.
MIN_LINE = 24


def corpus_lines(corpus_dir: Path, map_name: str) -> set[str]:
    folder = corpus_dir / map_name
    script = (folder / f"{map_name}.txt").read_text(encoding="utf-8", errors="replace")
    lump = BSP(folder / f"{map_name}.bsp").lumps[BSP_LUMPS.ENTITIES].data.decode("utf-8", "replace")
    return {line.strip() for line in (script + "\n" + lump).splitlines() if len(line.strip()) >= MIN_LINE}


def test_no_prompt_or_record_holds_a_corpus_script_or_entity_line(
    tmp_path: Path, corpus_dir: Path, corpus_maps: list[str]
) -> None:
    result, _ = run(tmp_path, [DIRECTOR, BUILDER, BUILDER, DIRECTOR, BUILDER], [COMPILE_ERROR, PASS])
    # Bytes, so a binary record (an image) is searched like a text one.
    records = {
        p.relative_to(result.folder).as_posix(): p.read_bytes() for p in sorted(result.folder.rglob("*")) if p.is_file()
    }
    assert any(name.endswith(".prompt.md") for name in records)
    for map_name in corpus_maps:
        lines = corpus_lines(corpus_dir, map_name)
        assert lines, f"{map_name}: no lines to look for"
        leaks = sorted((name, line) for name, text in records.items() for line in lines if line.encode() in text)
        assert not leaks, f"{map_name}: {leaks[:5]}"
