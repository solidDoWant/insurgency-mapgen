"""The puppet plugin's source as one text, for tests that read it."""

from __future__ import annotations

from pathlib import Path

SOURCEMOD = Path(__file__).parents[2] / "images" / "builder" / "sourcemod"
# The topic files that mapgen_puppet.sp includes where their code stood; the tests read them in place.
TOPIC_FILES = ("mapgen_seating.inc", "mapgen_drive.inc")


def puppet_source() -> str:
    """``mapgen_puppet.sp`` with each topic file's include replaced by that file's text."""
    source = (SOURCEMOD / "mapgen_puppet.sp").read_text()
    for name in TOPIC_FILES:
        include = f'#include "{name}"\n'
        assert source.count(include) == 1, f"mapgen_puppet.sp must include {name} once"
        source = source.replace(include, (SOURCEMOD / name).read_text())
    return source
