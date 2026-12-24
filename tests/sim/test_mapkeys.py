"""The key `nightlighting` of a map's text file, as data of the map."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from mapgen.sim import mapkeys
from tests.sim.test_jax_stock import _hold_map


@pytest.mark.parametrize(
    ("text", "night"),
    [
        ('"night_coop"\n{\n"NightLighting" "1"\n"checkpoint"\n{\n}\n}\n', True),
        ('"night_coop"\n{\n"nightlighting" "0"\n}\n', False),
        ('"night_coop"\n{\n"checkpoint"\n{\n"nightlighting" "1"\n}\n}\n', False),
        (None, False),
    ],
)
def test_the_key_goes_from_the_text_file_through_the_export_to_the_map(
    tmp_path: Path, text: str | None, night: bool
) -> None:
    script, keys = tmp_path / "night_coop.txt", tmp_path / f"night_coop{mapkeys.SUFFIX}"
    if text is not None:
        script.write_text(text, encoding="utf-8")
    assert mapkeys.read_night_lighting(keys) is False
    sim = mapkeys.with_night_lighting(_hold_map(), mapkeys.script_night_lighting(script))
    mapkeys.write_keys(sim, keys)
    assert mapkeys.read_night_lighting(keys) is night
    # A copy of the map with other fields keeps the key.
    assert mapkeys.night_lighting(replace(sim, map_name="other")) is night
    assert not mapkeys.night_lighting(_hold_map())
