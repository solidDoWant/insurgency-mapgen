"""The level-1 exam observations on the dashboard show the blast numbers, or why there are none."""

from __future__ import annotations

import json
from pathlib import Path

from mapgen.report.site_observations import RESULTS, observations_section


def _page(tmp_path: Path, blast: dict[str, object]) -> str:
    path = tmp_path / RESULTS
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"observations": {"mid": {"blast_damage": blast}}}), encoding="utf-8")
    return observations_section(tmp_path)


def test_the_page_shows_the_perceived_share_and_the_friendly_damage_per_throw(tmp_path: Path) -> None:
    html = _page(tmp_path, {"perceived_share": 0.25, "friendly_damage_per_throw": 12.5, "throws": 4})
    assert "Blast damage" in html
    assert "perceived share: 0.25" in html
    assert "friendly damage per throw: 12.5" in html


def test_the_page_says_not_measured_without_the_numbers(tmp_path: Path) -> None:
    assert "not measured: live_grenades" in _page(tmp_path, {"not_measured": "live_grenades"})


def test_the_page_shows_the_intent_error_and_its_alert(tmp_path: Path) -> None:
    path = tmp_path / RESULTS
    path.parent.mkdir(parents=True)
    intent = {"path_error": 12.5, "aim_error": 3.0, "alert": True, "over_limit": ["path_error"], "grown": []}
    path.write_text(json.dumps({"observations": {"mid": {"intent_error": intent}}}), encoding="utf-8")
    html = observations_section(tmp_path)
    assert "Intent error" in html
    assert "path error: 12.5" in html
    assert "alert: True" in html


def test_the_page_labels_every_removed_tactic_row(tmp_path: Path) -> None:
    path = tmp_path / RESULTS
    path.parent.mkdir(parents=True)
    keys = ("exposure", "misses", "grenade_landing", "intent_error")
    path.write_text(json.dumps({"observations": {"mid": {k: {"not_measured": k} for k in keys}}}), encoding="utf-8")
    html = observations_section(tmp_path)
    for label in ("Exposure", "Missed rounds", "Grenade landing", "Intent error"):
        assert f"<td>{label}</td>" in html
