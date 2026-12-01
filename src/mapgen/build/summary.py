"""Writing ``summary.json`` (the worker's `write_summary` activity uses this)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from mapgen.build.models import BuildSummary


def summary_json(summary: BuildSummary) -> str:
    return json.dumps(asdict(summary), indent=2, sort_keys=True) + "\n"


def write_summary(summary: BuildSummary, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "summary.json"
    path.write_text(summary_json(summary), encoding="utf-8")
    return path
