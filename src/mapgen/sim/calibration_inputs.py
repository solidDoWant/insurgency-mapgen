"""What a calibration report was made from, and which of it has changed since.

A calibration report records its `inputs`: the simulator code hash, the rules the simulator plays and, for each
baseline, the builder image tag, the puppet plugin hash, the theater hash and the rules it was played under.
`stale_inputs` compares the current inputs with a report's and names each input that differs.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import mapgen.sim as _sim_package
from mapgen.build.rules import rule_values
from mapgen.hashing import file_sha256

STATUS_SCHEMA: Final = {"name": "sim-calibration-status", "version": 1}

# The simulator's source files and the parameters in them decide the outcomes, so the model version is a hash of
# every module of the `mapgen.sim` package.
SIMULATOR_SOURCE: Final = Path(_sim_package.__file__).resolve().parent


def simulator_model_version(source: Path = SIMULATOR_SOURCE) -> str:
    """The sha256 over the names and bytes of the `.py` files of the simulator package, in name order."""
    digest = hashlib.sha256()
    for path in sorted(source.rglob("*.py")):
        digest.update(path.relative_to(source).as_posix().encode("utf-8") + b"\0")
        digest.update(bytes.fromhex(file_sha256(path)))
    return digest.hexdigest()


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def summary_inputs(summary: object) -> dict[str, object]:
    """The inputs one baseline's `summary.json` records; an entry is `null` when the summary has no such value."""
    document: Mapping[str, Any] = summary if isinstance(summary, dict) else {}
    theater = document.get("theater")
    recorded = rule_values(document)
    return {
        "builder_tag": _text(document.get("builder_tag")),
        "plugin_sha256": _text(document.get("plugin_sha256")),
        "theater_merged_sha256": _text(theater.get("merged_sha256")) if isinstance(theater, dict) else None,
        "rules": None if recorded is None else {"profile": recorded[0], "values": dict(sorted(recorded[1].items()))},
    }


def read_baselines(engine_dir: Path) -> dict[str, dict[str, dict[str, object]]]:
    """The inputs of every baseline folder `ENGINE_DIR/<map>/<run>/summary.json`, by map and run folder name."""
    found: dict[str, dict[str, dict[str, object]]] = {}
    for map_dir in sorted(p for p in engine_dir.iterdir() if p.is_dir()) if engine_dir.is_dir() else []:
        runs: dict[str, dict[str, object]] = {}
        for run in sorted(p for p in map_dir.iterdir() if (p / "summary.json").is_file()):
            try:
                summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                summary = None
            runs[run.name] = summary_inputs(summary)
        if runs:
            found[map_dir.name] = runs
    return found


def inputs_block(
    baselines: Mapping[str, Mapping[str, Mapping[str, object]]], played_rules: Mapping[str, object]
) -> dict[str, object]:
    """The report's `inputs`: the simulator and its rules, the map list and the baselines (build ids)."""
    return {
        "simulator_model_version": simulator_model_version(),
        "simulator_rules": dict(sorted(played_rules.items())),
        "maps": sorted(baselines),
        "baselines": {m: {r: dict(v) for r, v in sorted(baselines[m].items())} for m in sorted(baselines)},
    }


def _flatten(prefix: str, value: object, into: dict[str, object]) -> None:
    if isinstance(value, dict):
        for key in sorted(value):
            _flatten(f"{prefix}.{key}" if prefix else str(key), value[key], into)
        if not value:
            into[prefix] = {}
    else:
        into[prefix] = value


def stale_inputs(recorded: object, current: Mapping[str, object]) -> list[dict[str, object]]:
    """Each input whose current value differs from the report's, by name, sorted by name.

    A name is the path of the input in the `inputs` block (`baselines.<map>.<run>.theater_merged_sha256`); an input
    only one side has counts as changed, with `null` for the side that lacks it. Only the top-level inputs that
    `current` has are compared, so a status check without the baselines leaves them out."""
    if not isinstance(recorded, dict):
        return [{"input": "inputs", "recorded": None, "current": "present"}]
    old: dict[str, object] = {}
    new: dict[str, object] = {}
    _flatten("", {k: v for k, v in recorded.items() if k in current}, old)
    _flatten("", current, new)
    return [
        {"input": name, "recorded": old.get(name), "current": new.get(name)}
        for name in sorted(old.keys() | new.keys())
        if old.get(name) != new.get(name)
    ]


def warning(changed: list[dict[str, object]]) -> str:
    """One line that names the inputs of `changed`."""
    return "the calibration was made from other inputs than the current ones: " + ", ".join(
        str(c["input"]) for c in changed
    )


def current_simulator_inputs() -> dict[str, object]:
    """The inputs that need no baselines: the simulator hash and the rules it plays."""
    from mapgen.sim.calibrate import played_rules_block  # noqa: PLC0415

    return {"simulator_model_version": simulator_model_version(), "simulator_rules": played_rules_block()}


REFIT_SCHEMA: Final = {"name": "sim-calibration-refit", "version": 1}

# The engine-side inputs of a baseline. The simulator model and its rules are not here: a refit changes them.
ENGINE_KEYS: Final = ("builder_tag", "theater_merged_sha256", "rules")


def _engine_key(run: Mapping[str, object]) -> dict[str, object]:
    return {k: run.get(k) for k in ENGINE_KEYS}


def mismatched_maps(recorded: object, found: Mapping[str, Mapping[str, Mapping[str, object]]]) -> list[str]:
    """The maps whose stored baselines no longer match the report's: another builder tag, theater or rules in a
    run, or a run that only one side has. Sorted. A report with no `inputs` block matches no map."""
    block = recorded.get("baselines") if isinstance(recorded, dict) else None
    old: Mapping[str, Any] = block if isinstance(block, dict) else {}
    changed = []
    for name in sorted(old.keys() | found.keys()):
        before = old.get(name)
        before_runs: Mapping[str, Any] = before if isinstance(before, dict) else {}
        after = found.get(name, {})
        if before_runs.keys() != after.keys() or any(
            _engine_key(before_runs[r] if isinstance(before_runs[r], dict) else {}) != _engine_key(after[r])
            for r in after
        ):
            changed.append(name)
    return changed
