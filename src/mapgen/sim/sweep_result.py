"""The result files of a sweep: `STAGE-sweep.json` (every trial) and `STAGE.yaml` (the winning settings).

Both come from the sweep folder's `status.json` and `sweep.json`. They hold no clock time and no path, and the
same sweep gives the same bytes. `STAGE.yaml` uses the key names of `trainer/config.yaml` (a reward weight is
`reward_<key>`); a setting of the stage declaration (such as `plateau_window`) keeps its own name.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

from mapgen.sim.sweep import Setting, SweepError, load_space, settings_for
from mapgen.sim.sweep_driver import CONFIG_NAME, STATUS_NAME, SweepConfig

RESULT_SCHEMA: Final = "sweep_result"
RESULT_VERSION: Final = 1
CHECK_NAME: Final = "check.json"  # the winner's check run on new seeds, written by the operator when it is done


def _range(setting: Setting) -> dict[str, Any]:
    if setting.kind == "choice":
        return {"kind": "choice", "values": list(setting.values)}
    out: dict[str, Any] = {"kind": setting.kind, "low": setting.low, "high": setting.high, "log": setting.log}
    if setting.step is not None:
        out["step"] = setting.step
    return out


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SweepError(f"{path}: {error}") from error


def _space(config: SweepConfig) -> dict[str, Setting]:
    return load_space(Path(config.space)) if config.space else load_space()


def result_document(directory: Path) -> dict[str, Any]:
    """The result of the sweep in `directory`, as it stands now."""
    status = _read(directory / STATUS_NAME)
    config = SweepConfig.from_json((directory / CONFIG_NAME).read_text(encoding="utf-8"))
    trials = sorted(
        (
            {
                "number": t["number"],
                "settings": t["settings"],
                "seed_scores": t["seed_scores"],
                "score": t["score"],
                "status": t["status"],
                "pruned": t["status"] == "pruned",
                "reason": t["reason"],
                "seconds": t["seconds"],
                "ppo_stats": t.get("ppo_stats", {}),
            }
            for t in status["trials"]
        ),
        key=lambda t: t["number"],
    )
    best = status.get("best")
    chosen = next((t for t in trials if t["number"] == best), None)
    check_path = directory / CHECK_NAME
    return {
        "schema": RESULT_SCHEMA,
        "schema_version": RESULT_VERSION,
        "stage": config.stage,
        "seeds": list(config.seeds),
        "ranges": {name: _range(s) for name, s in sorted(settings_for(_space(config), config.stage).items())},
        "trials": trials,
        "chosen": None if chosen is None else {"number": chosen["number"], "settings": chosen["settings"]},
        "importance": status.get("importance", {}),
        "check": _read(check_path) if check_path.exists() else None,
    }


def winner_config(document: dict[str, Any], space: dict[str, Setting]) -> dict[str, Any]:
    """The winning settings under the key names of `trainer/config.yaml`."""
    chosen = document["chosen"]
    if chosen is None:
        raise SweepError("the sweep has no finished trial yet")
    allowed = settings_for(space, document["stage"])
    out: dict[str, Any] = {}
    for name, value in sorted(chosen["settings"].items()):
        setting = allowed.get(name)
        out[f"reward_{setting.key}" if setting is not None and setting.target == "reward" else name] = value
    return out


def write_result(directory: Path, out: Path) -> list[Path]:
    """Write `STAGE-sweep.json` and `STAGE.yaml` into `out`; return both paths."""
    document = result_document(directory)
    config = SweepConfig.from_json((directory / CONFIG_NAME).read_text(encoding="utf-8"))
    stage = document["stage"]
    winner = winner_config(document, _space(config))
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{stage}-sweep.json", out / f"{stage}.yaml"]
    paths[0].write_text(json.dumps(document, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    paths[1].write_text(json.dumps(winner, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return paths
