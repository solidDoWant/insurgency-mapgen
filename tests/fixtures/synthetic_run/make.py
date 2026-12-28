"""Writes the synthetic run folder next to this file (this project's own made-up data, no game content).

Run `python tests/fixtures/synthetic_run/make.py` to regenerate it. The values come from closed formulas, so
the same code gives the same bytes. The curriculum is made-up stages of levels 0, 1 and 2, so the preview
shows every state a stage can have.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

from mapgen.sim.curriculum import INSPECTOR_FIELDS, ExamRule, StageDeclaration, StageMetric, curriculum_json
from mapgen.sim.features import CurriculumStage

COMMIT = "0123456789abcdef0123456789abcdef01234567"
STEPS = list(range(0, 5001, 250))
SKILLS = ("reaction_time=fast", "reaction_time=slow", "aim_spread=tight", "aim_spread=wide")


def _stages() -> tuple[StageDeclaration, ...]:
    movement_aim = StageDeclaration(
        CurriculumStage("level0-movement-aim"),
        0,
        (
            StageMetric("path_error", "Path error", "lower", " units"),
            StageMetric("hit_rate", "Hit rate", "higher"),
            StageMetric("return", "Return", "higher"),
        ),
        (
            ExamRule("path_error", "scripted", -5.0),
            ExamRule("hit_rate", "scripted", -0.05),
            ExamRule("return", "warm_start", 0.0, split="training"),
        ),
        ("position", "aim", "target", "action", "policy_value", "policy_top_actions", "policy_entropy"),
    )
    moving = StageDeclaration(
        CurriculumStage("level0-moving-targets"),
        0,
        (StageMetric("path_error", "Path error", "lower", " units"), StageMetric("hit_rate", "Hit rate", "higher")),
        (ExamRule("hit_rate", "scripted", -0.05), ExamRule("path_error", "scripted", -5.0)),
        ("position", "aim", "target", "action", "policy_value", "policy_top_actions", "policy_entropy"),
    )
    skills = StageDeclaration(
        CurriculumStage("level1-skill-choice"),
        1,
        (
            StageMetric("skill_accuracy", "Skill choice accuracy", "higher"),
            StageMetric("objective_rate", "Objectives taken", "higher"),
        ),
        (ExamRule("skill_accuracy", "scripted", 0.0), ExamRule("objective_rate", "value", 0.6)),
        tuple(INSPECTOR_FIELDS),
    )
    squad = StageDeclaration(
        CurriculumStage("level1-squad-movement"),
        1,
        (StageMetric("cohesion", "Squad cohesion", "higher"),),
        (ExamRule("cohesion", "scripted", -0.1),),
        ("position", "action", "skill", "policy_value"),
    )
    commander = StageDeclaration(
        CurriculumStage("level2-commander"),
        2,
        (StageMetric("capture_rate", "Captures", "higher"),),
        (ExamRule("capture_rate", "warm_start", 0.0),),
        ("position", "command", "skill", "objective_state", "policy_value"),
    )
    return (movement_aim, moving, skills, squad, commander)


def _wave(step: int, low: float, high: float, scale: float = 1800.0) -> float:
    return low + (high - low) * (1 - math.exp(-step / scale))


def _stage_of(step: int) -> str:
    if step < 1500:
        return "level0-movement-aim"
    if step < 3000:
        return "level0-moving-targets"
    return "level1-skill-choice"


def _score(stage: str, step: int, split: str, who: str) -> dict[str, float]:
    local = {"level0-movement-aim": 0, "level0-moving-targets": 1500, "level1-skill-choice": 3000}[stage]
    t = step - local
    gap = 0.0 if split == "training" else 0.04 + 0.00002 * t
    if stage == "level0-movement-aim":
        if who == "scripted":
            return {"hit_rate": 0.62, "path_error": 12.0, "return": 4.0}
        return {
            "hit_rate": _wave(t, 0.2, 0.64, 500) - gap,
            "path_error": 30 - _wave(t, 0, 19, 500) + 60 * gap,
            "return": _wave(t, 1.0, 4.2, 500) - 4 * gap,
        }
    if stage == "level0-moving-targets":
        if who == "scripted":
            return {"hit_rate": 0.55, "path_error": 14.0}
        return {"hit_rate": _wave(t, 0.1, 0.45, 900) - gap, "path_error": 34 - _wave(t, 0, 12, 900) + 60 * gap}
    if who == "scripted":
        return {"skill_accuracy": 0.7, "objective_rate": 0.6, "return": 5.0}
    bump = -0.15 if step == 4500 and split == "training" else 0.0
    return {
        "skill_accuracy": round(_wave(t, 0.3, 0.8, 1200) - gap + bump, 4),
        "objective_rate": round(_wave(t, 0.1, 0.7, 1500) - gap + bump, 4),
        "return": round(_wave(t, 1.0, 5.5, 1500) - 3 * gap + 10 * bump, 4),
    }


def _round(values: dict[str, float]) -> dict[str, float]:
    return {k: round(v, 4) for k, v in sorted(values.items())}


def _exam(step: int) -> dict[str, Any]:
    stage = _stage_of(step)
    entry: dict[str, Any] = {
        "step": step,
        "stage": stage,
        "phase": "ppo",
        "elo": round(1000 + step * 0.05 + (-40 if step == 4500 else 0), 1),
    }
    for split in ("training", "holdout"):
        entry[split] = {w: _round(_score(stage, step, split, w)) for w in ("policy", "scripted")}
    entry["improved_over_warm_start"] = step > 500
    base = entry["holdout"]["policy"]
    first = next(d for d in _stages() if d.stage.name == stage).rules[0].metric
    entry["skills"] = {
        name: {first: round(base[first] * (0.7 if "slow" in name or "wide" in name else 1.0), 4)} for name in SKILLS
    }
    return entry


def _episode(step: int, stage: str, declared: tuple[str, ...], drift: float) -> tuple[dict[str, Any], dict[str, Any]]:
    ticks, bots = 50, 2
    actions = [[(t // 5 + b) % 4 for b in range(bots)] for t in range(ticks)]
    pos = [[[100.0 * b + 4.0 * t, 50.0 * b + math.sin(t / 5) * 10, 0.0] for b in range(bots)] for t in range(ticks)]
    light = {
        "schema": "episode-light/1",
        "seed": 1000 + step,
        "checkpoint_step": step,
        "commit": COMMIT,
        "dt": 0.1,
        "bots": bots,
        "actions": actions,
        "keyframes": [
            {"tick": t, "positions": [[round(c, 3) for c in p] for p in pos[t]]} for t in range(0, ticks, 10)
        ],
    }

    def value(name: str, t: int, b: int) -> Any:
        table: dict[str, Any] = {
            "position": [round(c, 3) for c in pos[t][b]],
            "speed": 4.0 * 10,
            "stance": "stand" if t % 20 < 15 else "crouch",
            "lean": 0.0,
            "health": max(0, 100 - (t * 2 if b == 1 else t // 2)),
            "armour": 50,
            "weapon": "m4a1",
            "magazine": 30 - t // 3 % 30,
            "reserve": 120,
            "grenades": 2,
            "alive": not (b == 1 and t > 45),
            "class_kit": "rifleman/standard",
            "aim": round((t * 7 + b * 90) % 360, 1),
            "target": f"enemy-{b}",
            "action": actions[t][b],
            "intent": "advance",
            "skill": "push" if t < 25 else "hold",
            "command": "take-point-a",
            "policy_value": round(2.0 + 0.05 * t, 3),
            "policy_top_actions": [[actions[t][b], 0.6], [(actions[t][b] + 1) % 4, 0.3]],
            "policy_entropy": round(1.1 - 0.01 * t, 3),
            "visible_enemies": 1 if 10 < t < 30 else 0,
            "last_seen": [[300.0, 40.0, 0.0]] if t > 10 else [],
            "objective_state": "contested" if t > 20 else "neutral",
            "suppression": round(0.2 if t > 30 else 0.0, 2),
        }
        return table[name]

    full = {
        "schema": "episode-full/1",
        "stage": stage,
        "fields": list(declared),
        "ticks": [[{name: value(name, t, b) for name in declared} for b in range(bots)] for t in range(ticks)],
        "events": [
            {"tick": 12, "type": "shot", "bot": 0},
            {"tick": 12, "type": "hit", "bot": 0},
            {"tick": 20, "type": "reload", "bot": 0},
            {"tick": 46, "type": "death", "bot": 1},
            {"tick": 40, "type": "capture", "bot": 0},
        ],
        "resim": {"status": "drifted" if drift > 1.0 else "ok", "max_keyframe_error": drift, "tolerance": 1.0},
    }
    return light, full


def write(folder: Path) -> None:
    stages = _stages()
    declared = {s.stage.name: s for s in stages}
    for sub in ("checkpoints", "replays"):
        (folder / sub).mkdir(parents=True, exist_ok=True)

    def dump(path: Path, data: object) -> None:
        compact = ".full." in path.name
        text = (
            json.dumps(data, sort_keys=True, separators=(",", ":"))
            if compact
            else json.dumps(data, indent=1, sort_keys=True)
        )
        path.write_text(text + "\n", encoding="utf-8")

    dump(folder / "curriculum.json", curriculum_json(stages))
    dump(
        folder / "stages.json",
        {
            "schema": 1,
            "current": "level1-skill-choice",
            "step": 5000,
            "eta_seconds": 5400,
            "stages": {
                "level0-movement-aim": {
                    "state": "passed",
                    "started": "2026-12-01T08:00:00Z",
                    "duration_seconds": 5400,
                    "checkpoint": 1500,
                    "margin": 0.12,
                },
                "level0-moving-targets": {
                    "state": "failed",
                    "started": "2026-12-01T09:30:00Z",
                    "duration_seconds": 7200,
                    "checkpoint": 3000,
                    "margin": -0.07,
                },
                "level1-skill-choice": {
                    "state": "training",
                    "started": "2026-12-01T11:30:00Z",
                    "duration_seconds": 6000,
                },
            },
        },
    )
    (folder / "config.yaml").write_text(
        "name: synthetic-run\nstage: level1-skill-choice\nlr: 0.0003\nseed: 7\n", encoding="utf-8"
    )
    dump(
        folder / "run.json",
        {
            "commit": COMMIT,
            "device": "synthetic gpu (made-up)",
            "resume_command": "trainer resume tests/fixtures/synthetic_run",
        },
    )
    rows = []
    for step in STEPS:
        stage = _stage_of(step)
        row: dict[str, Any] = {
            "step": step,
            "stage": stage,
            "workers": 8,
            "rounds_per_minute": 400 + (step // 250) * 5 - (60 if 2000 <= step < 2500 else 0),
        }
        row["loss"] = round(2.0 * math.exp(-step / 1500) + 0.1, 4)
        for key, value in _score(stage, step, "training", "policy").items():
            row[key] = round(value, 4)
        if stage == "level1-skill-choice" and step >= 4500:
            row["entropy"] = 0.31  # stalled
        else:
            row["entropy"] = round(1.2 * math.exp(-step / 2500) + 0.3, 4)
        rows.append(row)
    (folder / "metrics.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    exam_steps = [s for s in STEPS if s % 500 == 0 and s > 0]
    for step in exam_steps:
        if step != 2500:  # the checkpoint of this one is gone (retention), to show the message
            (folder / "checkpoints" / f"step-{step:08d}.ckpt").write_text("synthetic checkpoint\n", encoding="utf-8")
    dump(folder / "exams.json", {"exams": [_exam(s) for s in exam_steps]})
    for step, drift in ((1500, 0.2), (2500, 0.1), (4000, 0.3), (4500, 3.4)):
        stage = _stage_of(step)
        light, full = _episode(step, stage, declared[stage].fields, drift)
        dump(folder / "replays" / f"step-{step:08d}.episode-0.light.json", light)
        dump(folder / "replays" / f"step-{step:08d}.episode-0.full.json", full)


if __name__ == "__main__":
    write(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
