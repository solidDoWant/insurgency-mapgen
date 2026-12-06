"""The curriculum definition: its stages, the metrics each stage declares and the rule its exam must pass.

The training dashboard reads this module, so a new stage appears there with no dashboard change. A stage
declares three things besides its switches:

- `metrics`: the exam metrics that matter to the stage, each with the direction in which it improves;
- `rule`: the pass rule of the exam. Each `ExamRule` compares one metric of the policy with a reference
  (the scripted benchmark, the warm start or a fixed value) and a margin; the stage passes when every rule holds;
- `fields`: the per-bot fields a re-simulated episode carries for the replay inspector (see `INSPECTOR_FIELDS`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

from mapgen.sim.features import CurriculumStage, Features

Direction = Literal["lower", "higher"]
Reference = Literal["scripted", "warm_start", "value"]

# Every field the replay inspector can show: name to (group, label). A stage lists the names it carries.
INSPECTOR_FIELDS: Final[dict[str, tuple[str, str]]] = {
    "position": ("state", "Position"),
    "speed": ("state", "Speed"),
    "stance": ("state", "Stance"),
    "health": ("state", "Health"),
    "armour": ("state", "Armour"),
    "weapon": ("state", "Weapon"),
    "magazine": ("state", "Magazine ammo"),
    "reserve": ("state", "Reserve ammo"),
    "grenades": ("state", "Grenades"),
    "alive": ("state", "Alive"),
    "class_kit": ("state", "Class and kit"),
    "aim": ("level 0", "Aim direction"),
    "target": ("level 0", "Target"),
    "action": ("level 0", "Action"),
    "intent": ("level 0", "Intent"),
    "skill": ("level 1", "Skill"),
    "command": ("level 2", "Command"),
    "policy_value": ("why", "Policy value"),
    "policy_top_actions": ("why", "Top action probabilities"),
    "policy_entropy": ("why", "Policy entropy"),
    "visible_enemies": ("why", "Visible enemies"),
    "last_seen": ("why", "Last-seen positions"),
    "objective_state": ("why", "Objective state"),
    "suppression": ("why", "Suppression"),
}


@dataclass(frozen=True)
class StageMetric:
    """An exam metric a stage declares."""

    key: str
    label: str
    better: Direction
    unit: str = ""


@dataclass(frozen=True)
class ExamRule:
    """One pass condition: the policy's `metric` is at least `margin` better than the `reference`.

    A negative margin allows the policy to be that much worse. For `reference == "value"` the margin is the
    threshold itself and the comparison is direct.
    """

    metric: str
    reference: Reference
    margin: float
    split: Literal["training", "holdout"] = "holdout"

    def describe(self, metrics: dict[str, StageMetric]) -> str:
        metric = metrics[self.metric]
        sign = "at least" if metric.better == "higher" else "at most"
        if self.reference == "value":
            return f"{metric.label} {sign} {self.margin:g}{metric.unit}"
        name = "the scripted benchmark" if self.reference == "scripted" else "the warm start"
        if self.margin == 0:
            return (
                f"{metric.label} beats {name}" if self.reference == "warm_start" else f"{metric.label} matches {name}"
            )
        return f"{metric.label} within {abs(self.margin):g}{metric.unit} of {name}"


@dataclass(frozen=True)
class StageDeclaration:
    """What a curriculum stage declares to the dashboard."""

    stage: CurriculumStage
    level: int
    metrics: tuple[StageMetric, ...]
    rules: tuple[ExamRule, ...]
    fields: tuple[str, ...]

    def as_json(self) -> dict[str, object]:
        by_key = {m.key: m for m in self.metrics}
        return {
            "name": self.stage.name,
            "level": self.level,
            "metrics": [{"key": m.key, "label": m.label, "better": m.better, "unit": m.unit} for m in self.metrics],
            "rules": [
                {
                    "metric": r.metric,
                    "reference": r.reference,
                    "margin": r.margin,
                    "split": r.split,
                    "text": r.describe(by_key),
                }
                for r in self.rules
            ],
            "fields": list(self.fields),
        }


LEVEL0_STAGE: Final = CurriculumStage(
    name="level0-movement-aim",
    features=Features(respawns=False, counterattacks=False, objectives="none", teammates=False),
)

LEVEL0: Final = StageDeclaration(
    stage=LEVEL0_STAGE,
    level=0,
    metrics=(
        StageMetric("path_error", "Path error", "lower", " units"),
        StageMetric("hit_rate", "Hit rate", "higher"),
        StageMetric("return", "Return", "higher"),
    ),
    rules=(
        ExamRule("path_error", "scripted", -5.0),
        ExamRule("hit_rate", "scripted", -0.05),
        ExamRule("return", "warm_start", 0.0, split="training"),
    ),
    fields=(
        "position",
        "aim",
        "target",
        "action",
        "policy_value",
        "policy_top_actions",
        "policy_entropy",
    ),
)

CURRICULUM: Final[tuple[StageDeclaration, ...]] = (LEVEL0,)


def curriculum_json(stages: tuple[StageDeclaration, ...] = CURRICULUM) -> dict[str, object]:
    """The curriculum as the trainer writes it to `curriculum.json` of a run folder."""
    return {"schema": 1, "stages": [s.as_json() for s in stages]}
