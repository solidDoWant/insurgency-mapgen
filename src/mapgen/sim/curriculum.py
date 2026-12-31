"""The curriculum definition: its stages, the metrics each stage declares and the rule its exam must pass.

The training dashboard reads this module, so a new stage appears there with no dashboard change. A stage
declares three things besides its switches:

- `metrics`: the exam metrics that matter to the stage, each with the direction in which it improves;
- `rule`: the pass rule of the exam. Each `ExamRule` compares one metric of the policy with a reference
  (the scripted benchmark, the warm start or a fixed value) and a margin; the stage passes when every rule holds;
- `fields`: the per-bot fields a re-simulated episode carries for the replay inspector (see `INSPECTOR_FIELDS`).

A stage also says how it is trained in a run (`mapgen.sim.curriculum_trainer`): `starts_from`, the stage whose
best hold-out checkpoint it starts from (None: a new policy or a checkpoint given to the run); `plateau_window`,
the number of last checkpoints over which its hold-out exam must stay inside the exam's own spread to count as
plateaued, and only after `min_exams` exams; `main_metric`, the metric that must beat the stage's own warm
start for the stage to pass; and `step_cap`, the most training steps it may take.

Level 0 is five ordered sub-stages: movement, aim, move-and-shoot, positional primitives and grenades. A
sub-stage is declared here before its environment exists; the trainer stops before a stage that has none.

Level 1 is five stages: one against one, many against many, many against many with respawns, then with fire and with
a weapon cache. Each is judged against the scripted benchmark (`level1exam.stage_exam`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from statistics import NormalDist
from typing import Any, Final, Literal

from mapgen.sim.climbs import ClimbFeatures
from mapgen.sim.doors import DoorFeatures
from mapgen.sim.explosive_use import ExplosiveFeatures
from mapgen.sim.features import CurriculumStage, Features
from mapgen.sim.level1charges import CHARGE_STAGE

Direction = Literal["lower", "higher"]
Reference = Literal["scripted", "warm_start", "value"]

PLATEAU_WINDOW: Final = 4  # checkpoints the hold-out exam must stay inside its spread for, by default
PLATEAU_RELATIVE: Final = 0.05  # a window also counts as flat when each metric moves less than this share of itself
COLLAPSE_WINDOW: Final = 3  # consecutive exams that must all sit below the best one to end a stage as collapsed
COLLAPSE_DROP: Final = 0.1  # how far below the best exam's margin each of those exams must be
LEVEL0_MIN_EXAMS: Final = 10  # hold-out exams a level-0 stage takes before it may plateau
STEP_CAP: Final = 1000  # training steps a stage may take, by default
# A rule against a scripted rate below the floor (or, for a rule that wants a lower rate, above the ceiling)
# tests nothing as it stands. The exam flags it and judges the rule against the floor (or the ceiling) instead,
# so a weak benchmark stays visible but cannot block the stage.
BENCHMARK_FLOOR: Final = 0.05
BENCHMARK_CEILING: Final = 0.95
NOISE_SHARE: Final = 0.05  # a value this share of the best one is never counted as a real change
NOISE_SIGMAS: Final = 2.0  # how many standard errors (or seed spreads) a drop must exceed to be more than noise
# The exams round a rate to 4 decimals, so a rate read from an exam is off by up to 5e-5 and the gap of two rates by
# up to 1e-4. The resolution test of a rate rule allows for it.
RATE_ROUNDING: Final = 1e-4
# The resolution of a rate rule: a difference of one episode in a hundred.
RATE_RESOLUTION: Final = 0.01
STAGE_FALSE_FAIL: Final = 0.05  # the share of exams that may fail a stage by noise alone
DEFAULT_Z: Final = 2.0  # used when a rule is judged outside a stage
PASS_TOLERANCE: Final = 1e-9  # a margin this close to 0 passes (float rounding of the exam values)

# Every field the replay inspector can show: name to (group, label). A stage lists the names it carries.
INSPECTOR_FIELDS: Final[dict[str, tuple[str, str]]] = {
    "position": ("state", "Position"),
    "speed": ("state", "Speed"),
    "stance": ("state", "Stance"),
    "lean": ("state", "Lean"),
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
    "directive_utility": ("level 1", "Directive utility"),
    "pickup_order": ("state", "Pickup order"),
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
    # An exam key counting what the rule judges (episodes of a terrain kind, say). When the exam has none
    # of them the rule is "not measured": it is named in the report and left out of the pass test.
    count_key: str | None = None
    # False: the rule is shown with its value and verdict but does not enter the stage's pass test or its rank.
    gate: bool = True
    # True: no map the stage plays has what the rule judges (the stock maps have no ladder). The rule is reported
    # as "not used on these maps", which is not "not measured": it is left out of the pass test and the rule count.
    unused: bool = False
    # The fewest episodes the exam needs for the rule to be judged (at least one).
    min_count: int = 1
    # True: a rule with too few episodes keeps the stage from passing (it is still reported as not measured).
    required: bool = False
    # An exam key that is 1 when the rule is judged on too small a sample (too few distinct ladders, say). The
    # verdict stays what the rule gives; the result only carries the mark.
    sample_key: str | None = None
    # The smallest difference to the reference that matters. A rate rule defaults to `RATE_RESOLUTION`. A shortfall
    # above it that the exam cannot tell from noise makes the rule "not measured".
    resolution: float | None = None

    def resolution_of(self) -> float:
        if self.resolution is not None:
            return self.resolution
        return RATE_RESOLUTION if "rate" in self.metric else 0.0

    def measured(self, exam: Mapping[str, Any]) -> bool:
        """False when the rule has a `count_key` and the exam's policy entry has too few such episodes."""
        if self.count_key is None:
            return True
        count = exam_score(exam, self.split, "policy", self.count_key)
        return count is not None and count > 0 and count >= self.min_count

    def benchmark_flaw(self, metrics: dict[str, StageMetric], exam: Mapping[str, Any]) -> str | None:
        """Why the scripted benchmark of a rate rule tests nothing, or None. A rule to beat a rate of almost 0
        (`higher`) or to stay under a rate of almost 1 (`lower`) is passed by any policy."""
        if self.reference != "scripted" or "rate" not in self.metric or self.metric not in metrics:
            return None
        ref = exam_score(exam, self.split, "scripted", self.metric)
        if ref is None:
            return None
        if metrics[self.metric].better == "higher" and ref < BENCHMARK_FLOOR:
            return f"{self.metric}: the scripted benchmark {ref:g} is below the floor {BENCHMARK_FLOOR:g}"
        if metrics[self.metric].better == "lower" and ref > BENCHMARK_CEILING:
            return f"{self.metric}: the scripted benchmark {ref:g} is above the ceiling {BENCHMARK_CEILING:g}"
        return None

    def reference_used(
        self, metrics: dict[str, StageMetric], exam: Mapping[str, Any], warm: Mapping[str, Any] | None
    ) -> float | None:
        """The value the learner is compared with: the floor (ceiling) of a flawed benchmark, else the benchmark.
        None for a rule against a fixed value or without the value."""
        if self.reference == "scripted":
            ref = exam_score(exam, self.split, "scripted", self.metric)
            if ref is not None and self.benchmark_flaw(metrics, exam):
                return (
                    max(ref, BENCHMARK_FLOOR)
                    if metrics[self.metric].better == "higher"
                    else min(ref, BENCHMARK_CEILING)
                )
            return ref
        if self.reference == "warm_start" and warm is not None:
            return exam_score(warm, self.split, "policy", self.metric)
        return None

    def _is_rate_with_count(self, exam: Mapping[str, Any]) -> bool:
        return (
            self.count_key is not None
            and "rate" in self.metric
            and bool(exam_score(exam, self.split, "policy", self.count_key))
        )

    def standard_error(self, exam: Mapping[str, Any], got: float, ref: float) -> float | None:
        """The standard error of `got - ref`, or None when the exam gives no way to compute it.

        An exam may carry the error of the paired per-episode difference as `exam[split]["se"][metric]`. Without it
        a rate over `count` episodes uses the binomial error of the two rates, each moved half an episode toward
        the middle so a rate of 0 or 1 still has a width."""
        given = exam_score(exam, self.split, "se", self.metric)
        if given is not None:
            return given
        count = None if self.count_key is None else exam_score(exam, self.split, "policy", self.count_key)
        if not count or "rate" not in self.metric:
            return None

        def adjusted(rate: float) -> float:
            return (min(max(rate, 0.0), 1.0) * count + 1.0) / (count + 2.0)

        a, b = adjusted(got), adjusted(ref)
        return float(((a * (1.0 - a) + b * (1.0 - b)) / count) ** 0.5)

    def shortfall_class(
        self, exam: Mapping[str, Any], got: float, ref: float, shortfall: float, z: float
    ) -> Literal["small", "undecided"] | None:
        """How a shortfall (positive) compares with the noise: "small" when under the rule's resolution,
        "undecided" when over the resolution but inside `z` standard errors (the exam cannot tell a real loss from
        noise), None when it is a real loss or the exam has no standard error."""
        if shortfall <= self.resolution_of() + RATE_ROUNDING:
            return "small"
        se = self.standard_error(exam, got, ref)
        if se is not None and shortfall <= z * se + PASS_TOLERANCE:
            return "undecided"
        return None

    def undecided(
        self, metrics: dict[str, StageMetric], exam: Mapping[str, Any], warm: Mapping[str, Any] | None, z: float
    ) -> bool:
        """True when the learner is short of the scripted benchmark by more than the resolution but inside the noise
        of the exam: the rule is not measured, it neither passes nor fails."""
        if self.reference != "scripted" or self.unused:
            return False
        got = exam_score(exam, self.split, "policy", self.metric)
        ref = exam_score(exam, self.split, "scripted", self.metric)
        if got is None or ref is None or self.benchmark_flaw(metrics, exam):
            return False
        sign = 1.0 if metrics[self.metric].better == "higher" else -1.0
        shortfall = -(sign * (got - ref) - self.margin)
        return shortfall > 0 and self.shortfall_class(exam, got, ref, shortfall, z) == "undecided"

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

    def achieved(
        self,
        metrics: dict[str, StageMetric],
        exam: Mapping[str, Any],
        warm: Mapping[str, Any] | None,
        z: float = DEFAULT_Z,
    ) -> float | None:
        """How far the exam is past the rule's threshold (negative: short of it); None without the values."""
        return self.assess(metrics, exam, warm, z)[0]

    def assess(
        self,
        metrics: dict[str, StageMetric],
        exam: Mapping[str, Any],
        warm: Mapping[str, Any] | None,
        z: float = DEFAULT_Z,
    ) -> tuple[float | None, bool]:
        """`achieved`, and whether it is a tie: a shortfall that the exam cannot tell from noise (`z` standard
        errors of the difference, at least the rule's resolution) counts as no shortfall."""
        sign = 1.0 if metrics[self.metric].better == "higher" else -1.0
        got = exam_score(exam, self.split, "policy", self.metric)
        flawed = False
        if got is None:
            return None, False
        if self.reference == "value":
            return sign * (got - self.margin), False
        if self.reference == "scripted":
            ref = exam_score(exam, self.split, "scripted", self.metric)
            # A degenerate benchmark is replaced by the floor (or the ceiling): the learner must clear that.
            if ref is not None and self.benchmark_flaw(metrics, exam):
                ref = max(ref, BENCHMARK_FLOOR) if sign > 0 else min(ref, BENCHMARK_CEILING)
                flawed = True
        else:
            ref = exam_score(warm, self.split, "policy", self.metric) if warm is not None else None
        if ref is None:
            return None, False
        gap = sign * (got - ref) - self.margin
        if self.reference == "scripted" and gap < 0 and not flawed:
            # A shortfall inside the exam's own run-to-run spread is a tie, not a failure. The floor is strict.
            band = exam_score(exam, self.split, "spread", self.metric) or 0.0
            noise = self.shortfall_class(exam, got, ref, -gap, z) is not None
            if noise or (band >= -gap and not self._is_rate_with_count(exam)):
                return 0.0, True
        return gap, False


# The learner's fire rate below this share of the scripted shooter's raises the `fires_too_little` alert
# (`TrainConfig.fire_rate_alert_share` sets it per run).
FIRE_RATE_ALERT_SHARE: Final = 0.25


def fires_too_little(exam: Mapping[str, Any], share: float = FIRE_RATE_ALERT_SHARE) -> bool | None:
    """Whether the policy's `fire_rate` is below `share` of the scripted shooter's in any split of `exam`.

    None when no split has both rates, or the scripted shooter does not fire (nothing to compare with)."""
    verdicts = []
    for split in ("training", "holdout"):
        policy = exam_score(exam, split, "policy", "fire_rate")
        scripted = exam_score(exam, split, "scripted", "fire_rate")
        if policy is not None and scripted is not None and scripted > 0.0:
            verdicts.append(policy < share * scripted)
    return any(verdicts) if verdicts else None


COLLAPSE_EXAMS: Final = 2  # consecutive exams below the warm start that raise the collapse alert


def below_warm_start(
    decl: StageDeclaration, exams: list[dict[str, Any]], share: float = FIRE_RATE_ALERT_SHARE
) -> list[str]:
    """Why a run that has fallen under its warm start should be called collapsed, or an empty list.

    `exams` holds the stage's exams in order; the first is the warm start. Two things count, each over the last
    `COLLAPSE_EXAMS` exams after the warm start: the stage's main metric is worse than the warm start's by more than
    the exam's noise band, or the policy's fire rate is below `share` of the scripted shooter's. A learner that
    stopped doing the thing the stage trains (never fires, never peeks) shows up in one of them."""
    if len(exams) < COLLAPSE_EXAMS + 1:
        return []
    warm, last = exams[0], exams[-COLLAPSE_EXAMS:]
    if fires_too_little(warm, share) is None:  # a stage without firing (movement) never collapses by this alert
        return []
    reasons = []
    main = next((m for m in decl.metrics if m.key == decl.main_metric), None)
    start = None if main is None else exam_score(warm, "holdout", "policy", main.key)
    if main is not None and start is not None:
        sign = 1.0 if main.better == "higher" else -1.0
        values = [exam_score(e, "holdout", "policy", main.key) for e in last]
        if all(
            v is not None and sign * (start - v) > noise_band(e, "holdout", main.key, start)
            for v, e in zip(values, last, strict=True)
        ):
            reasons.append(f"{main.key} is below the warm start {start:g} on the last {COLLAPSE_EXAMS} exams")
    if all(fires_too_little(e, share) for e in last):
        reasons.append(
            f"the fire rate is below {share:.0%} of the scripted shooter's on the last {COLLAPSE_EXAMS} exams"
        )
    return reasons


# The learner's `reload_share` above this multiple of the scripted shooter's raises the `reloads_too_much` alert.
RELOAD_SHARE_ALERT_FACTOR: Final = 1.5


def reloads_too_much(exam: Mapping[str, Any], factor: float = RELOAD_SHARE_ALERT_FACTOR) -> bool | None:
    """Whether the policy's `reload_share` (the share of steps in sight with a reload under way) is above `factor`
    times the scripted shooter's in any split of `exam`.

    None when no split has both shares, or the scripted shooter never reloads in sight (nothing to compare with)."""
    verdicts = []
    for split in ("training", "holdout"):
        policy = exam_score(exam, split, "policy", "reload_share")
        scripted = exam_score(exam, split, "scripted", "reload_share")
        if policy is not None and scripted is not None and scripted > 0.0:
            verdicts.append(policy > factor * scripted)
    return any(verdicts) if verdicts else None


def exam_score(exam: Mapping[str, Any] | None, split: str, who: str, key: str) -> float | None:
    """One value of an exam entry (`exam[split][who][key]`), or None when it is missing or not a number."""
    value = ((exam or {}).get(split) or {}).get(who, {}).get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def noise_band(exam: Mapping[str, Any], split: str, key: str, best: float) -> float:
    """How far an exam value may sit from the best by chance alone. A drop beyond it is a real drop.

    The larger of `NOISE_SHARE` of the best value, `NOISE_SIGMAS` times the exam's seed spread and, for a rate,
    `NOISE_SIGMAS` binomial standard errors of the episode count the exam gives. The stall alerts of the dashboard
    and the collapse guard of the trainer both use it.
    """
    band = NOISE_SHARE * max(abs(best), 1e-9)
    spread = exam_score(exam, split, "spread", key)
    if spread is not None:
        band = max(band, NOISE_SIGMAS * spread)
    suffix = key.removeprefix("reach_rate").removeprefix("fall_rate") if "rate" in key else None
    if suffix is not None and 0.0 <= best <= 1.0:
        count = exam_score(exam, split, "policy", f"episodes{suffix}")
        if count:
            band = max(band, NOISE_SIGMAS * (best * (1.0 - best) / count) ** 0.5)
    return band


@dataclass(frozen=True)
class StageDeclaration:
    """What a curriculum stage declares to the dashboard."""

    stage: CurriculumStage
    level: int
    metrics: tuple[StageMetric, ...]
    rules: tuple[ExamRule, ...]
    fields: tuple[str, ...]
    starts_from: str | None = None
    plateau_window: int = PLATEAU_WINDOW
    step_cap: int = STEP_CAP
    collapse_window: int = COLLAPSE_WINDOW
    collapse_drop: float = COLLAPSE_DROP
    # The metric the stage must improve over its own warm start (None: no such gate), and the fewest hold-out
    # exams a stage takes before a plateau may be declared, so a stage cannot end on its first checkpoints.
    main_metric: str | None = None
    min_exams: int = 0
    # Stage steps spent cloning the scripted controller: no exam up to this step can collapse the stage.
    collapse_after: int = 0

    def __post_init__(self) -> None:
        if self.plateau_window < 1 or self.step_cap < 1:
            raise ValueError(f"stage {self.stage.name!r}: the plateau window and the step cap must be at least 1")

    @property
    def name(self) -> str:
        return self.stage.name

    @property
    def z(self) -> float:
        """How many standard errors a shortfall may be and still pass: one-sided, so a stage with all its gating rules
        at the reference fails by noise alone in `STAGE_FALSE_FAIL` of its exams (2.73 for 16 rules, 2.13 for 3)."""
        rules = max(1, sum(1 for r in self.rules if r.gate and not r.unused))
        return NormalDist().inv_cdf(1.0 - STAGE_FALSE_FAIL / rules)

    def _active(self, exam: Mapping[str, Any], warm: Mapping[str, Any] | None) -> list[ExamRule]:
        """The gating rules that are measured and decided on this exam."""
        by_key = {m.key: m for m in self.metrics}
        return [r for r in self.rules if r.gate and r.measured(exam) and not r.undecided(by_key, exam, warm, self.z)]

    def margin(self, exam: Mapping[str, Any], warm: Mapping[str, Any] | None) -> float | None:
        """The smallest margin over the stage's rules: at least 0 when the exam passes. None: no rule, or no value."""
        by_key = {m.key: m for m in self.metrics}
        found = [rule.achieved(by_key, exam, warm, self.z) for rule in self._active(exam, warm)]
        if not found or any(value is None for value in found):
            return None
        return min(value for value in found if value is not None)

    def benchmark_flaws(self, exam: Mapping[str, Any]) -> list[str]:
        """The gating rules whose scripted benchmark is degenerate (see `ExamRule.benchmark_flaw`), sorted.
        Such a rule is judged against the floor or ceiling; the flaw is only reported."""
        by_key = {m.key: m for m in self.metrics}
        found = (rule.benchmark_flaw(by_key, exam) for rule in self.rules if rule.gate and rule.measured(exam))
        return sorted(flaw for flaw in found if flaw)

    def rank(self, exam: Mapping[str, Any], warm: Mapping[str, Any] | None) -> float | None:
        """The exam's score for picking the best checkpoint (the sweep scores a trial with the same number).

        A rule with no value (no episode of a terrain kind reached the goal, say) does not hide the exam: it is
        ranked on the rules that were measured. None only when no rule has a value.

        An exam that fails a rule ranks below every passed exam: by its smallest margin (below 0), or, when the stage
        has a main metric, by that metric squeezed into (-1, 0). On a
        passed exam a rule whose margin is exactly 0 (a tie with the benchmark, a rate stuck at its best value,
        a shortfall inside the exam's spread) measures no distance past its line: it is a constraint and stays out of
        the minimum. The rank is the smallest margin over the rules that have a distance. When none has, it is the
        main metric of the held-out exam, signed so that higher is better and squeezed into (0, 1) so it still
        ranks above every failed exam.
        """
        by_key = {m.key: m for m in self.metrics}
        found = [
            v for v in (rule.achieved(by_key, exam, warm, self.z) for rule in self._active(exam, warm)) if v is not None
        ]
        # An exam judged at fixed urgencies ranks by its worst urgency too.
        found += [m for m in self.urgency_margins(exam, warm).values() if m is not None]
        found += [m for m in self.weapon_margins(exam, warm).values() if m is not None]
        found += [m for m in self.class_margins(exam, warm).values() if m is not None]
        if not found:
            return None
        lowest = min(found)
        main = next((m for m in self.metrics if m.key == self.main_metric), None)
        if lowest < -PASS_TOLERANCE:
            # Margins of different rules come in different units, so the smallest one says little about which failed
            # exam is the better policy: a stage with a main metric ranks its failed exams by that metric instead.
            value = None if main is None else exam_score(exam, "holdout", "policy", main.key)
            if main is None or value is None:
                return lowest
            return self._squeezed(main, value) - 1.0
        distances = [v for v in found if v > PASS_TOLERANCE]
        if distances:
            return min(distances)
        value = None if main is None else exam_score(exam, "holdout", "policy", main.key)
        if main is None or value is None:
            return PASS_TOLERANCE
        return self._squeezed(main, value)

    @staticmethod
    def _squeezed(main: StageMetric, value: float) -> float:
        """The main metric's value, signed so higher is better and squeezed into (0, 1)."""
        signed = value if main.better == "higher" else -value
        return 0.5 + math.atan(signed) / math.pi

    def _unjudged(self, rule: ExamRule, exam: Mapping[str, Any], warm: Mapping[str, Any] | None) -> bool:
        """Whether the exam cannot judge the rule: too few episodes, or a shortfall it cannot tell from noise."""
        by_key = {m.key: m for m in self.metrics}
        return not rule.measured(exam) or rule.undecided(by_key, exam, warm, self.z)

    def not_measured(self, exam: Mapping[str, Any], warm: Mapping[str, Any] | None = None) -> list[str]:
        """The metric keys of the rules the exam cannot judge, sorted: these rules neither pass nor fail."""
        return sorted(rule.metric for rule in self.rules if not rule.unused and self._unjudged(rule, exam, warm))

    def unmeasured_required(self, exam: Mapping[str, Any], warm: Mapping[str, Any] | None = None) -> list[str]:
        """The metric keys of the rules that keep the stage from passing, sorted: a required rule the exam cannot
        judge (too few episodes, or a shortfall it cannot tell from noise)."""
        return sorted(r.metric for r in self.rules if not r.unused and r.required and self._unjudged(r, exam, warm))

    def unmeasured_required_reasons(self, exam: Mapping[str, Any]) -> list[str]:
        """Why the stage cannot pass for want of episodes, one text per kind, such as
        `not enough ladder episodes (11 of 64)`; empty when no required rule lacks episodes."""
        reasons: dict[str, str] = {}
        for rule in self.rules:
            if rule.required and not rule.unused and not rule.measured(exam) and rule.count_key:
                kind = rule.count_key.removeprefix("episodes_")
                have = exam_score(exam, rule.split, "policy", rule.count_key) or 0
                reasons[kind] = f"not enough {kind} episodes ({int(have)} of {rule.min_count})"
        return [reasons[k] for k in sorted(reasons)]

    def not_used(self) -> list[str]:
        """The metric keys of the rules no map of the stage can judge, sorted."""
        return sorted(rule.metric for rule in self.rules if rule.unused)

    def learned(self, exam: Mapping[str, Any], warm: Mapping[str, Any] | None) -> bool:
        """Whether the exam beats the warm start on the main metric by more than the exam's spread.

        A stage with no main metric has nothing to check and counts as learned.
        """
        if self.main_metric is None:
            return True
        metric = next(m for m in self.metrics if m.key == self.main_metric)
        got = exam_score(exam, "holdout", "policy", metric.key)
        start = exam_score(warm, "holdout", "policy", metric.key)
        if got is None or start is None:
            return False
        sign = 1.0 if metric.better == "higher" else -1.0
        band = max(
            exam_score(exam, "holdout", "spread", metric.key) or 0.0,
            exam_score(warm, "holdout", "spread", metric.key) or 0.0,
        )
        return sign * (got - start) > band + PASS_TOLERANCE

    def meets_rules(self, exam: Mapping[str, Any], warm: Mapping[str, Any] | None) -> bool:
        """Whether the exam meets every pass rule, at each urgency and on each held-out weapon it was judged at, with
        none required unmeasured."""
        margin = self.margin(exam, warm)
        at_each = self.met_everywhere(exam, warm)
        return margin is not None and margin >= -PASS_TOLERANCE and at_each and not self.unmeasured_required(exam, warm)

    def warm_start_met_rules(self, warm: Mapping[str, Any] | None) -> bool:
        """Whether the warm start itself meets every pass rule (it is judged against itself)."""
        return warm is not None and self.meets_rules(warm, warm)

    def held_level(self, exam: Mapping[str, Any], warm: Mapping[str, Any] | None) -> bool:
        """Whether the exam's main metric is no worse than the warm start's by more than the spread."""
        if self.main_metric is None:
            return True
        metric = next(m for m in self.metrics if m.key == self.main_metric)
        got = exam_score(exam, "holdout", "policy", metric.key)
        start = exam_score(warm, "holdout", "policy", metric.key)
        if got is None or start is None:
            return False
        sign = 1.0 if metric.better == "higher" else -1.0
        band = max(
            exam_score(exam, "holdout", "spread", metric.key) or 0.0,
            exam_score(warm, "holdout", "spread", metric.key) or 0.0,
        )
        return sign * (got - start) >= -(band + PASS_TOLERANCE)

    def learned_or_kept(self, exam: Mapping[str, Any], warm: Mapping[str, Any] | None) -> bool:
        """The stage's learning check: the main metric beats the warm start, or the warm start already met every
        rule and the exam holds its level. Such a stage has nothing left to learn."""
        return self.learned(exam, warm) or (self.warm_start_met_rules(warm) and self.held_level(exam, warm))

    def not_passed_reason(self, exam: Mapping[str, Any], warm: Mapping[str, Any] | None) -> str | None:
        """Why an exam that meets every rule does not pass, or None when it passes or fails a rule."""
        if not self.meets_rules(exam, warm):
            return None
        if self.learned_or_kept(exam, warm):
            return None
        if self.warm_start_met_rules(warm):
            return f"meets every rule but {self.main_metric} fell below the warm start by more than the spread"
        return f"meets every rule but {self.main_metric} did not beat the warm start by more than the spread"

    def urgency_margins(self, exam: Mapping[str, Any], warm: Mapping[str, Any] | None) -> dict[str, float | None]:
        """The `margin` of the exam at each fixed urgency it was judged at (`mapgen.sim.urgencyexam`), by urgency."""
        judged: Mapping[str, Mapping[str, Any]] = exam.get("urgencies") or {}
        started: Mapping[str, Mapping[str, Any]] = (warm or {}).get("urgencies") or {}
        return {name: self.margin(sub, started.get(name, warm)) for name, sub in sorted(judged.items())}

    def weapon_margins(self, exam: Mapping[str, Any], warm: Mapping[str, Any] | None) -> dict[str, float | None]:
        """The `margin` of the exam on each held-out weapon it was judged on (`mapgen.sim.weaponexam`), by weapon."""
        judged: Mapping[str, Mapping[str, Any]] = exam.get("weapons") or {}
        started: Mapping[str, Mapping[str, Any]] = (warm or {}).get("weapons") or {}
        return {name: self.margin(sub, started.get(name, warm)) for name, sub in sorted(judged.items())}

    def class_margins(self, exam: Mapping[str, Any], warm: Mapping[str, Any] | None) -> dict[str, float | None]:
        """The `margin` of the exam on each weapon class it was judged on (`mapgen.sim.weaponexam`), by class."""
        judged: Mapping[str, Mapping[str, Any]] = exam.get("classes") or {}
        started: Mapping[str, Mapping[str, Any]] = (warm or {}).get("classes") or {}
        return {name: self.margin(sub, started.get(name, warm)) for name, sub in sorted(judged.items())}

    def met_everywhere(self, exam: Mapping[str, Any], warm: Mapping[str, Any] | None) -> bool:
        """Whether the pass rules hold at every urgency and on every held-out weapon the exam was judged at."""
        margins = [
            *self.urgency_margins(exam, warm).values(),
            *self.weapon_margins(exam, warm).values(),
            *self.class_margins(exam, warm).values(),
        ]
        return all(m is not None and m >= -PASS_TOLERANCE for m in margins)

    def _rows(
        self, key: str, field: str, margins: dict[str, float | None], exam: Mapping[str, Any]
    ) -> list[dict[str, Any]]:
        metric = self.main_metric or (self.rules[0].metric if self.rules else None)
        rows = []
        for name, margin in margins.items():
            sub = exam[key][name]
            rows.append(
                {
                    field: name,
                    "metric": metric,
                    "learner": None if metric is None else exam_score(sub, "holdout", "policy", metric),
                    "benchmark": None if metric is None else exam_score(sub, "holdout", "scripted", metric),
                    "passed": margin is not None and margin >= -PASS_TOLERANCE,
                }
            )
        return rows

    def weapon_rows(self, exam: Mapping[str, Any], warm: Mapping[str, Any] | None) -> list[dict[str, Any]]:
        """The report of the held-out weapon exams: one row per weapon, sorted by name, with the learner's and the
        benchmark's score on the stage's main metric (its first rule's when it has none) and the verdict of the
        stage's pass rules on that weapon."""
        return self._rows("weapons", "weapon", self.weapon_margins(exam, warm), exam)

    def class_rows(self, exam: Mapping[str, Any], warm: Mapping[str, Any] | None) -> list[dict[str, Any]]:
        """The report of the per-class exams: one row per weapon class, sorted by name, in the form of
        `weapon_rows` with a `class` key in place of `weapon`."""
        return self._rows("classes", "class", self.class_margins(exam, warm), exam)

    def passes(self, exam: Mapping[str, Any], warm: Mapping[str, Any] | None) -> bool:
        """Whether the exam meets every pass rule and learned something (a stage with no rule never passes).

        An exam that was judged at fixed urgencies, or on held-out weapons, must also meet every pass rule at each of
        them."""
        margin = self.margin(exam, warm)
        at_each = self.met_everywhere(exam, warm)
        return (
            margin is not None
            and margin >= -PASS_TOLERANCE
            and at_each
            and not self.unmeasured_required(exam, warm)
            and self.learned_or_kept(exam, warm)
        )

    def rule_results(self, exam: Mapping[str, Any], warm: Mapping[str, Any] | None) -> list[dict[str, Any]]:
        """The verdict of each rule on the exam, in the declared order: what `passes` decides, rule by rule.

        `status` is `not_used`, `not_measured` or `measured`. A measured rule has its `achieved` margin (None: no
        value), `tie` (a shortfall inside the exam's spread) and `ok` (it meets its line). A rule that does not gate
        the stage is `ok` only by its own margin and still does not enter the pass test.
        """
        by_key = {m.key: m for m in self.metrics}
        results: list[dict[str, Any]] = []
        for rule in self.rules:
            entry: dict[str, Any] = {"metric": rule.metric, "split": rule.split, "gate": rule.gate}
            if rule.unused:
                entry["status"] = "not_used"
            elif not rule.measured(exam) or rule.undecided(by_key, exam, warm, self.z):
                entry["status"] = "not_measured"
                if rule.required:
                    entry["required"] = True
            else:
                achieved, tie = rule.assess(by_key, exam, warm, self.z)
                flaw = rule.benchmark_flaw(by_key, exam)
                entry |= {
                    "flaw": flaw,
                    "status": "measured",
                    "achieved": None if achieved is None else round(achieved, 9),
                    "tie": tie,
                    "ok": achieved is not None and achieved >= -PASS_TOLERANCE,
                    "learner": exam_score(exam, rule.split, "policy", rule.metric),
                    "benchmark": exam_score(exam, rule.split, "scripted", rule.metric)
                    if rule.reference == "scripted"
                    else exam_score(warm, rule.split, "policy", rule.metric)
                    if rule.reference == "warm_start" and warm is not None
                    else None,
                    "reference": rule.reference_used(by_key, exam, warm),
                    "band": exam_score(exam, rule.split, "spread", rule.metric),
                }
                if rule.sample_key and exam_score(exam, rule.split, "policy", rule.sample_key) == 1.0:
                    entry["small_sample"] = True
            results.append(entry)
        return results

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
                    "count_key": r.count_key,
                    "gate": r.gate,
                    "unused": r.unused,
                    "text": r.describe(by_key),
                    # Only a rule with a floor above one episode, or one that blocks the pass, writes these keys.
                    **({"min_count": r.min_count} if r.min_count > 1 else {}),
                    **({"required": True} if r.required else {}),
                }
                for r in self.rules
            ],
            "fields": list(self.fields),
            "starts_from": self.starts_from,
            "plateau_window": self.plateau_window,
            "step_cap": self.step_cap,
            "main_metric": self.main_metric,
            "min_exams": self.min_exams,
        }


# The switches every level-0 sub-stage trains and examines with: one bot, nothing to capture, no waves.
# The fewest episodes a rate rule needs: a rate over fewer moves by whole episodes inside its own noise, so such a
# rule is reported as not measured and never passes or fails.
MIN_RATE_EPISODES: Final = 50
LEVEL0_STAGE: Final = CurriculumStage(
    name="level0-movement-aim",
    features=Features(respawns=False, counterattacks=False, objectives="none", teammates=False),
)

_LEVEL0_POLICY_FIELDS: Final = ("action", "policy_value", "policy_top_actions", "policy_entropy")
_PATH_ERROR: Final = StageMetric("path_error", "Path error", "lower", " units")
_HIT_RATE: Final = StageMetric("hit_rate", "Hit rate", "higher")
# The hit rate over the steps with the target in sight.
_SIGHT_HIT_RATE: Final = StageMetric("hit_rate_in_sight", "Hit rate in sight", "higher")
_REJECTED: Final = StageMetric("setups_rejected", "Setups rejected", "lower")
_RETURN: Final = StageMetric("return", "Return", "higher")
_REACH_NAMES: Final = ("close", "mid", "long")
_REACH_METRICS: Final = tuple(
    StageMetric(f"reach_rate_{name}", f"Reach rate, {name} targets", "higher") for name in _REACH_NAMES
)
# The training return must beat a degenerate policy, which the scripted controller's return does in every stage.
_RETURN_RULE: Final = ExamRule("return", "scripted", 0.0, split="training")


def _level0(
    name: str,
    starts_from: str | None,
    metrics: tuple[StageMetric, ...],
    rules: tuple[ExamRule, ...],
    fields: tuple[str, ...],
    *,
    main_metric: str,
    slide: bool = False,
) -> StageDeclaration:
    """A level-0 stage. `slide` lets its bot slide: on in the stages whose orders ask for a sprint."""
    stage = CurriculumStage(name=name, features=replace(LEVEL0_STAGE.features, slide=slide))
    return StageDeclaration(
        stage,
        0,
        metrics,
        rules,
        (*fields, *_LEVEL0_POLICY_FIELDS),
        starts_from=starts_from,
        main_metric=main_metric,
        min_exams=LEVEL0_MIN_EXAMS,
    )


# The movement exam sorts its episodes by terrain kind (`mapgen.sim.movementexam`). For each kind the policy must
# reach its goal at most REACH_MARGIN less often, take at most TIME_MARGIN seconds longer and lose at
# most FALL_MARGIN more health to falls than the scripted mover (all zero: parity, with the exam's spread as a tie), on
# regions of the held-out maps.
TERRAIN_KINDS: Final = ("flat", "slope", "stairs", "ladder", "drop")
REACH_MARGIN: Final = 0.0
TIME_MARGIN: Final = 0.0
FALL_MARGIN: Final = 0.0
# The smallest difference in the mean health an episode loses to falls that matters (health points). A first value.
FALL_HEALTH_RESOLUTION: Final = 1.0
# The movement reward (`Level0Config.reward_weights`). Every time-based weight is per second: the env multiplies it
# by `dt` once where it sums the reward. Plus goal on the step the bot first reaches the goal; minus time x each second
# before it has; minus fall x the health its falls cost (a share of a full health). No term names a place, a
# route or a move.
MOVEMENT_REWARD: Final = {"hit": 0.0, "goal": 5.0, "time": 0.5, "fall": 20.0}
_MOVEMENT_METRICS: Final = tuple(
    metric
    for kind in TERRAIN_KINDS
    for metric in (
        StageMetric(f"reach_rate_{kind}", f"Reach rate on {kind}", "higher"),
        StageMetric(f"time_{kind}", f"Time to goal on {kind}", "lower", " s"),
        StageMetric(f"fall_health_{kind}", f"Health lost to falls on {kind}", "lower"),
    )
)
# With `falling` the exam also reports the health the learner's falls cost on routes with a drop
# (`movementexam.drop_case`). The learner must lose no more than the scripted mover: none on a safe drop or a
# route around a damaging one, and no more than the drop costs over a damaging one. The rules are in the stage only
# when it is built with `falling` (`movement_stage`), as `curriculum_run.stages_for` does for a run with it on.
FALL_HEALTH_CASES: Final = ("safe_drop", "around_drop", "damaging_drop")
_FALL_HEALTH_METRICS: Final = tuple(
    StageMetric(f"fall_health_{case}", f"Fall health lost, {case.replace('_', ' ')} routes", "lower")
    for case in FALL_HEALTH_CASES
)
_FALL_HEALTH_RULES: Final = tuple(
    ExamRule(f"fall_health_{case}", "scripted", 0.0, count_key=f"episodes_fall_{case}") for case in FALL_HEALTH_CASES
)
# The stock maps have no ladder and the generator places none, so the ladder rules do not gate level 0 unless
# ladder training is on (`Level0Config.ladder_training`); then they are ordinary rules that need
# `LADDER_MIN_EPISODES` episodes of the kind: a ladder rate on a handful of episodes is inside the noise band.
UNUSED_TERRAIN_KINDS: Final = ("ladder",)
LADDER_MIN_EPISODES: Final = 64  # the same for a ladder kind, which the exam samples on purpose (`movementexam`)


def _movement_rules(ladder_training: bool) -> tuple[ExamRule, ...]:
    def unused(kind: str) -> bool:
        return kind in UNUSED_TERRAIN_KINDS and not ladder_training

    return tuple(
        ExamRule(
            f"{name}_{kind}",
            "scripted",
            margin,
            count_key=f"episodes_{kind}",
            gate=not unused(kind),
            unused=unused(kind),
            min_count=LADDER_MIN_EPISODES if kind in UNUSED_TERRAIN_KINDS and ladder_training else MIN_RATE_EPISODES,
            required=kind in UNUSED_TERRAIN_KINDS and ladder_training,
            sample_key="ladder_small_sample" if kind in UNUSED_TERRAIN_KINDS else None,
            resolution=FALL_HEALTH_RESOLUTION if name == "fall_health" else None,
        )
        for kind in TERRAIN_KINDS
        for name, margin in (("reach_rate", -REACH_MARGIN), ("time", -TIME_MARGIN), ("fall_health", -FALL_MARGIN))
    )


def movement_stage(ladder_training: bool = False, falling: bool = False) -> StageDeclaration:
    """The movement stage, which mixes the walking and ladder skills; with `ladder_training` the ladder rules gate it
    like the other terrain kinds, and with `falling` the fall-health rules judge the routes with a drop."""
    return _level0(
        "level0-1-movement",
        "level0-ladders",
        (*_MOVEMENT_METRICS, *(_FALL_HEALTH_METRICS if falling else ()), _RETURN),
        (*_movement_rules(ladder_training), *(_FALL_HEALTH_RULES if falling else ()), _RETURN_RULE),
        ("position",),
        main_metric="time_flat",
        slide=True,
    )


# The skill stages (`mapgen.sim.level0skills`; their exams are `mapgen.sim.skillexam`). Each trains one thing level 0
# does for an order, before the stage that mixes the skills of its group. Every rule compares the learner with the
# skill's scripted reference on the same episodes, by group: the terrain kind, the height of the point or the range.
# The smallest differences that matter, all first values: seconds, health points, and health per second in sight.
TIME_RESOLUTION: Final = 0.1
HEALTH_RATE_RESOLUTION: Final = 1.0
HEALTH_RESOLUTION: Final = 2.0
WALK_KINDS: Final = ("flat", "slope", "stairs", "drop")
TURN_HEIGHTS: Final = ("level", "above", "below")
FIRE_RANGES: Final = ("close", "mid", "long")
TRACK_RANGES: Final = ("mid", "long")


def _skill_rules(
    *numbers: tuple[str, float | None], groups: tuple[str, ...], required: bool = True
) -> tuple[ExamRule, ...]:
    """For each number (its key and its resolution) and each group ("": all episodes), the learner is not worse than
    the reference. `required`: a group with too few episodes keeps the stage from passing."""
    return tuple(
        ExamRule(
            f"{name}{ending}",
            "scripted",
            0.0,
            count_key=f"episodes{ending}",
            min_count=MIN_RATE_EPISODES,
            required=required,
            resolution=resolution,
        )
        for ending in (f"_{group}" if group else "" for group in groups)
        for name, resolution in numbers
    )


def _skill_metrics(*metrics: StageMetric, groups: tuple[str, ...]) -> tuple[StageMetric, ...]:
    """Each number over all episodes, then for each group."""
    return (
        *metrics,
        *(replace(m, key=f"{m.key}_{group}", label=f"{m.label}, {group}") for group in groups for m in metrics),
    )


_WALK_NUMBERS: Final = (("reach_rate", None), ("time", TIME_RESOLUTION), ("fall_health", FALL_HEALTH_RESOLUTION))
_WALK_METRICS: Final = (
    StageMetric("reach_rate", "Reach rate", "higher"),
    StageMetric("time", "Time to goal", "lower", " s"),
    StageMetric("fall_health", "Health lost to falls", "lower"),
)
LEVEL0_WALK: Final = _level0(
    "level0-walk",
    None,
    (*_skill_metrics(*_WALK_METRICS, groups=WALK_KINDS), _RETURN),
    _skill_rules(*_WALK_NUMBERS, groups=WALK_KINDS),
    ("position",),
    main_metric="time",
)
LEVEL0_LADDERS: Final = _level0(
    "level0-ladders",
    LEVEL0_WALK.name,
    (*_WALK_METRICS, _RETURN),
    _skill_rules(*_WALK_NUMBERS, groups=("",)),  # every route has a ladder
    ("position",),
    main_metric="time",
)
LEVEL0_MOVEMENT: Final = movement_stage()
LEVEL0_TURN: Final = _level0(
    "level0-turn",
    LEVEL0_MOVEMENT.name,
    (
        *_skill_metrics(
            StageMetric("on_point_rate", "Turns that end on the ordered point", "higher"),
            StageMetric("time_to_point", "Time to the ordered point", "lower", " s"),
            groups=TURN_HEIGHTS,
        ),
        _RETURN,
    ),
    _skill_rules(("on_point_rate", None), ("time_to_point", TIME_RESOLUTION), groups=TURN_HEIGHTS),
    ("aim",),
    main_metric="on_point_rate",
)
_KILL_RATE: Final = StageMetric("kill_rate", "Targets killed", "higher")
_REMOVED: Final = StageMetric("health_removed", "Health removed", "higher")
LEVEL0_STATIC_FIRE: Final = _level0(
    "level0-static-fire",
    LEVEL0_TURN.name,
    (
        *_skill_metrics(
            _KILL_RATE,
            StageMetric("time_to_first_hit", "Time to first hit", "lower", " s"),
            _REMOVED,
            groups=FIRE_RANGES,
        ),
        StageMetric("fired_against_order_rate", "Hold-fire orders broken", "lower"),
        _RETURN,
    ),
    (
        *_skill_rules(("kill_rate", None), ("time_to_first_hit", TIME_RESOLUTION), groups=FIRE_RANGES),
        ExamRule("fired_against_order_rate", "value", 0.0),
    ),
    ("aim", "target"),
    main_metric="kill_rate",
)
LEVEL0_TRACK: Final = _level0(
    "level0-track",
    LEVEL0_STATIC_FIRE.name,
    (
        *_skill_metrics(
            StageMetric("health_per_second_in_sight", "Health removed per second in sight", "higher"),
            StageMetric("time_to_kill", "Time to kill", "lower", " s"),
            _KILL_RATE,
            _REMOVED,
            groups=TRACK_RANGES,
        ),
        _RETURN,
    ),
    _skill_rules(
        ("health_per_second_in_sight", HEALTH_RATE_RESOLUTION),
        ("time_to_kill", TIME_RESOLUTION),
        groups=TRACK_RANGES,
    ),
    ("aim", "target"),
    main_metric="health_per_second_in_sight",
)
# The aim sub-stage is examined by target kind (`mapgen.sim.aimexam`) and by range. The full exam (`aimexam.run`) has
# rules of its own on hit rates and adds the skill sweep.
AIM_KINDS: Final = ("static", "moving", "above", "below")
_AIM_METRICS: Final = tuple(
    metric
    for kind in AIM_KINDS
    for metric in (
        StageMetric(f"hit_rate_{kind}", f"Hit rate, {kind} targets", "higher"),
        StageMetric(f"hit_rate_in_sight_{kind}", f"Hit rate in sight, {kind} targets", "higher"),
        StageMetric(f"setups_rejected_{kind}", f"Setups rejected, {kind} targets", "lower"),
    )
)
_AIM_LONG: Final = StageMetric("hit_rate_in_sight_long", "Hit rate in sight, long range", "higher")
_AIM_LONG_TIME: Final = StageMetric("time_to_first_hit_long", "Time to first hit, long range", "lower", " s")
_AIM_LEAD: Final = StageMetric("lead", "Lead on moving targets", "higher", "°")
# Bullets are hitscan, so the lead is an observation only. What the exam judges is where the view is at the
# moment of each shot: the share of shots with the view inside the target's hit box, within the exam's measured
# spread of the scripted controller's (the rule's tie, so the noise is counted once).
_AIM_ON_TARGET: Final = StageMetric("fire_on_target", "Shots on target at fire time", "higher")
_RELOAD_SECONDS: Final = StageMetric("reload_seconds", "Seconds an ordered reload takes", "lower", " s")
# The aggregate of the aim skills judges what the skills add up to: the health removed from every target kind and at
# every range, and an ordered reload that ends as soon as the reference's (which ends after the weapon's own reload
# time). Where the bot walks and how it aims are reported and never judged.
_AIM_RULES: Final = (
    *_skill_rules(("health_removed", HEALTH_RESOLUTION), groups=(*AIM_KINDS, *FIRE_RANGES), required=False),
    ExamRule(
        "reload_seconds",
        "scripted",
        0.0,
        count_key="episodes_reload",
        min_count=MIN_RATE_EPISODES,
        resolution=TIME_RESOLUTION,
    ),
)
LEVEL0_AIM: Final = _level0(
    "level0-2-aim",
    LEVEL0_TRACK.name,
    (
        *_AIM_METRICS,
        _AIM_LONG,
        _AIM_LONG_TIME,
        _PATH_ERROR,
        *_REACH_METRICS,
        _AIM_ON_TARGET,
        _AIM_LEAD,
        *_skill_metrics(_REMOVED, groups=(*AIM_KINDS, *FIRE_RANGES)),
        _RELOAD_SECONDS,
        _RETURN,
    ),
    (*_AIM_RULES, _RETURN_RULE),
    ("aim", "target"),
    main_metric="health_removed",
)
# With the gun model, the seconds per episode the bot spends badly timed with its gun: the enemy is in sight and it
# begins a reload with rounds still in the clip, or it starts a step with the clip empty. The scripted controller
# reloads at its own count of rounds; the policy must spend no more such time than it does (a tie within the exam's
# spread).
_RELOAD_TIMING: Final = StageMetric("bad_reload_seconds", "Badly timed gun seconds in sight", "lower", " s")
_RELOAD_RULE: Final = ExamRule("bad_reload_seconds", "scripted", 0.0, gate=False)
# Its exam judges the three outcomes the stage pays: getting there, how soon, and the health removed.
_SHOOT_RULES: Final = _skill_rules(
    ("reach_rate", None),
    ("time_to_goal", TIME_RESOLUTION),
    ("health_removed", HEALTH_RESOLUTION),
    groups=FIRE_RANGES,
    required=False,
)
_SHOOT_METRICS: Final = _skill_metrics(
    StageMetric("reach_rate", "Reach rate", "higher"),
    StageMetric("time_to_goal", "Time to goal", "lower", " s"),
    _REMOVED,
    groups=FIRE_RANGES,
)


def move_and_shoot_stage(orders: bool = False) -> StageDeclaration:
    """The move-and-shoot stage. With `orders` it has no rule on the timing of reloads: the order starts each of them,
    so no player can time one badly."""
    timing, timing_rule = ((), ()) if orders else ((_RELOAD_TIMING,), (_RELOAD_RULE,))
    return _level0(
        "level0-3-move-and-shoot",
        LEVEL0_AIM.name,
        (*_SHOOT_METRICS, _PATH_ERROR, _HIT_RATE, _SIGHT_HIT_RATE, *timing, _REJECTED, _RETURN),
        (*_SHOOT_RULES, *timing_rule, _RETURN_RULE),
        ("position", "aim", "target"),
        main_metric="health_removed",
        slide=True,
    )


LEVEL0_MOVE_AND_SHOOT: Final = move_and_shoot_stage()
# The positional sub-stage is examined by scenario (`mapgen.sim.positionalexam`): the bot starts in cover, the target
# cannot see it, and the order says to peek or to slice the corner. Its pass rule reads what came of the order
# (`positionalexam.outcome_table`). On the hold-out maps, for each kind, against the scripted bot on the same episodes:
# - the share of orders carried out is at least the scripted bot's. A peek is carried out when the watch point was in
#   sight for the ordered hold and the bot was back in cover after it. A pie corner ends at the opening, so it is
#   carried out once the watch point has been in sight for the ordered hold;
# - the health removed, over the orders to fire, is at least the scripted bot's;
# - the health the target's rounds took is at most the scripted bot's.
# At most one order not to fire in a hundred is broken (the resolution of a rate; no benchmark), and the training return
# is at least the scripted bot's. The hit rates and the seconds in sight are shown and gate nothing. The full exam
# (`positionalexam.run`) adds the skill sweep (the hit rate never falls from low to mid to high skill) and the time in
# sight after each hold, by gait.
# The smallest difference in the mean health of an episode that matters (health points). A first value.
POSITIONAL_HEALTH_RESOLUTION: Final = 1.0
POSITIONAL_KINDS: Final = ("peek", "corner")
_POSITIONAL_METRICS: Final = tuple(
    metric
    for kind in POSITIONAL_KINDS
    for metric in (
        StageMetric(f"carried_out_rate_{kind}", f"Orders carried out, {kind}", "higher"),
        StageMetric(f"health_removed_{kind}", f"Health removed, {kind}", "higher"),
        StageMetric(f"health_lost_{kind}", f"Health lost, {kind}", "lower"),
        StageMetric(f"fired_against_order_rate_{kind}", f"Hold-fire orders broken, {kind}", "lower"),
        StageMetric(f"hit_rate_{kind}", f"Hit rate, {kind}", "higher"),
        StageMetric(f"hit_rate_in_sight_{kind}", f"Hit rate in sight, {kind}", "higher"),
        StageMetric(f"setups_rejected_{kind}", f"Setups rejected, {kind}", "lower"),
        StageMetric(f"exposed_seconds_{kind}", f"Seconds in sight, {kind}", "lower", " s"),
    )
)
# Each outcome's number, what it is compared with, the margin (for "value" the threshold) and the resolution.
_POSITIONAL_OUTCOMES: Final[tuple[tuple[str, Reference, float, float], ...]] = (
    ("carried_out_rate", "scripted", 0.0, RATE_RESOLUTION),
    ("health_removed", "scripted", 0.0, POSITIONAL_HEALTH_RESOLUTION),
    ("health_lost", "scripted", 0.0, POSITIONAL_HEALTH_RESOLUTION),
    ("fired_against_order_rate", "value", RATE_RESOLUTION, RATE_RESOLUTION),
)
_POSITIONAL_RULES: Final = (
    *(
        rule
        for kind in POSITIONAL_KINDS
        for rule in (
            *(
                ExamRule(
                    f"{name}_{kind}",
                    reference,
                    margin,
                    count_key=f"episodes_{kind}",
                    min_count=MIN_RATE_EPISODES,
                    required=True,
                    resolution=resolution,
                )
                for name, reference, margin, resolution in _POSITIONAL_OUTCOMES
            ),
            ExamRule(f"exposed_seconds_{kind}", "scripted", 0.0, gate=False),
        )
    ),
)
LEVEL0_POSITIONAL: Final = _level0(
    "level0-4-positional-primitives",
    LEVEL0_MOVE_AND_SHOOT.name,
    (*_POSITIONAL_METRICS, _RETURN),
    (*_POSITIONAL_RULES, _RETURN_RULE),
    ("position", "aim", "target"),
    main_metric="carried_out_rate_peek",
    slide=True,
)
# The reward terms that grade an outcome, at every level. A term outside this list grades how the bot played (the
# distance from the scripted route, rounds fired, reload timing, time in the target's sight, a grenade's time on the
# ground, acting like the scripted policy): no stage's reward and no shipped configuration gives one a weight other
# than 0.
OUTCOME_TERMS: Final = (
    # Level 0 (`mapgen.sim.level0env.REWARD_TERMS`): a hit on the target (or the damage it did), reaching the goal,
    # the time taken, a fall, the ordered item picked up, the health the target's rounds took, the view on the point of
    # a turn order, a first round fired against an order not to fire, and a peek or a pie corner carried out.
    "hit",
    "goal",
    "time",
    "fall",
    "pickup_done",
    "on_point",
    "against_order",
    "carried_out",
    # Level 1 (`mapgen.sim.level1trainer.Rewards`): damage dealt to enemies, taken, and dealt to teammates; the goal
    # and the time (scaled by the order's urgency) as at level 0; the ordered grenade gone off in its area.
    "dealt",
    "taken",
    "teammates",
    "urgency_time",
    "utility_done",
    # Level 2 (`mapgen.sim.level2env.RewardWeights`): an objective taken, the round won, a life taken or lost, and an
    # objective kept through its counterattack.
    "objective",
    "win",
    "life",
    "kept",
)
# The reward terms each level-0 sub-stage trains with, by stage name: outcomes only (`OUTCOME_TERMS`). The weights
# are config keys (`mapgen.sim.trainer.TrainConfig`, `reward_<term>`).
STAGE_REWARD_TERMS: Final = {
    LEVEL0_WALK.name: ("goal", "time", "fall"),
    LEVEL0_LADDERS.name: ("goal", "time", "fall"),
    LEVEL0_MOVEMENT.name: ("goal", "time", "fall"),
    LEVEL0_TURN.name: ("on_point", "time"),
    LEVEL0_STATIC_FIRE.name: ("hit", "against_order"),
    LEVEL0_TRACK.name: ("hit",),
    LEVEL0_AIM.name: ("hit", "taken"),
    LEVEL0_MOVE_AND_SHOOT.name: ("hit", "goal", "time", "taken"),
    LEVEL0_POSITIONAL.name: ("hit", "taken", "against_order", "carried_out"),
}

# The terms that grade a tactic rather than an outcome. A run with `Level0Config.orders` has none of them: the
# environment refuses them in its weights, and the shooting stages train on hits and the shot cost only.
TACTIC_TERMS: Final = ("exposed", "bad_reload", "miss_extra")
# The terms that grade an order: a run without `Level0Config.orders` has none.
ORDER_TERMS: Final = ("on_point", "against_order", "carried_out")


def stage_reward_terms(stage: str, orders: bool) -> tuple[str, ...]:
    """The reward terms of the level-0 sub-stage `stage`: with `orders` none grades a tactic (`TACTIC_TERMS`), and
    without them none grades an order (`ORDER_TERMS`)."""
    left_out = TACTIC_TERMS if orders else ORDER_TERMS
    return tuple(t for t in STAGE_REWARD_TERMS[stage] if t not in left_out)


# The aim stage measures the reward its learner earns per round missed in sight (a diagnostic, logged as `aim_skill`):
# the first batch's value is taken whole, and each later batch moves it this share of the way.
AIM_SKILL_SMOOTHING: Final = 0.1
# The positional stage's time cost per second with the urgency switch on, multiplied by each episode's urgency: the
# same base weight as the movement stage's time term.
POSITIONAL_TIME_COST: Final = MOVEMENT_REWARD["time"]
# The grenade sub-stage is examined by the geometry of the throw (`mapgen.sim.grenadeexam`). Its pass rule: on the
# hold-out maps, for each thrown kind (`THROW_GRENADES`) and each geometry (open: the low arc is clear, over: only the
# high arc is clear; both found with the map's collision mesh) the share of throws that go off (a charge: come to lie)
# within `grenadeenv.SUCCESS_RADII` of the target is at least the scripted thrower's and the mean distance of the
# blast to the target is at most its; and the return on the training maps is at least the scripted thrower's. The
# seconds the grenade lies on the ground are shown and gate nothing: a target that has the time runs off, which the
# distance already counts. A bank shot off a wall is left out: a wall drops a grenade at its foot.
# Every kind that a kit can hold and a hand throws, in the order of `grenadeenv.ENTITIES`. C4 and IED are one kind.
THROW_GRENADES: Final = ("frag", "smoke", "flash", "molotov", "incendiary", "bundle", "c4")
THROW_GEOMETRIES: Final = ("open", "over")
THROW_KINDS: Final = tuple(f"{g}_{c}" for g in THROW_GRENADES for c in THROW_GEOMETRIES)
THROW_SUCCESS_MARGIN: Final = 0.0
THROW_ERROR_MARGIN: Final = 0.0
# The smallest difference in the mean distance that matters, in units: the blast's damage falls off over 750 units, so
# this is a hundredth of the damage (as a rate rule's resolution is a hundredth of the episodes).
THROW_ERROR_RESOLUTION: Final = 7.5
# A molotov breaks at its first contact and a charge has no fuse, so neither has seconds on the ground.
NEVER_WAIT: Final = ("molotov", "c4")
_THROW_METRICS: Final = tuple(
    metric
    for kind in THROW_KINDS
    for metric in (
        StageMetric(f"success_{kind}", f"Throws on target, {kind}", "higher"),
        StageMetric(f"error_{kind}", f"Landing error, {kind}", "lower", " units"),
        StageMetric(f"dwell_{kind}", f"Seconds on the ground, {kind}", "lower", " s"),
    )
    if not metric.key.startswith("dwell_") or kind.split("_")[0] not in NEVER_WAIT
)
# A flash and an incendiary fly 1.4 s before their fuse ends, and a high arc comes down after 2.8 s. So the scripted
# thrower's flashes and incendiaries over cover burst 700 to 800 units above the ground, and none is near enough to
# succeed (such a flash still blinds the target for about 0.73 of the longest time). A lower arc over the cover can be.
# A rule against a share of 0 would let everybody pass, so the distance and the return judge these throws.
SCRIPTED_NEVER_SUCCEEDS: Final = ("flash_over", "incendiary_over")
_THROW_RULES: Final = tuple(
    ExamRule(
        f"{name}_{kind}",
        "scripted",
        margin,
        count_key=f"episodes_{kind}",
        min_count=MIN_RATE_EPISODES,
        required=True,
        resolution=resolution,
    )
    for kind in THROW_KINDS
    for name, margin, resolution in (
        ("success", -THROW_SUCCESS_MARGIN, RATE_RESOLUTION),
        ("error", -THROW_ERROR_MARGIN, THROW_ERROR_RESOLUTION),
    )
    if name != "success" or kind not in SCRIPTED_NEVER_SUCCEEDS
)
LEVEL0_GRENADES: Final = _level0(
    "level0-5-grenades",
    LEVEL0_POSITIONAL.name,
    (*_THROW_METRICS, _RETURN),
    (*_THROW_RULES, _RETURN_RULE),
    ("position", "aim"),
    main_metric="error_frag_open",
)

LEVEL0: Final[tuple[StageDeclaration, ...]] = (
    LEVEL0_WALK,
    LEVEL0_LADDERS,
    LEVEL0_MOVEMENT,
    LEVEL0_TURN,
    LEVEL0_STATIC_FIRE,
    LEVEL0_TRACK,
    LEVEL0_AIM,
    LEVEL0_MOVE_AND_SHOOT,
    LEVEL0_POSITIONAL,
    LEVEL0_GRENADES,
)

# Level 1 teaches engaging, taking cover, clearing a room and holding an angle on regions of the stock maps, so
# every level-1 stage has doors, glass, ladders, surfaces, frags, smoke, flash and C4: one input width for all.
# Counterattacks belong to level 2, so they stay off, and so do objectives but the weapon cache: training turns one on
# in a share of the rounds, and the last stage in all of them (`mapgen.sim.level1cache`). Doors use the measured opening
# times.
_LEVEL1_FEATURES: Final = Features(
    respawns=False,
    counterattacks=False,
    objectives="none",
    teammates=False,
    explosives=ExplosiveFeatures(frag=True, smoke=True, launcher=False, fuse_timing=True, c4=True),
    flash=True,
    doors=DoorFeatures(doors=True, glass_blocks=True),
    climbs=ClimbFeatures(ladders=True, surfaces=True),
    slide=True,
    # The dead drop what they carry from the first stage on: a bot that only ever saw live grenades would learn that
    # every grenade on the floor goes off.
    drops=True,
)
_LEVEL1_FIELDS: Final = (
    "position",
    "aim",
    "target",
    "skill",
    "visible_enemies",
    "last_seen",
    "suppression",
    "policy_value",
    "policy_top_actions",
    "policy_entropy",
)


# A level-1 stage is judged on its games against the scripted benchmark at the mid skill setting
# (`level1exam.stage_exam`), by pass rules 1 and 5 of the design: the win rate, and an exchange ratio at least the
# benchmark's own. The bar of the win rate is `level1exam.MIN_WIN_RATE`, which reads this.
LEVEL1_MIN_WIN_RATE: Final = 0.55
_LEVEL1_METRICS: Final = (
    StageMetric("win_rate", "Win rate against the scripted benchmark", "higher"),
    StageMetric("exchange_ratio", "Exchange ratio (kills per death)", "higher"),
)
_LEVEL1_RULES: Final = (
    ExamRule("win_rate", "value", LEVEL1_MIN_WIN_RATE),
    ExamRule("exchange_ratio", "scripted", 0.0),
)


def _level1(name: str, starts_from: str, features: Features) -> StageDeclaration:
    return StageDeclaration(
        CurriculumStage(name, features),
        1,
        _LEVEL1_METRICS,
        _LEVEL1_RULES,
        _LEVEL1_FIELDS,
        starts_from=starts_from,
        main_metric="win_rate",
    )


LEVEL1_1V1: Final = _level1("level1-1-one-v-one", LEVEL0_GRENADES.name, _LEVEL1_FEATURES)
LEVEL1_MANY_V_MANY: Final = _level1("level1-2-many-v-many", LEVEL1_1V1.name, replace(_LEVEL1_FEATURES, teammates=True))
LEVEL1_RESPAWNS: Final = _level1(
    "level1-3-many-v-many-respawns",
    LEVEL1_MANY_V_MANY.name,
    replace(_LEVEL1_FEATURES, teammates=True, respawns=True, training_waves=True, loadout_variety=True),
)

# The respawn stage with fire on: a molotov and an incendiary are explosive kinds, a scripted opponent throws them
# (`Level1Config.scripted_fire`) and one fires its launcher (`Level1Config.scripted_launcher`), and the observation
# carries fire rows when the run's `Level1Config.fire_rows` is on (`mapgen.sim.fire`).
LEVEL1_FIRE: Final = _level1(
    "level1-4-many-v-many-fire",
    LEVEL1_RESPAWNS.name,
    replace(
        _LEVEL1_FEATURES,
        teammates=True,
        respawns=True,
        training_waves=True,
        loadout_variety=True,
        explosives=replace(_LEVEL1_FEATURES.explosives, fire=True, launcher=True),
    ),
)

# The fire stage with a weapon cache in every round (`mapgen.sim.level1cache`): one team must destroy it, the other
# keeps it. Only explosives and fires damage a cache, so the attackers also carry a launcher round.
LEVEL1_CACHE: Final = _level1(
    "level1-5-weapon-cache",
    LEVEL1_FIRE.name,
    replace(LEVEL1_FIRE.stage.features, objectives="cache"),
)

# The cache stage's rules with a charge (C4) in every kit and no other explosive (`mapgen.sim.level1charges`): in half
# of the rounds the charge must destroy a weapon cache, in the others an order names the area where it must explode.
LEVEL1_CHARGES: Final = _level1(CHARGE_STAGE, LEVEL1_CACHE.name, LEVEL1_FIRE.stage.features)

LEVEL1: Final[tuple[StageDeclaration, ...]] = (
    LEVEL1_1V1,
    LEVEL1_MANY_V_MANY,
    LEVEL1_RESPAWNS,
    LEVEL1_FIRE,
    LEVEL1_CACHE,
    LEVEL1_CHARGES,
)

CURRICULUM: Final[tuple[StageDeclaration, ...]] = (*LEVEL0, *LEVEL1)


def curriculum_json(stages: tuple[StageDeclaration, ...] = CURRICULUM) -> dict[str, object]:
    """The curriculum as the trainer writes it to `curriculum.json` of a run folder."""
    return {"schema": 1, "stages": [s.as_json() for s in stages]}
