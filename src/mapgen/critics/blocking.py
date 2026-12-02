"""The blocking critics: exactly the items of the gate, and nothing more.

Item 0 brief conformance (checked at lint time, no build), 1 lint errors, 2 compile errors, leaks and
nav or map-load failures, 3 validation findings, 4 the objective check, 5 no kills or a pooled stuck rate over
the limit. Reaching or completing any stage is not blocking: the official maps' bots take the first objective in
only 1 of 9 baseline rounds. Missing telemetry is reported as such (a plan finding), never guessed. Stages that no
round reached are plan findings too.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from mapgen.build import gate
from mapgen.build import validate as validation
from mapgen.build.models import BuildSummary
from mapgen.critics.finding import CriticFinding
from mapgen.generate.brief import SIZE_LIMITS, Brief
from mapgen.spec import lint
from mapgen.spec.model import Area, Spec
from mapgen.spec.model import Finding as SpecFinding

# Elements within this many units of a stuck cluster are named by the stuck-rate finding.
STUCK_RADIUS = 256

# Footprints (x then y extent, in units, rounded) of the nav meshes of the 13 official maps, for calibrating
# SIZE_LIMITS. Every official map is larger than the limits; only the operator changes the limits.
CORPUS_FOOTPRINTS: dict[str, tuple[int, int]] = {
    "buhriz_coop": (11825, 16800),
    "contact_coop": (7300, 8525),
    "district_coop": (11925, 8425),
    "drycanal_coop": (11450, 10850),
    "embassy_coop": (7225, 9850),
    "heights_coop": (6850, 12275),
    "market_coop": (10850, 7950),
    "ministry_coop": (10250, 5225),
    "revolt_coop": (9900, 6200),
    "siege_coop": (6100, 6796),
    "sinjar_coop": (12350, 7950),
    "tell_coop": (10525, 9825),
    "verticality_coop": (10750, 4250),
}

Point = tuple[float, float, float]


@dataclass(frozen=True)
class BuildEvidence:
    """What a revision produced. Every part is optional: a part that was not produced adds no finding."""

    spec: Spec | None = None
    lint_findings: Sequence[SpecFinding] = ()
    summary: BuildSummary | None = None
    # Spec IDs that the compile log's faults map to (`compile_log.spec_ids_of_faults`).
    compile_spec_ids: Sequence[str] = ()
    validation_findings: Sequence[validation.Finding] = ()
    # Stuck clusters of the bot rounds, from the bot-log ingest.
    stuck_clusters: Sequence[Point] = field(default_factory=tuple)
    baselines: Sequence[Mapping[str, Any]] = ()


def _blocking(item: int, kind: str, message: str, ids: Sequence[str] = ()) -> CriticFinding:
    return CriticFinding("blocking", kind, message, tuple(ids), item)


def brief_conformance(brief: Brief, spec: Spec) -> list[CriticFinding]:
    found: list[CriticFinding] = []
    stage_ids = [s.id for s in spec.stages]
    if len(spec.stages) != brief.stages:
        found.append(
            _blocking(
                0,
                "brief_stage_count",
                f"the brief asks for {brief.stages} stages, the spec has {len(spec.stages)}",
                stage_ids,
            )
        )
    for want, stage in zip(brief.objectives, spec.stages, strict=False):
        if stage.objective is not None and stage.objective.kind != want:
            found.append(
                _blocking(
                    0,
                    "brief_objective_kind",
                    f"stage {stage.id} has a {stage.objective.kind}, the brief asks for a {want}",
                    [stage.id],
                )
            )
    limit = SIZE_LIMITS[brief.size]
    for axis, name in ((0, "x"), (1, "y")):
        if not spec.areas:
            break
        low = min(a.min[axis] for a in spec.areas)
        high = max(a.min[axis] + a.size[axis] for a in spec.areas)
        if high - low > limit:
            edge = [a.id for a in spec.areas if a.min[axis] == low or a.min[axis] + a.size[axis] == high]
            found.append(
                _blocking(
                    0,
                    "brief_size",
                    f"the areas span {high - low} units on {name}, the {brief.size} size class allows {limit}",
                    edge,
                )
            )
    return found


def _lint(findings: Sequence[SpecFinding]) -> list[CriticFinding]:
    return [_blocking(1, f"lint_{f.code}", f.message, f.ids) for f in findings]


def _build_failure(summary: BuildSummary, fault_ids: Sequence[str]) -> list[CriticFinding]:
    if summary.failure is None:
        return []
    detail = "; ".join(summary.errors[:3])
    if summary.failure in ("compile_error", "leak"):
        return [_blocking(2, summary.failure, f"the map did not build ({summary.failure}): {detail}", fault_ids)]
    if summary.failure in ("nav_failed", "map_load_failed"):
        return [_blocking(2, summary.failure, f"the build failed ({summary.failure}): {detail}")]
    if summary.failure == "objective_check_failed":
        # The objective check's own finding (item 4) carries the result.
        return []
    if summary.failure == "bot_round_failed":
        return [_blocking(5, "bot_round_failed", f"the bot rounds failed: {detail}")]
    raise gate.GateError(f"the build ended with {summary.failure}, which is not a map result")


def _validation(findings: Sequence[validation.Finding]) -> list[CriticFinding]:
    return [_blocking(3, f"validation_{f.code}", f.message, f.spec_ids) for f in findings]


def _objective_ids(spec: Spec | None, stage_id: str) -> list[str]:
    ids = [stage_id]
    stage = next((s for s in (spec.stages if spec else ()) if s.id == stage_id), None)
    if spec is not None and stage is not None:
        area = lint.objective_area(spec, stage)
        ids += [area.id] if area else []
        ids += [s.area for s in (stage.attackers, stage.defenders) if s is not None]
    return ids


def _objective_check(summary: BuildSummary, spec: Spec | None) -> list[CriticFinding]:
    check = summary.objective_check
    if check is None or check.passed:
        return []
    found: list[CriticFinding] = []
    for stage in check.stages:
        if stage.not_attempted == "earlier_stage_failed":
            continue
        if stage.not_attempted is not None:
            message = f"stage {stage.stage}: the check never tried it ({stage.not_attempted})"
        elif not stage.objective_done:
            message = f"stage {stage.stage}: the objective did not complete"
        elif stage.spawns_moved is False:
            message = f"stage {stage.stage}: the spawns did not move"
        else:
            continue
        found.append(_blocking(4, "objective_check_failed", message, _objective_ids(spec, stage.stage)))
    if not found:
        found.append(_blocking(4, "objective_check_failed", "the objective check did not pass"))
    return found


def _near(area: Area, point: Point, radius: float) -> bool:
    dx = max(area.min[0] - point[0], 0, point[0] - (area.min[0] + area.size[0]))
    dy = max(area.min[1] - point[1], 0, point[1] - (area.min[1] + area.size[1]))
    dz = max(area.min[2] - point[2], 0, point[2] - (area.min[2] + area.size[2]))
    return math.sqrt(dx * dx + dy * dy + dz * dz) <= radius


def _first_stage_ids(spec: Spec | None) -> list[str]:
    if spec is None or not spec.stages:
        return []
    return _objective_ids(spec, spec.stages[0].id)


def _rounds(summary: BuildSummary, evidence: BuildEvidence) -> list[CriticFinding]:
    if not summary.rounds:
        return []
    document = asdict(summary)
    result = gate.check(document, evidence.baselines)
    found: list[CriticFinding] = []
    if result.kills == 0:
        found.append(
            _blocking(5, "no_kills", "no bot got a kill in any of the rounds", _first_stage_ids(evidence.spec))
        )
    if result.rate > result.limit:
        if evidence.spec is None:
            ids: list[str] = []
        elif evidence.stuck_clusters:
            ids = [a.id for a in evidence.spec.areas if any(_near(a, p, STUCK_RADIUS) for p in evidence.stuck_clusters)]
        else:
            ids = [a.id for a in evidence.spec.areas]
        found.append(
            _blocking(
                5,
                "stuck_rate",
                f"the pooled stuck rate is {result.rate:.3f} per bot-minute, the limit is {result.limit:.3f}",
                ids,
            )
        )
    return found


def _stages_reached(summary: BuildSummary) -> list[int | None]:
    return [getattr(r, "stages_reached", None) for r in summary.rounds]


def _telemetry(summary: BuildSummary, spec: Spec | None) -> list[CriticFinding]:
    if not summary.rounds:
        return []
    reached = _stages_reached(summary)
    known = [n for n in reached if n is not None]
    if not known:
        return [
            CriticFinding(
                "plan",
                "telemetry_missing",
                "the build has no stages_reached telemetry, so the stages the bots reached cannot be checked",
                tuple(_first_stage_ids(spec)),
            )
        ]
    found: list[CriticFinding] = []
    if spec is not None:
        for index, stage in enumerate(spec.stages[1:], start=2):
            if max(known) < index:
                found.append(
                    CriticFinding(
                        "plan", "stage_not_reached", f"the bots reached stage {stage.id} in no round", (stage.id,)
                    )
                )
    return found


def blocking_findings(brief: Brief, evidence: BuildEvidence) -> list[CriticFinding]:
    """All findings (blocking, plus the non-blocking stage-reach ones) for one revision, unranked."""
    found: list[CriticFinding] = []
    if evidence.spec is not None:
        found += brief_conformance(brief, evidence.spec)
    found += _lint(evidence.lint_findings)
    summary = evidence.summary
    if summary is not None:
        found += _build_failure(summary, evidence.compile_spec_ids)
    found += _validation(evidence.validation_findings)
    if summary is not None:
        found += _objective_check(summary, evidence.spec)
        found += _rounds(summary, evidence)
        found += _telemetry(summary, evidence.spec)
    return found
