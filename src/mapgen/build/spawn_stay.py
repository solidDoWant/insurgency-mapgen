"""How many defenders are still inside their spawn zone 30 s and 60 s into a round.

The input is the position samples of ``mapgen_telemetry pos`` lines (``mapgen.build.telemetry``), whose time
counts from the start of the round, and the defenders' ``ins_spawnzone`` boxes of the active stage. At each of
``CHECK_SECONDS`` a bot counts when its latest sample at or before that time is inside a box (the faces
belong to the box). Only Insurgent bots count, and a bot with no sample yet is not counted. The measure is meant
for rounds where the attackers stay in their closed spawn and never fire, so nobody hunts the defenders.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

from mapgen.analyze.output import dumps
from mapgen.build.telemetry import Sample
from mapgen.model.bsp_entities import CheckpointEntity
from mapgen.model.mapscript import MapScript

SCHEMA_VERSION: Final = 1
CHECK_SECONDS: Final = (30.0, 60.0)
INSURGENTS: Final = 3

Vec3 = tuple[float, float, float]
Box = tuple[Vec3, Vec3]


def defender_boxes(entities: Sequence[CheckpointEntity], script: MapScript, stage: int) -> list[Box]:
    """The boxes of the defenders' ``ins_spawnzone`` entities for ``stage``; empty when the stage has none."""
    name = script.spawn_zones.get(stage)
    attacking = {"security": 2, "insurgents": 3}.get(script.attacking_team.strip().lower())
    if name is None or attacking is None:
        return []
    return [
        e.bounds
        for e in entities
        if e.classname == "ins_spawnzone"
        and e.bounds is not None
        and e.targetname is not None
        and e.targetname.lower() == name.lower()
        and e.team != attacking
    ]


def _inside(sample: Sample, boxes: Sequence[Box]) -> bool:
    return any(
        all(lo <= value <= hi for lo, value, hi in zip(mins, (sample.x, sample.y, sample.z), maxes, strict=True))
        for mins, maxes in boxes
    )


def measure_round(samples: Sequence[Sample], boxes: Sequence[Box]) -> dict[str, Any]:
    """The count of Insurgent bots inside the boxes at each check time, and how many bots were seen by then."""
    by_bot: dict[int, list[Sample]] = {}
    for sample in samples:
        if sample.team == INSURGENTS:
            by_bot.setdefault(sample.uid, []).append(sample)
    checks = []
    for seconds in CHECK_SECONDS:
        inside = seen = 0
        for _uid, rows in sorted(by_bot.items()):
            known = [r for r in rows if r.t <= seconds]
            if not known:
                continue
            seen += 1
            if _inside(max(known, key=lambda r: r.t), boxes):
                inside += 1
        checks.append({"seconds": seconds, "bots_seen": seen, "bots_in_zone": inside})
    return {"checks": checks}


def measure_map(rounds: Sequence[Sequence[Sample]], boxes: Sequence[Box], stage: int) -> dict[str, Any]:
    """One entry per round, and per check time the counts summed and averaged over the rounds."""
    per_round = [measure_round(r, boxes) for r in rounds]
    summary = []
    for index, seconds in enumerate(CHECK_SECONDS):
        counts = [r["checks"][index]["bots_in_zone"] for r in per_round]
        summary.append(
            {
                "seconds": seconds,
                "bots_in_zone_total": sum(counts),
                "bots_in_zone_mean": round(sum(counts) / len(counts), 4) if counts else None,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "stage": stage,
        "zone_boxes": len(boxes),
        "rounds": per_round,
        "summary": summary,
    }


def measure_json(rounds: Sequence[Sequence[Sample]], boxes: Sequence[Box], stage: int) -> str:
    return dumps(measure_map(rounds, boxes, stage)).decode("utf-8")
