"""The critics' finding model, its ranking and its JSON document.

A finding is `blocking` (it fails the gate) or `plan` (advice only). Blocking findings carry the number of the
gate item they belong to, so the list ranks in gate order. The document goes through the shared JSON writer, so
the same findings give the same bytes.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from mapgen.analyze.output import dumps

SCHEMA_VERSION = 1
# The list handed to the Builder is cut to this many findings; the rest are only counted.
MAX_FINDINGS = 20
# Plan findings sort after every gate item.
PLAN_ITEM = 99

Severity = Literal["blocking", "plan"]
_SEVERITY_RANK: dict[str, int] = {"blocking": 0, "plan": 1}


@dataclass(frozen=True)
class CriticFinding:
    severity: Severity
    kind: str
    message: str
    spec_ids: tuple[str, ...] = ()
    # Gate item 0-6 for a blocking finding.
    item: int = PLAN_ITEM

    def __post_init__(self) -> None:
        object.__setattr__(self, "spec_ids", tuple(sorted(set(self.spec_ids))))


def rank_key(finding: CriticFinding) -> tuple[int, int, str, str, str]:
    first = finding.spec_ids[0] if finding.spec_ids else ""
    return (_SEVERITY_RANK[finding.severity], finding.item, first, finding.kind, finding.message)


def rank(findings: Sequence[CriticFinding], limit: int = MAX_FINDINGS) -> tuple[list[CriticFinding], int]:
    """The findings in rank order, cut to `limit`, and how many were dropped from the end."""
    ordered = sorted(set(findings), key=rank_key)
    return ordered[:limit], max(0, len(ordered) - limit)


def findings_document(findings: Sequence[CriticFinding], limit: int = MAX_FINDINGS) -> dict[str, Any]:
    kept, dropped = rank(findings, limit)
    return {
        "schema_version": SCHEMA_VERSION,
        "blocking_count": sum(1 for f in kept if f.severity == "blocking"),
        "dropped": dropped,
        "findings": [
            {
                "severity": f.severity,
                "kind": f.kind,
                "message": f.message,
                "spec_ids": list(f.spec_ids),
                "item": None if f.severity == "plan" else f.item,
            }
            for f in kept
        ],
    }


def findings_json(findings: Sequence[CriticFinding], limit: int = MAX_FINDINGS) -> bytes:
    return dumps(findings_document(findings, limit))
