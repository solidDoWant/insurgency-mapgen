"""How soon each bot first moves in a round, and which bots stay idle.

The input is the position samples of ``mapgen_telemetry pos`` lines (``mapgen.build.telemetry``). A bot has
moved once a sample lies at least ``MOVE_DISTANCE`` units (horizontal and vertical together) from its first
sample. Its time to first move counts from that first sample. A bot is idle when it has not moved within
``IDLE_SECONDS`` of its first sample, provided the log covers that long.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any, Final

from mapgen.build.telemetry import Sample

SCHEMA_VERSION: Final = 1
MOVE_DISTANCE: Final = 64.0
IDLE_SECONDS: Final = 30.0


def measure(samples: Sequence[Sample]) -> dict[str, Any]:
    """Per bot (by user ID) the time to first move, and the fraction of bots that stay idle.

    ``time_to_first_move`` is ``None`` for a bot that never moved. ``idle`` is true when the bot moved after
    more than ``IDLE_SECONDS``, or never moved although it was seen for more than ``IDLE_SECONDS``. A bot
    seen for less than that, and not moved, is ``unknown`` and out of the fraction.
    """
    by_bot: dict[int, list[Sample]] = {}
    for sample in samples:
        by_bot.setdefault(sample.uid, []).append(sample)
    bots = []
    for uid, rows in sorted(by_bot.items()):
        rows.sort(key=lambda s: s.t)
        first = rows[0]
        moved = next(
            (r for r in rows if math.dist((r.x, r.y, r.z), (first.x, first.y, first.z)) >= MOVE_DISTANCE),
            None,
        )
        seen = rows[-1].t - first.t
        if moved is not None:
            delay: float | None = round(moved.t - first.t, 2)
            state = "idle" if delay is not None and delay > IDLE_SECONDS else "moving"
        else:
            delay = None
            state = "idle" if seen > IDLE_SECONDS else "unknown"
        bots.append(
            {
                "bot": uid,
                "team": first.team,
                "time_to_first_move": delay,
                "seen_seconds": round(seen, 2),
                "state": state,
            }
        )
    judged = [b for b in bots if b["state"] != "unknown"]
    idle = [b for b in judged if b["state"] == "idle"]
    return {
        "schema_version": SCHEMA_VERSION,
        "move_distance": MOVE_DISTANCE,
        "idle_seconds": IDLE_SECONDS,
        "bots": bots,
        "judged_bots": len(judged),
        "idle_bots": len(idle),
        "idle_fraction": round(len(idle) / len(judged), 4) if judged else None,
    }


def measure_json(samples: Sequence[Sample]) -> str:
    return json.dumps(measure(samples), indent=2, sort_keys=True) + "\n"
