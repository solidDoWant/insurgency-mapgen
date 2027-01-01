"""Pure-Python staged BPTT ``chunk_len`` curriculum schedule parsing and resolution.

This module intentionally avoids importing JAX so CLI ``--dry-run`` plan construction
stays lightweight and CPU-safe.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class StagedBpttStage:
    """One phase of a staged BPTT ``chunk_len`` curriculum schedule."""

    chunk_len: int
    fraction: float


def parse_staged_bptt_chunks(raw: str | None) -> tuple[StagedBpttStage, ...]:
    """Parse a staged BPTT schedule like ``"32:0.8,128:0.2"`` into normalized stages.

    Returns an empty tuple when ``raw`` is ``None``, blank, or ``"none"`` (case-insensitive),
    disabling staged chunking so the trainer uses a single full chunk length.
    Each comma-separated entry has the form ``<chunk_len>:<fraction>`` with positive integer
    ``chunk_len`` and finite positive ``fraction``. Fractions are normalized to sum to 1.0.
    """
    if raw is None or not raw.strip() or raw.strip().lower() == "none":
        return ()
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        return ()
    parsed: list[tuple[int, float]] = []
    for part in parts:
        if ":" not in part:
            raise ValueError(
                f"Invalid --staged-bptt-chunks entry {part!r}; "
                "expected '<chunk_len>:<fraction>' (e.g. '32:0.8,128:0.2')"
            )
        chunk_s, frac_s = part.split(":", 1)
        try:
            chunk_len = int(chunk_s.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid chunk_len {chunk_s!r} in --staged-bptt-chunks entry {part!r}") from exc
        try:
            frac = float(frac_s.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid fraction {frac_s!r} in --staged-bptt-chunks entry {part!r}") from exc
        if chunk_len < 1:
            raise ValueError(f"Staged BPTT chunk_len must be >= 1, got {chunk_len}")
        if not math.isfinite(frac) or frac <= 0.0:
            raise ValueError(f"Staged BPTT fraction must be finite and > 0.0, got {frac}")
        parsed.append((chunk_len, frac))
    total = sum(frac for _, frac in parsed)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"Staged BPTT fractions must have positive finite sum, got {total}")
    return tuple(StagedBpttStage(chunk_len=c, fraction=f / total) for c, f in parsed)


def resolve_staged_bptt_chunk_len(
    stages: Sequence[StagedBpttStage],
    *,
    pass_index: int,
    total_passes: int,
    horizon: int,
) -> int | None:
    """Resolve the active BPTT ``chunk_len`` for 0-based ``pass_index`` out of ``total_passes``.

    Returns ``None`` when ``stages`` is empty so the trainer uses its default chunk length.
    Raises :class:`ValueError` if the resolved ``chunk_len`` does not divide ``horizon``.
    """
    if not stages:
        return None
    if total_passes < 1:
        raise ValueError(f"total_passes must be >= 1, got {total_passes}")
    if pass_index < 0 or pass_index >= total_passes:
        raise ValueError(f"pass_index must be in [0, {total_passes}), got {pass_index}")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    progress = pass_index / total_passes
    cum = 0.0
    chosen = stages[-1].chunk_len
    for stage in stages:
        cum += stage.fraction
        if progress < cum - 1e-12:
            chosen = stage.chunk_len
            break
    if horizon % chosen != 0:
        raise ValueError(f"Staged BPTT chunk_len ({chosen}) must divide horizon ({horizon})")
    return chosen


def resolve_staged_bptt_schedule_for_passes(
    raw: str | None,
    *,
    passes: int,
    horizons: Sequence[int],
) -> list[int | None]:
    """Parse ``raw`` and resolve per-pass ``chunk_len`` values across ``passes``."""
    stages = parse_staged_bptt_chunks(raw)
    if not stages:
        return [None] * passes
    if len(horizons) != passes:
        raise ValueError(f"horizons length ({len(horizons)}) must match passes ({passes})")
    return [
        resolve_staged_bptt_chunk_len(stages, pass_index=idx, total_passes=passes, horizon=int(horizons[idx]))
        for idx in range(passes)
    ]
