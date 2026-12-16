"""The one median and the one quantile: both give None for no values."""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Sequence


def median(values: Iterable[float]) -> float | None:
    """The median of `values` (the mean of the two middle ones for an even count), or None for no values."""
    items = list(values)
    return statistics.median(items) if items else None


def quantile(values: Sequence[float], q: float) -> float | None:
    """The `q`-quantile (0 to 1) of `values` by linear interpolation (numpy), or None for no values."""
    import numpy as np  # noqa: PLC0415  # the build image imports `median` without numpy installed

    return float(np.quantile(np.asarray(values, dtype=np.float64), q)) if len(values) else None
