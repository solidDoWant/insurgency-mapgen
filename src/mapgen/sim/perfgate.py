"""The perf gate: whether the measured rates of the sim benchmarks may merge.

A rate fails when it is below its budget, or more than `MAX_DROP` below master's rate. Master's rate is the median
of the last `HISTORY_LENGTH` master runs, kept in a JSON file in the CI cache. A benchmark with no budget is held to
the master comparison alone, and one with no master rate yet is held to its budget alone. The decision is a pure
function of its inputs, so tests build the rates in code.
"""

from __future__ import annotations

import json
import os
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

MAX_DROP: Final = 0.25
HISTORY_LENGTH: Final = 5
HISTORY_SCHEMA_VERSION: Final = 1
BUDGET_SCHEMA_VERSION: Final = 1


class PerfGateError(ValueError):
    """A budget or history file is malformed."""


@dataclass(frozen=True)
class Verdict:
    name: str
    rate: float
    budget: float | None
    master: float | None
    failures: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.failures


def median(values: Sequence[float]) -> float:
    if not values:
        raise PerfGateError("no values to take the median of")
    return float(statistics.median(values))


def master_rate(history: Sequence[float]) -> float | None:
    """The median of the last `HISTORY_LENGTH` saved rates, or None when there are none."""
    recent = list(history)[-HISTORY_LENGTH:]
    return median(recent) if recent else None


def decide(
    rates: Mapping[str, float], budgets: Mapping[str, float], history: Mapping[str, Sequence[float]]
) -> list[Verdict]:
    """One verdict per benchmark, in name order. Exactly the budget, and exactly `MAX_DROP` below master, pass."""
    verdicts = []
    for name in sorted(rates):
        rate = rates[name]
        budget = budgets.get(name)
        master = master_rate(history.get(name, ()))
        failures = []
        if budget is not None and rate < budget:
            failures.append(f"{name}: {rate:.4g} is below its budget of {budget:.4g}")
        if master is not None and rate < master * (1.0 - MAX_DROP):
            drop = 100.0 * (1.0 - rate / master)
            failures.append(
                f"{name}: {rate:.4g} is {drop:.0f}% below master's {master:.4g}; the limit is {MAX_DROP:.0%}"
            )
        verdicts.append(Verdict(name, rate, budget, master, tuple(failures)))
    return verdicts


def record(history: Mapping[str, Sequence[float]], rates: Mapping[str, float]) -> dict[str, list[float]]:
    """The history with this master run's rates added, cut to the last `HISTORY_LENGTH` of each benchmark."""
    merged = {name: list(values) for name, values in history.items()}
    for name, rate in rates.items():
        merged[name] = [*merged.get(name, []), rate][-HISTORY_LENGTH:]
    return merged


def load_budgets(path: Path) -> dict[str, float]:
    """The budgets by benchmark name; a missing file or a benchmark absent from it means no budget."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or data.get("schema_version") != BUDGET_SCHEMA_VERSION:
        raise PerfGateError(f"{path}: expected an object with schema_version {BUDGET_SCHEMA_VERSION}")
    budgets = data.get("budgets", {})
    if not isinstance(budgets, dict) or not all(
        isinstance(v, int | float) and not isinstance(v, bool) and v > 0 for v in budgets.values()
    ):
        raise PerfGateError(f"{path}: budgets must map names to positive numbers")
    return {str(k): float(v) for k, v in budgets.items()}


def load_history(path: Path) -> dict[str, list[float]]:
    """The saved master rates; a missing or unreadable file is no history."""
    try:
        data = json.loads(path.read_text())
        return {str(k): [float(x) for x in v] for k, v in data["rates"].items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def save_history(path: Path, history: Mapping[str, Sequence[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {"schema_version": HISTORY_SCHEMA_VERSION, "rates": {k: list(v) for k, v in sorted(history.items())}}
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(document, indent=1, sort_keys=True))
    temporary.replace(path)
