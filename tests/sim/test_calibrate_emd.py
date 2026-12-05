"""The report's 2D earth mover's distance: exact, fast and bounded in memory on large grids."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import threading
import time
from typing import Any

import numpy as np
import pytest
from scipy.stats import wasserstein_distance_nd

import mapgen.sim.calibrate as calibrate_module
from mapgen.analyze.output import dumps
from mapgen.sim.calibrate import CELL, Distributions, MapDistances, _emd_2d, emd, emd_job_bytes, measure_distances


def _cells(rng: np.random.Generator, n: int, side: int) -> dict[tuple[int, int], int]:
    out: dict[tuple[int, int], int] = {}
    while len(out) < n:
        out[(int(rng.integers(0, side)), int(rng.integers(0, side)))] = int(rng.integers(1, 40))
    return dict(sorted(out.items()))


def _dist(occ: dict[tuple[int, int], int], kills: dict[tuple[int, int], int]) -> Distributions:
    return Distributions(occ, kills, (1.0, 2.0, 5.0), (3.0, 4.0))


@pytest.mark.parametrize("seed", range(4))
def test_2d_emd_equals_scipy_exact_solution(seed: int) -> None:
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 1000, (40 + seed * 7, 2))
    b = rng.uniform(0, 1000, (55, 2))
    wa, wb = rng.integers(1, 30, len(a)).astype(float), rng.integers(1, 30, len(b)).astype(float)
    assert _emd_2d(a, b, wa, wb) == pytest.approx(float(wasserstein_distance_nd(a, b, wa, wb)), rel=1e-9)
    assert _emd_2d(a, b) == pytest.approx(float(wasserstein_distance_nd(a, b)), rel=1e-9)


def test_2d_emd_of_one_empty_side() -> None:
    pts = np.zeros((2, 2))
    assert _emd_2d(pts[:0], pts[:0]) == 0.0
    assert _emd_2d(pts, pts[:0]) is None


def test_emd_of_distributions_equals_scipy() -> None:
    rng = np.random.default_rng(7)
    a = _dist(_cells(rng, 60, 30), _cells(rng, 20, 30))
    b = _dist(_cells(rng, 70, 30), _cells(rng, 25, 30))
    expected = float(
        wasserstein_distance_nd(
            (np.array(list(a.occupancy), dtype=float) + 0.5) * CELL,
            (np.array(list(b.occupancy), dtype=float) + 0.5) * CELL,
            np.array(list(a.occupancy.values()), dtype=float),
            np.array(list(b.occupancy.values()), dtype=float),
        )
    )
    assert emd(a, b)["occupancy"] == pytest.approx(expected, rel=1e-9)


def _maps() -> dict[str, MapDistances]:
    rng = np.random.default_rng(3)
    return {
        name: MapDistances(
            _dist(_cells(rng, 50, 30), _cells(rng, 20, 30)),
            _dist(_cells(rng, 60, 30), _cells(rng, 25, 30)),
            _dist(_cells(rng, 10, 8), _cells(rng, 5, 8)) if name != "c" else None,
            _dist(_cells(rng, 12, 8), _cells(rng, 6, 8)) if name != "c" else None,
        )
        for name in ("b", "a", "c")
    }


def _run(monkeypatch: pytest.MonkeyPatch, budget: int, cores: int = 8) -> tuple[bytes, int]:
    """The distances of three maps and the most 2D solves seen running at the same moment."""
    real = calibrate_module._emd_2d
    lock = threading.Lock()
    state = {"now": 0, "most": 0}

    def watched(*args: Any) -> float | None:
        with lock:
            state["now"] += 1
            state["most"] = max(state["most"], state["now"])
        time.sleep(0.05)
        try:
            return real(*args)
        finally:
            with lock:
                state["now"] -= 1

    monkeypatch.setattr(calibrate_module, "_emd_2d", watched)
    result = measure_distances(_maps(), budget=budget, cores=cores)
    return dumps({"report": result[0], "fit": result[1]}), state["most"]


def test_one_job_budget_solves_one_at_a_time_and_a_larger_budget_side_by_side(monkeypatch: pytest.MonkeyPatch) -> None:
    biggest = emd_job_bytes(len(_maps()["a"].engine.occupancy), len(_maps()["a"].simulated.occupancy))
    one, one_most = _run(monkeypatch, biggest)
    many, many_most = _run(monkeypatch, 100 * biggest)
    assert one_most == 1
    assert many_most > 1
    assert one == many


def test_one_core_solves_one_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _run(monkeypatch, 10**12, cores=1)[1] == 1


def test_maps_are_removed_once_measured() -> None:
    maps = _maps()
    report, fit = measure_distances(maps, budget=10**12, cores=2)
    assert maps == {}
    assert sorted(report) == ["a", "b", "c"]
    assert sorted(fit) == ["a", "b"]


def test_large_grids_finish_within_a_bound() -> None:
    """900 cells each side: the linear program of scipy takes over a minute and a gigabyte here."""
    code = textwrap.dedent(
        """
        import json, resource, time
        import numpy as np
        from mapgen.sim.calibrate import _emd_2d
        rng = np.random.default_rng(1)
        a = rng.integers(0, 45, (900, 2)).astype(float) * 64
        b = rng.integers(0, 45, (900, 2)).astype(float) * 64
        wa, wb = rng.integers(1, 50, 900).astype(float), rng.integers(1, 50, 900).astype(float)
        t = time.monotonic()
        _emd_2d(a, b, wa, wb)
        print(json.dumps([time.monotonic() - t, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss]))
        """
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    seconds, peak_kib = (float(x) for x in out.strip("[]\n").split(","))
    assert seconds < 10
    assert peak_kib / 1024 < 700
