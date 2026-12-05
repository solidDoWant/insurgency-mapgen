"""The report's 2D earth mover's distance: exact, fast and bounded in memory on large grids."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import numpy as np
import pytest
from scipy.stats import wasserstein_distance_nd

from mapgen.sim.calibrate import CELL, Distributions, _emd_2d, emd, emd_job_bytes, emd_workers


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


def test_parallel_emd_gives_the_serial_values() -> None:
    rng = np.random.default_rng(7)
    a = _dist(_cells(rng, 60, 30), _cells(rng, 20, 30))
    b = _dist(_cells(rng, 70, 30), _cells(rng, 25, 30))
    assert emd(a, b, workers=2) == emd(a, b, workers=1)
    assert emd(a, b)["occupancy"] == pytest.approx(
        float(
            wasserstein_distance_nd(
                (np.array(list(a.occupancy), dtype=float) + 0.5) * CELL,
                (np.array(list(b.occupancy), dtype=float) + 0.5) * CELL,
                np.array(list(a.occupancy.values()), dtype=float),
                np.array(list(b.occupancy.values()), dtype=float),
            )
        ),
        rel=1e-9,
    )


def test_workers_follow_the_memory_budget() -> None:
    d = _dist({(i, 0): 1 for i in range(100)}, {(i, 0): 1 for i in range(50)})
    need = emd_job_bytes(100, 100) + emd_job_bytes(50, 50)
    assert emd_workers(d, d, need, cores=8) == 2
    assert emd_workers(d, d, need - 1, cores=8) == 1
    assert emd_workers(d, d, need, cores=1) == 1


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
