"""A map whose later stages the stock nav makes unreachable is compared only up to them."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from mapgen.sim.calibrate import PARAMETERS, MapInput, load_engine_runs, simulate
from mapgen.sim.map import SimObjective, visibility_matrix
from mapgen_trace.record import RoundRecord
from tests.sim.support import OPEN_AIR, with_rays_like_nav
from tests.sim.test_scripted import two_route_map

KILL = '"a<1><[U:1:1]><#Team_Security>" killed "b<2><BOT><#Team_Insurgent>" with "m4a1" at ({x}, 100, 0)'


def _write(root: Path, name: str) -> None:
    """One round of three stages: two captures at 20 s and 40 s, then 20 s stuck on the third; kills at 10 s and
    50 s."""
    folder = root / name / "run-1"
    folder.mkdir(parents=True)
    rows = [{"area": None, "t": 5.0 * k, "team": 2, "uid": 1, "x": 10 * k, "y": 100, "z": 0} for k in range(12)]
    (folder / "telemetry-1.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    log = [
        "L 12/02/2026 - 10:00:00: mapgen_telemetry pos uid=1 t=0.0",
        f"L 12/02/2026 - 10:00:10: {KILL.format(x=310)}",
        f"L 12/02/2026 - 10:00:50: {KILL.format(x=350)}",
        "L 12/02/2026 - 10:01:00: mapgen_telemetry pos uid=1 t=60.0",
    ]
    (folder / "server-logs.log").write_text("\n".join(log) + "\n")
    captures = [{"stage": 0, "t": 20.0}, {"stage": 1, "t": 40.0}]
    (folder / "summary.json").write_text(json.dumps({"rounds": [{"minutes": 1.0, "captures": captures}]}))


def test_verticality_rounds_are_compared_only_until_its_unreachable_stage_starts(tmp_path: Path) -> None:
    _write(tmp_path, "verticality_coop")
    _write(tmp_path, "market_coop")

    cut = load_engine_runs(tmp_path, "verticality_coop", 3)[0][0].rounds[0]
    whole = load_engine_runs(tmp_path, "market_coop", 3)[0][0].rounds[0]

    assert whole.objective_seconds == (20.0, 20.0)
    assert whole.censored_seconds == 20.0  # the round's 60 s less the last capture
    assert len(whole.cells) == 12
    assert whole.kills == ((310.0, 100.0), (350.0, 100.0))
    assert cut.objective_seconds == (20.0, 20.0)
    assert cut.censored_seconds is None
    assert len(cut.cells) == 9  # the samples at 0 s to 40 s
    assert cut.kills == ((310.0, 100.0),)


def test_simulated_verticality_rounds_are_cut_where_its_unreachable_stage_starts() -> None:
    """Three stages: the first two are taken in the attackers' spawn, the third is held by the defenders, who see
    every area, so the fight of a round happens in the third stage."""
    sim = two_route_map()
    ids = [a.id for a in sim.areas]
    sim = with_rays_like_nav(replace(sim, visibility=visibility_matrix(ids, dict.fromkeys(ids, ids))))
    home = SimObjective("capture_zone", (50.0, 100.0, 0.0), (1,))
    first = sim.stages[0]
    sim = replace(
        sim, stages=(replace(first, objective=home), replace(first, index=1, objective=home), replace(first, index=2))
    )
    vector = [(low + high) / 2 for _, low, high in PARAMETERS]

    def play(name: str) -> list[RoundRecord]:
        return simulate(MapInput(name, replace(sim, map_name=name), OPEN_AIR, (), 2, 2), vector, rounds=4, seed=12)

    whole, cut = play("market_coop"), play("verticality_coop")

    assert any(len(w.objective_seconds) == 2 and len(c.kills) < len(w.kills) for w, c in zip(whole, cut, strict=True))
    for w, c in zip(whole, cut, strict=True):
        assert c.objective_seconds == w.objective_seconds[:2]
        assert c.censored_seconds is None or len(w.objective_seconds) < 2
        assert len(c.cells) < len(w.cells) if len(w.objective_seconds) >= 2 else len(c.cells) == len(w.cells)
        assert set(c.kills) <= set(w.kills)
