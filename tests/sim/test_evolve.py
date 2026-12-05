"""Adversarial co-evolution on a map built in code, with a tiny population and few generations."""

from __future__ import annotations

import json
from dataclasses import fields, replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from mapgen.sim import evolve, limits
from mapgen.sim.skill_params import BOUNDS, SkillParams
from tests.sim.support import OPEN_AIR
from tests.sim.test_scripted import two_route_map

SETTINGS = evolve.EvolveSettings(
    seed=3, population=5, generations=2, opponents=1, rounds=1, side_size=2, time_limit=15.0
)


@cache
def run(settings: evolve.EvolveSettings = SETTINGS) -> dict[str, Any]:
    return evolve.evolve([evolve.EvolveMap("two_routes", two_route_map(), OPEN_AIR)], settings)


def test_the_same_seed_gives_byte_identical_archive_and_hall_of_fame(tmp_path: Path) -> None:
    small = replace(SETTINGS, generations=1)
    first = evolve.write_documents(run(small), tmp_path / "a")
    second = evolve.write_documents(run.__wrapped__(small), tmp_path / "b")
    for one, two in zip(first, second, strict=True):
        assert one.read_bytes() == two.read_bytes()
    other = evolve.write_documents(run(replace(small, seed=4)), tmp_path / "c")
    assert other[0].read_bytes() != first[0].read_bytes()


def test_the_hall_of_fame_keeps_each_generations_champion_and_the_archive_one_genome_per_cell() -> None:
    documents = run()
    champions = documents["hall_of_fame"]["champions"]
    for side in ("attackers", "defenders"):
        assert [c["generation"] for c in champions[side]] == [1, 2]
        cells = documents["archive"]["cells"][side]
        keys = [c["cell"] for c in cells]
        assert keys
        assert len(keys) == len(set(keys))
        assert all(
            c["cell"]
            == evolve.cell_key(
                evolve.ATTACK if side == "attackers" else evolve.DEFEND,
                [c["genome"][n] for n in evolve.names(evolve.ATTACK if side == "attackers" else evolve.DEFEND)],
            )
            for c in cells
        )
    assert documents["archive"]["schema"] == {"name": "sim-evolve-archive", "version": 1}


def test_the_hall_of_fame_is_a_fifth_of_the_opponents_and_never_empty_once_it_has_champions() -> None:
    current = np.zeros((5, 2))
    hall = [np.full(2, 9.0)]
    rng = np.random.default_rng(0)
    picked = evolve._sample(rng, current, hall, 5)
    assert sum(1 for p in picked if p[0] == 9.0) == 1
    assert all(p[0] == 0.0 for p in evolve._sample(rng, current, [], 5))


def test_the_style_cell_bins_follow_the_edges() -> None:
    base = evolve.default_vector(evolve.ATTACK)
    names = evolve.names(evolve.ATTACK)

    def cell(**values: float) -> tuple[str, str, str]:
        vector = base.copy()
        for k, v in values.items():
            vector[names.index(k)] = v
        return evolve.style(evolve.ATTACK, vector)

    assert cell(spread=0.32, aggression=0.33, group_size=2.4) == ("low", "mid", "low")
    assert cell(spread=0.66, aggression=0.67, group_size=4.4) == ("mid", "high", "mid")
    assert cell(spread=0.9, aggression=0.9, group_size=4.5)[2] == "high"


def test_no_genome_reaches_a_human_likeness_limit() -> None:
    before = (limits.MAX_SPEED, limits.MAX_CROUCH_SPEED, limits.MIN_REACTION, limits.AIM_ERROR_DEG, limits.SHARE_DELAY)
    documents = run()
    assert before == (
        limits.MAX_SPEED,
        limits.MAX_CROUCH_SPEED,
        limits.MIN_REACTION,
        limits.AIM_ERROR_DEG,
        limits.SHARE_DELAY,
    )
    for side in (evolve.ATTACK, evolve.DEFEND):
        # the genome has only commander and skill parameters, each inside its bounds
        assert set(evolve.names(side)) <= set(evolve.LEVEL2[side]) | {f.name for f in fields(SkillParams)}
        wild = evolve.clip(side, [1e9] * len(evolve.names(side)))
        _, skills = evolve.decode(side, wild)
        assert skills.speed == BOUNDS["speed"][1]
        # a genome asking for more than the game allows is still cut by the limits at the point of use
        assert limits.limit_speed(skills.speed) == limits.MAX_SPEED
        assert limits.limit_reaction(0.0) == limits.MIN_REACTION
    text = json.dumps(documents)
    assert "aim_error" not in text
    assert "share_delay" not in text
    for entry in documents["hall_of_fame"]["champions"]["attackers"]:
        low = dict(zip(evolve.names(evolve.ATTACK), evolve.bounds(evolve.ATTACK), strict=True))
        assert all(low[n][0] <= v <= low[n][1] for n, v in entry["genome"].items())
