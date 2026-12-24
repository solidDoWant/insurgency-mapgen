"""Nobody fires for long in the spawn area of the other team."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.model.bsp_entities import CheckpointEntity, Volume
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.guns import GUNS
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, clear_loop_cache, loop_traces, next_power_of_two
from mapgen.sim.jaxrestricted import JaxRestrictedArea, active_blocks
from mapgen.sim.map import SimStage, SimZone
from mapgen.sim.settings import ROUND_SERVER
from mapgen.sim.spawnpoints import (
    SUFFIX,
    FacingZone,
    SpawnPointError,
    ZoneBlock,
    read_blocks,
    with_exported_points,
    with_points,
    write_points,
    zone_blocks,
)
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map


def _entity(classname: str, team: int, name: str, x: tuple[float, float], blocks: str | None = None) -> Any:
    sides = [(-1, 0, 0, -x[0]), (1, 0, 0, x[1]), (0, -1, 0, 500), (0, 1, 0, 500), (0, 0, -1, 500), (0, 0, 1, 500)]
    return CheckpointEntity(
        classname=classname,
        targetname=name,
        origin=(0.0, 0.0, 0.0),
        team=team,
        bounds=None,
        volume=Volume((np.array(sides, np.float64),)),
        enabled=True,
        links=() if blocks is None else (("blockzone", blocks),),
    )


def test_the_block_zones_of_a_map_come_with_its_spawn_zones(tmp_path: Path) -> None:
    sim = corridor_map()
    zone = sim.stages[0].defender_spawn
    assert zone is not None
    centre = {a.id: a.center[0] for a in sim.areas}
    entities = (
        _entity("ins_spawnzone", zone.team, zone.name, (0, 1), "Block_A"),
        _entity("ins_blockzone", DEFEND, "block_a", (centre[8] - 5, centre[9] + 5)),
        _entity("ins_blockzone", DEFEND, "other", (centre[1] - 5, centre[1] + 5)),
    )
    blocks = zone_blocks(entities)
    write_points({}, "a" * 64, tmp_path / "m.json", blocks)
    assert read_blocks(tmp_path / "m.json") == blocks
    points = {(zone.name.lower(), zone.team): ((*sim.areas[9].center, 0.0),)}
    held = with_points(sim, points, blocks).stages[0].defender_spawn
    assert isinstance(held, FacingZone)
    assert held.blocks == (ZoneBlock("block_a", DEFEND, (8, 9)),)


@pytest.mark.parametrize("lost", ["blocks", "turns"])
def test_a_file_from_before_the_zones_is_refused(tmp_path: Path, lost: str) -> None:
    path = tmp_path / f"m{SUFFIX}"
    write_points({("a", ATTACK): ((0.0, 0.0, 0.0, 90.0, 0),)}, "a" * 64, path)
    doc = json.loads(path.read_text())
    for part in (doc, *doc["zones"]):
        part.pop(lost, None)
    path.write_text(json.dumps(doc))
    (tmp_path / "m.simmap.simsrc.json").write_text(json.dumps({"bsp_sha256": "a" * 64}))
    for lenient in (False, True):
        with pytest.raises(SpawnPointError, match="export-spawns"):
            with_exported_points(corridor_map(), tmp_path, "m", allow_missing=lenient)


def test_an_export_without_the_file_is_refused_unless_a_measurement_allows_it(tmp_path: Path) -> None:
    sim = corridor_map()
    with pytest.raises(SpawnPointError, match="missing"):
        with_exported_points(sim, tmp_path, "m")
    assert with_exported_points(sim, tmp_path, "m", allow_missing=True) is sim


def _stages(count: int) -> list[SimStage]:
    """Stages whose two zones have a block zone each, "a0" and "d0" in the first."""

    def zone(side: str, team: int, i: int) -> FacingZone:
        return FacingZone(f"{side}{i}", team, ((0.0, 0.0, 0.0),), (), blocks=(ZoneBlock(f"{side}{i}", team, ()),))

    stage = corridor_map().stages[0]
    return [
        replace(stage, attacker_spawn=zone("a", ATTACK, i), defender_spawn=zone("d", DEFEND, i)) for i in range(count)
    ]


@pytest.mark.parametrize(
    ("index", "phase", "names"),
    [
        (0, 0, {"a0", "d0"}),
        # The defenders go on to the next stage, and the third stage from the end is closed as well.
        (0, 1, {"a0", "d1", "a3", "d3"}),
        (1, 1, {"a1", "d2", "a2"}),
        # That one goes off with the counterattack, also where the defenders of the next stage need it.
        (2, 2, {"a2"}),
        (3, 2, {"a3", "d3"}),
        # At the last objective the defenders go back two stages.
        (3, 1, {"a3", "d1"}),
    ],
)
def test_the_block_zones_go_on_and_off_with_the_stages(index: int, phase: int, names: set[str]) -> None:
    assert {b.name for b in active_blocks(_stages(4), index, phase)} == names


def _batch(
    attacker: int,
    defender: int,
    limit: float,
    closed: tuple[tuple[int, ...], ...] = ((9, 10),),
    bucket: Callable[[int], int] | None = None,
) -> JaxBatch:
    """An attacker and a defender who see and fire at each other; `closed` has the areas of the defenders' block zones,
    and area 1 is the attackers'."""
    sim = corridor_map()
    ends = {"attacker_spawn": (ATTACK, 1, ((1,),)), "defender_spawn": (DEFEND, 9, closed)}
    zones: dict[str, SimZone] = {
        key: FacingZone(
            key,
            team,
            (sim.areas[spawn - 1].center,),
            (spawn,),
            blocks=tuple(ZoneBlock(f"{key}{i}", team, areas) for i, areas in enumerate(blocks)),
        )
        for key, (team, spawn, blocks) in ends.items()
    }
    sim = replace(sim, stages=tuple(replace(s, **zones) for s in sim.stages))
    engagement = JaxEngagement(
        ["rifle"] * 2, reactions=[0.1] * 2, rate_scales=[0.0] * 2, guns=[GUNS["weapon_m4a1"]] * 2
    )
    agents = [AgentSpec(ATTACK, ((attacker,),)), AgentSpec(DEFEND, ((defender,),))]
    rule = JaxRestrictedArea(replace(ROUND_SERVER, restricted_area_time=limit))
    return JaxBatch(
        sim, agents, seed=3, rounds=1, time_limit=60.0, hooks=(engagement, rule), ends_on_arrival=False, bucket=bucket
    )


@pytest.mark.parametrize(("attacker", "defender", "closed"), [(9, 10, 0), (2, 1, 1), (2, 8, None)])
def test_a_player_fires_for_three_seconds_in_the_enemys_spawn_area(
    attacker: int, defender: int, closed: int | None
) -> None:
    batch = _batch(attacker, defender, 3.0)
    share, locked = [], []
    for _ in range(40):
        batch.step()
        share.append(np.asarray(batch.state["restricted"])[0])
        locked.append(np.asarray(batch.state["weapon_locked"])[0])
    for agent in (0, 1):
        down = [bool(x[agent]) for x in locked]
        if agent == closed:
            # Shut from the 30th tick on, for the ticks after it.
            assert down == [False] * 29 + [True] * 11
            assert [x[agent] for x in share[:3]] == pytest.approx([1 / 30, 2 / 30, 3 / 30], abs=1e-4)
        else:
            assert not any(down)
            assert not any(x[agent] for x in share)


def test_a_weapon_that_is_down_does_not_fire() -> None:
    batch = _batch(9, 10, 0.0)
    fired = np.zeros(2, int)
    for _ in range(40):
        batch.step()
        fired += np.asarray(batch.state["shots_fired"])[0] > 0
    assert fired[1] > 0
    assert fired[0] == 0


def test_maps_with_other_block_zones_share_the_compiled_loop() -> None:
    clear_loop_cache()
    before = loop_traces()
    shares = []
    # No block zone, one of two areas, and three that overlap, on maps padded to one size.
    for zones in ((), ((9, 10),), ((2,), (2, 3, 4), (9,))):
        batch = _batch(9, 10, 3.0, zones, bucket=next_power_of_two)
        assert batch.hooks[-1]._closed.shape[-1] == 16  # type: ignore[attr-defined]
        batch.run()
        shares.append(np.asarray(batch.state["restricted"])[0, 0] > 0)
    assert loop_traces() == before + 1
    assert shares == [False, True, True]
