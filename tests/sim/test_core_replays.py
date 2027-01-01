"""Replays of the exam episodes of a core run."""

from __future__ import annotations

import json
import shutil
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import jax
import numpy as np
import pytest

from mapgen.build.core_policy import weapon_ids
from mapgen.report import player
from mapgen.report.episode_schema import CORE_FIELDS, EpisodeSchemaError, validate_full, validate_light
from mapgen.sim import core_replays
from mapgen.sim.core import exams, map_cache, train_runner
from mapgen.sim.core.checkpoint import load_core_policy
from mapgen.sim.core.step import sim_reset as orig_sim_reset
from mapgen.sim.core.step import sim_step as orig_sim_step
from mapgen.sim.core.train_runner import CoreTrainConfig, train_level0_core, train_level1_core, train_level2_core
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix, write_sim_map


def _lane(ticks: int, end: int) -> tuple[dict[str, Any], dict[str, Any]]:
    agents = 2
    state = {
        "pos": np.zeros((agents, 3), np.float32),
        "vel": np.zeros((agents, 3), np.float32),
        "yaw": np.zeros(agents, np.float32),
        "pitch": np.zeros(agents, np.float32),
        "stance": np.zeros(agents, np.int8),
        "lean": np.zeros(agents, np.float32),
        "health": np.full(agents, 100.0, np.float32),
        "alive": np.ones(agents, bool),
        "weapon": np.zeros(agents, np.int32),
        "clip": np.full(agents, 30, np.int16),
        "reserve": np.full(agents, 90, np.int16),
        "clip_size": np.full(agents, 30, np.int16),
        "reload_kind": np.zeros(agents, np.int8),
        "reload_timer": np.zeros(agents, np.float32),
        "stage": np.int16(0),
        "progress": np.float32(0.0),
        "outcome": np.int8(0),
    }
    frames = {k: np.repeat(np.asarray(v)[None], ticks, axis=0) for k, v in state.items()}
    frames["kills"] = np.zeros((ticks, agents), np.int32)
    frames["team_kills"] = np.zeros((ticks, agents), np.int32)
    frames["deaths"] = np.zeros((ticks, agents), np.int32)
    frames["damage"] = np.zeros((ticks, agents), np.float32)
    frames["captured"] = np.zeros(ticks, bool)
    frames["reward"] = np.zeros(ticks, np.float32)
    frames["outcome"][end:] = 2
    first = state | {"team": np.array([2, 3], np.int8), "active": np.ones(agents, bool)}
    return first, frames


def test_the_player_data_takes_every_player_and_leaves_old_replays_alone() -> None:
    one = {"team": 2, "model": True, "track": [[0, 0, 5], [1, 0, 5]], "yaw": [0, 90], "pitch": [0, 0],
           "stance": [0, 1], "alive": [1, 0], "shot": [0, 1]}  # fmt: skip
    block = {"attacking_team": 2, "outcome": "time ran out", "objectives": [[1, 2, 3, 4]], "stage": [0, 0],
             "progress": [0.0, 0.5], "list": [one]}  # fmt: skip

    found = player._players([block], 0, 2)

    assert found is not None
    assert found["list"][0]["track"] == [[0.0, 0.0, 5.0], [1.0, 0.0, 5.0]]
    assert "health" not in found["list"][0]  # a replay from before these fields
    assert "lean" not in found["list"][0]
    assert found["events"] == []
    assert found["weapons"] == {}  # a replay from before the names: none, not a wrong one
    assert player._players(None, 0, 2) is None
    assert player._players([block], 0, 3) is None  # not as long as the episode
    assert player._players([block | {"list": [one | {"alive": [1]}]}], 0, 2) is None


def test_an_episode_ends_with_the_round_is_thinned_and_lies_in_world_coordinates() -> None:
    first, frames = _lane(ticks=20, end=10)
    frames["clip"][4:, 1] = 29  # one round fired at tick 5
    frames["deaths"][4, 0] = 1
    frames["alive"][4:, 0] = False

    one = core_replays.episode(first, frames, (1000.0, -500.0), max_frames=7)

    assert (one["stride"], one["picked"]) == (3, [0, 3, 6, 9, 11])
    assert one["track"][0, 0].tolist() == [1000.0, -500.0, 0.0]
    assert one["shot"][:, 1].tolist() == [0, 0, 1, 0, 0]
    assert one["alive"][:, 0].tolist() == [1, 1, 0, 0, 0]
    assert one["outcome"] == "defenders won"
    assert {"type": "death", "tick": 2, "bot": 0} in one["events"]


@pytest.mark.parametrize("max_frames", [None, 0])
def test_an_episode_records_every_sim_tick_by_default(tmp_path: Path, max_frames: int | None) -> None:
    ticks = 600
    first, frames = _lane(ticks=ticks, end=ticks)
    frames["clip"][500:, 0] = 29  # fired at tick 501

    one = core_replays.episode(first, frames, (0.0, 0.0), max_frames=max_frames)

    assert one["stride"] == 1
    assert one["picked"] == list(range(ticks + 1))
    assert len(one["track"]) == ticks + 1
    assert int(one["shot"][501, 0]) == 1

    out_dir = tmp_path / f"mf_{max_frames}"
    path = core_replays.write_replays(out_dir, 1, "level1", played=[(one, 0, 1, [], 2, 0)], area_maps=[], dt=0.1)
    step_doc = json.loads(path.read_text(encoding="utf-8"))
    light_doc = json.loads((out_dir / "replays" / "step-00000001.episode-0.light.json").read_text(encoding="utf-8"))
    assert step_doc["time_step"] == pytest.approx(0.1)
    assert light_doc["dt"] == pytest.approx(0.1)
    assert len(step_doc["bot"][0]) == ticks + 1


def test_explicit_max_frames_thins_long_episodes_and_scales_time_step(tmp_path: Path) -> None:
    ticks = 1800
    first, frames = _lane(ticks=ticks, end=ticks)

    unthinned = core_replays.episode(first, frames, (0.0, 0.0))
    assert unthinned["stride"] == 1
    assert len(unthinned["track"]) == ticks + 1

    thinned = core_replays.episode(first, frames, (0.0, 0.0), max_frames=300)
    assert thinned["stride"] == 6
    assert len(thinned["track"]) == 301

    path = core_replays.write_replays(tmp_path, 1, "level1", played=[(thinned, 0, 1, [], 2, 0)], area_maps=[], dt=0.1)
    step_doc = json.loads(path.read_text(encoding="utf-8"))
    light_doc = json.loads((tmp_path / "replays" / "step-00000001.episode-0.light.json").read_text(encoding="utf-8"))
    assert step_doc["time_step"] == pytest.approx(0.6)
    assert light_doc["dt"] == pytest.approx(0.6)


def test_cli_defaults_max_frames_to_none_and_accepts_explicit_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.json").write_text("{}", encoding="utf-8")
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    dummy_out = run_dir / "replays" / "step-00000001.json"
    dummy_out.parent.mkdir()
    dummy_out.write_text("{}", encoding="utf-8")

    seen: list[int | None] = []

    def fake_export_level(folder: Path, maps: Path, **kwargs: Any) -> Path:
        seen.append(kwargs["max_frames"])
        return dummy_out

    monkeypatch.setattr(core_replays, "export_level", fake_export_level)

    assert core_replays.main([str(run_dir), str(maps_dir)]) == 0
    assert core_replays.main([str(run_dir), str(maps_dir), "--max-frames", "300"]) == 0
    assert seen == [None, 300]


def test_a_kill_names_its_victim_only_when_the_tick_leaves_one_answer_and_a_capture_is_the_teams() -> None:
    first, frames = _lane(ticks=4, end=4)
    frames["kills"][0, 1] = frames["deaths"][0, 0] = 1
    frames["deaths"][1, 0] = 1  # a death without a kill, such as by a grenade
    frames["kills"][2, 1] = 1
    frames["deaths"][2] = 1  # one kill, two dead: which one was shot is unknown
    frames["captured"][3] = True
    frames["stage"][3:] = 1

    events = core_replays.episode(first, frames, (0.0, 0.0))["events"]

    assert [e for e in events if e["type"] != "shot"] == [
        {"type": "kill", "tick": 1, "bot": 1, "victim": 0},
        {"type": "kill", "tick": 3, "bot": 1},
        {"type": "death", "tick": 1, "bot": 0, "killer": 1},
        {"type": "death", "tick": 2, "bot": 0},
        {"type": "death", "tick": 3, "bot": 0},
        {"type": "death", "tick": 3, "bot": 1},
        {"type": "capture", "tick": 4, "bot": -1, "stage": 0},
    ]
    marks = player.timeline_marks({"events": events}, 0)
    assert {"type": "capture", "frame": 4} in marks
    assert {"type": "kill", "frame": 1} not in marks


def _squads(ticks: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """`_lane` with two players a team: agents 0 and 1 against agents 2 and 3."""
    first, frames = _lane(ticks=ticks, end=ticks)
    first = {k: v if np.ndim(v) == 0 else np.concatenate([v, v]) for k, v in first.items()}
    first["team"] = np.array([2, 2, 3, 3], np.int8)
    return first, {k: v if v.ndim == 1 else np.concatenate([v, v], axis=1) for k, v in frames.items()}


def _combat(kills: dict[int, int], team_kills: dict[int, int], dead: list[int]) -> list[tuple[str, int, int | None]]:
    """The kills and deaths of one tick as `(type, bot, victim or killer)`."""
    first, frames = _squads(ticks=1)
    for bot, count in kills.items():
        frames["kills"][0, bot] = count
    for bot, count in team_kills.items():
        frames["team_kills"][0, bot] = count
    frames["deaths"][0, dead] = 1
    events = core_replays.episode(first, frames, (0.0, 0.0))["events"]
    return [(e["type"], e["bot"], e.get("victim", e.get("killer"))) for e in events if e["type"] in ("kill", "death")]


@pytest.mark.parametrize(
    ("kills", "team_kills", "dead", "expected"),
    [
        pytest.param({}, {0: 1}, [1], [("kill", 0, 1), ("death", 1, 0)], id="a team kill alone names both"),
        pytest.param(
            {0: 1}, {2: 1}, [2, 3],  # both dead are of one team, so which one was the team kill is open
            [("kill", 0, None), ("death", 2, None), ("death", 3, None)],
            id="a team kill and a kill of the same team's players",
        ),
        pytest.param(
            {0: 1}, {0: 1}, [1, 2], [("kill", 0, 1), ("kill", 0, 2), ("death", 1, 0), ("death", 2, 0)],
            id="one grenade takes an enemy and a teammate",
        ),
        pytest.param(
            {}, {0: 1}, [0, 1], [("death", 0, None), ("death", 1, None)],
            id="the thrower dies with the teammate it killed",
        ),
        pytest.param(
            {0: 1}, {3: 1}, [1, 2], [("kill", 0, None), ("death", 1, None), ("death", 2, None)],
            id="counts that do not fit the teams of the dead",
        ),
        pytest.param(
            {0: 1, 2: 1}, {}, [1, 2], [("kill", 0, 2), ("kill", 2, 1), ("death", 1, 2), ("death", 2, 0)],
            id="a trade between the teams",
        ),
        pytest.param(
            {}, {0: 1, 1: 1}, [0, 1], [("death", 0, None), ("death", 1, None)],
            id="two team killers in one team",
        ),
        pytest.param({}, {}, [0], [("death", 0, None)], id="a suicide, a fall or a fire: core counts no kill"),
        pytest.param(
            {}, {0: 1}, [1, 2], [("death", 1, None), ("death", 2, None)], id="a team kill and a death of another cause"
        ),
    ],
)  # fmt: skip
def test_the_counts_and_the_team_of_the_dead_say_who_killed_whom(
    kills: dict[int, int], team_kills: dict[int, int], dead: list[int], expected: list[tuple[str, int, int | None]]
) -> None:
    assert _combat(kills, team_kills, dead) == expected


def test_a_replay_with_a_team_kill_loads(tmp_path: Path) -> None:
    first, frames = _squads(ticks=2)
    frames["team_kills"][1, 0] = frames["deaths"][1, 1] = 1
    frames["alive"][1:, 1] = False
    one = core_replays.episode(first, frames, (0.0, 0.0))

    path = core_replays.write_replays(tmp_path, 1, "level0", played=[(one, 0, 1, [], 2, 0)], area_maps=[], dt=0.1)
    found = player._players(json.loads(path.read_text(encoding="utf-8"))["players"], 0, 3)

    assert found is not None
    assert {"type": "kill", "tick": 2, "bot": 0, "victim": 1} in found["events"]
    assert {"type": "death", "tick": 2, "bot": 1, "killer": 0} in found["events"]
    assert found["list"][0]["team"] == found["list"][1]["team"]


def test_reloads_and_weapon_switches_are_events_of_the_living() -> None:
    first, frames = _lane(ticks=4, end=4)
    frames["reload_kind"][1:3, 0] = 1  # one reload that lasts two ticks
    frames["weapon"][2:, 0] = 5
    frames["alive"][3:, 1] = False
    frames["weapon"][3:, 1] = 5  # not a switch: the player dies on this tick
    frames["reload_kind"][3:, 1] = 1

    events = core_replays.episode(first, frames, (0.0, 0.0))["events"]

    assert [e for e in events if e["type"] in ("reload", "switch")] == [
        {"type": "reload", "tick": 2, "bot": 0},
        {"type": "switch", "tick": 3, "bot": 0},
    ]


def test_every_player_of_the_models_team_is_marked_and_carries_its_state(tmp_path: Path) -> None:
    first, frames = _lane(ticks=3, end=3)
    first = {k: v if np.ndim(v) == 0 else np.concatenate([v, v]) for k, v in first.items()}
    first["team"] = np.array([2, 3, 2, 3], np.int8)
    frames = {k: v if v.ndim == 1 else np.concatenate([v, v], axis=1) for k, v in frames.items()}
    frames["reload_kind"][1, 2], frames["reload_timer"][1, 2] = 2, 1.25
    frames["lean"][0, 0], frames["lean"][1, 2], frames["lean"][2, 1] = -0.754, 1.0, 1.5
    one = core_replays.episode(first, frames, (0.0, 0.0))

    path = core_replays.write_replays(tmp_path, 1, "level0", played=[(one, 0, 1, [], 2, 0)], area_maps=[], dt=0.1)
    block = json.loads(path.read_text(encoding="utf-8"))["players"]
    found = player._players(block, 0, 4)

    assert found is not None
    assert [p["model"] for p in found["list"]] == [True, False, True, False]
    third = found["list"][2]
    assert (third["health"][2], third["clip"][2], third["reserve"][2], third["clip_size"][2]) == (100, 30, 90, 30)
    assert (third["reload_kind"][2], third["reload_timer"][2], third["speed"][2], third["weapon"][2]) == (2, 1.25, 0, 0)
    assert found["list"][0]["lean"] == [0.0, -0.75, 0.0, 0.0]
    assert found["list"][1]["lean"] == [0.0, 0.0, 0.0, 1.0]
    assert third["lean"] == [0.0, 0.0, 1.0, 0.0]
    full_doc = json.loads((tmp_path / "replays" / "step-00000001.episode-0.full.json").read_text(encoding="utf-8"))
    assert "lean" in full_doc["fields"]
    assert full_doc["ticks"][1][0]["lean"] == -0.75
    assert full_doc["ticks"][2][2]["lean"] == 1.0
    assert full_doc["ticks"][3][1]["lean"] == 1.0
    assert found["events"] == one["events"]
    assert found["weapons"] == core_replays.weapons_held(np.array([0]))
    assert found["weapons"]["0"]["name"].startswith("weapon_")


def test_the_weapons_held_are_named_by_their_row_of_the_weapon_table() -> None:
    m4 = weapon_ids()["weapon_m4a1"]

    held = core_replays.weapons_held(np.array([[m4, -1], [m4, len(weapon_ids())]]))

    assert list(held) == [str(m4)]  # nothing for "no weapon" or a row the table lacks
    found = held[str(m4)]
    assert (found["name"], found["class"], found["clip"], found["rpm"], found["fire_modes"]) == (
        "weapon_m4a1", "rifle_automatic_fire", 30, 740, ["full", "semi"],
    )  # fmt: skip
    every = core_replays.weapons_held(np.arange(len(weapon_ids())))
    assert {w["name"]: int(row) for row, w in every.items()} == dict(weapon_ids())


def test_a_replay_is_the_episode_the_exam_counts(tmp_path: Path) -> None:
    """Same model, map and seed: each recorded lane ends, dies and scores as the exam counts it."""
    config = CoreTrainConfig(
        iterations=1, batch_size=2, horizon=4, hidden_dim=16, num_minibatches=2, num_epochs=1,
        num_agents=4, num_rays=16, seed=5,
    )  # fmt: skip
    trained = train_level0_core(None, tmp_path / "l0", config)
    assert trained.checkpoint_path is not None
    policy = load_core_policy(trained.checkpoint_path)
    spec = train_runner._resolve_map_specs(None, enable_rays=True, num_agents=4, num_rays=16)[0]
    lanes, ticks, seed = 4, 400, 11

    exam = exams.evaluate_policy_on_map(
        spec, policy, cfg=exams.CoreExamConfig(episodes_per_map=lanes, max_ticks=ticks, seed=seed)
    )
    first, frames, _ = jax.device_get(
        core_replays._rollout(
            jax.random.PRNGKey(seed),
            spec.tables,
            (policy.params, policy.obs_norm),
            None,
            config=spec.config,
            rules=spec.rules,
            episodes=lanes,
            keep=lanes,
            max_ticks=ticks,
            policy_meta=exams._extract_policy_meta(policy),
            lower_meta=None,
        )
    )
    played = [
        core_replays.episode(
            {k: np.asarray(v[i]) for k, v in first.items()},
            {k: np.asarray(v[:, i]) for k, v in frames.items()},
            (0.0, 0.0),
        )
        for i in range(lanes)
    ]

    attackers = spec.rules.attacking_team
    won = [e["outcome"] == ("attackers won" if e["teams"][0] == attackers else "defenders won") for e in played]
    deaths = [
        sum(ev["type"] == "death" and e["teams"][ev["bot"]] == attackers for ev in e["events"])
        / max(sum(t == attackers for t in e["teams"]), 1)
        for e in played
    ]
    assert exam.win_rate == pytest.approx(np.mean(won))
    assert exam.deaths_per_episode == pytest.approx(np.mean(deaths))
    assert exam.mean_reward == pytest.approx(np.mean([e["reward"] for e in played]), abs=1e-4)


def test_objective_positions_anchor_on_floor_objective_area() -> None:
    """Replay objective markers keep exact zone XY and anchor Z on the floor objective area."""
    spec = train_runner._resolve_map_specs(None, enable_rays=False, num_agents=4, num_rays=8)[0]
    floor_centers = np.asarray(spec.tables.area_centers, dtype=np.float32).copy()
    floor_centers[0] = np.array([10.0, 20.0, -1034.0], dtype=np.float32)
    floating_zones = np.asarray(spec.tables.objective_zones, dtype=np.float32).copy()
    floating_zones[0] = np.array([-45.0, -120.0, -859.0, 160.0, 0.0], dtype=np.float32)
    tables_with_idx = spec.tables._replace(
        area_centers=jax.numpy.asarray(floor_centers),
        objective_zones=jax.numpy.asarray(floating_zones),
        objective_area_idx=jax.numpy.zeros((floating_zones.shape[0],), dtype=jax.numpy.int32),
    )
    origin_xy = jax.numpy.asarray([100.0, -50.0], dtype=jax.numpy.float32)
    patched = spec._replace(tables=tables_with_idx, origin_xy=origin_xy)
    anchored = core_replays._objective_positions(patched)
    assert anchored[0] == [55.0, -170.0, -1034.0, 160.0]

    cache_zones = floating_zones.copy()
    cache_zones[0, 4] = 1.0
    cache_spec = patched._replace(tables=tables_with_idx._replace(objective_zones=jax.numpy.asarray(cache_zones)))
    assert core_replays._objective_positions(cache_spec)[0] == [55.0, -170.0, -1034.0, 40.0]

    fallback_tables = tables_with_idx._replace(objective_area_idx=None)
    fallback_spec = spec._replace(tables=fallback_tables, origin_xy=origin_xy)
    fallback = core_replays._objective_positions(fallback_spec)
    assert fallback[0] == [55.0, -170.0, -859.0, 160.0]


def test_objective_polygons_export_multi_floor_quads_and_skip_caches() -> None:
    """Capture zones export world-space 3D nav quads across multiple floors; caches stay empty for circle fallback."""
    spec = train_runner._resolve_map_specs(None, enable_rays=False, num_agents=4, num_rays=8)[0]
    area_rects = np.asarray(spec.tables.area_rects, dtype=np.float32).copy()
    area_centers = np.asarray(spec.tables.area_centers, dtype=np.float32).copy()
    # Two stacked areas (basement and upstairs) for stage 0, plus a third area for a cache stage.
    area_rects[0] = np.array([-20.14, -10.26, 30.34, 40.44], dtype=np.float32)
    area_centers[0] = np.array([5.0, 15.0, -1034.24], dtype=np.float32)
    area_rects[1] = np.array([-20.0, -10.0, 30.0, 40.0], dtype=np.float32)
    area_centers[1] = np.array([5.0, 15.0, -859.16], dtype=np.float32)
    area_rects[2] = np.array([100.0, 100.0, 140.0, 140.0], dtype=np.float32)
    area_centers[2] = np.array([120.0, 120.0, 0.0], dtype=np.float32)

    zones = np.zeros((2, 5), dtype=np.float32)
    zones[0] = np.array([5.0, 15.0, -1034.0, 160.0, 0.0], dtype=np.float32)  # capture_zone
    zones[1] = np.array([120.0, 120.0, 0.0, 40.0, 1.0], dtype=np.float32)  # cache
    mask = np.zeros((2, area_centers.shape[0]), dtype=np.bool_)
    mask[0, 0] = True
    mask[0, 1] = True
    mask[1, 2] = True

    origin_xy = jax.numpy.asarray([100.0, -50.0], dtype=jax.numpy.float32)
    tables = spec.tables._replace(
        area_rects=jax.numpy.asarray(area_rects),
        area_centers=jax.numpy.asarray(area_centers),
        objective_zones=jax.numpy.asarray(zones),
        objective_area_mask=jax.numpy.asarray(mask),
    )
    rules = replace(spec.rules, num_stages=2)
    patched = spec._replace(
        tables=tables, rules=rules, origin_xy=origin_xy, valid_area_count=max(spec.valid_area_count, 3)
    )

    polygons, kinds = core_replays._objective_polygons(patched)

    assert kinds == ["capture_zone", "cache"]
    assert len(polygons) == 2
    assert len(polygons[0]) == 2  # basement + upstairs quads
    assert polygons[0][0] == [
        [79.9, -60.3, -1034.2],
        [130.3, -60.3, -1034.2],
        [130.3, -9.6, -1034.2],
        [79.9, -9.6, -1034.2],
    ]
    assert polygons[0][1] == [
        [80.0, -60.0, -859.2],
        [130.0, -60.0, -859.2],
        [130.0, -10.0, -859.2],
        [80.0, -10.0, -859.2],
    ]
    assert polygons[1] == []  # cache stays empty so viewers draw the compact marker

    # Absent objective_area_mask falls back cleanly to empty polygon lists.
    no_mask_spec = patched._replace(tables=tables._replace(objective_area_mask=None))
    fallback_polys, fallback_kinds = core_replays._objective_polygons(no_mask_spec)
    assert fallback_kinds == ["capture_zone", "cache"]
    assert fallback_polys == [[], []]


def test_player_data_preserves_objective_polygons_and_keeps_old_replays_compatible(tmp_path: Path) -> None:
    """Exported objective polygons round-trip through `player._players`, while old replays without them still load."""
    first, frames = _lane(ticks=2, end=2)
    one = core_replays.episode(first, frames, (0.0, 0.0))
    objectives = [[10.0, 20.0, -100.0, 160.0], [50.0, 60.0, 0.0, 40.0]]
    polygons = [
        [
            [[0.0, 0.0, -100.0], [20.0, 0.0, -100.0], [20.0, 40.0, -100.0], [0.0, 40.0, -100.0]],
            [[0.0, 0.0, 28.0], [20.0, 0.0, 28.0], [20.0, 40.0, 28.0], [0.0, 40.0, 28.0]],
        ],
        [],
    ]
    kinds = ["capture_zone", "cache"]

    path = core_replays.write_replays(
        tmp_path,
        1,
        "level0",
        played=[(one, 0, 1, objectives, 2, 0)],
        area_maps=[],
        dt=0.1,
        objective_polygons=[polygons],
        objective_kinds=[kinds],
    )
    block = json.loads(path.read_text(encoding="utf-8"))["players"]
    found = player._players(block, 0, 3)

    assert found is not None
    assert found["objectives"] == objectives
    assert found["objective_polygons"] == polygons
    assert found["objective_kinds"] == kinds

    # Legacy replay without polygon metadata omits the new keys.
    legacy_block = [dict(block[0])]
    legacy_block[0].pop("objective_polygons")
    legacy_block[0].pop("objective_kinds")
    legacy = player._players(legacy_block, 0, 3)
    assert legacy is not None
    assert "objective_polygons" not in legacy
    assert "objective_kinds" not in legacy

    # Mismatched lengths or unknown kinds are safely ignored rather than failing the replay.
    bad_block = [block[0] | {"objective_polygons": [polygons[0]], "objective_kinds": ["invalid_kind", "cache"]}]
    sanitized = player._players(bad_block, 0, 3)
    assert sanitized is not None
    assert "objective_polygons" not in sanitized
    assert "objective_kinds" not in sanitized


def _write_tiny_simmap(maps_dir: Path, name: str = "tiny_coop") -> Path:
    """Write a minimal 4-area `.simmap.json` suitable for fast CPU replay export tests."""
    areas = tuple(
        SimArea(
            i + 1,
            (i * 120.0, 0.0, 0.0),
            0,
            (
                (i * 120.0 - 50.0, -50.0, 0.0),
                (i * 120.0 + 50.0, -50.0, 0.0),
                (i * 120.0 + 50.0, 50.0, 0.0),
                (i * 120.0 - 50.0, 50.0, 0.0),
            ),
            None,
        )
        for i in range(4)
    )
    edges = tuple(
        SimEdge(areas[i].id, areas[j].id, 120.0, 1.0, "walk")
        for i, j in ((0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2))
    )
    sees = {a.id: [b.id for b in areas] for a in areas}
    vis = visibility_matrix([a.id for a in areas], sees)
    sim_map = replace(SimMap(name, None, areas, edges, vis, ()), ray_visibility=vis)
    return write_sim_map(sim_map, maps_dir)


def _train_tiny_l2_stack(tmp_path: Path, spec: Any) -> tuple[Path, Path, Path, Path]:
    """Train tiny 1-iteration L0, L1 (with L2 order suffix), and L2 checkpoints for replay tests."""
    common: dict[str, Any] = {
        "iterations": 1,
        "batch_size": 2,
        "horizon": 4,
        "hidden_dim": 16,
        "num_minibatches": 2,
        "num_epochs": 1,
        "num_agents": 4,
        "num_rays": 8,
    }
    l0_res = train_level0_core([spec], tmp_path / "l0", CoreTrainConfig(**common, include_l1_directive=True, seed=3))
    assert l0_res.checkpoint_path is not None
    l1_res = train_level1_core(
        [spec],
        tmp_path / "l1",
        CoreTrainConfig(
            **common, decision_stride=4, lower_checkpoint=l0_res.checkpoint_path, include_l2_order=True, seed=4
        ),
    )
    assert l1_res.checkpoint_path is not None
    l2_dir = tmp_path / "l2"
    l2_res = train_level2_core(
        [spec],
        l2_dir,
        CoreTrainConfig(
            **common,
            decision_stride=5,
            min_order_hold_ticks=10,
            attacker_frag_stock_max=2,
            lower_checkpoint=l1_res.checkpoint_path,
            l0_checkpoint=l0_res.checkpoint_path,
            seed=5,
        ),
    )
    assert l2_res.checkpoint_path is not None
    return l2_dir, l2_res.checkpoint_path, l1_res.checkpoint_path, l0_res.checkpoint_path


def test_level2_three_level_replay_export_end_to_end_and_nested_resolution(tmp_path: Path) -> None:
    """Full 3-level (L2 -> L1 -> L0) replay export works via metadata, nested lower/lower/, and CLI --l1/--l0."""
    maps_dir = tmp_path / "maps"
    map_path = _write_tiny_simmap(maps_dir, "tiny_coop")
    spec = train_runner._resolve_map_specs([map_path], enable_rays=True, num_agents=4, num_rays=8)[0]
    l2_dir, l2_ckpt, l1_ckpt, l0_ckpt = _train_tiny_l2_stack(tmp_path, spec)

    # 1. Export via metadata recorded in run.json / meta.json.
    out_path = core_replays.export_level(
        l2_dir, maps_dir, checkpoint="latest", held_out=["tiny_coop"], episodes=2, keep=1, max_ticks=20, seed=7
    )
    assert out_path == l2_dir / "replays" / "step-00000001.json"
    step_doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert step_doc["stage"] == "core-level2"
    assert len(step_doc["bot"]) == 1
    assert len(step_doc["bot"][0]) >= 2
    full_doc = json.loads((l2_dir / "replays" / "step-00000001.episode-0.full.json").read_text(encoding="utf-8"))
    assert full_doc["stage"] == "core-level2"
    assert len(full_doc["ticks"]) == len(step_doc["bot"][0])
    light_doc = json.loads((l2_dir / "replays" / "step-00000001.episode-0.light.json").read_text(encoding="utf-8"))
    assert len(light_doc["actions"]) == len(step_doc["bot"][0])
    loaded_players = player._players(step_doc["players"], 0, len(step_doc["bot"][0]))
    assert loaded_players is not None
    assert len(loaded_players["list"]) > 0

    # 2. Verify _rollout_level2 matches evaluate_level2_commander_on_map on the same seed.
    l2_pol, l1_pol, l0_pol = load_core_policy(l2_ckpt), load_core_policy(l1_ckpt), load_core_policy(l0_ckpt)
    spec_frag = spec._replace(rules=replace(spec.rules, attacker_frag_stock_max=2))
    exam_m = exams.evaluate_level2_commander_on_map(
        spec_frag,
        l2_pol,
        cfg=exams.CoreExamConfig(episodes_per_map=2, max_ticks=20, seed=7),
        l1_policy=l1_pol,
        l0_policy=l0_pol,
        min_order_hold_ticks=10,
    )
    first_all, frames_all, _ = jax.device_get(
        core_replays._rollout_level2(
            jax.random.PRNGKey(7),
            spec_frag.tables,
            (l2_pol.params, l2_pol.obs_norm),
            (l1_pol.params, l1_pol.obs_norm),
            (l0_pol.params, l0_pol.obs_norm),
            config=spec_frag.config,
            rules=spec_frag.rules,
            episodes=2,
            keep=2,
            max_ticks=20,
            min_defenders=None,
            max_defenders=None,
            min_order_hold_ticks=10,
            l2_meta=exams._extract_policy_meta(l2_pol),
            l1_meta=exams._extract_policy_meta(l1_pol),
            l0_meta=exams._extract_policy_meta(l0_pol),
        )
    )
    played = [
        core_replays.episode(
            {k: np.asarray(v[i]) for k, v in first_all.items()},
            {k: np.asarray(v[:, i]) for k, v in frames_all.items()},
            (0.0, 0.0),
        )
        for i in range(2)
    ]
    attackers = spec_frag.rules.attacking_team
    won = [e["outcome"] == ("attackers won" if e["teams"][0] == attackers else "defenders won") for e in played]
    assert exam_m.win_rate == pytest.approx(np.mean(won))

    # 3. Export from a standalone relocated L2 folder using nested <ckpt>/lower/ and <ckpt>/lower/lower/.
    relocated = tmp_path / "relocated_l2"
    shutil.copytree(l2_dir, relocated)
    shutil.rmtree(relocated / "replays")
    run_info = json.loads((relocated / "run.json").read_text(encoding="utf-8"))
    run_info["lower_checkpoint"], run_info["l0_checkpoint"] = "/nonexistent/l1", "/nonexistent/l0"
    (relocated / "run.json").write_text(json.dumps(run_info), encoding="utf-8")
    nested_l1 = relocated / "checkpoints" / "latest" / "lower"
    shutil.copytree(l1_ckpt, nested_l1)
    shutil.copytree(l0_ckpt, nested_l1 / "lower")

    nested_out = core_replays.export_level(
        relocated, maps_dir, checkpoint="latest", held_out=["tiny_coop"], episodes=2, keep=1, max_ticks=20, seed=7
    )
    assert nested_out.is_file()
    assert json.loads(nested_out.read_text(encoding="utf-8"))["stage"] == "core-level2"

    # 4. CLI --l1 and --l0 override flags work cleanly.
    rc = core_replays.main(
        [
            str(l2_dir), str(maps_dir), "--checkpoint", "latest", "--l1", str(l1_ckpt), "--l0", str(l0_ckpt),
            "--held-out", "tiny_coop", "--episodes", "2", "--keep", "1", "--max-ticks", "15", "--seed", "9",
        ]
    )  # fmt: skip
    assert rc == 0


def _utility_lane(ticks: int) -> tuple[dict[str, Any], dict[str, Any]]:
    first, frames = _lane(ticks=ticks, end=ticks)
    k_ord = 8
    first |= {
        "ordnance_active": np.zeros(k_ord, dtype=bool),
        "ordnance_pos": np.zeros((k_ord, 3), dtype=np.float32),
        "ordnance_kind": np.arange(1, k_ord + 1, dtype=np.int8),
        "ordnance_owner": np.zeros(k_ord, dtype=np.int16),
        "smoke_active": np.zeros(2, dtype=bool),
        "smoke_pos": np.zeros((2, 3), dtype=np.float32),
        "fire_active": np.zeros(2, dtype=bool),
        "fire_pos": np.zeros((2, 3), dtype=np.float32),
        "directive_utility_kind": np.array([0, 0], dtype=np.int8),
        "pickup_active": np.bool_(False),
        "pickup_completed": np.bool_(False),
        "pickup_item_kind": np.int8(0),
        "pickup_ordnance_kind": np.int8(0),
        "pickup_pos": np.zeros(3, dtype=np.float32),
    }
    ord_act = np.zeros((ticks, k_ord), dtype=bool)
    ord_act[0, :] = True  # all 8 typed utility kinds active at tick 1, detonate at tick 2
    ord_pos = np.zeros((ticks, k_ord, 3), dtype=np.float32)
    ord_pos[0, :, 0] = np.arange(k_ord, dtype=np.float32) * 10.0
    smk_act, smk_pos = np.zeros((ticks, 2), dtype=bool), np.zeros((ticks, 2, 3), dtype=np.float32)
    smk_act[1, 0], smk_pos[1, 0] = True, [10.0, 20.0, 5.0]
    fir_act, fir_pos = np.zeros((ticks, 2), dtype=bool), np.zeros((ticks, 2, 3), dtype=np.float32)
    fir_act[2, 0], fir_pos[2, 0] = True, [30.0, 40.0, 2.0]
    dir_util = np.zeros((ticks, 2), dtype=np.int8)
    dir_util[0, 0], dir_util[1, 0] = 5, 7  # c4, gl_40mm_he
    frames |= {
        "ordnance_active": ord_act,
        "ordnance_pos": ord_pos,
        "ordnance_kind": np.repeat(np.arange(1, k_ord + 1, dtype=np.int8)[None], ticks, axis=0),
        "ordnance_owner": np.zeros((ticks, k_ord), dtype=np.int16),
        "smoke_active": smk_act,
        "smoke_pos": smk_pos,
        "fire_active": fir_act,
        "fire_pos": fir_pos,
        "directive_utility_kind": dir_util,
        "pickup_active": np.array([True, True, False, False], dtype=bool),
        "pickup_completed": np.array([False, True, True, True], dtype=bool),
        "pickup_item_kind": np.full(ticks, 2, dtype=np.int8),
        "pickup_ordnance_kind": np.full(ticks, 1, dtype=np.int8),
        "pickup_pos": np.repeat(np.array([[15.0, 25.0, 0.0]], dtype=np.float32), ticks, axis=0),
    }
    return first, frames


def test_typed_utility_ordnance_smokes_fires_directives_and_pickups_export_and_load(tmp_path: Path) -> None:
    first, frames = _utility_lane(ticks=4)
    one = core_replays.episode(first, frames, (100.0, -50.0))
    expected_kinds = ["frag", "smoke", "flash", "incendiary", "c4", "rocket", "gl_40mm_he", "gl_40mm_smoke"]
    assert [item["kind"] for item in one["ordnance"][1]] == expected_kinds
    assert one["ordnance"][1][0]["pos"] == [100.0, -50.0, 0.0]
    assert [item["kind"] for item in one["explosions"][2]] == expected_kinds
    assert one["smokes"][2] == [[110.0, -30.0, 5.0]]
    assert one["fires"][3] == [[130.0, -10.0, 2.0]]
    assert one["pickup_order"][1]["status"] == "active"
    assert one["pickup_order"][1]["ordnance_kind"] == "frag"
    assert one["pickup_order"][2]["status"] == "completed"

    core_replays.write_replays(tmp_path, 1, "level2", played=[(one, 0, 1, [], 2, 0)], area_maps=[], dt=0.1)
    data = player.player_data(tmp_path)
    ep = data["checkpoints"][0]["episodes"][0]
    pl = ep["players"]
    assert [item["kind"] for item in pl["ordnance"][1]] == expected_kinds
    assert [item["kind"] for item in pl["explosions"][2]] == expected_kinds
    assert pl["smokes"][2] == [[110.0, -30.0, 5.0]]
    assert pl["fires"][3] == [[130.0, -10.0, 2.0]]
    assert pl["list"][0]["directive_utility_kind"][1] == 5
    assert pl["list"][0]["directive_utility_kind"][2] == 7
    assert ep["state"] == "ok"
    assert ep["full"]["ticks"][1][0]["directive_utility"] == "c4"
    assert ep["full"]["ticks"][1][0]["pickup_order"] == "frag (active)"
    assert ep["full"]["ticks"][2][0]["directive_utility"] == "gl_40mm_he"
    assert ep["full"]["ticks"][2][0]["pickup_order"] == "frag (completed)"


def test_skip_obs_rollout_is_bit_exact_with_full_obs_rollout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Passing `skip_obs=True` in `_rollout` produces bit-exact frames and episodes."""
    config = CoreTrainConfig(
        iterations=1,
        batch_size=2,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        seed=13,
    )
    trained = train_level0_core(None, tmp_path / "l0", config)
    assert trained.checkpoint_path is not None
    policy = load_core_policy(trained.checkpoint_path)
    spec = train_runner._resolve_map_specs(None, enable_rays=True, num_agents=4, num_rays=8)[0]
    policy_meta = exams._extract_policy_meta(policy)

    first_fast, frames_fast, _ = jax.device_get(
        core_replays._rollout(
            jax.random.PRNGKey(21),
            spec.tables,
            (policy.params, policy.obs_norm),
            None,
            config=spec.config,
            rules=spec.rules,
            episodes=2,
            keep=2,
            max_ticks=25,
            policy_meta=policy_meta,
            lower_meta=None,
        )
    )

    # Compare against an uncached reference rollout that forces `skip_obs=False`.
    def _ref_reset(*args: Any, **kwargs: Any) -> Any:
        kwargs["skip_obs"] = False
        return orig_sim_reset(*args, **kwargs)

    def _ref_step(*args: Any, **kwargs: Any) -> Any:
        kwargs["skip_obs"] = False
        return orig_sim_step(*args, **kwargs)

    monkeypatch.setattr(core_replays, "sim_reset", _ref_reset)
    monkeypatch.setattr(core_replays, "sim_step", _ref_step)
    rollout_unwrapped = cast(Any, core_replays._rollout).__wrapped__
    first_full, frames_full, _ = jax.device_get(
        rollout_unwrapped(
            jax.random.PRNGKey(21),
            spec.tables,
            (policy.params, policy.obs_norm),
            None,
            config=spec.config,
            rules=spec.rules,
            episodes=2,
            keep=2,
            max_ticks=25,
            policy_meta=policy_meta,
            lower_meta=None,
        )
    )

    assert first_fast.keys() == first_full.keys()
    for key in first_fast:
        assert np.array_equal(np.asarray(first_fast[key]), np.asarray(first_full[key])), f"first[{key!r}] mismatch"
    assert frames_fast.keys() == frames_full.keys()
    for key in frames_fast:
        assert np.array_equal(np.asarray(frames_fast[key]), np.asarray(frames_full[key])), f"frames[{key!r}] mismatch"


def test_export_level_reuses_preloaded_map_specs_and_caches_geometry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-loaded `map_specs` bypasses `load_or_build_map_spec` and geometry cache skips repeat reads."""
    maps_dir = tmp_path / "maps"
    map_path = _write_tiny_simmap(maps_dir, "tiny_coop")
    spec = train_runner._resolve_map_specs([map_path], enable_rays=True, num_agents=4, num_rays=8)[0]
    run_dir = tmp_path / "l0"
    train_level0_core(
        [spec],
        run_dir,
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=4,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            seed=5,
        ),
    )

    def _fail_load_or_build(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("load_or_build_map_spec must not be called when preloaded map_specs match")

    monkeypatch.setattr(map_cache, "load_or_build_map_spec", _fail_load_or_build)
    monkeypatch.setattr(train_runner, "_resolve_map_specs", _fail_load_or_build)

    read_calls = 0
    orig_read = core_replays.read_sim_map

    def _counting_read(path: Path) -> SimMap:
        nonlocal read_calls
        read_calls += 1
        return orig_read(path)

    monkeypatch.setattr(core_replays, "read_sim_map", _counting_read)
    core_replays._MAP_GEOMETRY_CACHE.clear()

    # First call: uses pre-loaded spec (sequence), parses geometry once.
    out1 = core_replays.export_level(
        run_dir,
        maps_dir,
        checkpoint="latest",
        held_out=["tiny_coop"],
        episodes=2,
        keep=1,
        max_ticks=12,
        seed=7,
        map_specs=[spec],
    )
    assert out1.is_file()
    assert read_calls == 1

    # Second call: uses pre-loaded spec (mapping with resized agent cap) and hits geometry cache (no re-read).
    larger_spec = spec._replace(config=replace(spec.config, caps=replace(spec.config.caps, agents=8)))
    out2 = core_replays.export_level(
        run_dir,
        maps_dir,
        checkpoint="latest",
        held_out=["tiny_coop"],
        episodes=2,
        keep=1,
        max_ticks=12,
        seed=7,
        map_specs={"tiny_coop": larger_spec},
    )
    assert out2.is_file()
    assert read_calls == 1


def test_export_level_async_write_flushes_cleanly_and_matches_sync_bytes(tmp_path: Path) -> None:
    """Async background replay serialization writes byte-identical JSON files and shuts down cleanly on flush."""
    maps_dir = tmp_path / "maps"
    map_path = _write_tiny_simmap(maps_dir, "tiny_coop")
    spec = train_runner._resolve_map_specs([map_path], enable_rays=True, num_agents=4, num_rays=8)[0]

    sync_dir = tmp_path / "sync_l0"
    train_level0_core(
        [spec],
        sync_dir,
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=4,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            seed=5,
        ),
    )
    async_dir = tmp_path / "async_l0"
    shutil.copytree(sync_dir, async_dir)

    sync_out = core_replays.export_level(
        sync_dir,
        maps_dir,
        checkpoint="latest",
        held_out=["tiny_coop"],
        episodes=2,
        keep=2,
        max_ticks=15,
        seed=7,
        map_specs=[spec],
        async_write=False,
    )
    async_out = core_replays.export_level(
        async_dir,
        maps_dir,
        checkpoint="latest",
        held_out=["tiny_coop"],
        episodes=2,
        keep=2,
        max_ticks=15,
        seed=7,
        map_specs=[spec],
        async_write=True,
    )
    written = core_replays.flush_replay_writes()
    assert written == [async_out]
    assert sync_out.name == async_out.name

    sync_files = {p.name: p.read_bytes() for p in sorted((sync_dir / "replays").iterdir())}
    async_files = {p.name: p.read_bytes() for p in sorted((async_dir / "replays").iterdir())}
    assert sync_files == async_files
    assert not [t for t in threading.enumerate() if t.name.startswith("core-replay-writer")]


def _reference_write_replays(
    folder: Path,
    step: int,
    level: str,
    *,
    played: list[tuple[dict[str, Any], int, int, list[list[float]], int, int]],
    area_maps: list[dict[str, Any]],
    dt: float,
) -> Path:
    """Scalar reference serializer mirroring the original per-frame/per-agent dict construction."""
    stage = f"core-{level}"
    replays = folder / "replays"
    replays.mkdir(parents=True, exist_ok=True)
    stride = played[0][0]["stride"]
    commit = core_replays._commit()
    out: dict[str, Any] = {
        k: [] for k in ("bot", "target_track", "route_points", "hits", "returns", "episode_map", "players")
    }
    for k, (e, map_index, seed, objectives, attacking, lane) in enumerate(played):
        track = e["track"]
        frames, players = len(track), track.shape[1]
        learner = track[:, 0].tolist()
        out["bot"].append(learner)
        out["target_track"].append([learner[0]] * frames)
        out["route_points"].append([])
        out["hits"].append(e["hit"].tolist())
        out["returns"].append(round(e["reward"], 3))
        out["episode_map"].append(map_index)
        player_block: dict[str, Any] = {
            "attacking_team": attacking,
            "outcome": e["outcome"],
            "objectives": objectives,
            "stage": e["objective_stage"].tolist(),
            "progress": e["progress"].tolist(),
            "events": e["events"],
            "weapons": core_replays.weapons_held(e["weapon"]),
            "list": [
                {
                    "team": e["teams"][p],
                    "model": e["model"][p],
                    "track": track[:, p].tolist(),
                    **{n: e[n][:, p].tolist() for n in core_replays.PLAYER_SERIES},
                    **(
                        {"directive_utility_kind": e["directive_utility_kind"][:, p].tolist()}
                        if "directive_utility_kind" in e
                        else {}
                    ),
                }
                for p in range(players)
            ],
        }
        for opt_key in ("ordnance", "explosions", "smokes", "fires", "pickup_order"):
            if e.get(opt_key):
                player_block[opt_key] = e[opt_key]
        out["players"].append(player_block)
        keyed = max(1, round(1.0 / (dt * e["stride"])))
        light = {
            "schema": core_replays.LIGHT_SCHEMA,
            "seed": seed,
            "episode": lane,
            "checkpoint_step": step,
            "commit": commit,
            "dt": dt * e["stride"],
            "bots": players,
            "actions": e["shot"].tolist(),
            "views": [[float(e["yaw"][t, 0]), float(e["pitch"][t, 0])] for t in range(frames)],
            "keyframes": [{"tick": t, "positions": track[t].tolist()} for t in range(0, frames, keyed)],
        }
        (replays / f"step-{step:08d}.episode-{k}.light.json").write_text(
            json.dumps(light, separators=(",", ":"), sort_keys=True), encoding="utf-8"
        )
        has_utility_meta = "directive_utility_kind" in e or "pickup_order" in e
        full_fields = core_replays.CORE_UTILITY_FIELDS if has_utility_meta else CORE_FIELDS
        dir_util = e.get("directive_utility_kind")
        pickup_orders = e.get("pickup_order")
        full = {
            "schema": core_replays.FULL_SCHEMA,
            "stage": stage,
            "fields": list(full_fields),
            "ticks": [
                [
                    {
                        "position": track[t, p].tolist(),
                        "speed": float(e["speed"][t, p]),
                        "stance": core_replays.STANCES[e["stance"][t, p]],
                        "lean": round(float(e["lean"][t, p]), 2),
                        "health": float(e["health"][t, p]),
                        "magazine": int(e["clip"][t, p]),
                        "reserve": int(e["reserve"][t, p]),
                        "alive": bool(e["alive"][t, p]),
                        "aim": [float(e["yaw"][t, p]), float(e["pitch"][t, p])],
                        **(
                            {
                                "directive_utility": (
                                    core_replays.ORDNANCE_KINDS[int(dir_util[t, p])]
                                    if dir_util is not None
                                    and 0 <= int(dir_util[t, p]) < len(core_replays.ORDNANCE_KINDS)
                                    else "none"
                                ),
                                "pickup_order": (
                                    core_replays._pickup_summary(pickup_orders[t])
                                    if pickup_orders is not None
                                    else "none"
                                ),
                            }
                            if has_utility_meta
                            else {}
                        ),
                    }
                    for p in range(players)
                ]
                for t in range(frames)
            ],
            "events": e["events"],
            "resim": {"status": "ok", "max_keyframe_error": 0.0, "tolerance": 0.0},
        }
        (replays / f"step-{step:08d}.episode-{k}.full.json").write_text(
            json.dumps(full, separators=(",", ":"), sort_keys=True), encoding="utf-8"
        )
    path = replays / f"step-{step:08d}.json"
    path.write_text(
        json.dumps(
            out | {"time_step": dt * stride, "stage": stage, "area_maps": area_maps},
            separators=(",", ":"),
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    ("max_frames", "include_utility", "drop_agent"),
    [
        pytest.param(None, True, False, id="unthinned-utility-all-active"),
        pytest.param(7, True, True, id="thinned-utility-inactive-agent"),
        pytest.param(None, False, False, id="unthinned-base-fields"),
        pytest.param(5, False, True, id="thinned-base-inactive-agent"),
    ],
)
def test_fast_replay_serialization_matches_scalar_reference_json(
    tmp_path: Path,
    max_frames: int | None,
    include_utility: bool,
    drop_agent: bool,
) -> None:
    """Fast `episode()` + `write_replays()` produces exact JSON and byte parity with the scalar reference."""
    ticks = 20
    first, frames = _utility_lane(ticks=ticks) if include_utility else _lane(ticks=ticks, end=15)
    # Expand to 4 agents so inactive-agent slicing and multi-agent combat events are exercised.
    for key in list(first):
        val = first[key]
        if isinstance(val, np.ndarray) and val.ndim >= 1 and val.shape[0] == 2:
            first[key] = np.concatenate([val, val], axis=0)
    first["team"] = np.array([2, 2, 3, 3], dtype=np.int8)
    first["active"] = np.array([True, not drop_agent, True, True], dtype=bool)
    for key in list(frames):
        val = frames[key]
        if isinstance(val, np.ndarray) and val.ndim >= 2 and val.shape[1] == 2:
            frames[key] = np.concatenate([val, val], axis=1)
    rng = np.random.default_rng(123)
    frames["pos"] = rng.uniform(-500.0, 500.0, frames["pos"].shape).astype(np.float32)
    frames["vel"] = rng.uniform(-100.0, 100.0, frames["vel"].shape).astype(np.float32)
    frames["yaw"] = rng.uniform(-180.0, 180.0, frames["yaw"].shape).astype(np.float32)
    frames["pitch"] = rng.uniform(-45.0, 45.0, frames["pitch"].shape).astype(np.float32)
    frames["lean"] = rng.uniform(-1.2, 1.2, frames["lean"].shape).astype(np.float32)
    frames["clip"][3:, 0] = 29
    frames["kills"][4, 0] = 1
    frames["deaths"][4, 2] = 1
    frames["alive"][4:, 2] = False
    frames["damage"][4, 0] = 35.0
    frames["captured"][6] = True
    frames["stage"][6:] = 1
    if include_utility:
        # `_utility_lane` hardcodes 4-tick pickup arrays; size them to `ticks` for multi-frame tests.
        frames["pickup_active"] = np.array([i < 4 for i in range(ticks)], dtype=bool)
        frames["pickup_completed"] = np.array([i >= 3 for i in range(ticks)], dtype=bool)
        # Exercise out-of-range directive_utility_kind fallback to "none".
        frames["directive_utility_kind"][2, 0] = 99

    ep = core_replays.episode(first, frames, (125.5, -60.25), max_frames=max_frames)
    played = [(ep, 0, 42, [[10.0, 20.0, 0.0, 160.0]], 2, 0)]
    fast_dir = tmp_path / "fast"
    ref_dir = tmp_path / "ref"
    core_replays.write_replays(fast_dir, 7, "level2", played=played, area_maps=[], dt=0.1)
    _reference_write_replays(ref_dir, 7, "level2", played=played, area_maps=[], dt=0.1)

    fast_files = {p.name: p.read_bytes() for p in sorted((fast_dir / "replays").iterdir())}
    ref_files = {p.name: p.read_bytes() for p in sorted((ref_dir / "replays").iterdir())}
    assert fast_files.keys() == ref_files.keys()
    for name, fast_bytes in fast_files.items():
        assert json.loads(fast_bytes) == json.loads(ref_files[name]), f"JSON mismatch in {name}"
        assert fast_bytes == ref_files[name], f"byte mismatch in {name}"


def test_fast_schema_validators_still_reject_malformed_records() -> None:
    """Fast-path `validate_light` and `validate_full` preserve strict error reporting on invalid inputs."""
    valid_light: dict[str, Any] = {
        "schema": core_replays.LIGHT_SCHEMA,
        "seed": 1,
        "checkpoint_step": 1,
        "commit": "abc",
        "dt": 0.1,
        "bots": 2,
        "actions": [[0, 1], [1, 0]],
        "views": [[0.0, 1.5], [10.0, -2.5]],
        "keyframes": [{"tick": 0, "positions": [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]}],
    }
    validate_light(valid_light)

    with pytest.raises(EpisodeSchemaError):
        validate_light(valid_light | {"actions": [[True, 0], [0, 0]]})
    with pytest.raises(EpisodeSchemaError):
        validate_light(valid_light | {"views": [[0.0, True], [1.0, 2.0]]})
    with pytest.raises(EpisodeSchemaError):
        validate_light(valid_light | {"keyframes": [{"tick": 0, "positions": [[0.0, 0.0, False], [1.0, 2.0, 3.0]]}]})

    valid_bot = {
        "position": [0.0, 0.0, 0.0],
        "speed": 0.0,
        "stance": "stand",
        "lean": 0.0,
        "health": 100.0,
        "magazine": 30,
        "reserve": 90,
        "alive": True,
        "aim": [0.0, 0.0],
    }
    valid_full: dict[str, Any] = {
        "schema": core_replays.FULL_SCHEMA,
        "stage": "core-level0",
        "fields": list(CORE_FIELDS),
        "ticks": [[valid_bot]],
        "events": [{"type": "shot", "tick": 1, "bot": 0}],
        "resim": {"status": "ok", "max_keyframe_error": 0.0, "tolerance": 0.0},
    }
    validate_full(valid_full, CORE_FIELDS)

    with pytest.raises(EpisodeSchemaError):
        validate_full(valid_full | {"ticks": [[{k: v for k, v in valid_bot.items() if k != "lean"}]]}, CORE_FIELDS)
    with pytest.raises(EpisodeSchemaError):
        validate_full(valid_full | {"events": [{"type": "shot", "tick": True, "bot": 0}]}, CORE_FIELDS)
    with pytest.raises(EpisodeSchemaError):
        validate_full(valid_full | {"events": [{"type": "unknown", "tick": 1, "bot": 0}]}, CORE_FIELDS)


def test_early_exit_rollout_matches_exact_horizon_bit_exact(tmp_path: Path) -> None:
    """Early-exit ``while_loop`` in ``_rollout`` produces bit-exact episodes compared to full-horizon execution."""
    config = CoreTrainConfig(
        iterations=1,
        batch_size=2,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        seed=17,
    )
    trained = train_level0_core(None, tmp_path / "l0", config)
    assert trained.checkpoint_path is not None
    policy = load_core_policy(trained.checkpoint_path)
    base_spec = train_runner._resolve_map_specs(None, enable_rays=True, num_agents=4, num_rays=8)[0]
    short_spec = base_spec._replace(rules=replace(base_spec.rules, round_time_ticks=6))
    policy_meta = exams._extract_policy_meta(policy)

    first_exact, frames_exact, ticks_exact = jax.device_get(
        core_replays._rollout(
            jax.random.PRNGKey(31),
            short_spec.tables,
            (policy.params, policy.obs_norm),
            None,
            config=short_spec.config,
            rules=short_spec.rules,
            episodes=4,
            keep=2,
            max_ticks=6,
            policy_meta=policy_meta,
            lower_meta=None,
        )
    )
    first_early, frames_early, ticks_early = jax.device_get(
        core_replays._rollout(
            jax.random.PRNGKey(31),
            short_spec.tables,
            (policy.params, policy.obs_norm),
            None,
            config=short_spec.config,
            rules=short_spec.rules,
            episodes=4,
            keep=2,
            max_ticks=24,
            policy_meta=policy_meta,
            lower_meta=None,
        )
    )
    assert int(ticks_exact) == 6
    assert int(ticks_early) == 6
    for lane in range(2):
        ep_exact = core_replays.episode(
            {k: np.asarray(v[lane]) for k, v in first_exact.items()},
            {k: np.asarray(v[:, lane]) for k, v in frames_exact.items()},
            (0.0, 0.0),
        )
        ep_early = core_replays.episode(
            {k: np.asarray(v[lane]) for k, v in first_early.items()},
            {k: np.asarray(v[:, lane]) for k, v in frames_early.items()},
            (0.0, 0.0),
        )
        assert ep_exact.keys() == ep_early.keys()
        for key in ep_exact:
            v_exact, v_early = ep_exact[key], ep_early[key]
            if isinstance(v_exact, np.ndarray):
                assert np.array_equal(v_exact, v_early), f"lane {lane} key {key!r} mismatch"
            else:
                assert v_exact == v_early, f"lane {lane} key {key!r} mismatch"


def test_export_level_pads_different_shaped_maps_and_compiles_once(tmp_path: Path) -> None:
    """``export_level`` lazily pads differently-shaped held-out maps so ``_rollout`` compiles once."""
    maps_dir = tmp_path / "maps"
    small_path = _write_tiny_simmap(maps_dir, "small_coop")
    large_areas = tuple(
        SimArea(
            i + 1,
            (i * 120.0, 0.0, 0.0),
            0,
            (
                (i * 120.0 - 50.0, -50.0, 0.0),
                (i * 120.0 + 50.0, -50.0, 0.0),
                (i * 120.0 + 50.0, 50.0, 0.0),
                (i * 120.0 - 50.0, 50.0, 0.0),
            ),
            None,
        )
        for i in range(65)
    )
    large_edges = tuple(
        SimEdge(large_areas[i].id, large_areas[i + 1].id, 120.0, 1.0, "walk") for i in range(64)
    ) + tuple(SimEdge(large_areas[i + 1].id, large_areas[i].id, 120.0, 1.0, "walk") for i in range(64))
    large_vis = visibility_matrix([a.id for a in large_areas], {a.id: [b.id for b in large_areas] for a in large_areas})
    large_path = write_sim_map(
        replace(SimMap("large_coop", None, large_areas, large_edges, large_vis, ()), ray_visibility=large_vis),
        maps_dir,
    )
    specs = train_runner._resolve_map_specs([small_path, large_path], enable_rays=True, num_agents=4, num_rays=8)
    assert specs[0].config.caps.areas != specs[1].config.caps.areas

    run_dir = tmp_path / "l0"
    train_level0_core(
        [specs[0]],
        run_dir,
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=4,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            seed=5,
        ),
    )

    cast(Any, core_replays._rollout).clear_cache()
    out_path = core_replays.export_level(
        run_dir,
        maps_dir,
        checkpoint="latest",
        held_out=["small_coop", "large_coop"],
        episodes=2,
        keep=2,
        max_ticks=12,
        seed=7,
        map_specs=specs,
    )
    assert out_path.is_file()
    assert int(cast(Any, core_replays._rollout)._cache_size()) == 1


def test_export_level_reuses_preloaded_policy_and_flushes_async_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``export_level(..., policy=..., async_write=True)`` skips disk policy reload and flushes valid JSON."""
    maps_dir = tmp_path / "maps"
    small_path = _write_tiny_simmap(maps_dir, "small_coop")
    specs = train_runner._resolve_map_specs([small_path], enable_rays=True, num_agents=4, num_rays=8)
    run_dir = tmp_path / "l0"
    train_level0_core(
        [specs[0]],
        run_dir,
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=4,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            seed=9,
        ),
    )
    preloaded = core_replays.load_core_policy(run_dir / "checkpoints" / "latest")

    def _fail_load(_path: Path) -> Any:
        raise AssertionError("load_core_policy must not be called when preloaded policy is provided")

    monkeypatch.setattr(core_replays, "load_core_policy", _fail_load)
    out_path = core_replays.export_level(
        run_dir,
        maps_dir,
        checkpoint="latest",
        held_out=["small_coop"],
        episodes=2,
        keep=2,
        max_ticks=8,
        seed=11,
        map_specs=specs,
        policy=preloaded,
        async_write=True,
    )
    written = core_replays.flush_replay_writes()
    assert out_path in written
    assert out_path.is_file()
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(payload["players"]) == 2
    assert len(payload["episode_map"]) == 2
    assert len(payload["area_maps"]) == 1
