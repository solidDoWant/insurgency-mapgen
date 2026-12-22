"""The perception values read from the game files, against what the level-1 simulator plays."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.corpus.roles import STOCK_MAPS
from mapgen.sim.level1env import Level1Config

READS = json.loads((Path(__file__).resolve().parents[1] / "fixtures" / "perception_reads.json").read_text())
VALUE = {row["name"]: row["expected"] for row in READS["values"]}


def test_every_read_value_names_its_source() -> None:
    assert all(row["source"] for row in READS["values"])


def test_the_bots_see_a_narrower_cone_when_attacking_than_when_idle() -> None:
    assert 0 < VALUE["bot_vis_fov_attack_base"] < VALUE["bot_vis_fov_idle_base"] < 360


def test_the_order_delay_is_a_whole_number_of_server_ticks() -> None:
    ticks = Level1Config().order_latency * VALUE["server_tickrate"]
    assert ticks == pytest.approx(round(ticks))


def test_the_order_delay_is_not_shorter_than_one_client_command() -> None:
    longest_command_gap = 1 / VALUE["sv_mincmdrate"]
    assert Level1Config().order_latency >= longest_command_gap


def test_a_harder_difficulty_gives_a_wider_cone() -> None:
    easy, hard, impossible = (VALUE[f"bot_vis_fov_frac_{n}"] for n in ("easy", "hard", "impossible"))
    assert easy < 1 < hard < impossible


def test_no_stock_map_turns_night_lighting_on() -> None:
    maps = READS["nightlighting"]["maps"]
    assert sorted(maps) == sorted(STOCK_MAPS)
    assert not any(maps.values())


def test_no_stock_map_has_a_brush_that_stops_one_team() -> None:
    maps = READS["team_blockers"]["maps"]
    assert sorted(maps) == sorted(STOCK_MAPS)
    assert not any(maps.values())
