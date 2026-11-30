"""Map-script reader: small scripts written here, plus the corpus scripts."""

import re
from pathlib import Path

import pytest

from mapgen.model.mapscript import MapScriptError, parse_map_script, read_map_script

SCRIPT = """
"cpsetup.txt"
{
    "navfile" "demo"
    "survival" { "x" "1" }
    "checkpoint"
    {
        "AttackingTeam" "security"
        "controlpoint" "cp1"
        "ControlPoint" "Cache_B"
        "controlpoint" "cp3"
        "spawnzones"
        {
            "disablespawns" "1"
            "0" "zone_a"
            "1" "zone_b"
            "2" "zone_c"
        }
        "entities"
        {
            "obj_weapon_cache"
            {
                "origin" "1.5 -20 32"
                "angles" "0 90.5 0"
                "targetname" "cache_b"
                "teamnumber" "3"
                "ControlPoint" "Cache_B"
            }
            "point_controlpoint"
            {
                "origin" "1 2 3"
                "TeamNum" "2"
            }
        }
    }
}
"""


def test_checkpoint_block_gives_team_points_and_spawn_zones() -> None:
    script = parse_map_script(SCRIPT, "demo")
    assert script.attacking_team == "security"
    assert script.control_points == ("cp1", "Cache_B", "cp3")
    assert script.spawn_zones == {0: "zone_a", 1: "zone_b", 2: "zone_c"}
    assert script.disable_spawns is True


def test_entities_keep_classname_keys_and_numeric_origin_and_angles() -> None:
    cache, point = parse_map_script(SCRIPT, "demo").entities
    assert cache.classname == "obj_weapon_cache"
    assert cache.origin == (1.5, -20.0, 32.0)
    assert cache.angles == (0.0, 90.5, 0.0)
    assert ("targetname", "cache_b") in cache.keys
    assert cache.get("controlpoint") == "Cache_B"
    assert point.angles is None


@pytest.mark.parametrize("key", ["teamnumber", "TeamNum", "TEAMNUMBER"])
def test_team_key_spelling_is_accepted(key: str) -> None:
    text = SCRIPT.replace('"TeamNum" "2"', f'"{key}" "2"')
    assert parse_map_script(text, "demo").entities[1].team == 2


@pytest.mark.parametrize("key", ["AttackingTeam", "attackingteam"])
def test_attacking_team_key_case_is_ignored(key: str) -> None:
    text = SCRIPT.replace("AttackingTeam", key)
    assert parse_map_script(text, "demo").attacking_team == "security"


def test_checkpoint_block_may_sit_at_the_top_level() -> None:
    text = '"checkpoint"\n{\n"AttackingTeam" "insurgents"\n"controlpoint" "a"\n}\n'
    script = parse_map_script(text, "demo")
    assert script.attacking_team == "insurgents"
    assert script.entities == ()


def test_missing_checkpoint_block_names_the_map() -> None:
    with pytest.raises(MapScriptError, match=r"'demo'.*no checkpoint block"):
        parse_map_script('"cpsetup.txt"\n{\n"navfile" "demo"\n}\n', "demo")


def test_malformed_file_names_the_map() -> None:
    with pytest.raises(MapScriptError, match=r"'demo'.*malformed"):
        parse_map_script('"cpsetup.txt"\n{\n"checkpoint"\n{\n', "demo")


def test_bad_origin_names_the_map() -> None:
    text = SCRIPT.replace("1.5 -20 32", "1.5 -20")
    with pytest.raises(MapScriptError, match=r"'demo'.*origin"):
        parse_map_script(text, "demo")


def test_missing_attacking_team_is_an_error() -> None:
    text = '"checkpoint"\n{\n"controlpoint" "a"\n}\n'
    with pytest.raises(MapScriptError, match="AttackingTeam"):
        parse_map_script(text, "demo")


def test_unreadable_file_names_the_map(tmp_path: Path) -> None:
    with pytest.raises(MapScriptError, match=r"'gone'"):
        read_map_script(tmp_path / "gone.txt")


@pytest.mark.corpus
def test_corpus_scripts_match_their_text(corpus_dir: Path, corpus_maps: list[str]) -> None:
    for name in corpus_maps:
        path = corpus_dir / name / f"{name}.txt"
        text = re.sub(r"//.*", "", path.read_text(encoding="utf-8", errors="replace"))
        script = read_map_script(path, name)
        team = re.search(r'"attackingteam"\s+"([^"]*)"', text, re.I)
        assert team is not None
        assert script.attacking_team == team.group(1)
        # Control points sit before the spawnzones block; the cache entities
        # repeats the key, so count only the checkpoint's own lines.
        head = re.split(r'"entities"', text, flags=re.I)[0]
        assert list(script.control_points) == re.findall(r'"controlpoint"\s+"([^"]*)"', head, re.I)
        zones = re.search(r'"spawnzones"\s*\{(.*?)\}', text, re.I | re.S)
        assert zones is not None
        written = {int(k): v for k, v in re.findall(r'^\s*"(\d+)"[ \t]+"([^"]*)"', zones.group(1), re.M)}
        assert script.spawn_zones == written
        assert len(script.entities) == len(
            re.findall(r'^\s*"(?:obj_weapon_cache|point_controlpoint)"', text, re.I | re.M)
        )


@pytest.mark.corpus
def test_ministry_caches_come_back_with_positions(corpus_dir: Path) -> None:
    script = read_map_script(corpus_dir / "ministry_coop" / "ministry_coop.txt", "ministry_coop")
    caches = [e for e in script.entities if e.classname == "obj_weapon_cache"]
    assert [c.get("targetname") for c in caches] == ["cache_a", "cache_b", "cache_e"]
    assert caches[0].origin == (2457.0, -1057.0, 32.0)
    assert caches[2].origin == (-134.721619, -3306.582764, -271.96875)
