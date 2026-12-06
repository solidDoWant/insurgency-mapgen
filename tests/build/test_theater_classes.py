"""The Security squad slot chosen for each weapon, on synthetic theaters written in code."""

from pathlib import Path

import pytest
from srctools.vpk import VPK

from mapgen.build import theater as th
from mapgen.build.theater_classes import CHECKPOINT_THEATER, read_weapon_slots, security_slots, weapon_slots

BASE = """
"theater"
{
    "player_templates"
    {
        "template_base"
        {
            "IsBase" "1"
            "allowed_items"
            {
                "weapon" "weapon_m9"
            }
        }
        "template_rifleman"
        {
            "allowed_items"
            {
                "weapon" "weapon_m4a1"
                "weapon" "weapon_ump45"
            }
        }
        "template_support"
        {
            "allowed_items"
            {
                "weapon" "weapon_m249"
            }
        }
        "template_marksman"
        {
            "import" "template_base"
            "allowed_items"
            {
                "weapon" "weapon_M40A1"
            }
        }
        "template_insurgent"
        {
            "allowed_items"
            {
                "weapon" "weapon_akm"
            }
        }
    }
}
"""

CHECKPOINT = """
"#base" "default.theater"
"theater"
{
    "teams"
    {
        "security"
        {
            "squads"
            {
                "#Fireteam_Alpha"
                {
                    "#Squad_A" "template_rifleman"
                    "#Squad_B" "template_marksman"
                }
                "#Fireteam_Bravo"
                {
                    "#Squad_A" "template_rifleman"
                    "#Squad_C" "template_marksman"
                    "#Squad_D" "template_support"
                }
            }
        }
        "insurgents"
        {
            "squads"
            {
                "#Cell"
                {
                    "#Fighter" "template_insurgent"
                }
            }
        }
    }
}
"""


def _theater(tmp_path: Path) -> th.Theater:
    (tmp_path / "default.theater").write_text(BASE, encoding="latin-1")
    (tmp_path / CHECKPOINT_THEATER).write_text(CHECKPOINT, encoding="latin-1")
    return th.load(th.directory_reader(tmp_path), CHECKPOINT_THEATER)


def test_security_slots_count_squads_and_slots_from_zero_in_theater_order(tmp_path: Path) -> None:
    assert security_slots(_theater(tmp_path)) == [
        (0, 0, "template_rifleman"),
        (0, 1, "template_marksman"),
        (1, 0, "template_rifleman"),
        (1, 1, "template_marksman"),
        (1, 2, "template_support"),
    ]


def test_each_weapon_gets_the_first_security_slot_whose_class_can_carry_it(tmp_path: Path) -> None:
    slots = weapon_slots(_theater(tmp_path), ["weapon_m249", "weapon_m40a1", "weapon_m4a1", "weapon_m9"])
    # The support class is only in the third slot of the second squad, and the marksman class names the
    # weapon in another case. Its own "weapon" key wins over its base's in the merge, so no class keeps
    # the pistol.
    assert slots == {"weapon_m249": (1, 2), "weapon_m40a1": (0, 1), "weapon_m4a1": (0, 0)}


def test_a_weapon_that_no_security_class_can_carry_has_no_slot(tmp_path: Path) -> None:
    # Only an insurgent class carries the AKM, and no class carries the M590.
    assert weapon_slots(_theater(tmp_path), ["weapon_akm", "weapon_m590"]) == {}


def test_a_theater_without_security_squads_gives_no_slot(tmp_path: Path) -> None:
    (tmp_path / "default.theater").write_text(BASE, encoding="latin-1")
    theater = th.load(th.directory_reader(tmp_path), "default.theater")
    assert weapon_slots(theater, ["weapon_m4a1"]) == {}


def _archive(tmp_path: Path) -> Path:
    path = tmp_path / "game" / "insurgency_misc_dir.vpk"
    path.parent.mkdir()
    with VPK(path, mode="w") as archive:
        archive.add_file("scripts/theaters/default.theater", BASE.encode("latin-1"))
        archive.add_file("scripts/theaters/default_checkpoint.theater", b'"theater" {}\n')
    return path


def test_a_named_theater_is_read_from_the_loose_file_next_to_the_archive(tmp_path: Path) -> None:
    archive = _archive(tmp_path)
    folder = archive.parent / "scripts" / "theaters"
    folder.mkdir(parents=True)
    (folder / "tug39.theater").write_text(CHECKPOINT, encoding="latin-1")
    slots = read_weapon_slots(archive, ["weapon_m4a1", "weapon_m249"], "tug39")
    assert slots == {"weapon_m249": (1, 2), "weapon_m4a1": (0, 0)}
    # The stock theater of the archive has no squads.
    assert read_weapon_slots(archive, ["weapon_m4a1"]) == {}


def test_a_named_theater_that_is_not_installed_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(th.TheaterError, match="not found"):
        read_weapon_slots(_archive(tmp_path), ["weapon_m4a1"], "missing")
