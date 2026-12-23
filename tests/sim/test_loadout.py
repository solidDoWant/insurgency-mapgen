"""Class kits as numbers with their sources, and the seeded loadout sampler."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import numpy as np
import pytest

from mapgen.sim import kit_values, loadout, weapon_stats
from mapgen.sim.guns import GUNS
from mapgen.sim.kits import kit_guns, kit_primaries, report_block

# Read from the stock buy orders by hand (the game's files, as listed in the stock theater report).
SECURITY_CLASSES = {
    "template_breacher_security",
    "template_demolitions_security",
    "template_designated_marksman_security",
    "template_engineer_security",
    "template_escort_security",
    "template_grenadier_security",
    "template_recon_security",
    "template_rifleman_security",
    "template_sniper_security",
    "template_specialist_security",
    "template_support_security",
}
INSURGENT_CLASSES = {
    "template_bomber_insurgent",
    "template_fighter_insurgent",
    "template_machinegunner_insurgent",
    "template_militant_insurgent",
    "template_rocketeer_insurgent",
    "template_sapper_insurgent",
    "template_scout_insurgent",
    "template_sharpshooter_insurgent",
    "template_sniper_insurgent",
    "template_specialist_insurgent",
    "template_striker_insurgent",
}


def test_sampler_draws_from_the_stock_classes_of_each_team() -> None:
    assert set(loadout.stock_classes("security")) == SECURITY_CLASSES
    assert set(loadout.stock_classes("insurgents")) == INSURGENT_CLASSES


def test_every_kit_primary_has_reloads_and_a_measured_weapon_takes_no_stand_in() -> None:
    block = report_block()
    reloads = block["reloads"]
    assert isinstance(reloads, dict)
    for weapon in ("weapon_fal", "weapon_sks", "weapon_aks74u", "weapon_m1a1", "weapon_mp40"):
        assert weapon not in reloads
    for weapon in kit_primaries():
        gun = kit_guns([weapon])[0]
        if not gun.round_by_round:
            assert gun.missing() == ()


def test_a_class_gets_its_buy_order_kit() -> None:
    kit = loadout.kit("template_breacher_security")
    assert kit.primary == "weapon_m590"
    assert kit.engagement_class == "shotgun"
    assert kit.secondary == "weapon_m9"
    assert kit.explosives == ("weapon_m67",)
    assert kit.explosive_count == 3
    assert kit.armour == "sec_light_armor"
    assert kit.optic == "optic_2xaimpoint"
    rifleman = loadout.kit("template_rifleman_security")
    assert (rifleman.secondary, rifleman.armour, rifleman.optic) == ("none", "sec_heavy_armor", "none")
    assert rifleman.effective_range is not None
    assert rifleman.effective_range.value == 10000
    assert rifleman.magazine == 30


def test_a_kit_without_armour_or_explosives_says_none() -> None:
    sniper = loadout.kit("template_sniper_insurgent")
    assert sniper.explosives == ()
    assert sniper.explosive_count == 0
    striker = loadout.kit("template_striker_insurgent")
    assert striker.armour == "none"
    assert striker.explosives == ("weapon_rpg7",)


def test_every_kit_value_carries_its_file_and_key() -> None:
    doc = kit_values.load()
    for cls in doc["classes"].values():  # ty: ignore[missing-attribute]
        for entry in cls["buy_order"]:
            assert entry["file"]
            assert entry["key"].startswith("theater/player_templates/")
    for row in doc["weapons"].values():  # ty: ignore[missing-attribute]
        for entry in row.values():
            assert entry["file"].endswith(".theater")
            assert entry["key"].startswith("theater/weapons/")
    for template in loadout.stock_classes("security"):
        kit = loadout.kit(template)
        for _, value in kit.recoil:
            assert value.file
            assert value.key.startswith("theater/weapons/")


def test_classes_follow_the_uniform_distribution_at_a_fixed_seed() -> None:
    n = 11000
    counts = Counter(k.template for k in loadout.sample(np.random.SeedSequence(7), "security", n))
    assert set(counts) == SECURITY_CLASSES
    expected = n / len(SECURITY_CLASSES)
    chi2 = sum((c - expected) ** 2 / expected for c in counts.values())
    # 10 degrees of freedom: 29.59 is the 0.001 critical value (the insurgents have 11 classes, too).
    assert chi2 < 29.59


def test_sampled_agents_take_the_kit_of_their_class() -> None:
    for sampled in loadout.sample(3, "insurgents", 40):
        assert sampled == loadout.kit(sampled.template)
        assert sampled.team == "insurgents"


def test_a_round_gives_the_same_loadouts_in_any_batch() -> None:
    seeds = np.random.SeedSequence(5).spawn(4)
    alone = loadout.sample(seeds[2], "security", 6)
    in_batch = loadout.sample(np.random.SeedSequence(5).spawn(1000)[2], "security", 6)
    assert alone == in_batch
    assert loadout.sample(seeds[2], "security", 3) == alone[:3]
    assert loadout.sample(seeds[2], "security", 6) != loadout.sample(seeds[3], "security", 6)


def test_same_seed_gives_the_same_bytes() -> None:
    first = repr(loadout.sample(11, "security", 30))
    assert first == repr(loadout.sample(11, "security", 30))


def test_kit_document_regenerates_byte_identical_and_holds_no_theater_text() -> None:
    raw = kit_values.VALUES_FILE.read_text(encoding="ascii")
    doc = json.loads(raw)
    assert kit_values.to_bytes(doc) == raw.encode("ascii")
    # Names and numbers only: every string value is a definition name or a file or key path.
    for cls in doc["classes"].values():
        assert set(cls) == {"buy_order", "explosives", "primary", "secondary", "team", "team_file", "team_key"}


def test_every_kit_primary_has_an_engagement_class() -> None:
    for template in loadout.stock_classes("security") + loadout.stock_classes("insurgents"):
        assert loadout.kit(template).primary in GUNS
        assert loadout.kit(template).engagement_class in {
            "rifle",
            "smg",
            "shotgun",
            "sniper",
            "marksman",
            "machine_gun",
        }


def test_the_class_of_a_gun_is_read_from_the_theater_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """An environment with drawn kits asks for thousands of rows of a few guns."""
    load, reads = weapon_stats.load, []

    def counted() -> dict[str, Any]:
        reads.append(1)
        return load()

    monkeypatch.setattr(weapon_stats, "load", counted)
    loadout.engagement_class.cache_clear()
    names = sorted(load()["weapons"])
    first = [loadout.engagement_class(name) for name in names]
    count = len(reads)
    assert count >= 1
    assert [loadout.engagement_class(name) for name in names * 20] == first * 20
    assert len(reads) == count
