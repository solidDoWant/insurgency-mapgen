"""The theater report reads the blocks that hold an optic's zoom, on synthetic theaters built in code."""

from mapgen.build import theater as th
from tests.build.test_theater import by_name, reader

THEATER = """
"theater"
{
    "weapon_upgrades"
    {
        "optic_test"
        {
            "upgrade_cost" "2"
            "optics_fov_override" { "fov_wpn_scope" "16" "fov_wpn_ironsight" "39" }
        }
    }
    "weapons"
    {
        "weapon_rifle"
        {
            "optics" { "optic_reticle_size" "3" }
            "fov" { "fov_wpn_ironsight" "60" "fov_wpn_default" "70" }
        }
    }
}
"""


def test_the_report_reads_an_optics_fov_override_of_an_upgrade() -> None:
    loaded = th.load(reader({"t.theater": THEATER}), "t.theater")
    upgrade = by_name(th.records(loaded)["weapon_upgrades"], "optic_test")
    assert upgrade.values["optics_fov_override/fov_wpn_scope"].value == 16
    assert upgrade.values["optics_fov_override/fov_wpn_ironsight"].value == 39
    rifle = by_name(th.records(loaded)["weapons"], "weapon_rifle")
    assert rifle.values["optics/optic_reticle_size"].value == 3
    assert rifle.values["fov/fov_wpn_ironsight"].value == 60
    assert rifle.values["fov/fov_wpn_default"].value == 70
