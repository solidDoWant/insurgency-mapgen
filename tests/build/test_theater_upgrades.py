"""The stock-theater upgrade list, on synthetic theaters built in code."""

import json
import re

import pytest

from mapgen.build import theater_upgrades as tu

DEFAULT = """
"theater"
{
	"#base"	"default_upgrades.theater"
	"weapons"
	{
		"weapon_m4a1"
		{
			"allowed_weapon_upgrades" { "0" "ext_mag" "1" "scope" "2" "extra_reload" }
		}
		"weapon_unused" { "allowed_weapon_upgrades" { "0" "ext_mag" } }
	}
	"player_templates"
	{
		"template_bot_rifleman"
		{
			"buy_order" { "0" "weapon_m4a1" }
			"weapon_upgrades" { "0" "ext_mag" }
		}
		"template_player"
		{
			"buy_order" { "0" "weapon_m4a1" }
			"weapon_upgrades" { "0" "extra_reload" }
		}
	}
}
"""
BASE = """
"theater"
{
	"weapon_upgrades"
	{
		"ext_mag" { "magazine_capacity" "40" "price" "2" }
		"scope" { "zoom" "4" }
		"extra_reload" { "reload_time_scale" "0.8" }
	}
}
"""
FILES = {"scripts/theaters/default.theater": DEFAULT, "scripts/theaters/default_upgrades.theater": BASE}


def lines(text: str) -> str:
    """One name, pair or brace per line: the layout the game's files use and srctools needs."""
    out: list[str] = []
    pending: list[str] = []
    for token in re.findall(r'"[^"]*"|[{}]', text):
        if token in "{}":
            out += [*pending, token]
            pending = []
        else:
            pending.append(token)
            if len(pending) == 2:
                out.append(" ".join(pending))
                pending = []
    return "\n".join(out)


def read(name: str) -> bytes | None:
    text = FILES.get(name) or FILES.get("scripts/theaters/" + name)
    return None if text is None else lines(text).encode()


def test_lists_kit_weapons_with_magazine_and_reload_upgrades_and_bot_use() -> None:
    report = tu.upgrade_report(tu.load_theater(read, "scripts/theaters/default.theater"))

    assert report["bot_upgrades"] == ["ext_mag"]
    assert report["weapons"] == [
        {
            "weapon": "weapon_m4a1",
            "upgrades": [
                {"name": "ext_mag", "fields": {"magazine_capacity": "40"}, "used_by_bots": True},
                {"name": "extra_reload", "fields": {"reload_time_scale": "0.8"}, "used_by_bots": False},
            ],
        }
    ]


def test_output_is_byte_identical_across_runs_and_has_a_schema_version() -> None:
    first = tu.report_json(tu.load_theater(read, "scripts/theaters/default.theater"))
    second = tu.report_json(tu.load_theater(read, "scripts/theaters/default.theater"))

    assert first == second
    assert json.loads(first)["schema_version"] == tu.SCHEMA_VERSION


def test_a_base_chain_deeper_than_the_bound_is_refused() -> None:
    def chain(name: str) -> bytes:
        index = int(name.rsplit("_", maxsplit=1)[-1].split(".", maxsplit=1)[0]) if "_" in name else 0
        return lines(f'"theater" {{ "#base" "n_{index + 1}.theater" }}').encode()

    with pytest.raises(tu.TheaterError, match="deeper"):
        tu.load_theater(chain, "n_0.theater")


def test_a_base_chain_of_exactly_the_bound_loads() -> None:
    def chain(name: str) -> bytes:
        index = int(name.split("_")[1].split(".", maxsplit=1)[0])
        base = f'"#base" "n_{index + 1}.theater"' if index < tu.MAX_BASE_DEPTH else ""
        return lines(f'"theater" {{ {base} }}').encode()

    assert tu.load_theater(chain, "n_0.theater") == {}


def test_a_base_loop_is_refused() -> None:
    with pytest.raises(tu.TheaterError):
        tu.load_theater(lambda _n: lines('"theater" { "#base" "a.theater" }').encode(), "a.theater")


def test_a_file_over_the_size_bound_is_refused() -> None:
    big = b'"theater" {}' + b" " * tu.MAX_FILE_BYTES
    with pytest.raises(tu.TheaterError, match="larger"):
        tu.load_theater(lambda _n: big, "a.theater")
    exact = b'"theater" {}'
    exact += b" " * (tu.MAX_FILE_BYTES - len(exact))
    assert tu.load_theater(lambda _n: exact, "a.theater") == {}


def test_a_missing_base_file_is_refused() -> None:
    with pytest.raises(tu.TheaterError, match="not found"):
        tu.load_theater(
            lambda n: lines('"theater" { "#base" "gone.theater" }').encode() if n == "a.theater" else None, "a.theater"
        )
