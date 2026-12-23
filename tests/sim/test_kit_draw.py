"""Live classes and the seeded draw of legal kits (`mapgen.sim.live_classes`, `mapgen.sim.kit_draw`)."""

import json
import re
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.build.theater import load
from mapgen.sim import live_classes, weapon_stats
from mapgen.sim.kit_draw import (
    BUDGET_RANGE,
    NOT_PLAYED,
    DrawnGun,
    DrawnKit,
    DrawSettings,
    Pool,
    draw_kit,
    draw_round,
    kit_cost,
    problems,
    stock_classes,
    stock_kit,
)

POOL = Pool.live()
SUPPORT = "template_support_security_coop"
RIFLEMAN = "template_rifleman_security_coop"
FIGHTER = "template_coop_fighter"
ROUNDS = 250
type Rounds = list[tuple[tuple[int, int], tuple[list[DrawnKit], list[DrawnKit]]]]


@pytest.fixture(scope="module")
def rounds() -> Rounds:
    return [draw_round(POOL, 7, r, (6, 6)) for r in range(ROUNDS)]


def _primary(kit: DrawnKit) -> str:
    found = [g.weapon for g in kit.guns if POOL.slots["weapons"][g.weapon]["slot"] == "primary"]
    return found[0] if found else "none"


def _type(kit: DrawnKit) -> str:
    name = _primary(kit)
    return name if name == "none" else POOL.type_of(name)


def _gap(first: list[DrawnKit], second: list[DrawnKit]) -> float:
    """The largest difference between two sides in a share of the primary types or of the kits up to a cost."""
    a, b = Counter(map(_type, first)), Counter(map(_type, second))
    types = max(abs(a[t] / len(first) - b[t] / len(second)) for t in {*a, *b})
    x, y = np.asarray([k.cost for k in first]), np.asarray([k.cost for k in second])
    return float(max(types, *(abs((x <= c).mean() - (y <= c).mean()) for c in range(int(max(x.max(), y.max())) + 1))))


def test_every_drawn_kit_is_legal_and_within_its_budget(rounds: Rounds) -> None:
    for budgets, sides in rounds:
        assert budgets[0] == budgets[1]
        assert BUDGET_RANGE[0] <= budgets[0] <= BUDGET_RANGE[1]
        for kit in (*sides[0], *sides[1]):
            assert problems(POOL, kit, budgets[0]) == []
            assert kit.cost == kit_cost(POOL, kit) <= budgets[0]


def test_every_drawn_kit_keeps_the_prices_the_access_and_the_counts_of_the_theater(rounds: Rounds) -> None:
    """The same rules, read here from the values of the live theater and not through the functions that draw."""
    theater = json.loads(live_classes.CLASSES_FILE.read_text())
    for (budget, _), sides in rounds:
        for kit in (*sides[0], *sides[1]):
            counts = dict(kit.explosives)
            bought = [
                *(("weapon", g.weapon) for g in kit.guns),
                *(("weapon_upgrade", u) for g in kit.guns for u in g.upgrades),
                # Each one in a slot is a purchase of its own.
                *(("weapon", name) for name, count in counts.items() for _ in range(count)),
                *(("weapon", name) for name in kit.class_tools),
                *(("gear", name) for name in kit.gear),
            ]
            allowed = {entry["value"] for entry in theater["classes"][kit.template]["allowed_items"]}
            price = 0
            for kind, name in bought:
                row = theater["items"][kind][name]
                price += row["cost"]["value"] if row["cost"] else 0
                assert row["teams"] is None or kit.team in row["teams"]["value"], name
                assert not (row["restricted"] and row["restricted"]["value"]) or f"{kind}:{name}" in allowed, name
            assert price == kit.cost <= budget
            for name, count in counts.items():
                # The theater counts the rounds in reserve; a launcher has one in the tube and none in reserve.
                assert 1 <= count <= max(theater["carry"][name]["value"], 1), name


def test_both_sides_have_the_same_kits_and_a_richer_side_shows(rounds: Rounds) -> None:
    first = [k for _, sides in rounds for k in sides[0]]
    second = [k for _, sides in rounds for k in sides[1]]
    # The 99.9 % limit of the two-sample test, for the number of kits here.
    limit = 1.95 * (2 / len(first)) ** 0.5
    assert _gap(first, second) < limit
    richer = DrawSettings(budgets=((2, 200), (2, 12)))
    drawn = [draw_round(POOL, 7, r, (6, 6), richer)[1] for r in range(ROUNDS)]
    assert _gap([k for s in drawn for k in s[0]], [k for s in drawn for k in s[1]]) > limit


def test_a_round_draws_the_same_kits_again_and_a_fixed_budget_holds() -> None:
    assert draw_round(POOL, 3, 5, (4, 4)) == draw_round(POOL, 3, 5, (4, 4))
    assert draw_round(POOL, 3, 5, (4, 4)) != draw_round(POOL, 3, 6, (4, 4))
    assert draw_round(POOL, 3, 5, (2, 2), budget=35)[0] == (35, 35)


def test_the_even_half_reaches_every_legal_primary() -> None:
    rng = np.random.default_rng(0)
    legal = set(POOL.legal("security", SUPPORT).guns["primary"])
    kits = [draw_kit(POOL, "security", SUPPORT, 120, rng, measured=False) for _ in range(800)]
    assert len(legal) == 52
    assert {_primary(k) for k in kits} == legal | {"none"}


@pytest.mark.parametrize("measured", [True, False])
def test_no_drawn_kit_pays_for_a_thing_that_no_bot_can_use(measured: bool) -> None:
    rng = np.random.default_rng(0)
    # Each name is one of the theater, so a wrong one cannot hide an item that is still drawn.
    assert set(POOL.slots["weapons"]) | set(POOL.stats["upgrades"]) >= NOT_PLAYED
    # The measured shares of a Rifleman hold no bundle, because too few people carried one. A class without shares of
    # its own takes those of all classes, and they hold it.
    classes = (("security", RIFLEMAN), ("insurgents", FIGHTER))
    kits = [draw_kit(POOL, *who, 120, rng, measured=measured) for who in classes for _ in range(800)]
    held = {name for k in kits for name in (*k.weapons(), *(u for g in k.guns for u in g.upgrades))}
    assert not held & NOT_PLAYED
    assert {"weapon_rpg7", "weapon_geballteladung"} <= held


def test_the_measured_half_has_the_measured_types_and_keeps_out_what_nobody_carried() -> None:
    rng = np.random.default_rng(0)
    kits = [draw_kit(POOL, "security", SUPPORT, 120, rng, measured=True) for _ in range(800)]
    shares = Counter(map(_type, kits))
    assert shares["lmg"] / len(kits) == pytest.approx(0.894, abs=0.04)
    assert shares["rifle"] / len(kits) == pytest.approx(0.074, abs=0.035)
    assert not {"weapon_famas", "weapon_g36c"} & {_primary(k) for k in kits}


@pytest.mark.parametrize("measured", [True, False])
def test_a_legal_kit_exists_at_the_lowest_budgets(measured: bool) -> None:
    rng = np.random.default_rng(0)
    for budget in (0, BUDGET_RANGE[0]):
        kits = [draw_kit(POOL, "security", RIFLEMAN, budget, rng, measured=measured) for _ in range(60)]
        assert all(problems(POOL, k, budget) == [] for k in kits)
        assert any(_primary(k) == "none" for k in kits)


def test_the_rules_refuse_cost_slot_class_and_upgrade() -> None:
    kit = DrawnKit(RIFLEMAN, "security", guns=(DrawnGun("weapon_m4a1", ("optic_aimpoint",)),))
    assert problems(POOL, kit, 4) == []
    assert "costs 4 supply points of 3" in problems(POOL, kit, 3)[0]
    two = replace(kit, guns=(DrawnGun("weapon_m4a1"), DrawnGun("weapon_acr")))
    assert "primary slot" in problems(POOL, two, 99)[0]
    assert problems(POOL, replace(two, gear=("primary_sling",)), 99) == []
    machine_gun = replace(kit, guns=(DrawnGun("weapon_m249"),))
    assert "may not buy weapon_m249" in problems(POOL, machine_gun, 99)[0]
    assert problems(POOL, replace(machine_gun, template=SUPPORT), 99) == []
    # The theater restricts no class for the RPG-7, and Security has access to it.
    assert problems(POOL, replace(kit, explosives=(("weapon_rpg7", 1),)), 99) == []
    wrong = replace(kit, guns=(DrawnGun("weapon_m4a1", ("ammo_ap_rpk",)),))
    assert "does not fit" in problems(POOL, wrong, 99)[0]
    assert "has a limit of 1" in "".join(problems(POOL, replace(kit, explosives=(("weapon_c4_clicker", 2),)), 99))


def test_the_kits_of_the_servers_bots_follow_the_buy_order_without_its_unused_items() -> None:
    assert len(stock_classes(POOL)) == 8
    assert sum(POOL.shares["stock_bots"][c]["share"] for c in stock_classes(POOL)) == pytest.approx(100, abs=0.2)
    for name in stock_classes(POOL):
        kit = stock_kit(POOL, name)
        order = {e["value"].partition(":")[2] for e in POOL.classes["classes"][name]["buy_order"]}
        assert {*kit.weapons(), *kit.gear, *(u for g in kit.guns for u in g.upgrades)} <= order
    # The server gives this class a gun that it may not buy.
    heavy = stock_kit(POOL, "template_coop_heavygunner")
    assert [g.weapon for g in heavy.guns] == ["weapon_mg42", "weapon_toz"]
    assert any("may not buy weapon_mg42" in p for p in problems(POOL, heavy, 999))


def test_the_class_file_and_the_stat_table_hold_the_same_items() -> None:
    assert set(POOL.stats["upgrades"]) == set(POOL.classes["items"]["weapon_upgrade"])
    assert set(POOL.stats["weapons"]) <= set(POOL.classes["items"]["weapon"])
    assert set(weapon_stats.load()["gear"]) <= set(POOL.classes["items"]["gear"])
    assert len(live_classes.slots(POOL.classes, "security")) == 12
    assert len(live_classes.slots(POOL.classes, "insurgents")) == 48


_THEATER = """
"theater" {
  "teams" {
    "security" { "squads" { "a" { "slot" "guard" } } }
    "insurgents" { "squads" { "b" { "slot" "raider" } } }
  }
  "player_templates" {
    "guard" { "team" "security" "allowed_items" { "weapon" "gun" } "buy_order" { "weapon" "gun" "weapon" "ghost" } }
    "raider" { "team" "insurgent" "buy_order" { "weapon" "nade" } }
  }
  "weapons" {
    "gun" { "weapon_slot" "primary" "weapon_cost" "3" "class_restricted" "1" }
    "nade" { "weapon_slot" "explosive" "team_access" "insurgent" "ammo_clip" { "ammo_type" "nades" } }
  }
  "weapon_upgrades" { "dot" { "upgrade_cost" "1" } }
  "player_gear" { "vest" { "gear_cost" "2" } }
  "ammo" { "nades" { "carry" "4" } }
}
"""


def _theater() -> bytes:
    """`_THEATER` with one name or brace on each line, as the parser wants it."""
    pairs = re.sub(r'("[^"]*" "[^"]*")', r"\1\n", _THEATER)
    return re.sub(r"([{}])", r"\n\1\n", pairs).encode()


def test_the_reader_keeps_access_costs_and_lists_a_name_with_no_definition() -> None:
    doc, again = (live_classes.document(load(lambda name: _theater(), "made_up.theater")) for _ in range(2))
    assert dumps(doc) == dumps(again)
    assert doc["classes"]["guard"]["undefined"] == ["weapon:ghost"]
    assert live_classes.may_buy(doc, "security", "guard", "weapon", "gun")
    assert not live_classes.may_buy(doc, "insurgents", "raider", "weapon", "gun")
    assert live_classes.may_buy(doc, "insurgents", "raider", "weapon", "nade")
    assert not live_classes.may_buy(doc, "security", "guard", "weapon", "nade")
    items = (("weapon", "gun"), ("weapon", "nade"), ("gear", "vest"))
    assert [live_classes.cost(doc, kind, name) for kind, name in items] == [3, 0, 2]
    assert doc["carry"]["nade"]["value"] == 4
