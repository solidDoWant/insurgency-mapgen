"""Class mixes and kits stay inside the slot limits and the supply budget; a kit change waits."""

from hypothesis import given
from hypothesis import strategies as st

from mapgen.sim import class_choice as cc


def entry(value: object) -> dict[str, object]:
    return {"file": "f", "key": "k", "value": value}


DOC: dict[str, object] = {
    "squads": {
        "security": [
            [entry("rifle"), entry("rifle"), entry("medic")],
            [entry("rifle"), entry("gunner")],
        ],
        "insurgents": [],
    },
    "costs": {
        "weapon_cost": {"weapon_a": entry(5), "weapon_b": entry(50)},
        "upgrade_cost": {"optic": entry(10)},
        "gear_cost": {"vest": entry(40), "rig": entry(30)},
    },
    "supply_budget": {
        "mp_supply_token_base": entry(100),
        "mp_supply_token_bot_base": entry(999),
        "sm_supply_bot_tokens": entry(120),
    },
}
LIMITS = cc.SquadLimits.from_document(DOC, "security")
NAMES = ["rifle", "medic", "gunner", "sniper"]
ITEMS = [("weapon", "weapon_a"), ("weapon", "weapon_b"), ("weapon_upgrade", "optic"), ("gear", "vest"), ("gear", "rig")]


def test_a_squad_may_hold_a_template_only_as_often_as_it_has_slots() -> None:
    assert cc.valid_mix(LIMITS, [["rifle", "rifle", "medic"], ["rifle"]])
    assert not cc.valid_mix(LIMITS, [["rifle", "rifle", "rifle"], ["rifle"]])  # third rifle: no slot
    assert not cc.valid_mix(LIMITS, [["rifle"], ["medic"]])  # the medic slot is in the other squad
    assert not cc.valid_mix(LIMITS, [["rifle"]])  # a squad is missing


@given(st.lists(st.lists(st.sampled_from(NAMES), max_size=6), max_size=4))
def test_no_requested_class_mix_breaks_the_slot_limits_after_clamping(wanted: list[list[str]]) -> None:
    mix = cc.clamp_mix(LIMITS, wanted)
    assert cc.valid_mix(LIMITS, mix)
    assert [len(m) for m in mix] == [3, 2]


def test_a_legal_request_is_kept_and_the_scripted_mix_is_the_roster() -> None:
    assert cc.clamp_mix(LIMITS, [["medic", "rifle"], ["gunner"]])[0][:2] == ("medic", "rifle")
    assert cc.scripted_mix(LIMITS) == (("rifle", "rifle", "medic"), ("rifle", "gunner"))
    assert cc.valid_mix(LIMITS, cc.scripted_mix(LIMITS))


def test_a_kit_costing_exactly_the_budget_fits_and_one_point_more_does_not() -> None:
    # 5 + 50 + 10 + 40 + 30 = 135: over 120 by 15; without the 30-point rig it is 105.
    assert cc.kit_cost(DOC, ITEMS) == 135
    assert cc.fit_kit(DOC, ITEMS[:4]) == tuple(ITEMS[:4])  # 105
    tight = {**DOC, "supply_budget": {**DOC["supply_budget"], "sm_supply_bot_tokens": entry(104)}}  # type: ignore[dict-item]
    assert cc.fit_kit(tight, ITEMS[:4]) == tuple(ITEMS[:3])  # the vest (40) would make 105


@given(st.lists(st.sampled_from(ITEMS), max_size=8), st.sampled_from(["player", "bot"]))
def test_no_fitted_kit_goes_over_the_supply_points(wanted: list[tuple[str, str]], who: str) -> None:
    assert cc.kit_cost(DOC, cc.fit_kit(DOC, wanted, who)) <= cc.budget(DOC, who)


def test_the_player_and_the_bot_budget_come_from_their_own_keys() -> None:
    assert (cc.budget(DOC, "player"), cc.budget(DOC, "bot")) == (100, 120)


def test_a_kit_change_waits_for_a_respawn_or_a_resupply() -> None:
    old, new = (("weapon", "weapon_a"),), (("weapon", "weapon_b"),)
    state = cc.KitState(old)
    state.request(new)
    assert state.kit == old
    assert state.pending == new
    state.respawn()
    assert state.kit == new
    assert state.pending is None
    state.request(old)
    assert state.kit == new
    state.resupply()
    assert state.kit == old
