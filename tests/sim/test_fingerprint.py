"""The fingerprint compare tiers and the sidecar file."""

import copy
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import fingerprint, level1order, model_versions
from mapgen.sim.curriculum import LEVEL1_MANY_V_MANY
from mapgen.sim.fingerprint import Verdict, compare
from mapgen.sim.grenadestage import ACTIONS, THROW_FEATURES
from mapgen.sim.level1env import Level1Config
from mapgen.sim.settings import PositionNoise
from mapgen.sim.trainer import Level0Net, TrainConfig


def base() -> dict[str, object]:
    return {
        "layout": {
            "observation": {"base": 22},
            "rays": {"step": 16.0},
            "order_interface": 0,
            "action_heads": {"move": 3},
        },
        "models": {"movement": 1, "gun": 1, "aim_model": {"aim_spread": 0.5}},
    }


def test_identical_fingerprints_are_ok() -> None:
    assert compare(base(), base()) == Verdict("ok")


@pytest.mark.parametrize("field", ["observation", "rays", "order_interface", "action_heads"])
def test_a_layout_change_means_retrain_naming_the_field(field: str) -> None:
    current = copy.deepcopy(base())
    layout = current["layout"]
    assert isinstance(layout, dict)
    layout[field] = "changed"
    assert compare(base(), current) == Verdict("retrain", (field,))


def test_a_layout_field_added_or_removed_means_retrain() -> None:
    current = copy.deepcopy(base())
    current["layout"]["extra"] = 1  # ty: ignore[invalid-assignment]
    assert compare(base(), current) == Verdict("retrain", ("extra",))
    assert compare(current, base()) == Verdict("retrain", ("extra",))


def test_a_model_change_means_reexamine_listing_the_models_sorted() -> None:
    current = copy.deepcopy(base())
    current["models"]["movement"] = 2  # ty: ignore[invalid-assignment]
    current["models"]["aim_model"] = {"aim_spread": 0.6}  # ty: ignore[invalid-assignment]
    assert compare(base(), current) == Verdict("reexamine", ("aim_model", "movement"))


def test_layout_change_wins_over_a_model_change() -> None:
    current = copy.deepcopy(base())
    current["layout"]["rays"] = "changed"  # ty: ignore[invalid-assignment]
    current["models"]["gun"] = 2  # ty: ignore[invalid-assignment]
    assert compare(base(), current) == Verdict("retrain", ("rays",))


def test_a_model_added_since_the_checkpoint_means_reexamine() -> None:
    current = copy.deepcopy(base())
    current["models"]["ladders"] = 1  # ty: ignore[invalid-assignment]
    assert compare(base(), current) == Verdict("reexamine", ("ladders",))


def test_the_current_code_matches_its_own_fingerprint() -> None:
    assert compare(
        fingerprint.level0_fingerprint(TrainConfig()), fingerprint.level0_fingerprint(TrainConfig())
    ) == Verdict("ok")
    assert compare(
        fingerprint.level1_fingerprint(Level1Config()), fingerprint.level1_fingerprint(Level1Config())
    ) == Verdict("ok")


def test_a_checkpoint_without_a_fingerprint_means_retrain_naming_the_fingerprint() -> None:
    assert compare(None, base()) == Verdict("retrain", ("fingerprint",))


def test_a_missing_sidecar_reads_as_none(tmp_path: Path) -> None:
    assert fingerprint.read_sidecar(tmp_path / "step-00000001.msgpack") is None


@pytest.mark.parametrize(
    ("changed", "field"),
    [
        ({"senses": True}, "observation"),
        ({"weapon_lowering": True}, "observation"),
        ({"episode_loadout": True}, "observation"),
        ({"urgency": True}, "observation"),
        ({"ladder_training": True}, "observation"),
        ({"orders": True}, "observation"),
        ({"rays": 8}, "rays"),
        ({"ray_step": 24.0}, "rays"),
        ({"ray_refresh": 4}, "rays"),
        ({"ray_crouch": True}, "rays"),
        ({"rays": 8, "ring_encoder": "conv"}, "rays"),
    ],
)
def test_the_run_config_changes_the_level0_layout(changed: dict[str, Any], field: str) -> None:
    extra: dict[str, Any] = {"rays": 8} if "ring_encoder" in changed else {}
    base_config = TrainConfig(**extra)
    verdict = compare(
        fingerprint.level0_fingerprint(base_config), fingerprint.level0_fingerprint(TrainConfig(**changed))
    )
    assert verdict == Verdict("retrain", (field,))


def test_level0_fingerprint_names_layout_and_models() -> None:
    document = fingerprint.level0_fingerprint(TrainConfig())
    assert sorted(document["layout"]) == ["action_heads", "observation", "order_interface", "rays"]
    assert {
        "movement",
        "gun",
        "recoil",
        "hit_model",
        "ladders",
        "weapon_lowering",
        "pickup",
        "turn_aim_limits",
        "exam",
        "aim_model",
        "human_limits_mode",
    } <= set(document["models"])


def test_human_limits_mode_is_a_model(monkeypatch: pytest.MonkeyPatch) -> None:
    before = fingerprint.level0_fingerprint(TrainConfig())
    monkeypatch.setattr(
        "mapgen.sim.settings.HUMAN_LIMITS_MODE", "off" if before["models"]["human_limits_mode"] != "off" else "all"
    )
    assert compare(before, fingerprint.level0_fingerprint(TrainConfig())) == Verdict(
        "reexamine", ("human_limits_mode",)
    )


def test_level1_layout_holds_the_flat_input_fields() -> None:
    flat = fingerprint.level1_fingerprint(Level1Config())["layout"]["observation"]["flat_input"]
    assert {
        "kinds",
        "hit_seconds",
        "count_scale",
        "units",
        "knob_names",
        "route_width",
        "urgencies",
        "settings",
        "parts_sha256",
    } <= set(flat)


def test_level1_fingerprint_holds_level0_as_a_model() -> None:
    level0 = fingerprint.level0_fingerprint(TrainConfig())
    assert fingerprint.level1_fingerprint(Level1Config(), level0)["models"]["level0"] == level0
    assert fingerprint.level1_fingerprint(Level1Config())["models"]["level0"] == "scripted"


def test_sidecar_sits_beside_the_checkpoint_and_is_byte_identical_across_runs(tmp_path: Path) -> None:
    checkpoint = tmp_path / "step-00000040.msgpack"
    checkpoint.write_bytes(b"weights")
    first = fingerprint.write_sidecar(checkpoint, fingerprint.level0_fingerprint(TrainConfig())).read_bytes()
    second = fingerprint.write_sidecar(checkpoint, fingerprint.level0_fingerprint(TrainConfig())).read_bytes()
    assert fingerprint.sidecar_path(checkpoint).name == "step-00000040.fingerprint.json"
    assert first == second
    assert checkpoint.read_bytes() == b"weights"
    assert fingerprint.read_sidecar(checkpoint) == fingerprint.level0_fingerprint(TrainConfig())


@pytest.mark.parametrize(
    ("changed", "field"),
    [
        ({"position_noise": PositionNoise()}, "observation"),
        ({"team_counts": True}, "observation"),
        ({"kit_stats": True}, "observation"),
        ({"contract": True}, "observation"),
        ({"area_rows": 6}, "observation"),
        ({"heads": True}, "action_heads"),
        ({"urgency": True}, "action_heads"),
    ],
)
def test_the_level1_config_changes_the_level1_layout(changed: dict[str, Any], field: str) -> None:
    verdict = compare(
        fingerprint.level1_fingerprint(Level1Config(contract=False)),
        fingerprint.level1_fingerprint(replace(Level1Config(contract=False), **changed)),
    )
    assert verdict == Verdict("retrain", (field,))


def test_level1_action_heads_list_only_the_heads_that_are_on() -> None:
    def heads(**on: Any) -> set[str]:
        return set(
            fingerprint.level1_fingerprint(Level1Config(contract=False, **on))["layout"]["action_heads"]["heads"]
        )

    assert heads() == set()
    assert heads(urgency=True) == {"urgency"}
    assert heads(heads=True) == heads(heads=True, urgency=True) - {"urgency"}
    assert "urgency" in heads(heads=True, urgency=True)


def test_the_level1_fingerprint_records_the_order_rows_only_with_the_contract_on() -> None:
    assert "order" not in fingerprint.level1_fingerprint(Level1Config(contract=False))["layout"]["observation"]
    order = fingerprint.level1_fingerprint(Level1Config(contract=True))["layout"]["observation"]["order"]
    assert order == {
        "fields": [
            "order_kind",
            "order_center",
            "order_urgency",
            "order_waypoints",
            "watch_point",
            "has_watch",
            "order_age",
            "utility_kind",
            "utility_center",
            "utility_age",
        ],
        "goals": ["move", "take", "hold", "leave"],
        "utility_kinds": ["frag", "smoke", "launcher", "flash", "c4", "bundle", "fire", "incendiary"],
        "waypoints": 3,
        "route_rejoin": 512.0,
        "urgency_stream": 0x0E6C,
    }


def test_a_change_to_the_order_rows_means_retrain(monkeypatch: pytest.MonkeyPatch) -> None:
    before = fingerprint.level1_fingerprint(Level1Config(contract=True))
    monkeypatch.setattr(level1order, "LAYOUT", {**level1order.LAYOUT, "waypoints": 4})
    after = fingerprint.level1_fingerprint(Level1Config(contract=True))
    assert compare(before, after) == Verdict("retrain", ("observation",))


def test_the_item_slots_are_recorded_with_the_contract_on_and_a_change_means_retrain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mapgen.sim import level1items  # noqa: PLC0415

    assert "items" not in fingerprint.level1_fingerprint(Level1Config(contract=False))["layout"]["observation"]
    before = fingerprint.level1_fingerprint(Level1Config(contract=True))
    assert before["layout"]["observation"]["items"]["slots"] == 4
    monkeypatch.setattr(level1items, "LAYOUT", {**level1items.LAYOUT, "slots": 5})
    after = fingerprint.level1_fingerprint(Level1Config(contract=True))
    assert compare(before, after) == Verdict("retrain", ("observation",))


def _kernel(rows: int, columns: int = 4) -> dict[str, Any]:
    return {"kernel": np.zeros((rows, columns))}


def _level0_params(width: int) -> dict[str, Any]:
    return {"params": {"Dense_0": _kernel(width), "Dense_1": _kernel(4)}}


def test_the_level0_fingerprint_records_the_input_width_the_saved_network_has() -> None:
    config = TrainConfig()
    params = Level0Net(hidden=8).init(jax.random.key(0), jnp.zeros((1, 37)))
    assert fingerprint.level0_fingerprint(config, params)["layout"]["input_width"] == 37


def test_a_level0_network_with_another_input_width_means_retrain_even_when_the_config_is_the_same() -> None:
    config = TrainConfig()
    stored = fingerprint.level0_fingerprint(config, _level0_params(40))
    assert compare(stored, fingerprint.level0_fingerprint(config, _level0_params(40))) == Verdict("ok")
    wider = fingerprint.level0_fingerprint(config, _level0_params(41))
    assert compare(stored, wider) == Verdict("retrain", ("input_width",))


def test_the_grenade_checkpoint_records_the_throw_head_and_its_input_width() -> None:
    params = {"level0": _level0_params(40), "throw": {"Dense_0": _kernel(17), "Dense_1": _kernel(4)}}
    heads = fingerprint.level0_fingerprint(TrainConfig(), params, throw_head=True)
    assert heads["layout"]["input_width"] == 40
    assert heads["layout"]["throw_input_width"] == 17
    assert heads["layout"]["action_heads"]["throw"] == {"outputs": ACTIONS, "features": THROW_FEATURES}
    plain = fingerprint.level0_fingerprint(TrainConfig(), _level0_params(40))
    assert compare(plain, heads) == Verdict("retrain", ("action_heads",))


def test_the_level1_fingerprint_records_both_input_widths_of_the_saved_network() -> None:
    def params(areas: int, flat: int) -> dict[str, Any]:
        return {"params": {"Dense_0": _kernel(areas), "Dense_1": _kernel(4), "Dense_2": _kernel(flat)}}

    stored = fingerprint.level1_fingerprint(Level1Config(), params=params(9, 70))
    assert stored["layout"]["input_widths"] == {"area_row": 9, "pooled_and_flat": 70}
    assert compare(stored, fingerprint.level1_fingerprint(Level1Config(), params=params(9, 70))) == Verdict("ok")
    for other in (params(10, 70), params(9, 71)):
        verdict = compare(stored, fingerprint.level1_fingerprint(Level1Config(), params=other))
        assert verdict == Verdict("retrain", ("input_widths",))


def test_the_stage_team_sizes_change_the_level1_layout() -> None:
    sized = Level1Config(stage=LEVEL1_MANY_V_MANY.stage, learners=2, opponents_count=2)
    other = Level1Config(stage=LEVEL1_MANY_V_MANY.stage, learners=3, opponents_count=2)
    assert sized.team_sizes() != other.team_sizes()
    verdict = compare(fingerprint.level1_fingerprint(sized), fingerprint.level1_fingerprint(other))
    assert verdict == Verdict("retrain", ("observation",))


def test_the_loadout_layout_records_the_weapon_stat_vector_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    from mapgen.sim import weapon_stats  # noqa: PLC0415

    config = TrainConfig(episode_loadout=True)
    stored = fingerprint.level0_fingerprint(config)
    doc = weapon_stats.load()
    assert stored["layout"]["observation"]["weapon_stats"] == weapon_stats.fingerprint(doc)
    # A checkpoint trained before the stat vectors (no weapon-stat layout) cannot read the new input.
    older = copy.deepcopy(stored)
    del older["layout"]["observation"]["weapon_stats"]
    assert compare(older, stored) == Verdict("retrain", ("observation",))
    # The checkpoint learnt that only the damage follows the draw: a vector whose gun values follow it too is new.
    assert stored["layout"]["observation"]["weapon_draw"] == "damage_only"
    from mapgen.sim import level0loadout  # noqa: PLC0415

    with monkeypatch.context() as patched:
        patched.setattr(level0loadout, "WEAPON_DRAW", "full_gun")
        assert compare(stored, fingerprint.level0_fingerprint(config)) == Verdict("retrain", ("observation",))
    # The played columns follow the gun mode: a checkpoint that read 0 in the reload columns cannot read them filled.
    aim = fingerprint.level0_fingerprint(TrainConfig(episode_loadout=True, guns="aim"))
    full = fingerprint.level0_fingerprint(TrainConfig(episode_loadout=True, guns="full"))
    aim_columns = aim["layout"]["observation"]["weapon_played_columns"]
    full_columns = full["layout"]["observation"]["weapon_played_columns"]
    assert "fire_cycle" in aim_columns
    assert "reload_empty" not in aim_columns
    assert "reload_empty" in full_columns
    assert full_columns == sorted(full_columns)
    assert compare(aim, full) == Verdict("retrain", ("observation",))
    # The pellet count is played only with a drawn gun, so a run without the draw keeps its fingerprint.
    from mapgen.sim import level0loadout  # noqa: PLC0415

    for mode, columns in (("aim", aim_columns), ("full", full_columns)):
        assert "projectile_pellets" not in columns
        assert "projectile_pellets" in level0loadout.played_columns(mode, drawn=True)
        assert "projectile_pellets" not in level0loadout.played_columns(mode)
    # A new vector layout or new scales mean retrain too.
    rescaled = copy.deepcopy(doc)
    rescaled["scales"]["fire_cycle"]["hi"] = float(rescaled["scales"]["fire_cycle"]["hi"]) * 2
    monkeypatch.setattr(weapon_stats, "load", lambda *_: rescaled)
    assert compare(stored, fingerprint.level0_fingerprint(config)) == Verdict("retrain", ("observation",))
    # Without the loadout the layout does not depend on the stat table.
    assert "weapon_stats" not in fingerprint.level0_fingerprint(TrainConfig())["layout"]["observation"]


def test_the_level1_kit_fingerprint_names_the_played_damage_columns() -> None:
    played = fingerprint.level1_fingerprint(Level1Config(kit_stats=True))["layout"]["observation"]["kit_stats"]
    assert "fire_cycle" in played["played"]
    assert "damage_chest_none_10" in played["played"]


def test_a_level1_fingerprint_with_combat_records_the_hit_model() -> None:
    fought = fingerprint.level1_fingerprint(Level1Config())
    assert fought["models"]["hit_model"] == model_versions.HIT_MODEL_VERSION
    assert "hit_model" not in fingerprint.level1_fingerprint(Level1Config(combat=False))["models"]
    older = copy.deepcopy(fought)
    older["models"]["hit_model"] = model_versions.HIT_MODEL_VERSION - 1
    assert compare(older, fought) == Verdict("reexamine", ("hit_model",))


def test_the_level0_state_switch_changes_the_level1_layout() -> None:
    verdict = compare(
        fingerprint.level1_fingerprint(Level1Config(heads=True)),
        fingerprint.level1_fingerprint(Level1Config(heads=True, level0_state=True)),
    )
    assert verdict == Verdict("retrain", ("observation",))


def test_launcher_rows_in_the_grenade_rows_change_the_level1_layout() -> None:
    from dataclasses import replace  # noqa: PLC0415

    from mapgen.sim.curriculum import LEVEL1  # noqa: PLC0415

    stage = LEVEL1[1].stage
    on = replace(stage, features=replace(stage.features, explosives=replace(stage.features.explosives, launcher=True)))
    plain = Level1Config(stage=stage, live_grenades=True)
    rows = Level1Config(stage=on, live_grenades=True)
    assert compare(fingerprint.level1_fingerprint(plain), fingerprint.level1_fingerprint(rows)) == Verdict(
        "retrain", ("observation",)
    )
    # Launchers on without the grenade rows add no rows.
    assert compare(
        fingerprint.level1_fingerprint(Level1Config(stage=stage)),
        fingerprint.level1_fingerprint(Level1Config(stage=on)),
    ) == Verdict("ok")


def test_the_order_latency_is_recorded_with_the_level1_models() -> None:
    verdict = compare(
        fingerprint.level1_fingerprint(Level1Config()), fingerprint.level1_fingerprint(Level1Config(order_latency=0.25))
    )
    assert verdict == Verdict("reexamine", ("order_latency",))


def test_the_level1_fingerprint_changes_with_the_gun_model_version(monkeypatch: pytest.MonkeyPatch) -> None:
    before = fingerprint.level1_fingerprint(Level1Config())
    monkeypatch.setattr(model_versions, "GUN_VERSION", model_versions.GUN_VERSION + 1)
    after = fingerprint.level1_fingerprint(Level1Config())
    verdict = fingerprint.compare(before, after)
    assert (verdict.action, verdict.fields) == ("reexamine", ("gun",))


def test_the_contract_layout_is_recorded_and_a_changed_width_reads_retrain() -> None:
    from mapgen.sim import level1contract  # noqa: PLC0415

    on = fingerprint.level1_fingerprint(Level1Config(contract=True))
    observation = on["layout"]["observation"]
    assert observation["contract"] == level1contract.FIELDS_LAYOUT
    assert observation["area_features"][-2:] == ["resupply_zone", "ally_goal_here"]
    patched = copy.deepcopy(on)
    patched["layout"]["observation"]["contract"]["allowed_items"] = [99]
    assert compare(patched, on) == Verdict("retrain", ("observation",))


def test_a_checkpoint_from_a_pool_without_the_pump_shotguns_reads_retrain() -> None:
    config = TrainConfig(episode_loadout=True, guns="full", weapon_draw=True)
    current = fingerprint.level0_fingerprint(config)
    pool = current["layout"]["observation"]["weapon_pool"]
    assert {"weapon_nova", "weapon_toz", "weapon_saiga12auto"} <= set(pool)
    older = copy.deepcopy(current)
    older["layout"]["observation"]["weapon_pool"] = [w for w in pool if w not in ("weapon_nova", "weapon_toz")]
    assert compare(older, current) == Verdict("retrain", ("observation",))


def _ORIGINAL_POOL() -> Any:
    from mapgen.sim import level0draw, weapon_stats  # noqa: PLC0415

    return level0draw.pool(weapon_stats.load())


def _drawn_fingerprint(monkeypatch: pytest.MonkeyPatch, **changes: Any) -> dict[str, Any]:
    from dataclasses import replace  # noqa: PLC0415

    from mapgen.sim import level0weapons  # noqa: PLC0415

    changed = replace(_ORIGINAL_POOL(), **changes)
    monkeypatch.setattr(level0weapons, "pool", lambda: changed)
    return fingerprint.level0_fingerprint(TrainConfig(episode_loadout=True, guns="full", weapon_draw=True))


def test_another_upgrade_set_or_share_in_the_draw_reads_retrain(monkeypatch: pytest.MonkeyPatch) -> None:

    pool = _ORIGINAL_POOL()
    current = _drawn_fingerprint(monkeypatch)
    assert pool.variants
    fewer = _drawn_fingerprint(monkeypatch, variants=pool.variants[1:])
    assert compare(fewer, current) == Verdict("retrain", ("observation",))
    other_share = _drawn_fingerprint(monkeypatch, upgrade_share=pool.upgrade_share / 2)
    assert compare(other_share, current) == Verdict("retrain", ("observation",))
