"""The fingerprint compare tiers and the sidecar file."""

import copy
from pathlib import Path
from typing import Any

import pytest

from mapgen.sim import fingerprint
from mapgen.sim.fingerprint import Verdict, compare
from mapgen.sim.level1env import Level1Config
from mapgen.sim.settings import PositionNoise
from mapgen.sim.trainer import TrainConfig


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
    current["layout"]["extra"] = 1  # type: ignore[index]
    assert compare(base(), current) == Verdict("retrain", ("extra",))
    assert compare(current, base()) == Verdict("retrain", ("extra",))


def test_a_model_change_means_reexamine_listing_the_models_sorted() -> None:
    current = copy.deepcopy(base())
    current["models"]["movement"] = 2  # type: ignore[index]
    current["models"]["aim_model"] = {"aim_spread": 0.6}  # type: ignore[index]
    assert compare(base(), current) == Verdict("reexamine", ("aim_model", "movement"))


def test_layout_change_wins_over_a_model_change() -> None:
    current = copy.deepcopy(base())
    current["layout"]["rays"] = "changed"  # type: ignore[index]
    current["models"]["gun"] = 2  # type: ignore[index]
    assert compare(base(), current) == Verdict("retrain", ("rays",))


def test_a_model_added_since_the_checkpoint_means_reexamine() -> None:
    current = copy.deepcopy(base())
    current["models"]["ladders"] = 1  # type: ignore[index]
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
        "hit_values",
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
        ({"area_rows": 6}, "observation"),
        ({"heads": True}, "action_heads"),
        ({"urgency": True}, "action_heads"),
    ],
)
def test_the_level1_config_changes_the_level1_layout(changed: dict[str, Any], field: str) -> None:
    verdict = compare(
        fingerprint.level1_fingerprint(Level1Config()), fingerprint.level1_fingerprint(Level1Config(**changed))
    )
    assert verdict == Verdict("retrain", (field,))


def test_level1_action_heads_list_only_the_heads_that_are_on() -> None:
    def heads(**on: Any) -> set[str]:
        return set(fingerprint.level1_fingerprint(Level1Config(**on))["layout"]["action_heads"]["heads"])

    assert heads() == set()
    assert heads(urgency=True) == {"urgency"}
    assert heads(heads=True) == heads(heads=True, urgency=True) - {"urgency"}
    assert "urgency" in heads(heads=True, urgency=True)
