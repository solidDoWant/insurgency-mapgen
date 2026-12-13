"""The fingerprint compare tiers and the sidecar file."""

import copy
from pathlib import Path

import pytest

from mapgen.sim import fingerprint
from mapgen.sim.fingerprint import Verdict, compare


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


@pytest.mark.parametrize("make", [fingerprint.level0_fingerprint, fingerprint.level1_fingerprint])
def test_the_current_code_matches_its_own_fingerprint(make: object) -> None:
    assert callable(make)
    assert compare(make(), make()) == Verdict("ok")


def test_level0_fingerprint_names_layout_and_models() -> None:
    document = fingerprint.level0_fingerprint()
    assert sorted(document["layout"]) == ["action_heads", "observation", "order_interface", "rays"]
    assert {"movement", "gun", "recoil", "hit_model", "ladders", "weapon_lowering", "exam", "aim_model"} <= set(
        document["models"]
    )


def test_level1_fingerprint_holds_level0_as_a_model() -> None:
    assert fingerprint.level1_fingerprint()["models"]["level0"] == fingerprint.level0_fingerprint()


def test_sidecar_sits_beside_the_checkpoint_and_is_byte_identical_across_runs(tmp_path: Path) -> None:
    checkpoint = tmp_path / "step-00000040.msgpack"
    checkpoint.write_bytes(b"weights")
    first = fingerprint.write_sidecar(checkpoint, fingerprint.level0_fingerprint()).read_bytes()
    second = fingerprint.write_sidecar(checkpoint, fingerprint.level0_fingerprint()).read_bytes()
    assert fingerprint.sidecar_path(checkpoint).name == "step-00000040.fingerprint.json"
    assert first == second
    assert checkpoint.read_bytes() == b"weights"
    assert fingerprint.read_sidecar(checkpoint) == fingerprint.level0_fingerprint()
