"""Every exam metric of the curriculum has a plain label, a description and a better direction."""

from pathlib import Path

import pytest

from mapgen.sim import curriculum, level2stage
from mapgen.sim.metric_help import FAMILIES, help_for

DECLARED = [(decl.stage.name, m) for decl in (*curriculum.CURRICULUM, *level2stage.LEVEL2) for m in decl.metrics]


@pytest.mark.parametrize(("stage", "metric"), DECLARED, ids=[f"{s}/{m.key}" for s, m in DECLARED])
def test_every_exam_metric_has_a_label_a_description_and_the_declared_direction(stage: str, metric: object) -> None:
    key, better = metric.key, metric.better  # ty: ignore[missing-attribute]
    found = help_for(key)
    assert found is not None, key
    assert found.label
    assert found.description
    assert not found.description.endswith(".")
    assert "{" not in found.description
    assert found.better == better


def test_the_per_terrain_variants_share_one_family() -> None:
    families = {help_for(f"reach_rate_{kind}").family for kind in ("flat", "slope", "stairs", "drop")}  # ty: ignore[missing-union-attribute]
    assert families == {"reach_rate"}
    assert help_for("reach_rate_flat").description == (  # ty: ignore[missing-union-attribute]
        "Fraction of exam episodes where the bot reached its goal, flat regions only"
    )


def test_a_key_of_no_family_has_no_help() -> None:
    assert help_for("nothing_like_it") is None


def test_the_developer_doc_lists_every_label_and_description() -> None:
    doc = (Path(__file__).parents[2] / "docs" / "dev" / "sim-dashboard.md").read_text(encoding="utf-8")
    for family in FAMILIES:
        assert f"`{family.key}`" in doc
        assert family.label in doc
        assert family.description.replace("{scope}", "") in doc


CORE_HIGHER = ("mean_reward", "explained_variance", "pickup_completion_rate", "train_cache_damage")
CORE_NEITHER = (
    "value_loss",
    "policy_loss",
    "entropy",
    "approx_kl",
    "clip_fraction",
    "epochs_run",
    "her_mean_reward",
    "her_relabeled_frac",
    "pickup_ordered",
    "pickup_completed",
    "pickup_ordered_total",
    "pickup_completed_total",
    "pfsp_opponent_win_rate",
    "pfsp_opponent_idx",
    "pfsp_pool_size",
    "pfsp_episodes",
    "pfsp_use_learned",
)


@pytest.mark.parametrize("key", CORE_HIGHER + CORE_NEITHER)
def test_every_value_a_core_run_logs_has_its_own_help(key: str) -> None:
    found = help_for(key)
    assert found is not None, key
    assert (found.family, found.kind) == (key, "")  # not read as a variant of a shorter key
    assert found.better == ("higher" if key in CORE_HIGHER else "")
    assert found.arrow == ("↑" if key in CORE_HIGHER else "")
