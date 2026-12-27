"""No reward grades how a bot played: every stage's reward and every shipped configuration gives a weight other than 0
only to a term on the outcome list (`curriculum.OUTCOME_TERMS`)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TypedDict

import pytest

from mapgen.sim.curriculum import LEVEL0_POSITIONAL, LEVEL0_TURN, OUTCOME_TERMS, STAGE_REWARD_TERMS
from mapgen.sim.level0skills import SKILLS
from mapgen.sim.level1trainer import Rewards
from mapgen.sim.level2env import RewardWeights
from mapgen.sim.sweep import load_space
from mapgen.sim.trainer import TrainConfig, read_yaml_mapping, stage_reward_weights

TRAINER_DIR = Path(__file__).resolve().parents[2] / "trainer"
SHIPPED_CONFIGS = sorted(p for p in TRAINER_DIR.glob("*.yaml") if p.name != "sweep_space.yaml")
# Fields of the level-1 weights that say how the terms are shared among teammates, not a term of their own.
LEVEL1_SHARING = {"team_share", "share_mode", "share_radius"}


class _Switches(TypedDict):
    orders: bool
    urgency: bool


# Each switch combination a level-0 run can have (`orders` refuses `urgency`).
SWITCHES: list[_Switches] = [
    {"orders": orders, "urgency": urgency}
    for orders in (False, True)
    for urgency in (False, True)
    if not (orders and urgency)
]


def _paid(weights: dict[str, float]) -> set[str]:
    return {term for term, weight in weights.items() if weight != 0.0}


@pytest.mark.parametrize("switches", SWITCHES, ids=str)
@pytest.mark.parametrize("stage", sorted(STAGE_REWARD_TERMS))
def test_every_level0_stage_pays_outcome_terms_only(stage: str, switches: _Switches) -> None:
    if stage == LEVEL0_TURN.name:
        # The run config has no weight for the point of a turn: this stage trains with the weights of its skill.
        paid = _paid(dict(SKILLS["turn"].rewards))
        assert paid == set(STAGE_REWARD_TERMS[stage])
    else:
        paid = _paid(stage_reward_weights(TrainConfig(**switches), stage))
    assert paid <= set(OUTCOME_TERMS)


def test_the_stage_term_table_lists_outcome_terms_only() -> None:
    for stage, terms in STAGE_REWARD_TERMS.items():
        assert set(terms) <= set(OUTCOME_TERMS), stage


def test_every_reward_key_of_the_run_config_weights_an_outcome() -> None:
    keys = [k for k in TrainConfig.model_fields if k.startswith("reward_")]
    assert keys
    for key in keys:
        assert any(key.endswith(f"_{term}") for term in OUTCOME_TERMS), key


@pytest.mark.parametrize("path", SHIPPED_CONFIGS, ids=lambda p: p.name)
def test_every_shipped_config_weights_outcomes_only(path: Path) -> None:
    config = read_yaml_mapping(path)
    for key, value in config.items():
        if key.startswith("reward_") and value != 0:
            assert any(key.endswith(f"_{term}") for term in OUTCOME_TERMS), (path.name, key)


def test_every_reward_weight_a_sweep_tunes_is_an_outcome() -> None:
    tuned = {s.key for s in load_space().values() if s.target == "reward"}
    assert tuned
    assert tuned <= set(OUTCOME_TERMS)


@pytest.mark.parametrize("key", ["reward_path_error", "reward_shot", "reward_exposed", "reward_bad_reload"])
def test_the_run_config_refuses_a_process_weight(key: str) -> None:
    with pytest.raises(ValueError, match=key):
        TrainConfig.model_validate({key: 0.1})


def test_every_level1_reward_weight_is_an_outcome() -> None:
    terms = {f.name for f in dataclasses.fields(Rewards)} - LEVEL1_SHARING
    assert terms <= set(OUTCOME_TERMS)


def test_every_level2_reward_weight_is_an_outcome() -> None:
    assert {f.name for f in dataclasses.fields(RewardWeights)} <= set(OUTCOME_TERMS)


def test_the_positional_stage_pays_no_exposure_with_or_without_orders() -> None:
    for orders in (False, True):
        weights = stage_reward_weights(TrainConfig(orders=orders), LEVEL0_POSITIONAL.name)
        # With orders the stage also pays for the order: a round against it, and a peek or a pie carried out.
        assert _paid(weights) == ({"hit", "against_order", "carried_out"} if orders else {"hit"})
