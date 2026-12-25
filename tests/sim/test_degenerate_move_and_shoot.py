"""The move-and-shoot stage's reward pays the scripted policy more than each degenerate one
(tests/sim/degenerate_shared.py). `test_degenerate_paired_episodes.py` judges the policies that do one of its two jobs.
"""

import pytest

from tests.sim import degenerate_shared as ds

pytestmark = pytest.mark.slow_bench


@pytest.mark.parametrize("name", ds.judged("move-and-shoot"))
def test_the_scripted_policy_beats_a_degenerate_policy_at_the_starting_skill(name: str) -> None:
    ds.assert_scripted_beats("move-and-shoot", name)


def test_the_competent_policy_hits_about_as_often_as_a_learner_at_its_warm_start() -> None:
    ds.assert_competent_policy_hits_like_a_learner("move-and-shoot")
