"""The positional stage with the gun model pays the scripted policy more than each degenerate one
(tests/sim/degenerate_shared.py).
"""

import pytest

from tests.sim import degenerate_shared as ds


@pytest.mark.parametrize("name", ds.judged("positional with guns"))
def test_the_scripted_policy_beats_a_degenerate_policy_at_the_starting_skill(name: str) -> None:
    ds.assert_scripted_beats("positional with guns", name)


def test_the_competent_policy_hits_about_as_often_as_a_learner_at_its_warm_start() -> None:
    ds.assert_competent_policy_hits_like_a_learner("positional with guns")
