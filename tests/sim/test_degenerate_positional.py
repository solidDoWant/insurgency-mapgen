"""The positional stage's reward pays the scripted policy more than each degenerate one
(tests/sim/degenerate_shared.py)."""

import pytest

from tests.sim import degenerate_shared as ds


@pytest.mark.parametrize("name", ds.judged("positional"))
def test_the_scripted_policy_beats_a_degenerate_policy_at_the_starting_skill(name: str) -> None:
    ds.assert_scripted_beats("positional", name)
