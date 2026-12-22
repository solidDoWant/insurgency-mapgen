"""What the learnability probes of the skills share: the assertion and its message."""

from __future__ import annotations

from mapgen.sim import learnability, level0skills


def assert_learnable(name: str) -> None:
    """The probe of skill `name` finds it learnable; the message has the numbers."""
    result = learnability.probe(level0skills.SKILLS[name], iterations=learnability.ITERATIONS[name])
    print(learnability.report(result))
    found = learnability.failures(result, least_gain=learnability.LEAST_GAINS[name])
    assert not found, f"{found}\n{learnability.report(result)}"
