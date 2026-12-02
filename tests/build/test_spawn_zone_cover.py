"""A written spawn zone covers every spawn point, and a ring point stays within the ring limit."""

from __future__ import annotations

from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from mapgen.build.speccheck import check_written_map
from mapgen.build.vmf import build_map
from mapgen.spec import Spec, parse_spec
from mapgen.spec.lint import load_yaml

FIRST = Path(__file__).parents[2] / "specs" / "examples" / "first.yaml"


def _spec() -> Spec:
    spec, findings = parse_spec(load_yaml(FIRST.read_text(encoding="utf-8")))
    assert spec is not None, findings
    return spec


def _lifted(spec: Spec, lift: int, shrink: int) -> Spec:
    """The spec with every spawn zone raised off the floor by `lift` and made `shrink` smaller on x."""
    stages = []
    for stage in spec.stages:
        update = {}
        for side in ("attackers", "defenders"):
            spawn = getattr(stage, side)
            zone = spawn.zone.model_copy(
                update={
                    "min": (spawn.zone.min[0], spawn.zone.min[1], lift),
                    "size": (spawn.zone.size[0] - shrink, spawn.zone.size[1], spawn.zone.size[2] - lift),
                }
            )
            update[side] = spawn.model_copy(update={"zone": zone})
        stages.append(stage.model_copy(update=update))
    return spec.model_copy(update={"stages": tuple(stages)})


def _spawn_problems(spec: Spec) -> list[str]:
    built = build_map(spec)
    return [
        p
        for p in check_written_map(spec, built.vmf, built.script, built.name)
        if "spawn" in p and ("does not cover" in p or "units from the objective" in p)
    ]


def test_a_zone_raised_off_the_floor_still_covers_the_points_on_the_floor() -> None:
    assert _spawn_problems(_lifted(_spec(), 16, 0)) == []


@settings(max_examples=15, deadline=None)
@given(lift=st.sampled_from([0, 8, 16, 32, 64]), shrink=st.sampled_from([0, 64, 128, 192]))
def test_every_written_zone_covers_its_points_and_every_ring_point_is_within_the_limit(lift: int, shrink: int) -> None:
    assert _spawn_problems(_lifted(_spec(), lift, shrink)) == []
