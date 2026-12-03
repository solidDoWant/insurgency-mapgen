from pathlib import Path

from ruamel.yaml import YAML

from mapgen.report.spec_plan import write_spec_plans
from mapgen.spec.model import Spec, parse_spec

FIRST = Path(__file__).resolve().parents[2] / "specs" / "examples" / "first.yaml"


def _spec() -> Spec:
    spec, findings = parse_spec(YAML(typ="safe").load(FIRST.read_text(encoding="utf-8")))
    assert spec is not None, findings
    return spec


def test_the_same_spec_draws_byte_identical_pictures(tmp_path: Path) -> None:
    spec = _spec()
    one = write_spec_plans(spec, tmp_path / "a")
    two = write_spec_plans(spec, tmp_path / "b")
    assert len(one) == len(spec.stages) == len(two)
    assert [p.read_bytes() for p in one] == [p.read_bytes() for p in two]
    assert len({p.read_bytes() for p in one}) == len(one)
