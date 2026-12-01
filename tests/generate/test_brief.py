from pathlib import Path

import pytest

from mapgen.cli import main
from mapgen.generate.brief import (
    MEDIUM_SIZE_LIMIT,
    SMALL_SIZE_LIMIT,
    THEMES,
    BriefError,
    dump_brief,
    new_brief,
    parse_brief,
)

VALID = "brief: {version: 1}\nseed: 5\nstages: 3\nobjectives: [capture, cache, capture]\nsize: small\n"


def test_same_seed_gives_byte_identical_brief() -> None:
    assert dump_brief(new_brief(77)) == dump_brief(new_brief(77))
    assert dump_brief(new_brief(77)) != dump_brief(new_brief(78))


def test_generated_brief_round_trips_through_the_loader() -> None:
    for seed in (1, 2, 50, 2**31 - 1):
        brief = new_brief(seed)
        assert parse_brief(dump_brief(brief)) == brief
        assert brief.objectives[-1] == "capture"
        assert brief.theme in THEMES


def _covers(seeds: range) -> bool:
    briefs = [new_brief(s) for s in seeds]
    return (
        {b.stages for b in briefs} == {3, 4, 5}
        and {o for b in briefs for o in b.objectives} == {"capture", "cache"}
        and {b.size for b in briefs} == {"small", "medium"}
    )


def test_seeds_one_to_hundred_cover_every_value() -> None:
    assert _covers(range(1, 101))


@pytest.mark.parametrize("start", [1, 2, 7, 13, 1000, 2**31 - 12])
def test_any_twelve_consecutive_seeds_cover_every_value(start: int) -> None:
    assert _covers(range(start, start + 12))


def test_default_name_and_bsp_name() -> None:
    brief = parse_brief(VALID)
    assert brief.map_name == "gen0005"
    assert brief.bsp_name == "mg_gen0005_coop"
    named = parse_brief(VALID + "name: harbor_2\n")
    assert named.bsp_name == "mg_harbor_2_coop"


def test_size_limits_are_exposed() -> None:
    assert (SMALL_SIZE_LIMIT, MEDIUM_SIZE_LIMIT) == (3072, 6144)


@pytest.mark.parametrize(
    "text",
    [
        VALID.replace("seed: 5", "seed: 0"),
        VALID.replace("seed: 5", f"seed: {2**31}"),
        VALID.replace("stages: 3", "stages: 2").replace("[capture, cache, capture]", "[capture, capture]"),
        VALID.replace("stages: 3", "stages: 6").replace(
            "[capture, cache, capture]", "[capture, capture, capture, capture, capture, capture]"
        ),
        VALID.replace("[capture, cache, capture]", "[capture, cache]"),
        VALID.replace("[capture, cache, capture]", "[capture, capture, cache]"),
        VALID.replace("[capture, cache", "[capture, tank"),
        VALID.replace("small", "huge"),
        VALID + "theme: nonsense\n",
        VALID + "name: Bad-Name\n",
        VALID + "extra: 1\n",
        VALID.replace("{version: 1}", "{version: 2}"),
        "- not a mapping\n",
        "seed: [unclosed\n",
    ],
)
def test_bad_briefs_are_rejected_with_a_message(text: str) -> None:
    with pytest.raises(BriefError) as caught:
        parse_brief(text)
    assert str(caught.value)


def test_boundary_seeds_and_stage_counts_are_accepted() -> None:
    assert parse_brief(VALID.replace("seed: 5", "seed: 1")).seed == 1
    assert parse_brief(VALID.replace("seed: 5", f"seed: {2**31 - 1}")).seed == 2**31 - 1
    five = VALID.replace("stages: 3", "stages: 5").replace(
        "[capture, cache, capture]", "[cache, capture, capture, cache, capture]"
    )
    assert parse_brief(five).stages == 5


def test_brief_new_command_writes_the_brief(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "brief.yaml"
    assert main(["brief", "new", "--seed", "9", "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == dump_brief(new_brief(9))
    assert main(["brief", "new", "--seed", "9"]) == 0
    assert capsys.readouterr().out == dump_brief(new_brief(9))


def test_brief_new_command_rejects_bad_seed() -> None:
    assert main(["brief", "new", "--seed", "0"]) == 2


def test_the_cycle_starts_at_seed_one_and_repeats_every_twelve() -> None:
    first = new_brief(1)
    assert (first.stages, first.size, first.objectives) == (3, "small", ["capture"] * 3)
    last = new_brief(12)
    assert (last.stages, last.size, "cache" in last.objectives) == (5, "medium", True)
    assert new_brief(13).stages == 3
    assert new_brief(13).size == "small"
