"""Report and index pages, built from documents made in code, plus the commands on the checkpoint fixture."""

import json
import shutil
from pathlib import Path

import pytest

from mapgen.analyze.ranges import compute_ranges
from mapgen.cli import main
from mapgen.report.html import render_index, render_report

FIXTURES = Path(__file__).parents[1] / "fixtures"
MAP = "fixture_checkpoint"
DESCRIPTIONS = {"geo": "Sizes that describe the shape of the map."}
PNG = b"\x89PNG\r\n\x1a\nfake"


def doc(length: float, widths: list[float]) -> list[dict[str, object]]:
    results = {"length": length, "stages": [{"stage": i, "width": w} for i, w in enumerate(widths)]}
    return [{"schema": {"name": "geo", "version": 1}, "map": "x", "inputs": [], "results": results}]


CORPUS = {"alpha": doc(10, [1, 2]), "beta": doc(20, [3]), "gamma": doc(30, [5])}
RANGES = compute_ranges(CORPUS)


def report(name: str = "beta") -> str:
    return render_report(name, CORPUS[name], RANGES, DESCRIPTIONS, {0: PNG})


def test_report_has_plan_view_every_metric_and_corpus_range() -> None:
    page = report()
    assert "data:image/png;base64,iVBORw0KGgpmYWtl" in page
    assert "geo.length" in page
    assert "geo.stages.width" in page
    # beta is the middle of three maps: 10, 20, 30.
    cells = ["20", "10", "20", "30", "50"]
    assert "".join(f'<td class="number">{c}</td>' for c in cells) in page
    assert "Sizes that describe the shape of the map." in page
    assert "http" not in page.replace("https://", "")  # no outside files


def test_report_escapes_text() -> None:
    page = render_report("<b>x</b>", CORPUS["beta"], RANGES, {"geo": "<script>"}, {})
    assert "<script>" not in page
    assert "<b>x</b>" not in page


def test_index_lists_every_map_with_headline_metrics_and_links() -> None:
    page = render_index(CORPUS, RANGES, DESCRIPTIONS, headline=("geo.length", "geo.missing"))
    for name, length in (("alpha", "10"), ("beta", "20"), ("gamma", "30")):
        assert f'<a href="{name}/report.html">{name}</a></td><td class="number">{length}</td>' in page
    assert "geo.missing" not in page
    assert page.index("alpha") < page.index("beta") < page.index("gamma")
    assert "Sizes that describe the shape of the map." in page


def test_pages_are_byte_identical_across_runs() -> None:
    assert report().encode() == report().encode()
    assert render_index(CORPUS, RANGES, DESCRIPTIONS, ("geo.length",)) == render_index(
        dict(reversed(CORPUS.items())), RANGES, DESCRIPTIONS, ("geo.length",)
    )


def test_commands_write_the_report_and_the_index(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus = tmp_path / "corpus"
    shutil.copytree(FIXTURES / MAP, corpus / MAP)
    files = {f.name: {"size": f.stat().st_size, "sha256": "0" * 64} for f in (corpus / MAP).iterdir()}
    (corpus / "MANIFEST.json").write_text(json.dumps({"maps": {MAP: files}}))
    analyzed, out = tmp_path / "analyzed", tmp_path / "out"
    ranges = tmp_path / "metrics.json"
    assert main(["analyze", "all", MAP, "--corpus", str(corpus), "--out", str(analyzed)]) == 0
    assert main(["corpus", "metrics", "--corpus", str(corpus), "--analyzed", str(analyzed), "--out", str(ranges)]) == 0
    base = ["--analyzed", str(analyzed), "--ranges", str(ranges), "--out", str(out)]
    assert main(["report", MAP, "--corpus", str(corpus), *base]) == 0
    assert main(["index", *base]) == 0
    page = (out / MAP / "report.html").read_text()
    assert "data:image/png;base64," in page
    assert "entity-counts.total" in page
    index = (out / "index.html").read_text()
    assert f'href="{MAP}/report.html"' in index
    first = (out / MAP / "report.html").read_bytes()
    assert main(["report", MAP, "--corpus", str(corpus), *base]) == 0
    assert (out / MAP / "report.html").read_bytes() == first
    assert main(["report", "nope_map", "--corpus", str(corpus), *base]) == 2
    assert MAP in capsys.readouterr().err


def test_report_lists_the_problems_of_each_stage() -> None:
    documents = [
        {
            "schema": {"name": "geo", "version": 1},
            "map": "x",
            "inputs": [],
            "results": {
                "stages": [{"stage": 0, "problems": []}, {"stage": 2, "problems": ["attacker spawn <z> is cut off"]}]
            },
        }
    ]
    page = render_report("beta", documents, RANGES, DESCRIPTIONS, {})
    assert "<li>Stage 2: attacker spawn &lt;z&gt; is cut off</li>" in page
    assert "Stage 0:" not in page


def test_report_has_no_problems_section_when_there_are_none() -> None:
    assert "Problems" not in report()
