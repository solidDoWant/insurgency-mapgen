"""Tests that run a built dashboard page in a headless browser.

They skip when no browser is installed (CI has none). Set `MAPGEN_BROWSER` to a Chromium binary, for example
`MAPGEN_BROWSER="$(scripts/dashboard-browser.sh)" uv run pytest -m browser`.
"""

import functools
import http.server
import itertools
import json
import re
import shutil
import threading
from collections.abc import Iterator
from contextlib import AbstractContextManager
from pathlib import Path

import pytest

from mapgen.report import site
from mapgen.report.headless_browser import Browser, Page, find_browser, launch
from mapgen.report.site_charts import HLine, Series, line_chart
from mapgen.sim.curriculum import CURRICULUM, TERRAIN_KINDS, curriculum_json
from tests.report.test_site import full_gate_run
from tests.report.test_stage_verdicts import NAME, STAGE, _tie_exam

pytestmark = pytest.mark.browser

OVERLAPS = (
    "(() => { const bad = [];"
    " for (const fig of document.querySelectorAll('figure.chart[data-kind=\"line\"]')) {"
    " const t = [...fig.querySelectorAll('svg text')].filter(e => e.textContent.trim())"
    ".map(e => [e.textContent, e.getBoundingClientRect()]);"
    " for (let i = 0; i < t.length; i++) for (let j = i + 1; j < t.length; j++) {"
    " const a = t[i][1], b = t[j][1];"
    " if (a.left < b.right - 1 && b.left < a.right - 1 && a.top < b.bottom - 1 && b.top < a.bottom - 1)"
    " bad.push([t[i][0], t[j][0]]); } }"
    " return bad; })()"
)

FIXTURE = Path(__file__).parents[1] / "fixtures" / "synthetic_run"


@pytest.fixture(scope="session")
def browser() -> Iterator[Browser]:
    binary = find_browser()
    if binary is None:
        pytest.skip("no headless browser: set MAPGEN_BROWSER to a Chromium binary (scripts/dashboard-browser.sh)")
    with launch(binary) as started:
        yield started


@pytest.fixture(scope="session")
def built_site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("site")
    site.write_site(FIXTURE, out)
    return out


def test_the_theme_button_changes_its_label_when_clicked(browser: Browser, built_site: Path) -> None:
    with browser.open((built_site / "index.html").as_uri(), 1440, 900) as page:
        assert page.text(".theme-toggle") == "Theme: auto"
        page.click(".theme-toggle")
        assert page.text(".theme-toggle") != "Theme: auto"


def test_the_checkpoints_page_draws_its_charts_with_script(browser: Browser, built_site: Path) -> None:
    with browser.open((built_site / "checkpoints.html").as_uri(), 1920, 1080) as page:
        assert page.count("svg") > 0


def test_only_the_ticked_checkpoints_show_their_scores(browser: Browser, built_site: Path) -> None:
    with browser.open((built_site / "checkpoints.html").as_uri(), 1920, 1080) as page:
        assert page.count(".ckpt") == 0
        page.evaluate(
            "document.querySelectorAll('input.pick')[0].click(); document.querySelectorAll('input.pick')[1].click()"
        )
        page.settle()
        assert page.count(".ckpt") == 2
        page.click("#clear-picks")
        page.settle()
        assert page.count(".ckpt") == 0
        assert page.evaluate("document.querySelectorAll('input.pick:checked').length") == 0


def test_a_link_to_a_checkpoint_opens_its_stage_and_shows_its_scores(browser: Browser, built_site: Path) -> None:
    address = (built_site / "checkpoints.html").as_uri() + "#ckpt-500"
    with browser.open(address, 1280, 900) as page:
        assert page.count(".ckpt") == 1
        assert page.evaluate("document.querySelector('[data-row=\"500\"]').closest('details').open") is True


@pytest.mark.parametrize("width", [1280, 1920])
def test_a_run_of_130_checkpoints_keeps_its_stage_in_view_and_never_scrolls_sideways(
    browser: Browser, tmp_path: Path, width: int
) -> None:
    run = tmp_path / "run"
    shutil.copytree(FIXTURE, run)
    document = json.loads((run / "exams.json").read_text(encoding="utf-8"))
    stage = document["exams"][-1]["stage"]
    pattern = document["exams"][-1]
    document["exams"] = document["exams"][:-1] + [{**pattern, "step": 100_000 + 250 * i} for i in range(121)]
    (run / "exams.json").write_text(json.dumps(document), encoding="utf-8")
    site.write_site(run, tmp_path / "site")
    with browser.open((tmp_path / "site" / "checkpoints.html").as_uri(), width, 900) as page:
        page.evaluate("document.querySelector('[data-row=\"115000\"]').scrollIntoView({block: 'center'})")
        page.settle(200)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth") is True
        wide = "[...document.querySelectorAll('.stage-group .table-wrap')].some(t => t.scrollWidth > t.clientWidth)"
        assert page.evaluate(wide) is False
        # The line that names the stage stays on the screen, below the page's own bar.
        seen = f"document.elementFromPoint({width // 2}, 70).closest('summary')?.title"
        assert page.evaluate(seen) == stage


@pytest.fixture(scope="module")
def gate_site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("gate")
    site.write_site(full_gate_run(root / "run"), root / "site")
    return root / "site"


@pytest.mark.parametrize("width", [1280, 1920])
def test_the_stage_line_takes_one_line_and_the_column_names_stay_in_view(
    browser: Browser, gate_site: Path, width: int
) -> None:
    with browser.open((gate_site / "checkpoints.html").as_uri(), width, 900) as page:
        page.evaluate("document.querySelectorAll('.stage-group').forEach(d => d.open = true)")
        heights = "[...document.querySelectorAll('.stage-group > summary')].map(s => s.getBoundingClientRect().height)"
        assert max(page.evaluate(heights)) <= 46
        aim = "document.querySelectorAll('.stage-group')[1]"
        page.evaluate(f"{aim}.querySelectorAll('tbody tr')[25].scrollIntoView({{block: 'center'}})")
        page.settle(200)
        below = f"{aim}.querySelector('summary').getBoundingClientRect().bottom + 8"
        assert page.evaluate(f"document.elementFromPoint(400, {below}).closest('thead') !== null") is True
        assert page.evaluate("document.elementFromPoint(400, 70).closest('summary')?.title") == "level0-2-aim"


@pytest.mark.parametrize("width", [1280, 1920])
def test_six_compared_checkpoints_wrap_no_label_and_keep_their_step_in_view(
    browser: Browser, gate_site: Path, width: int
) -> None:
    with browser.open((gate_site / "checkpoints.html").as_uri(), width, 900) as page:
        page.evaluate("[...document.querySelectorAll('input.pick')].slice(30, 36).forEach(p => p.click())")
        page.settle(200)
        cards = "[...document.querySelectorAll('.ckpt:not(.hidden)')]"
        assert page.evaluate(f"{cards}.length") == 6
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth") is True
        assert page.evaluate("(g => g.scrollWidth <= g.clientWidth)(document.querySelector('.ckpts'))") is True
        spill = "c => c.querySelector('table').getBoundingClientRect().right > c.getBoundingClientRect().right"
        assert page.evaluate(f"{cards}.filter({spill}).length") == 0
        labels = f"{cards}.flatMap(c => [...c.querySelectorAll('td.metric')].map(e => e.offsetHeight))"
        assert max(page.evaluate(labels)) < 40  # one line
        page.evaluate(f"{cards}[0].scrollIntoView(); window.scrollBy(0, 500)")
        page.settle(200)
        left = page.evaluate(f"{cards}[0].getBoundingClientRect().left") + 100
        head = f"document.elementFromPoint({left}, 70).closest('.ckpt-head')"
        assert str(2750 * 31) in page.evaluate(f"{head}?.innerText || ''")
        under = f"document.elementFromPoint({left + 250}, {head}.getBoundingClientRect().bottom + 8)"
        assert page.evaluate(f"{under}.closest('thead') !== null") is True


@pytest.mark.parametrize("width", [1440, 1920])
def test_stage_cards_on_the_overview_never_overlap_and_keep_their_label_on_one_line(
    browser: Browser, built_site: Path, width: int
) -> None:
    script = """(() => {
      const r = [...document.querySelectorAll('.tcard')].map(e => e.getBoundingClientRect());
      let overlaps = 0;
      for (let i = 0; i < r.length; i++) for (let j = i + 1; j < r.length; j++) {
        const a = r[i], b = r[j];
        if (a.left < b.right - 1 && b.left < a.right - 1 && a.top < b.bottom - 1 && b.top < a.bottom - 1) overlaps++;
      }
      const lines = [...document.querySelectorAll('.facts dt')].filter(e => e.getClientRects()[0].height > 20).length;
      return [r.length, overlaps, lines, document.documentElement.scrollWidth <= window.innerWidth];
    })()"""
    with browser.open((built_site / "index.html").as_uri(), width, 900) as page:
        cards, overlaps, wrapped_labels, fits = page.evaluate(script)
        assert cards == 5
        assert overlaps == 0
        assert wrapped_labels == 0
        assert fits


def test_the_gap_chart_axis_starts_at_zero_for_positive_data_and_below_it_for_negative_data(
    browser: Browser, built_site: Path, tmp_path: Path
) -> None:
    ticks = (
        "[...document.querySelectorAll('figure[data-floor-zero] svg text')]"
        ".map(t => t.textContent).filter(t => t.endsWith('%') && !t.includes('.'))"
    )
    with browser.open((built_site / "checkpoints.html").as_uri(), 1440, 900) as page:
        assert page.evaluate(ticks)[0] == "0%"
    # a chart with a negative value keeps the axis below zero
    chart = line_chart("gap", [Series("hold", ((1.0, -10.0), (2.0, 5.0)))], [], floor_zero=True)
    shutil.copy(built_site / "site.css", tmp_path / "site.css")
    shutil.copy(built_site / "site.js", tmp_path / "site.js")
    (tmp_path / "chart.html").write_text(
        f'<link rel="stylesheet" href="site.css"><main>{chart}</main><script src="site.js"></script>', encoding="utf-8"
    )
    with browser.open((tmp_path / "chart.html").as_uri(), 1440, 900) as page:
        labels = page.evaluate("[...document.querySelectorAll('figure svg text')].map(t => t.textContent)")
        assert any(label[:1] in "-\u2212" and label[1:2].isdigit() for label in labels), labels


POSITIONAL = "level0-4-positional-primitives"
GRENADES = "level0-5-grenades"
NO_PLAYER = {GRENADES: "a grenade episode is one throw: it has no track for the player"}


def rename_stage(run: Path, old: str, new: str) -> None:
    """Give a stage of a copied run another name, in every file that carries it."""
    for path in sorted(run.glob("*.json*")):
        path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")


@pytest.fixture(scope="module")
def replay_site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The multi-stage run with an exam trajectory at each checkpoint, so the stage pages link to the player."""
    run = tmp_path_factory.mktemp("run") / "run"
    shutil.copytree(FIXTURE, run)
    rename_stage(run, "level0-moving-targets", POSITIONAL)
    ticks = range(20)
    exam_steps = [int(e["step"]) for e in json.loads((run / "exams.json").read_text(encoding="utf-8"))["exams"]]
    for step in sorted(set(exam_steps)):
        document = {
            "step": step,
            "time_step": 0.1,
            "bot": [[[t * 10.0, 0.0, 0.0] for t in ticks]],
            "target_track": [[[100.0, 50.0, 0.0] for _ in ticks]],
            "route_points": [[[100.0, 0.0, 0.0] for _ in ticks]],
            "hits": [[0 for _ in ticks]],
        }
        (run / "replays" / f"step-{step:08d}.json").write_text(json.dumps(document), encoding="utf-8")
    out = tmp_path_factory.mktemp("replay-site")
    site.write_site(run, out)
    return out


@pytest.fixture(scope="module")
def served_replay_site(replay_site: Path) -> Iterator[str]:

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

    handler = functools.partial(Quiet, directory=str(replay_site))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    thread.join()


def test_no_page_says_mock_up_and_every_replay_link_lands_on_the_player(
    browser: Browser, replay_site: Path, served_replay_site: str
) -> None:
    for redirect in replay_site.glob("episode-*.html"):  # these send the reader on at once: read them as text
        assert "mock-up" not in redirect.read_text(encoding="utf-8").lower(), redirect.name
    pages = sorted(p.name for p in replay_site.glob("*.html") if not p.name.startswith("episode-"))
    assert len([p for p in pages if p.startswith("stage-")]) > 1
    links: set[tuple[str, str]] = set()
    for name in pages:
        with browser.open(f"{served_replay_site}/{name}", 1440, 900) as page:
            assert "mock-up" not in page.evaluate("document.documentElement.innerText").lower(), name
            found = page.evaluate(
                "[...document.querySelectorAll('a[href], option[value]')]"
                ".map(e => e.getAttribute('href') || e.value).filter(h => /player|episode-/.test(h))"
            )
            links.update((name, href) for href in found)
    assert any(name.startswith("stage-") for name, _ in links)
    with browser.open(f"{served_replay_site}/stage-level1-skill-choice.html", 1440, 900) as page:
        labels = page.evaluate("[...document.querySelectorAll('.replays a.btn')].map(a => a.textContent)")
        assert "download replay data" in labels
        assert not any(label.endswith(".json") for label in labels)
    for name, href in sorted(links):
        with browser.open(f"{served_replay_site}/{href}", 1440, 900) as page:
            page.settle(1500)  # a redirect page may still be sending the reader on
            path, query = page.evaluate("[location.pathname, location.search]")
            assert path == "/player.html", (name, href)
            assert re.search(r"[?&]a=\d+", query), (name, href)
            assert "mock-up" not in page.evaluate("document.documentElement.innerText").lower()
            if "episode=" in href:
                assert re.search(r"episode=\d+", query), (name, href)


def test_every_stage_with_exams_links_its_replays_to_the_player(
    browser: Browser, replay_site: Path, served_replay_site: str
) -> None:
    run = json.loads((FIXTURE / "exams.json").read_text(encoding="utf-8"))["exams"]
    stages = sorted({str(e["stage"]).replace("level0-moving-targets", POSITIONAL) for e in run} - set(NO_PLAYER))
    assert POSITIONAL in stages
    assert len(stages) > 1
    for stage in stages:
        with browser.open(f"{served_replay_site}/stage-{stage}.html", 1440, 900) as page:
            hrefs = page.evaluate(
                "[...document.querySelectorAll('.replays a.btn')].map(a => a.getAttribute('href'))"
                ".filter(h => h.startsWith('player.html'))"
            )
        assert hrefs, stage
        with browser.open(f"{served_replay_site}/{hrefs[0]}", 1440, 900) as page:
            page.settle(1500)
            path, query, text = page.evaluate("[location.pathname, location.search, document.body.innerText]")
            assert path == "/player.html", stage
            assert re.search(r"[?&]a=\d+", query), stage
            assert "episode" in text.lower(), stage


@pytest.fixture
def served_site(built_site: Path) -> Iterator[str]:
    """The built site over HTTP, the way the live dashboard serves it."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(built_site))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("width", [1440, 1920])
def test_every_regression_mark_of_every_stage_page_lies_inside_its_chart_plot_area(
    browser: Browser, built_site: Path, served_site: str, width: int
) -> None:
    script = """(() => {
      const bad = []; let marks = 0;
      for (const fig of document.querySelectorAll('figure.chart[data-kind="line"]')) {
        const axis = fig.querySelector('line.axisline');
        if (!axis) continue;
        const a = axis.getBoundingClientRect();
        for (const m of fig.querySelectorAll('.reg-line')) {
          marks++;
          const r = m.getBoundingClientRect();
          if (r.left < a.left - 1 || r.right > a.right + 1) bad.push(fig.querySelector('figcaption').textContent);
        }
      }
      return [marks, bad];
    })()"""
    total = 0
    for stage_page in sorted(built_site.glob("stage-*.html")):
        with browser.open(f"{served_site}/{stage_page.name}", width, 900) as page:
            marks, outside = page.evaluate(script)
            total += marks
            assert outside == [], (stage_page.name, outside)
    assert total > 0


def test_a_flat_noisy_line_is_not_zoomed_into_its_noise(browser: Browser, tmp_path: Path, built_site: Path) -> None:
    chart = line_chart(
        "noise", [Series("train", tuple((float(i), v) for i, v in enumerate((0.8005, 0.8025, 0.8010, 0.8015))))], []
    )
    shutil.copy(built_site / "site.css", tmp_path / "site.css")
    shutil.copy(built_site / "site.js", tmp_path / "site.js")
    (tmp_path / "chart.html").write_text(
        f'<link rel="stylesheet" href="site.css"><main>{chart}</main><script src="site.js"></script>', encoding="utf-8"
    )
    with browser.open((tmp_path / "chart.html").as_uri(), 1440, 900) as page:
        labels = page.evaluate("[...document.querySelectorAll('figure svg text')].map(t => t.textContent)")
    ticks = [float(t) for t in labels if t.replace(".", "", 1).isdigit() and "." in t]
    assert max(ticks) - min(ticks) >= 0.03, ticks


def test_regression_labels_close_together_never_overlap(browser: Browser, tmp_path: Path, built_site: Path) -> None:
    marks = tuple((float(x), f"m at step {x}") for x in (500, 520, 540, 1500))
    chart = line_chart(
        "c",
        [Series("train", tuple((float(x), 1.0 / x) for x in (500, 520, 540, 1000, 1500)), bad=marks)],
        [],
        better="lower",
    )
    shutil.copy(built_site / "site.css", tmp_path / "site.css")
    shutil.copy(built_site / "site.js", tmp_path / "site.js")
    (tmp_path / "chart.html").write_text(
        f'<link rel="stylesheet" href="site.css"><main>{chart}</main><script src="site.js"></script>', encoding="utf-8"
    )
    with browser.open((tmp_path / "chart.html").as_uri(), 1440, 900) as page:
        xs = page.evaluate(
            "[...document.querySelectorAll('.reg-label')]"
            ".map(t => t.getBoundingClientRect().left).sort((a, b) => a - b)"
        )
    assert len(xs) >= 2
    assert all(b - a >= 8 for a, b in itertools.pairwise(xs)), xs


@pytest.mark.parametrize("width", [1440, 1920])
def test_no_text_of_a_chart_overlaps_another_text_of_it(
    browser: Browser, built_site: Path, served_site: str, width: int
) -> None:
    pages = [*sorted(built_site.glob("stage-*.html")), built_site / "checkpoints.html"]
    for target in pages:
        with browser.open(f"{served_site}/{target.name}", width, 900) as page:
            assert page.evaluate(OVERLAPS) == [], target.name


def test_the_end_label_of_a_line_that_ends_at_the_bottom_stays_clear_of_the_x_ticks(
    browser: Browser, tmp_path: Path, built_site: Path
) -> None:
    train = Series("train", ((500.0, 0.5), (1000.0, 0.6), (2500.0, 0.7)))
    hold = Series("hold", ((500.0, 0.5), (1000.0, 0.3), (2500.0, 0.0)))
    chart = line_chart(
        "c", [train, hold], [HLine("bench", 0.0, "scripted benchmark")], better="higher", floor_zero=True
    )
    shutil.copy(built_site / "site.css", tmp_path / "site.css")
    shutil.copy(built_site / "site.js", tmp_path / "site.js")
    (tmp_path / "chart.html").write_text(
        f'<link rel="stylesheet" href="site.css"><main>{chart}</main><script src="site.js"></script>', encoding="utf-8"
    )
    with browser.open((tmp_path / "chart.html").as_uri(), 1440, 900) as page:
        assert page.evaluate(OVERLAPS) == []


def test_the_grenade_stage_page_says_it_has_no_replay_and_links_none(tmp_path: Path) -> None:
    run = tmp_path / "run"
    shutil.copytree(FIXTURE, run)
    rename_stage(run, "level0-moving-targets", GRENADES)
    out = tmp_path / "site"
    site.write_site(run, out)
    page = (out / f"stage-{GRENADES}.html").read_text(encoding="utf-8")
    assert "Grenade episodes are single throws, so this stage has no replay." in page
    assert "watch in the player" not in page


def test_a_noisy_run_shows_at_most_three_alerts_and_the_timeline_in_the_first_screen(
    browser: Browser, tmp_path: Path
) -> None:
    folder = tmp_path / "noisy"
    shutil.copytree(FIXTURE, folder)
    doc = json.loads((folder / "exams.json").read_text(encoding="utf-8"))
    template = next(e for e in doc["exams"] if e["stage"] == "level0-moving-targets")
    for i in range(30):  # a finished stage whose exams wobble up and down
        wobble = 0.3 if i % 2 else 0.0
        extra = json.loads(json.dumps(template))
        extra["step"] = 10_000 + 250 * i
        extra["phase"] = "bc" if i < 10 else "ppo"
        for split in ("training", "holdout"):
            policy = extra[split]["policy"]
            for key in policy:
                policy[key] = policy[key] + wobble * (1 if key.endswith("error") else -1)
        doc["exams"].append(extra)
    (folder / "exams.json").write_text(json.dumps(doc), encoding="utf-8")
    out = tmp_path / "site"
    site.write_site(folder, out)
    with browser.open((out / "index.html").as_uri(), 1920, 1080) as page:
        assert page.evaluate("document.querySelectorAll('.alert').length") <= 3
        assert page.evaluate("document.querySelector('.track').getBoundingClientRect().bottom") <= 1080


@pytest.fixture(scope="module")
def margins_site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A movement run whose exam has a zero-against-zero fall rate, a large and a small time margin and no ladder."""
    root = tmp_path_factory.mktemp("margins")
    run = root / "run"
    run.mkdir()
    (run / "curriculum.json").write_text(json.dumps(curriculum_json(CURRICULUM)), encoding="utf-8")
    kinds = [k for k in TERRAIN_KINDS if k != "ladder"]

    def scores(reach: float, time: float) -> dict[str, float]:
        out: dict[str, float] = {"return": 1.0}
        for k in kinds:
            out |= {f"reach_rate_{k}": reach, f"time_{k}": time, f"fall_health_{k}": 0.0, f"episodes_{k}": 66.0}
        out["episodes_ladder"] = 0.0
        return out

    policy, scripted = scores(0.906, 10.513), scores(0.8, 11.026)
    policy["time_drop"], scripted["time_drop"] = 5.0, 5.4  # a small share of the reference
    policy["episodes_stairs"] = 0.0  # a rule with no episodes is not measured
    exam = {
        "stage": "level0-1-movement",
        "step": 3,
        "phase": "ppo",
        "training": {"policy": policy, "scripted": scripted},
        "holdout": {"policy": policy, "scripted": scripted, "spread": dict.fromkeys(policy, 0.01)},
    }
    (run / "exams.json").write_text(json.dumps({"exams": [exam]}), encoding="utf-8")
    out = root / "site"
    site.write_site(run, out)
    return out


ROWS = (
    "(() => Object.fromEntries([...document.querySelectorAll('table.rules tbody tr')].map(r => [r.cells[0]"
    ".childNodes[0].textContent, [r.cells[3].innerText.trim(), r.querySelector('.mbar i') ? "
    "r.querySelector('.mbar i').getBoundingClientRect().width / r.querySelector('.mbar').getBoundingClientRect().width"
    " : null, r.cells[0].innerText]])))()"
)


def test_the_rules_table_shows_best_possible_scaled_bars_and_a_headline_that_is_not_green(
    browser: Browser, margins_site: Path
) -> None:
    with browser.open((margins_site / "stage-level0-1-movement.html").as_uri(), 1920, 1080) as page:
        rows = page.evaluate(ROWS)
        fall = next(v for k, v in rows.items() if "Health lost to falls on flat" in k)
        time_ = next(v for k, v in rows.items() if "Time to goal on flat" in k)
        reach = next(v for k, v in rows.items() if "Reach rate on flat" in k)
        assert "best possible" in fall[0]
        assert fall[1] == pytest.approx(0.5, abs=0.02)  # the full bar is half the track: it fills the good side
        assert time_[0].endswith(" s")
        assert "+0.513" in time_[0]
        assert "+0.106" in reach[0]
        assert time_[1] < reach[1]  # same-looking absolute margins no longer fill the same bar
        assert "lower is better" in time_[2]
        assert page.evaluate("document.querySelector('.verdict .score').className").split()[-1] == "warn"
        assert re.search(r"of \d+", page.text(".verdict .score"))
        assert "not measured" in page.text(".verdict")
        assert "not measured" in page.text("table.rules")
        shot = margins_site / "stage.png"
        page.screenshot(1920, 1080, shot)
        assert shot.stat().st_size > 0


def test_rules_not_used_at_level_zero_are_listed_apart_greyed_and_never_counted_or_red(
    browser: Browser, margins_site: Path
) -> None:
    with browser.open((margins_site / "stage-level0-1-movement.html").as_uri(), 1440, 900) as page:
        assert "this run has ladder training off" in page.text(".unused")
        assert page.evaluate("document.querySelectorAll('.unused li').length") == 3
        assert page.evaluate("document.querySelectorAll('table.rules tbody tr').length") == page.evaluate(
            "document.querySelectorAll('table.rules .pill').length"
        )
        assert "ladder" not in page.text("table.rules").lower()
        assert page.evaluate("document.querySelectorAll('.unused .pill.no, .unused .mval.no').length") == 0
        assert page.evaluate("getComputedStyle(document.querySelector('.unused')).opacity") != "1"
        assert "pass" in page.text(".verdict")


def first_stage_page(site_dir: Path) -> str:
    return sorted(p.name for p in site_dir.glob("stage-*.html"))[0]


def test_a_clicked_chart_fills_the_window_with_its_labels_unclipped_and_esc_closes_it(
    browser: Browser, built_site: Path
) -> None:
    with browser.open((built_site / first_stage_page(built_site)).as_uri(), 1920, 1080) as page:
        page.evaluate(
            "document.querySelector('figure.chart[data-kind=\"line\"] .plot')"
            ".dispatchEvent(new MouseEvent('click', {bubbles: true}))"
        )
        page.settle()
        assert page.count(".chart-overlay") == 1
        panel = page.evaluate(
            "(() => { const r = document.querySelector('.chart-overlay-panel').getBoundingClientRect();"
            " return [r.width, r.height]; })()"
        )
        assert panel[0] > 1920 * 0.9
        assert panel[1] > 1080 * 0.9
        svg = page.evaluate(
            "(() => { const s = document.querySelector('.chart-overlay .plot svg');"
            " const r = s.getBoundingClientRect();"
            " const clipped = [...s.querySelectorAll('text')].filter(t => { const b = t.getBoundingClientRect();"
            " return b.width > 0 && (b.left < r.left - 1 || b.right > r.right + 1 || b.top < 0 ||"
            " b.bottom > innerHeight); }).length;"
            " return [r.width, r.height, clipped]; })()"
        )
        assert svg[0] > 1920 * 0.8
        assert svg[1] > 1080 * 0.5
        assert svg[2] == 0
        assert "view=" in page.evaluate("location.hash")
        page.evaluate("document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape'}))")
        page.settle()
        assert page.count(".chart-overlay") == 0


def test_the_close_button_and_the_back_button_close_a_chart_and_a_link_reopens_it(
    browser: Browser, built_site: Path
) -> None:
    url = (built_site / first_stage_page(built_site)).as_uri()
    with browser.open(url, 1440, 900) as page:
        page.evaluate("document.querySelector('figure.chart .plot').click()")
        page.settle()
        assert page.count(".chart-overlay") == 1
        page.evaluate("history.back()")
        page.settle()
        assert page.count(".chart-overlay") == 0
        page.evaluate("document.querySelector('figure.chart .plot').click()")
        page.settle()
        page.click(".chart-close")
        page.settle()
        assert page.count(".chart-overlay") == 0
        page.evaluate("document.querySelector('figure.chart .plot').click()")
        page.settle()
        link = page.evaluate("location.hash")
    with browser.open(url + link, 1440, 900) as page:
        page.settle()
        assert page.count(".chart-overlay") == 1


def test_a_tie_within_noise_reads_as_a_pass_and_a_passed_stage_that_still_trains_says_so(
    browser: Browser, tmp_path: Path
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    exam = _tie_exam()
    (run / "curriculum.json").write_text(json.dumps(curriculum_json(CURRICULUM)), encoding="utf-8")
    (run / "exams.json").write_text(json.dumps({"exams": [exam]}), encoding="utf-8")
    entry = {
        "state": "training",
        "passed": True,
        "plateaued": False,
        "plateau_flat": 2,
        "plateau_window": 4,
        "rule_results": STAGE.rule_results(exam, exam),
    }
    (run / "stages.json").write_text(json.dumps({"stages": {NAME: entry}}), encoding="utf-8")
    site.write_site(run, tmp_path / "site")
    with browser.open((tmp_path / "site" / f"stage-{NAME}.html").as_uri(), 1440, 900) as page:
        assert "✓ tie within noise (\u22120.007, band ±0.025)" in page.text("table.rules")
        assert "✘ fails" not in page.text("table.rules")
        assert "passed: training until it plateaus (2 of 4 checkpoints flat)" in page.text(".page-head")
        page.screenshot(1440, 900, tmp_path / "tie.png")


def test_the_aim_page_marks_a_range_bucket_whose_draws_fell_back(browser: Browser, tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "curriculum.json").write_text(json.dumps(curriculum_json(CURRICULUM)), encoding="utf-8")
    policy = {
        "return": 1.0,
        "episodes_close": 9.0,
        "episodes_long": 0.0,
        "range_episodes_drawn_long": 3.0,
        "range_fallbacks_long": 3.0,
    }
    exam = {
        "stage": "level0-2-aim",
        "step": 3,
        "phase": "ppo",
        "training": {"policy": policy, "scripted": policy},
        "holdout": {"policy": policy, "scripted": policy, "spread": dict.fromkeys(policy, 0.01)},
    }
    (run / "exams.json").write_text(json.dumps({"exams": [exam]}), encoding="utf-8")
    out = tmp_path / "site"
    site.write_site(run, out)
    with browser.open((out / "stage-level0-2-aim.html").as_uri(), 1920, 1080) as page:
        assert "3 of 3 fell back" in page.text("td.fell-back")


def _open_chart(browser: Browser, tmp_path: Path, built_site: Path, chart: str) -> AbstractContextManager[Page]:
    shutil.copy(built_site / "site.css", tmp_path / "site.css")
    shutil.copy(built_site / "site.js", tmp_path / "site.js")
    (tmp_path / "chart.html").write_text(
        f'<link rel="stylesheet" href="site.css"><main>{chart}</main><script src="site.js"></script>', encoding="utf-8"
    )
    return browser.open((tmp_path / "chart.html").as_uri(), 1440, 900)


@pytest.mark.parametrize("switch", [0.0, 15.0, 50.0, 97.0, 100.0])
def test_switch_labels_stay_inside_the_plot_and_clear_of_other_labels(
    browser: Browser, tmp_path: Path, built_site: Path, switch: float
) -> None:
    points = tuple((float(x), 0.1 + x / 200) for x in range(0, 101, 5))
    chart = line_chart("c", [Series("hold", points)], [], better="higher", switch=switch)
    with _open_chart(browser, tmp_path, built_site, chart) as page:
        outside = page.evaluate(
            "(() => { const svg = document.querySelector('figure svg');"
            " const s = svg.getBoundingClientRect(); const g = svg.querySelector('.gridline').getBoundingClientRect();"
            " return [...svg.querySelectorAll('.switch-label')].map(e => e.getBoundingClientRect())"
            ".filter(r => r.left < g.left || r.right > g.right || r.top < s.top).length; })()"
        )
        assert outside == 0
        assert page.evaluate(OVERLAPS) == []
        assert page.evaluate("document.querySelector('.switch-line title').textContent").startswith("Left of the line")


def test_the_long_warm_start_label_is_used_only_when_it_fits(
    browser: Browser, tmp_path: Path, built_site: Path
) -> None:
    points = tuple((float(x), 0.5) for x in range(0, 101, 5))
    texts = []
    for switch in (15.0, 60.0):
        chart = line_chart("c", [Series("hold", points)], [], better="higher", switch=switch)
        with _open_chart(browser, tmp_path, built_site, chart) as page:
            texts.append(page.evaluate("[...document.querySelectorAll('.switch-label')].map(e => e.textContent)"))
    assert texts[0] == ["cloning", "PPO"]
    assert texts[1] == ["warm start: cloning the scripted controller", "PPO"]


def test_the_legend_lists_only_series_that_have_points(browser: Browser, tmp_path: Path, built_site: Path) -> None:
    chart = line_chart(
        "c",
        [Series("hold", ((0.0, 0.1), (1.0, 0.2))), Series("train", ())],
        [HLine("bench", 0.5, "scripted benchmark")],
    )
    with _open_chart(browser, tmp_path, built_site, chart) as page:
        legend = page.evaluate("document.querySelector('.legend').textContent")
    assert "Training" not in legend


@pytest.mark.parametrize("switch", [15.0, 50.0, 97.0])
def test_switch_labels_clear_regression_marks_and_the_cursor_label_beside_them(
    browser: Browser, tmp_path: Path, built_site: Path, switch: float
) -> None:
    marks = tuple((switch + dx, f"m at {dx}") for dx in (-6.0, -3.0, 0.0, 3.0, 6.0) if 0 <= switch + dx <= 100)
    points = tuple((float(x), 0.1 + x / 200) for x in range(0, 101, 5))
    chart = line_chart(
        "c",
        [Series("hold", points, bad=marks)],
        [],
        better="higher",
        switch=switch,
        cursor=int(switch) + (12 if switch < 90 else -12),
    )
    with _open_chart(browser, tmp_path, built_site, chart) as page:
        assert page.evaluate("document.querySelectorAll('.reg-label').length") >= 1
        assert page.evaluate("document.querySelectorAll('.cursor-label').length") == 1
        assert page.evaluate(OVERLAPS) == []
