import importlib.util
import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mapgen.cli import main
from mapgen.report import player, site
from mapgen.report.dashboard import natural_key
from mapgen.report.episode_schema import EpisodeSchemaError, validate_full, validate_light
from mapgen.sim.curriculum import CURRICULUM, INSPECTOR_FIELDS, TERRAIN_KINDS, curriculum_json
from mapgen.sim.level1pin import Level0PinError, PinnedLevel0, pin_level0, record_level0
from tests.sim.test_level1pin import _checkpoint

FIXTURE = Path(__file__).parents[1] / "fixtures" / "synthetic_run"


@pytest.fixture
def built(tmp_path: Path) -> Path:
    out = tmp_path / "site"
    site.write_site(FIXTURE, out)
    return out


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _plain(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", re.sub(r"<svg.*?</svg>", "", html, flags=re.S)))


def _curriculum() -> list[dict[str, Any]]:
    stages: list[dict[str, Any]] = json.loads(_text(FIXTURE / "curriculum.json"))["stages"]
    return stages


GATE_STAGES = {
    "level0-1-movement": 24,
    "level0-2-aim": 40,
    "level0-3-move-and-shoot": 40,
    "level0-4-positional-primitives": 26,
}


def full_gate_run(folder: Path) -> Path:
    """A run the size of a full gate run: 130 checkpoints in four stages. The replays of the first stage open in the
    player, all the others are over its size limit. The first checkpoint of each stage has training scores of zero."""
    curriculum = curriculum_json(CURRICULUM)
    declared = {d["name"]: d for d in curriculum["stages"]}  # ty: ignore[not-iterable]
    replays = folder / "replays"
    replays.mkdir(parents=True)
    exams: list[dict[str, Any]] = []
    for stage, count in GATE_STAGES.items():
        for index in range(count):
            step = 2750 * (len(exams) + 1)
            exam: dict[str, Any] = {"stage": stage, "step": step, "phase": "ppo"}
            for split in ("training", "holdout"):
                share = 0.2 + 0.6 * index / count + (0.08 if index % 3 else -0.08)
                policy = {
                    m["key"]: share if m["better"] == "higher" else 6 - 4 * share for m in declared[stage]["metrics"]
                }
                if split == "training" and index == 0:
                    policy = dict.fromkeys(policy, 0.0)
                counts = {r["count_key"]: 200 for r in declared[stage]["rules"] if r.get("count_key")}
                exam[split] = {
                    "policy": policy | counts,
                    "scripted": dict.fromkeys(policy, 0.75),
                    "spread": dict.fromkeys(policy, 0.01),
                }
            exams.append(exam)
            replay = replays / f"step-{step:08d}.json"
            if stage == "level0-1-movement":
                track = [[[float(t), 0.0, 0.0] for t in range(5)]]
                replay.write_text(json.dumps({"step": step, "time_step": 0.1, "bot": track, "hits": [[0] * 5]}))
            else:
                with replay.open("wb") as large:
                    large.truncate(player.MAX_BYTES + 1)  # sparse: it takes no disk
    (folder / "curriculum.json").write_text(json.dumps(curriculum), encoding="utf-8")
    (folder / "exams.json").write_text(json.dumps({"exams": exams}), encoding="utf-8")
    states = dict(zip(GATE_STAGES, ("passed", "failed", "passed", "training"), strict=True))
    (folder / "stages.json").write_text(json.dumps({"stages": {k: {"state": v} for k, v in states.items()}}))
    return folder


def test_the_checkpoint_page_of_a_full_gate_run_wraps_no_label_on_a_wide_screen(tmp_path: Path) -> None:
    site.write_site(full_gate_run(tmp_path / "run"), tmp_path / "site")
    html = _text(tmp_path / "site" / "checkpoints.html")
    assert len(re.findall(r'data-row="\d+"', html)) == 130
    assert html.count('<details class="stage-group"') == len(GATE_STAGES)
    assert html.count(">too large (64 MiB)<") == 106
    assert "4 checkpoints have no gap (n/a)" in _plain(html)
    css = _text(tmp_path / "site" / "site.css")
    wide = css.partition("@media (min-width: 1100px) {")[2].partition("\n}\n")[0]
    assert re.search(r"\.stage-group th, \.ckpt td\.metric \{ white-space: nowrap", wide)
    for head in (".stage-group thead", ".ckpt-head", ".ckpt thead"):
        assert re.search(re.escape(head) + r" \{ position: sticky", wide), head
    # A sideways strip of cards, narrower than their score tables, is what made labels wrap.
    assert "comparing" not in css + _text(tmp_path / "site" / "site.js").replace('"Comparing "', "")


def test_site_builds_every_page_from_the_synthetic_folder(built: Path) -> None:
    names = {p.name for p in built.iterdir()}
    assert {"index.html", "checkpoints.html", "run.html", "site.css", "site.js"} <= names
    for stage in _curriculum():
        assert f"stage-{site.slug(stage['name'])}.html" in names


def test_overview_shows_every_stage_with_its_state_grouped_by_level(built: Path) -> None:
    page = _plain(_text(built / "index.html"))
    expected = {
        "level0-movement-aim": "✔ passed",
        "level0-moving-targets": "✘ failed",
        "level1-skill-choice": "▶ training",
        "level1-squad-movement": "○ not started",
        "level2-commander": "○ not started",
    }
    assert [s["name"] for s in _curriculum()] == list(expected)
    positions = []
    for name, mark in expected.items():
        assert f"{site.stage_title(name)} {mark}" in page
        positions.append(page.index(f"{site.stage_title(name)} {mark}"))
    assert positions == sorted(positions)
    assert page.index("Level 0") < page.index("Level 1") < page.index("Level 2")
    level0, rest = page[page.index("Level 0: movement") :].split("Level 1: skills")
    level1, level2 = rest.split("Level 2: commander")
    assert "Moving targets" in level0
    assert "Skill choice" not in level0
    assert "Squad movement" in level1
    assert "Commander" not in level1
    assert "Commander" in level2
    assert "Moving targets" not in level2
    assert "Stage 3 of 5" in page
    assert "Pass margin: +0.12" in page
    assert page.count("✘ Regression") <= 1
    assert "Stalled metric" not in page


def test_overview_reads_the_code_curriculum_when_the_folder_has_none(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    out = tmp_path / "site"
    site.write_site(run, out)
    page = _plain(_text(out / "index.html"))
    for decl in CURRICULUM:
        assert f"{site.stage_title(decl.stage.name)} ○ not started" in page


def test_stage_page_shows_only_the_metrics_the_stage_declares(built: Path) -> None:
    page = _plain(_text(built / "stage-level0-moving-targets.html"))
    assert "Hit rate" in page
    assert "Path error" in page
    assert "Skill choice accuracy" not in page
    assert "Return" not in page
    assert "entropy" not in page.lower()
    other = _plain(_text(built / "stage-level1-skill-choice.html"))
    assert "Skill choice accuracy" in other
    assert "Path error" not in other


def test_stage_page_states_the_pass_margin_and_the_weak_skill(built: Path) -> None:
    page = _plain(_text(built / "stage-level1-skill-choice.html"))
    assert "matches the scripted benchmark" in page
    assert "Objectives taken at least 0.6" in page
    assert "Weakest skill setting:" in page


def test_explorer_marks_only_the_regression(built: Path) -> None:
    html = _text(built / "checkpoints.html")
    marked = re.findall(r'<section class="ckpt regression" id="ckpt-(\d+)"', html)
    assert marked == ["4500"]
    assert len(re.findall(r'<section class="ckpt', html)) == len(json.loads(_text(FIXTURE / "exams.json"))["exams"])


def test_two_builds_give_the_same_bytes(tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    site.write_site(FIXTURE, first)
    site.write_site(FIXTURE, second)
    files = sorted(p.name for p in first.iterdir())
    assert files == sorted(p.name for p in second.iterdir())
    for name in files:
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_site_needs_no_network_and_escapes_the_folder(tmp_path: Path) -> None:
    run = tmp_path / "run"
    shutil.copytree(FIXTURE, run)
    doc = json.loads(_text(run / "curriculum.json"))
    doc["stages"][0]["name"] = "<script>alert(1)</script>"
    (run / "curriculum.json").write_text(json.dumps(doc), encoding="utf-8")
    out = tmp_path / "site"
    site.write_site(run, out)
    for page in out.glob("*.html"):
        html = _text(page)
        assert "<script>alert" not in html
        assert not re.search(r"https?://", html.replace("http://www.w3.org/2000/svg", ""))
        assert 'src="http' not in html
    assert "&lt;script&gt;alert(1)" in _text(out / "index.html")


def test_pass_rule_boundary_is_exact() -> None:
    decl = next(d for d in _curriculum() if d["name"] == "level0-moving-targets")
    scripted = {"hit_rate": 0.55, "path_error": 14.0}

    def exam(hit: float, error: float) -> dict[str, Any]:
        return {"holdout": {"policy": {"hit_rate": hit, "path_error": error}, "scripted": scripted}}

    assert all(c["ok"] for c in site._check(decl, exam(0.50, 19.0), None))
    assert not site._check(decl, exam(0.49, 19.0), None)[0]["ok"]
    assert not site._check(decl, exam(0.50, 19.01), None)[1]["ok"]


def test_records_validate_and_carry_exactly_the_declared_fields() -> None:
    declared = {d["name"]: tuple(d["fields"]) for d in _curriculum()}
    for light_path in sorted((FIXTURE / "replays").glob("*.light.json")):
        light = json.loads(_text(light_path))
        validate_light(light)
        full = json.loads(_text(light_path.with_name(light_path.name.replace(".light.", ".full."))))
        validate_full(full, declared[full["stage"]])
        broken = json.loads(json.dumps(full))
        del broken["ticks"][3][0][declared[full["stage"]][0]]
        with pytest.raises(EpisodeSchemaError):
            validate_full(broken, declared[full["stage"]])
    assert any(set(f) == set(INSPECTOR_FIELDS) for f in declared.values())
    light["actions"][0] = [1]
    with pytest.raises(EpisodeSchemaError):
        validate_light(light)


def test_episode_pages_redirect_to_the_player_with_that_episode_open(built: Path) -> None:
    html = _text(built / "episode-4000-0.html")
    assert '<meta http-equiv="refresh" content="0; url=player.html?a=4000&amp;episode=0">' in html
    assert 'href="player.html?a=4000&amp;episode=0"' in html
    assert "MOCK-UP" not in html


def test_episode_pages_highlight_the_checkpoints_tab_not_overview(built: Path) -> None:
    html = _text(built / "episode-4000-0.html")
    assert re.findall(r'<a href="([^"]+)" aria-current="page">', html) == ["checkpoints.html"]


def test_committed_fixture_matches_its_generator(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("synthetic_make", FIXTURE / "make.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.write(tmp_path)
    for path in sorted(tmp_path.rglob("*.*")):
        assert path.read_bytes() == (FIXTURE / path.relative_to(tmp_path)).read_bytes(), path.name


def test_cli_site_writes_the_folder(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["sim", "dashboard", str(FIXTURE), "--site", "--out", str(tmp_path / "s")]) == 0
    assert (tmp_path / "s" / "index.html").is_file()
    assert "index.html" in capsys.readouterr().out
    assert main(["sim", "dashboard", str(FIXTURE), "--site"]) == 1


def test_rules_table_shows_the_fixed_value_as_the_reference(built: Path) -> None:
    html = _text(built / "stage-level1-skill-choice.html")
    row = next(r for r in re.findall(r"<tr><td class=\"rule\">.*?</tr>", html, flags=re.S) if "at least 0.6" in r)
    assert 'data-label="Reference">0.6<' in row


def test_margin_bar_length_is_the_margin_share_of_the_threshold_capped_at_one() -> None:
    rule = {"margin": 0.05}
    assert site._margin_width({"rule": rule, "achieved": -0.015}) == 0.5
    assert site._margin_width({"rule": rule, "achieved": 0.015}) == 0.5
    assert site._margin_width({"rule": rule, "achieved": -0.5}) == 1.0
    assert site._margin_width({"rule": rule, "achieved": None}) == 0.0


def test_charts_carry_their_numbers_in_a_values_table(built: Path) -> None:
    html = _text(built / "stage-level1-skill-choice.html")
    figures = re.findall(r'<figure class="chart"[^>]*data-kind="(?:line|bars)".*?</figure>', html, flags=re.S)
    assert figures
    for figure in figures:
        assert '<div class="plot"></div>' in figure
        assert '<details class="values">' in figure
        assert '<table class="data">' in figure
    assert 'data-better="higher"' in html
    marks = re.search(r'data-regress="([^"]*)"', html)
    assert marks is not None
    assert "4500" in marks.group(1)


def test_pages_apply_the_saved_theme_before_drawing(built: Path) -> None:
    for page in built.glob("*.html"):
        html = _text(page)
        assert html.index("localStorage") < html.index('rel="stylesheet"')
        assert 'class="theme-toggle"' in html


def _movement_run(
    root: Path, *, exams: list[dict[str, Any]] | None, state: str | None = None, metrics: list[dict[str, Any]] | None
) -> str:
    """The movement stage page of a run folder written as the curriculum trainer writes it."""
    folder = root / "run"
    folder.mkdir()
    (folder / "curriculum.json").write_text(json.dumps(curriculum_json(CURRICULUM)), encoding="utf-8")
    if exams is not None:
        (folder / "exams.json").write_text(
            json.dumps({"schema": "trainer_exams", "version": 1, "exams": exams}), encoding="utf-8"
        )
    if state:
        (folder / "stages.json").write_text(json.dumps({"stages": {"level0-1-movement": {"state": state}}}))
    if metrics is not None:
        (folder / "metrics.jsonl").write_text("".join(json.dumps(m) + "\n" for m in metrics), encoding="utf-8")
    out = root / "site"
    site.write_site(folder, out)
    return _text(out / "stage-level0-1-movement.html")


def _exam(step: int, value: float, kinds: tuple[str, ...] | None = None) -> dict[str, Any]:
    def scores(v: float) -> dict[str, float]:
        out = {f"{n}_{k}": v for k in kinds or TERRAIN_KINDS for n in ("reach_rate", "time", "fall_health")}
        return out | {"return": v}

    return {
        "stage": "level0-1-movement",
        "step": step,
        "phase": "ppo",
        "training": {"policy": scores(value), "scripted": scores(0.9)},
        "holdout": {"policy": scores(value), "scripted": scores(0.9), "spread": scores(0.01)},
    }


def test_stage_page_draws_the_exams_of_a_curriculum_written_run(tmp_path: Path) -> None:
    page = _movement_run(tmp_path, exams=[_exam(3, 0.4), _exam(6, 0.5)], state="training", metrics=None)
    section = page[page.index("Did this stage really pass") :]
    assert section.count('data-kind="line"') == 16
    assert "No exam yet" not in page
    assert "No data yet" not in page


def test_empty_training_boxes_name_the_missing_metrics_file(tmp_path: Path) -> None:
    page = _movement_run(tmp_path, exams=[_exam(3, 0.4)], state="training", metrics=None)
    assert "no training metrics: this run writes no metrics.jsonl" in page
    assert page.count('<details class="empty-group">') == 1


def test_empty_training_boxes_name_a_metrics_file_without_this_stage(tmp_path: Path) -> None:
    other = [{"stage": "level0-2-aim", "step": 1, "return": 1.0}]
    page = _movement_run(tmp_path, exams=[_exam(3, 0.4)], state="training", metrics=other)
    assert "has no row with this stage" in page


def test_empty_training_boxes_name_a_stage_that_has_not_started(tmp_path: Path) -> None:
    page = _movement_run(tmp_path, exams=None, state="not started", metrics=None)
    assert "stage not started" in page
    assert "writes no metrics.jsonl" not in page


def test_exam_section_says_the_exams_belong_to_other_stages(tmp_path: Path) -> None:
    other = {**_exam(3, 0.4), "stage": "level0-2-aim"}
    page = _movement_run(tmp_path, exams=[other], state="training", metrics=None)
    assert "no exam for this stage yet: exams.json holds 1 exam(s), none for level0-1-movement" in page


def test_exam_section_says_the_exam_file_holds_no_exam(tmp_path: Path) -> None:
    page = _movement_run(tmp_path, exams=[], state="training", metrics=None)
    assert "no exam for this stage yet: exams.json holds no exam" in page


def test_exam_boxes_without_values_say_the_exam_played_no_such_episode(tmp_path: Path) -> None:
    page = _movement_run(tmp_path, exams=[_exam(3, 0.4, kinds=("flat", "slope"))], state="training", metrics=None)
    section = page[page.index("Did this stage really pass") :]
    assert "hold no value for `reach_rate_drop`" in section
    assert section.count('data-kind="line"') == 7


def test_episodes_sort_by_number_not_text(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    shutil.copytree(FIXTURE, folder)
    replays = folder / "replays"
    source = next(replays.glob("step-*.episode-0.light.json"))
    stem = source.name.split(".episode-")[0]
    for k in (1, 2, 9, 10, 100):
        shutil.copy(source, replays / f"{stem}.episode-{k}.light.json")
    run = site._load(folder, tmp_path / "out")
    assert site.episode_ids(run, stem) == ["0", "1", "2", "9", "10", "100"]
    html = site._episode_picker(run, stem)
    assert html.index("Episode 9<") < html.index("Episode 10<") < html.index("Episode 100<")
    assert "6 episodes" in html
    assert "Inspect episode" in html
    assert html.count("<a ") == 3


def test_file_names_sort_by_number_not_text() -> None:
    names = ["step-10.json", "step-9.json", "step-100.json", "step-1.json"]
    assert sorted(names, key=natural_key) == ["step-1.json", "step-9.json", "step-10.json", "step-100.json"]


def test_a_smoke_run_shows_capped_stages_and_the_unbuilt_stop(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    shutil.copytree(FIXTURE, folder)
    stages = json.loads(_text(folder / "stages.json"))
    first = next(iter(stages["stages"]))
    stages["stages"][first].update({"state": "failed", "capped": True})
    last = _curriculum()[-1]["name"]
    stages["current"] = last
    stages["stopped_unbuilt"] = last
    (folder / "stages.json").write_text(json.dumps(stages), encoding="utf-8")
    config = folder / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8") + "\ncontinue_after_cap: true\n", encoding="utf-8")
    out = tmp_path / "out"
    site.write_site(folder, out)
    text = _plain(_text(out / "index.html"))
    assert "Smoke run" in text
    assert "capped" in text
    assert "not built yet" in text
    assert site._state(site._load(folder, out), first)["state"] == "capped"


def test_no_page_links_to_an_episode_page_or_says_mock_up(built: Path) -> None:
    for page in sorted(built.glob("*.html")):
        html = _text(page)
        assert "mock-up" not in html.lower(), page.name
        if not page.name.startswith("episode-"):
            assert "episode-" not in re.sub(r'href="player\.html[^"]*"', "", html).replace("data-ep-step", ""), (
                page.name
            )


def test_rules_table_judges_the_best_checkpoint_not_the_last(tmp_path: Path) -> None:
    exams = [_exam(3, 0.4), _exam(6, 0.95), _exam(9, 0.3)]
    page = _movement_run(tmp_path, exams=exams, state="training", metrics=None)
    assert "must hold on the best checkpoint (step 6)" in page
    assert "latest exam" not in page


def test_unmeasured_drop_rules_read_not_measured_even_from_an_old_curriculum_file(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    old = curriculum_json(CURRICULUM)
    for stage in old["stages"]:  # ty: ignore[not-iterable]
        for rule in stage["rules"]:
            rule.pop("count_key", None)
    (folder / "curriculum.json").write_text(json.dumps(old), encoding="utf-8")
    exam = _exam(3, 0.9)
    for split in ("training", "holdout"):
        for who in ("policy", "scripted"):
            exam[split][who] = {k: v for k, v in exam[split][who].items() if "drop" not in k}
    (folder / "exams.json").write_text(json.dumps({"exams": [exam]}), encoding="utf-8")
    site.write_site(folder, tmp_path / "site")
    page = _text(tmp_path / "site" / "stage-level0-1-movement.html")
    assert "not measured: reach_rate_drop" in page


def test_ladder_rules_read_not_used_on_these_maps_and_are_not_counted(tmp_path: Path) -> None:
    page = _movement_run(tmp_path, exams=[_exam(3, 0.9)], state="training", metrics=None)
    text = _plain(page)
    assert text.count("Not used: this run has ladder training off") == 1
    assert "not measured: reach_rate_ladder" not in page
    movement = next(s for s in CURRICULUM if s.name == "level0-1-movement")
    assert f" of {len(movement.rules) - 3} rules pass" in text


@pytest.mark.parametrize(
    ("name", "title"),
    [
        ("level0-1-movement", "Movement"),
        ("level0-3-move-and-shoot", "Move and shoot"),
        ("level1-skill-choice", "Skill choice"),
        ("level2-commander", "Commander"),
    ],
)
def test_a_stage_id_reads_as_a_title(name: str, title: str) -> None:
    assert site.stage_title(name) == title


def test_the_rating_section_is_absent_when_there_is_no_rating(tmp_path: Path) -> None:
    run = tmp_path / "run"
    shutil.copytree(FIXTURE, run)
    exams = json.loads(_text(run / "exams.json"))
    for exam in exams["exams"]:
        exam.pop("elo", None)
    (run / "exams.json").write_text(json.dumps(exams), encoding="utf-8")
    out = tmp_path / "site"
    site.write_site(run, out)
    assert "Rating" not in _text(out / "index.html")


def test_stage_page_draws_the_stopping_distance_with_the_reach_radius(tmp_path: Path) -> None:
    exam = _exam(3, 0.4, kinds=("flat",))
    for split in ("training", "holdout"):
        exam[split]["policy"].update({"final_distance_flat": 21.5, "reach_radius": 48.0})
    page = _movement_run(tmp_path, exams=[exam], state="training", metrics=None)
    section = page[page.index("How near does the bot stop") :]
    assert "reach radius 48" in section
    assert "Final distance to goal" in section


def test_level1_stage_page_shows_the_exam_observations_and_names_the_missing_field(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    shutil.copytree(FIXTURE, folder)
    (folder / "exams").mkdir(exist_ok=True)
    observed = {
        "engage": {"enemies_seen": 4, "fired_within_window": 3, "share": 0.75},
        "take_cover": {"not_measured": "damage below a kill <b>"},
    }
    document = {"observations": {"low": observed, "mid": observed}}
    (folder / "exams" / "level1_exam.json").write_text(json.dumps(document), encoding="utf-8")
    out = tmp_path / "site"
    site.write_site(folder, out)
    level1 = [d["name"] for d in _curriculum() if d.get("level") == 1]
    pages = [_text(out / f"stage-{site.slug(n)}.html") for n in level1]
    assert pages, "the synthetic curriculum has a level-1 stage"
    html = pages[0]
    assert "exam observations" in html
    assert "fired within window: 3" in html
    assert "not measured: damage below a kill &lt;b&gt;" in html
    level0 = [d["name"] for d in _curriculum() if d.get("level") == 0]
    assert "exam observations" not in _text(out / f"stage-{site.slug(level0[0])}.html")


def test_level1_stage_page_shows_the_win_share_of_each_side_per_setup(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    shutil.copytree(FIXTURE, folder)
    (folder / "exams").mkdir(exist_ok=True)
    balance = {
        "ministry <b>": {
            "take vs hold": {"take": 0.25, "hold": 0.625, "draw": 0.125, "rounds": 48.0},
        }
    }
    (folder / "exams" / "level1_exam.json").write_text(json.dumps({"setup_balance": balance}), encoding="utf-8")
    out = tmp_path / "site"
    site.write_site(folder, out)
    level1 = [d["name"] for d in _curriculum() if d.get("level") == 1]
    html = _text(out / f"stage-{site.slug(level1[0])}.html")
    assert "lopsided" in html
    assert "ministry &lt;b&gt;" in html
    assert "take 25%, hold 62%" in html or "take 25%, hold 63%" in html
    level0 = [d["name"] for d in _curriculum() if d.get("level") == 0]
    assert "lopsided" not in _text(out / f"stage-{site.slug(level0[0])}.html")


def _movement_decl() -> dict[str, Any]:
    metrics = [
        {"key": "fall_health_flat", "label": "Fall rate", "better": "lower", "unit": ""},
        {"key": "time_flat", "label": "Time", "better": "lower", "unit": " s"},
        {"key": "reach_rate_flat", "label": "Reach", "better": "higher", "unit": ""},
        {"key": "time_ladder", "label": "Time ladder", "better": "lower", "unit": " s"},
    ]
    rules = [
        {
            "metric": "fall_health_flat",
            "reference": "scripted",
            "margin": 0.0,
            "split": "holdout",
            "count_key": "episodes_flat",
            "text": "fall rule",
        },
        {
            "metric": "time_flat",
            "reference": "scripted",
            "margin": 0.0,
            "split": "holdout",
            "count_key": "episodes_flat",
            "text": "time rule",
        },
        {
            "metric": "reach_rate_flat",
            "reference": "scripted",
            "margin": 0.0,
            "split": "holdout",
            "count_key": "episodes_flat",
            "text": "reach rule",
        },
        {
            "metric": "time_ladder",
            "reference": "scripted",
            "margin": 0.0,
            "split": "holdout",
            "count_key": "episodes_ladder",
            "text": "ladder rule",
        },
    ]
    return {"metrics": metrics, "rules": rules}


def _movement_exam() -> dict[str, Any]:
    policy = {
        "fall_health_flat": 0.0,
        "time_flat": 10.513,
        "reach_rate_flat": 0.906,
        "episodes_flat": 66.0,
        "episodes_ladder": 0.0,
    }
    scripted = {"fall_health_flat": 0.0, "time_flat": 11.026, "reach_rate_flat": 0.8, "episodes_flat": 66.0}
    return {"holdout": {"policy": policy, "scripted": scripted}}


def _movement_rows(html: str) -> dict[str, str]:
    rows = re.findall(r"<tr><td class=\"rule\">.*?</tr>", html, flags=re.S)
    return {
        name: next(r for r in rows if name in r) for name in ("fall rule", "time rule", "reach rule", "ladder rule")
    }


def test_zero_against_zero_is_best_possible_with_a_full_bar() -> None:
    row = _movement_rows(site._rules_table(site._check(_movement_decl(), _movement_exam(), None), 1))["fall rule"]
    assert "best possible" in row
    assert "--w:1" in row
    assert "+0.000" not in row


def test_bars_scale_per_rule_and_margins_carry_units() -> None:
    rows = _movement_rows(site._rules_table(site._check(_movement_decl(), _movement_exam(), None), 1))
    assert "--w:1" not in rows["time rule"]  # +0.513 s of 11 s is a small share
    assert "+0.513 s" in rows["time rule"]
    assert "+0.106<" in rows["reach rule"]
    widths = {k: re.search(r"--w:([0-9.]+)", v) for k, v in rows.items()}
    time_w, reach_w = widths["time rule"], widths["reach rule"]
    assert time_w is not None
    assert reach_w is not None
    assert float(time_w.group(1)) < float(reach_w.group(1))


def test_rows_say_lower_is_better_and_show_episodes_and_noise_band() -> None:
    rows = _movement_rows(site._rules_table(site._check(_movement_decl(), _movement_exam(), None), 1))
    assert "lower is better" in rows["time rule"]
    assert "lower is better" not in rows["reach rule"]
    assert "on 66 episodes" in rows["time rule"]
    assert "noise band" in rows["time rule"]


def test_headline_counts_unmeasured_rules_and_is_not_green() -> None:
    html = site._rules_table(site._check(_movement_decl(), _movement_exam(), None), 1)
    assert "3 of 4" in html
    assert "1 not measured" in html
    assert 'class="score warn"' in html
    assert "not measured: time_ladder" in _movement_rows(html)["ladder rule"]


def test_a_required_rule_below_its_episode_floor_reads_blocking_on_the_page() -> None:
    decl = _movement_decl()
    decl["rules"][-1] |= {"min_count": 64, "required": True}
    exam = _movement_exam()
    exam["holdout"]["policy"]["episodes_ladder"] = 63.0
    html = site._rules_table(site._check(decl, exam, None), 1)
    assert "blocks the pass, not measured: time_ladder" in _movement_rows(html)["ladder rule"]
    assert 'class="score no"' in html
    exam["holdout"]["policy"]["episodes_ladder"] = 64.0
    exam["holdout"]["policy"]["time_ladder"] = 1.0
    exam["holdout"]["scripted"]["time_ladder"] = 1.0
    assert "not measured: time_ladder" not in site._rules_table(site._check(decl, exam, None), 1)


def test_stage_charts_mark_where_cloning_hands_over_to_ppo(tmp_path: Path) -> None:
    rows = [
        {"stage": "level0-1-movement", "step": s, "phase": "bc" if s <= 4 else "ppo", "return": float(s)}
        for s in (2, 4, 6, 8)
    ]
    page = _movement_run(tmp_path, exams=[_exam(4, 0.4)], state="training", metrics=rows)
    assert 'data-switch="4"' in page
    assert "measured, not optimised" in page


def test_stage_charts_have_no_switch_mark_without_cloning(tmp_path: Path) -> None:
    rows = [{"stage": "level0-1-movement", "step": s, "phase": "ppo", "return": float(s)} for s in (2, 4)]
    page = _movement_run(tmp_path, exams=[_exam(4, 0.4)], state="training", metrics=rows)
    assert "data-switch" not in page
    assert "measured, not optimised" not in page


def _with_scripted_return(step: int, scripted: float | None) -> dict[str, Any]:
    exam = _exam(step, 0.4)
    if scripted is None:
        del exam["holdout"]["scripted"]["return"]
    else:
        exam["holdout"]["scripted"]["return"] = scripted
    return exam


def test_return_chart_draws_the_latest_scripted_exam_return(tmp_path: Path) -> None:
    rows = [{"stage": "level0-1-movement", "step": s, "return": -50.0} for s in (2, 4)]
    exams = [_with_scripted_return(2, -3.0), _with_scripted_return(4, -7.5)]
    page = _movement_run(tmp_path, exams=exams, state="training", metrics=rows)
    assert 'data-ref-bench="-7.5"' in page
    assert 'data-ref-bench-label="scripted controller (exam episodes)"' in page
    assert "comparison is approximate" in page


def test_return_chart_has_no_scripted_line_without_a_scripted_return(tmp_path: Path) -> None:
    rows = [{"stage": "level0-1-movement", "step": s, "return": -50.0} for s in (2, 4)]
    page = _movement_run(tmp_path, exams=[_with_scripted_return(4, None)], state="training", metrics=rows)
    assert "scripted controller (exam episodes)" not in page
    assert "comparison is approximate" not in page


def test_level1_stage_page_shows_the_league_win_rates_and_escapes_names(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    shutil.copytree(FIXTURE, folder)
    (folder / "exams").mkdir(exist_ok=True)
    history = [
        {"step": 100, "win_rate": {"scripted_benchmark": 0.25, "ckpt-<b>": 0.5}},
        {"step": 200, "win_rate": {"scripted_benchmark": 0.75}},
    ]
    (folder / "exams" / "league.json").write_text(json.dumps({"history": history}), encoding="utf-8")
    out = tmp_path / "site"
    site.write_site(folder, out)
    level1 = [d["name"] for d in _curriculum() if d.get("level") == 1]
    html = _text(out / f"stage-{site.slug(level1[0])}.html")
    assert "win rate against each pool member" in html
    assert "<td>25%</td>" in html
    assert "<td>75%</td>" in html
    assert "ckpt-&lt;b&gt;" in html
    level0 = [d["name"] for d in _curriculum() if d.get("level") == 0]
    assert "win rate against each pool member" not in _text(out / f"stage-{site.slug(level0[0])}.html")


def test_level1_stage_page_plots_the_damage_concentration_by_ratio_over_training(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    shutil.copytree(FIXTURE, folder)
    level1 = [d["name"] for d in _curriculum() if d.get("level") == 1]
    rows = [
        {"stage": level1[0], "step": 10, "concentration_learner_even": 0.25, "concentration_opponent_even": 0.5},
        {"stage": level1[0], "step": 20, "concentration_learner_even": 0.75, "concentration_learner_outnumbered": 0.5},
    ]
    with (folder / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in rows)
    out = tmp_path / "site"
    site.write_site(folder, out)
    html = _text(out / f"stage-{site.slug(level1[0])}.html")
    assert "Share of damage into enemies who died, at even numbers" in html
    assert "Share of damage into enemies who died, when outnumbered" in html
    assert "when outnumbering the enemy" not in html
    assert "<tr><td>10</td><td>0.25</td><td>0.5</td></tr>" in html
    assert "<tr><td>20</td><td>0.75</td><td></td></tr>" in html
    level0 = [d["name"] for d in _curriculum() if d.get("level") == 0]
    assert "enemies who died" not in _text(out / f"stage-{site.slug(level0[0])}.html")


def _pinned_stage_page(tmp_path: Path, edit: Any, examiner: Any) -> str:
    """The first stage page of a run whose `run.json` the level-0 pin wrote for a checkpoint changed by `edit`."""
    spec = _checkpoint(tmp_path / "pinned", edit)
    run = tmp_path / "run"
    shutil.copytree(FIXTURE, run)
    try:
        pinned = pin_level0(spec, examiner=examiner)
    except Level0PinError as error:
        pinned = PinnedLevel0(error.record or {})
    record_level0(run, pinned)
    out = tmp_path / "site"
    site.write_site(run, out)
    return _text(out / f"stage-{site.slug(_curriculum()[0]['name'])}.html")


def _never(path: Path) -> list[str]:
    raise AssertionError("the exams ran")


def test_stage_page_shows_a_current_pinned_checkpoint_without_a_badge(tmp_path: Path) -> None:
    page = _pinned_stage_page(tmp_path, None, _never)
    assert "Level-0 checkpoint" in page
    assert "action_heads" in page
    assert "[stale]" not in page
    assert "[re-examined]" not in page


def test_stage_page_badges_a_refused_pinned_checkpoint_as_stale(tmp_path: Path) -> None:
    page = _pinned_stage_page(tmp_path, lambda d: d["layout"]["action_heads"].update(move=99), _never)
    assert '<span class="badge regression">[stale]</span>' in page
    assert "<dt>Fields that differ</dt><dd>action_heads</dd>" in page


def test_stage_page_badges_a_pinned_checkpoint_whose_exams_failed_as_stale(tmp_path: Path) -> None:
    page = _pinned_stage_page(
        tmp_path, lambda d: d["models"].update(gun=d["models"]["gun"] + 1), lambda path: ["aim: hit_rate on holdout"]
    )
    assert "[stale]" in page
    assert "<dt>Failing exam rules</dt><dd>aim: hit_rate on holdout</dd>" in page


def test_stage_page_badges_a_re_examined_pinned_checkpoint(tmp_path: Path) -> None:
    page = _pinned_stage_page(tmp_path, lambda d: d["models"].update(gun=d["models"]["gun"] + 1), lambda path: [])
    assert '<span class="badge pending">[re-examined]</span>' in page
    assert "[stale]" not in page


@pytest.mark.parametrize(
    ("record", "shown"),
    [
        ({"sha256": "<b>x</b>" + "0" * 56, "check": "retrain", "reason": "<script>alert(1)</script>"}, "&lt;b&gt;x"),
        ({"source": "<script>s</script>", "check": "retrain"}, "&lt;script&gt;s"),
    ],
)
def test_stage_page_escapes_the_pin_record(tmp_path: Path, record: dict[str, str], shown: str) -> None:
    run = tmp_path / "run"
    shutil.copytree(FIXTURE, run)
    (run / "run.json").write_text(json.dumps({"level0": record}), encoding="utf-8")
    out = tmp_path / "site"
    site.write_site(run, out)
    page = _text(out / f"stage-{site.slug(_curriculum()[0]['name'])}.html")
    assert "<script>alert" not in page
    assert "<script>s</script>" not in page
    assert "<b>x" not in page
    assert shown in page


def test_stage_page_without_a_pin_has_no_pinned_section(built: Path) -> None:
    assert "Pinned lower-level" not in _text(built / f"stage-{site.slug(_curriculum()[0]['name'])}.html")


def _checkpoints_page(tmp_path: Path, change: Callable[[dict[str, Any]], None]) -> str:
    run = tmp_path / "run"
    shutil.copytree(FIXTURE, run)
    document = json.loads(_text(run / "exams.json"))
    change(document)
    (run / "exams.json").write_text(json.dumps(document), encoding="utf-8")
    site.write_site(run, tmp_path / "site")
    return _text(tmp_path / "site" / "checkpoints.html")


def _marked(html: str) -> tuple[list[str], list[str]]:
    """The steps marked as a regression in the tables, and on the cards."""
    rows = re.findall(r'<tr class=regression data-row="(\d+)"', html)
    return rows, re.findall(r'<section class="ckpt regression[^"]*" id="ckpt-(\d+)"', html)


def test_a_fall_of_a_side_metric_is_no_regression_of_the_checkpoint(tmp_path: Path) -> None:
    def change(document: dict[str, Any]) -> None:
        first = document["exams"][0]
        first["training"]["policy"]["hit_rate"] = 0.95  # falls at step 1000; the main metric keeps improving

    assert _marked(_checkpoints_page(tmp_path, change)) == (["4500"], ["4500"])


def test_a_stage_that_never_recovers_has_one_regression_mark(tmp_path: Path) -> None:
    def change(document: dict[str, Any]) -> None:
        stage = document["exams"][0]["stage"]
        for index, exam in enumerate(document["exams"]):
            exam["stage"] = stage
            error = [5.0, 9.0, 5.1, 9.0][index % 4]  # lower is better; no exam is better than the first
            exam["training"]["policy"]["path_error"] = error

    html = _checkpoints_page(tmp_path, change)
    assert _marked(html) == (["1000"], ["1000"])
    row = re.search(r'data-row="1500".*?</tr>', html)
    assert row is not None
    assert "below" not in row.group(0)
    row = re.search(r'data-row="2000".*?</tr>', html)
    assert row is not None
    assert '<td class="num below">+4</td>' in row.group(0)


def test_each_stage_is_a_group_that_names_its_best_checkpoint_and_the_rules_that_hold(built: Path) -> None:
    html = _text(built / "checkpoints.html")
    exams = json.loads(_text(FIXTURE / "exams.json"))["exams"]
    groups = re.findall(r'<details class="stage-group".*?</details>', html, re.S)
    assert len(groups) == len({e["stage"] for e in exams})
    for group in groups:
        assert re.search(r'<span class="facts">\d+ checkpoints?.*best: step \d+, \d+ of \d+ rules hold', group)
    assert re.findall(r'data-row="(\d+)"', html) == [str(e["step"]) for e in exams]
    assert re.search(r"\.stage-group td \{[^}]*white-space: nowrap", _text(built / "site.css"))


@pytest.mark.parametrize("training", [0.0, 0.004])
def test_a_training_score_of_zero_has_no_hold_out_gap(tmp_path: Path, training: float) -> None:
    def change(document: dict[str, Any]) -> None:
        for exam in document["exams"]:
            for split, value in (("training", 0.5), ("holdout", 0.4)):
                exam[split]["policy"] = dict.fromkeys(exam[split]["policy"], value)
        first = document["exams"][0]
        first["training"]["policy"]["path_error"] = training
        first["training"].setdefault("spread", {})["path_error"] = 0.01

    html = _plain(_checkpoints_page(tmp_path, change))
    assert "1 checkpoint has no gap (n/a)" in html
    assert "Hold-out differs from training by 20.0%" in html
    assert not re.search(r"\d{4,}\.\d%", html)


def test_the_replay_column_links_to_the_player_or_says_why_there_is_no_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "run"
    shutil.copytree(FIXTURE, folder)
    ticks = 5
    document = {
        "step": 4000,
        "time_step": 0.1,
        "bot": [[[float(t), 0.0, 0.0] for t in range(ticks)]],
        "target_track": [[[4.0, 0.0, 0.0] for _ in range(ticks)]],
        "route_points": [[[4.0, 0.0, 0.0] for _ in range(ticks)]],
        "hits": [[0] * ticks],
    }
    replays = folder / "replays"
    for old in replays.glob("step-*.json"):
        old.unlink()
    (replays / "step-00004000.json").write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(player, "MAX_BYTES", 2 << 20)
    (replays / "step-00004500.json").write_text(json.dumps(document) + " " * (3 << 20), encoding="utf-8")
    site.write_site(folder, tmp_path / "site")
    html = _text(tmp_path / "site" / "checkpoints.html")
    cells = dict(re.findall(r'data-row="(\d+)".*?<td>((?:(?!<td>).)*)</td></tr>', html))
    assert f'href="{player.link(4000)}"' in cells.pop("4000")
    assert "too large (3 MiB)" in cells.pop("4500")
    assert "download replay data" in html
    assert cells
    assert all(">none<" in cell for cell in cells.values())


def test_stage_page_lists_each_weapon_class_with_its_scores_and_verdict(tmp_path: Path) -> None:
    run = tmp_path / "run"
    shutil.copytree(FIXTURE, run)
    status = json.loads(_text(run / "stages.json"))
    rows = [
        {"class": "lmg", "metric": "hit_rate", "learner": 0.25, "benchmark": 0.5, "passed": False},
        {"class": "rifle", "metric": "hit_rate", "learner": 0.75, "benchmark": 0.5, "passed": True},
    ]
    status["stages"]["level0-moving-targets"]["class_rows"] = rows
    (run / "stages.json").write_text(json.dumps(status), encoding="utf-8")
    out = tmp_path / "site"
    site.write_site(run, out)
    page = _plain(_text(out / "stage-level0-moving-targets.html"))
    assert "Does it pass on every weapon class?" in page
    assert "Class Learner Benchmark Verdict" in page
    assert "lmg 0.25 0.5 does not pass" in page
    assert "rifle 0.75 0.5 passes" in page
    assert "Does it pass on every weapon class?" not in _plain(_text(built_page(tmp_path)))


def built_page(tmp_path: Path) -> Path:
    out = tmp_path / "plain"
    site.write_site(FIXTURE, out)
    return out / "stage-level0-moving-targets.html"
