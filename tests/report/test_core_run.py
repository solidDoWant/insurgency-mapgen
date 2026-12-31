"""The pages of a unified-core training run, on small made-up run folders."""

import json
import re
import threading
import urllib.request
from pathlib import Path

import pytest

from mapgen.report import copy as texts
from mapgen.report import core_run, dashboard, live, site, sweep_site

NOW = 1_800_000_000.0


def _run(folder: Path, level: str = "level0") -> Path:
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(
        json.dumps({"schema": "core_train_run", "version": 1, "level": level, "maps": ["made_up"], "iterations": 2})
    )
    rows = [
        {"step": 1.0, "mean_reward": 0.5, "entropy": 3.0, "explained_variance": float("nan"), "pfsp_episodes": 1.0},
        {"step": 2.0, "mean_reward": float("inf"), "entropy": 3.5, "explained_variance": float("-inf")},
    ]
    # a line cut off by a stopped run, then a resumed run that wrote on after it, then a cut last line
    text = json.dumps(rows[0]) + '\n{"step": 2.0, "mean_re\n' + json.dumps(rows[1]) + '\n{"step": 3.0, "entr'
    (folder / "metrics.jsonl").write_text(text)
    return folder


def _beat(folder: Path, state: str, when: float, reason: str | None = None) -> None:
    (folder / "heartbeat.json").write_text(
        json.dumps({"schema": 1, "time": when, "pid": 1, "state": state, "step": 2, "reason": reason})
    )


def _stages(folder: Path, state: str) -> None:
    (folder / "stages.json").write_text(
        json.dumps({"current": "core-level0", "stages": {"core-level0": {"state": state, "target_steps": 2}}})
    )


def _exam(folder: Path, passed: bool) -> dict[str, object]:
    entry = {"checkpoint": "step_000002", "stage": "x", "passed": passed, "elo": 990.0, "scores": {"win_rate": 0.25}}
    (folder / "exams.json").write_text(json.dumps(entry))
    return entry


def _states(folder: Path) -> list[str]:
    return [s.state for s in core_run.stages(folder, NOW)]


def test_the_schema_alone_makes_a_core_run(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    (folder / "curriculum.json").write_text(json.dumps({"stages": [{"name": "side-script", "level": 0}]}))
    assert core_run.is_core_run(folder)
    pages = _site(folder, tmp_path / "out")
    assert "side-script" not in "".join(pages.values())
    (folder / "run.json").write_text('{"schema": "core_train_run", "maps": [')  # half written
    assert core_run.is_core_run(folder)
    (folder / "run.json").write_text('{"schema": "other"}')
    assert not core_run.is_core_run(folder)


def _site(folder: Path, out: Path) -> dict[str, str]:
    return {p.name: p.read_text() for p in site.write_site(folder, out) if p.suffix == ".html"}


def test_bad_lines_and_values_that_are_not_finite_break_no_page(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    metrics = core_run.read_metrics(folder)
    assert [r["step"] for r in metrics.rows] == [1.0, 2.0]
    assert metrics.unreadable == 2
    index = _site(folder, tmp_path / "out")["index.html"]
    assert texts.CORE["lines_lost"].format(count=2) in index
    assert texts.CORE["no_value"] in index  # explained_variance
    assert texts.CORE["nan_values"].format(count=1) in index  # mean_reward
    assert texts.CORE["not_finite"] in index  # the newest mean_reward
    assert "<td>nan</td>" not in index
    assert "<td>inf</td>" not in index
    assert "Mean reward per step" in index
    page = dashboard.dashboard_html(folder)
    assert "Mean reward per step" in page
    assert "level0: no state recorded" in page


def test_a_stage_is_passed_only_when_an_exam_says_so(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    _stages(folder, "passed")
    _beat(folder, "stopped", NOW - 1000, "finished")
    assert _states(folder) == ["finished, no exam"]
    index = _site(folder, tmp_path / "a")["index.html"]
    assert "finished, no exam" in index
    assert 'class="badge passed"' not in index
    assert texts.CORE["step_of"].format(step=2, target=2) in index
    _exam(folder, passed=False)
    assert _states(folder) == ["not passed"]
    entry = _exam(folder, passed=True)
    assert _states(folder) == ["passed"]
    pages = _site(folder, tmp_path / "b")
    assert 'class="badge passed"' in pages["index.html"]
    assert "passed at step_000002" in pages["index.html"]
    assert "Round win rate" in pages["index.html"]
    for shape in ([entry, {**entry, "passed": False}], {"exams": [entry, {**entry, "passed": False}]}):
        (folder / "exams.json").write_text(json.dumps(shape))
        assert _states(folder) == ["not passed"]  # the newest
    (folder / "exams.json").write_text('{"exams": [')
    assert _states(folder) == ["finished, no exam"]
    assert "Passed. " not in dashboard.dashboard_html(folder)


def test_the_heartbeat_tells_a_running_stage_from_a_stopped_one(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    _stages(folder, "training")
    _beat(folder, "running", NOW - 5)
    assert _states(folder) == ["training"]
    _beat(folder, "running", NOW - 1000)
    assert _states(folder) == ["stopped"]
    (folder / "heartbeat.json").write_text("{")
    assert _states(folder) == ["training"]


def test_checkpoints_are_listed(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    for name in ("step_000010", "step_000002", "latest"):
        (folder / "checkpoints" / name).mkdir(parents=True)
    page = _site(folder, tmp_path / "out")["checkpoints.html"]
    assert page.index("step_000010") < page.index("step_000002")


def test_a_folder_of_levels_lists_each_level(tmp_path: Path) -> None:
    for name, level in (("l0", "level0"), ("l1", "level1"), ("l2", "level2")):
        _run(tmp_path / "runs" / name, level)
    (tmp_path / "runs" / "l2" / "metrics.jsonl").unlink()  # just started
    assert sweep_site.is_root(tmp_path / "runs")
    sweep_site.write(tmp_path / "runs", tmp_path / "out")
    root = (tmp_path / "out" / "index.html").read_text()
    assert "level1: no state recorded, step 2" in root
    assert "level2: not started" in root
    assert "Level 1: skills" in (tmp_path / "out" / "l1" / "index.html").read_text()


def test_the_live_server_serves_a_core_run(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    server = live.make_server(folder, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def get(path: str) -> str:
        url = f"http://127.0.0.1:{server.server_address[1]}{path}"
        with urllib.request.urlopen(url, timeout=10) as response:
            return response.read().decode()

    try:
        for path in ("/", "/checkpoints.html", "/run.html", "/metrics.html"):
            assert "<main" in get(path)
        assert 'data-field="seen"' in get("/")
        progress = json.loads(get("/api/progress"))
        assert progress["step"] == 2
        assert set(progress["text"]) == {"state", "step", "seen"}
        metrics = json.loads(get("/api/metrics"), parse_constant=lambda name: name)
        assert metrics["series"]["mean_reward"] == [0.5, None]
        assert metrics["missing"] == []
        assert json.loads(get("/api/stages"))["stages"][0]["passed"] is None
        first = server.cache.revision
        _beat(folder, "running", 2e10)
        server.cache.refresh()
        assert server.cache.revision != first
        assert "training" in get("/")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_a_failed_exam_says_which_condition_failed_and_beats_the_state_in_stages_json(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    _stages(folder, "passed")
    _beat(folder, "stopped", NOW - 1000, "finished")
    scores = {
        "win_rate": 0.0,
        "mean_reward": -0.25,
        "baseline.scripted.win_rate": 0.0,
        "baseline.scripted.mean_reward": -0.375,
        "baseline.random.win_rate": 0.0,
        "baseline.random.mean_reward": -0.5,
        "pass.beats_random": 1.0,
        "pass.beats_scripted": 0.0,
    }
    entry = {"checkpoint": "latest", "stage": "core-level0", "passed": False, "elo": 1000.0, "scores": scores}
    (folder / "exams.json").write_text(json.dumps(entry))
    index = _site(folder, tmp_path / "out")["index.html"]
    assert _states(folder) == ["not passed"]
    assert 'class="badge passed"' not in index
    assert "Failed: beats scripted baseline." in index
    nowrap = '<td style="white-space:nowrap">'
    assert f"<td>{texts.EXAM_SCORES['mean_reward']}</td>{nowrap}-0.25</td>{nowrap}-0.375</td>{nowrap}-0.5</td>" in index
    assert f"<td>{texts.EXAM_CONDITIONS['pass.beats_random']}</td><td>yes</td>" in index
    assert texts.CORE["exam_decides"].format(stage="core-level0") in index


def _play(folder: Path, *exams: dict[str, object]) -> str:
    """The part of the overview that says how well the model plays."""
    (folder / "exams.json").write_text(json.dumps({"exams": list(exams)}))
    index = _site(folder, folder / "out")["index.html"]
    return index[index.index(texts.CORE["how_well"]) : index.index('<span class="qnum">03</span>')]


def _played(checkpoint: str, stage: str = "core-8v8", **scores: float) -> dict[str, object]:
    return {"checkpoint": checkpoint, "stage": stage, "passed": False, "scores": scores}


def _recorded(checkpoint: str, scores: dict[str, float]) -> dict[str, object]:
    return {**_played(checkpoint), "scores": scores}


def _figure(page: str, title: str) -> str:
    start = page.rindex("<figure", 0, page.index(f"<figcaption>{title}</figcaption>"))
    return page[start : page.index("</figure>", start)]


def test_the_exam_trend_draws_a_baseline_only_where_the_exams_have_one(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    page = _play(
        folder,
        _played("step_000100", kills_per_attacker=0.25, scripted_kills_per_attacker=0.95, aim_yaw_deg=6.0),
        _played("step_000200", kills_per_attacker=0.5, scripted_kills_per_attacker=0.95, aim_yaw_deg=3.0),
    )
    kills = _figure(page, "Kills per attacker")
    assert 'data-ref-bench="0.95"' in kills
    assert "<tr><td>100</td><td>0.25</td></tr><tr><td>200</td><td>0.5</td></tr>" in kills
    aim = _figure(page, texts.EXAM_SCORES["aim_yaw_deg"])
    assert "data-ref-" not in aim
    assert 'data-better="lower"' in aim
    assert "+0.25 (better)</span> vs step_000100" in page
    assert '<span class="ok">-3 (better)</span>' in page
    assert "<figcaption>Objectives per round</figcaption>" not in page


def test_a_baseline_that_changes_is_a_line_and_not_one_level(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    page = _play(
        folder,
        _played("step_000100", win_rate=0.1, scripted_win_rate=0.5),
        _played("step_000200", win_rate=0.2, scripted_win_rate=0.75),
    )
    chart = _figure(page, "Round win rate")
    assert "data-ref-bench" not in chart
    assert "<tr><td>200</td><td>0.2</td><td>0.75</td></tr>" in chart


def test_one_exam_shows_no_change_and_says_that_there_is_no_trend(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    page = _play(folder, _played("step_000100", kills_per_attacker=0.25, a_coop_kills=0.5))
    assert texts.EXAMS["no_trend"] in page
    assert " vs " not in page
    assert "(better)" not in page
    assert "<td>a_coop</td>" in page


def test_stages_are_never_joined_and_a_checkpoint_without_a_step_is_not_charted(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    page = _play(
        folder,
        _played("step_000100", "duel-1v1", kills_per_attacker=0.75),
        _played("step_000200", "team-8v8", kills_per_attacker=0.25),
        _played("<late>", "team-8v8", kills_per_attacker=0.5),
        {"checkpoint": "step_000300", "stage": "team-8v8", "passed": False},  # no scores
    )
    duel = _figure(page, "Kills per attacker (duel-1v1)")
    team = _figure(page, "Kills per attacker (team-8v8)")
    assert "<td>0.75</td>" in duel
    assert "<td>0.25</td>" not in duel
    assert "<td>0.25</td>" in team
    assert "<td>0.75</td>" not in team
    assert "<td>0.5</td>" not in team
    assert texts.EXAMS["no_step"].format(count=1, names="&lt;late&gt;") in page
    assert "<late>" not in page


def test_a_change_on_a_map_is_signed_and_says_better_or_worse(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    page = _play(
        folder,
        _played("step_000100", a_coop_kills=0.5, a_coop_obj=0.5, deaths_per_attacker=0.5, **{"<b>_kills": 0.25}),
        _played("step_000200", a_coop_kills=0.75, a_coop_obj=0.25, deaths_per_attacker=0.75, **{"<b>_kills": 0.25}),
    )
    assert '<td style="white-space:nowrap">0.75 <span class="ok">+0.25 (better)</span></td>' in page
    assert '<td style="white-space:nowrap">0.25 <span class="no">-0.25 (worse)</span></td>' in page
    assert '<span class="no">+0.25 (worse)</span> vs step_000100' in page  # more deaths
    assert "<td>&lt;b&gt;</td>" in page
    assert "0.25 no change" in page
    assert "Kills, scripted" not in page
    assert "Scripted benchmark" not in page


def test_more_reloads_with_an_empty_magazine_are_better(tmp_path: Path) -> None:
    page = _play(
        _run(tmp_path / "run"),
        _played("step_000100", empty_mag_reload_frac=0.25, extreme_pitch_frac=0.5),
        _played("step_000200", empty_mag_reload_frac=0.5, extreme_pitch_frac=0.625),
    )
    assert "+0.25 (better)</span> vs step_000100" in page
    assert "+0.125 (worse)</span> vs step_000100" in page


def test_the_training_curves_are_in_the_closed_part_below_the_play_results(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    index = _site(folder, tmp_path / "out")["index.html"]
    start = index.index('<details class="secondary" id="ppo-health">')
    assert index.index(texts.CORE["how_well"]) < start
    assert "Mean reward per step" not in index[:start]
    assert "Mean reward per step" in index[start:]
    assert texts.EXAMS["none"] in index[:start]


def _card(page: str, label: str) -> str:
    start = page.index(f'<div class="k">{label}</div>')
    end = page.find('<div class="k">', start + 1)
    return page[start : end if end > 0 else page.index(texts.EXAMS["side_by_side"])]


def _row(page: str, label: str) -> list[str]:
    """The cells after the name in the side by side table."""
    table = page[page.index(texts.EXAMS["side_by_side"]) :]
    row = table[table.index(f"<tr><td>{label}</td>") : table.index("</tr>", table.index(f"<tr><td>{label}</td>"))]
    return re.findall(r"<td[^>]*>(.*?)</td>", row)[1:]


TRACKED_LABELS = (
    texts.EXAM_SCORES["win_rate"],
    texts.EXAM_SCORES["elo"],
    texts.EXAM_SCORES["gate_score"],
    texts.EXAM_SCORES["kills_per_episode"],
    texts.EXAM_SCORES["team_kills_per_episode"],
    texts.EXAM_SCORES["objectives_per_round"],
    texts.EXAM_SCORES["directive_progress_u"],
    texts.EXAM_SCORES["stuck_walk_frac"],
    texts.EXAM_SCORES["empty_mag_reload_frac"],
    texts.EXAM_SCORES["aim_yaw_deg"],
    texts.EXAM_SCORES["aim_pitch_deg"],
)


def test_a_score_that_no_exam_records_is_not_measured_and_not_zero(tmp_path: Path) -> None:
    page = _play(_run(tmp_path / "run"), _played("step_000100"))
    for label in TRACKED_LABELS:
        assert '<div class="v">not measured</div>' in _card(page, label)
        assert _row(page, label) == ["not measured"]
    assert "<figure" not in page
    assert texts.EXAMS["one"] in page


@pytest.mark.parametrize(
    ("key", "label", "better"),
    [
        ("win_rate", texts.EXAM_SCORES["win_rate"], "higher"),
        ("elo", texts.EXAM_SCORES["elo"], "higher"),
        ("gate_score", texts.EXAM_SCORES["gate_score"], "higher"),
        ("kills_per_attacker", texts.EXAM_SCORES["kills_per_attacker"], "higher"),
        ("team_kills_per_episode", texts.EXAM_SCORES["team_kills_per_episode"], "lower"),
        ("objectives_per_round", texts.EXAM_SCORES["objectives_per_round"], "higher"),
        ("directive_progress_u", texts.EXAM_SCORES["directive_progress_u"], "higher"),
        ("stuck_walk_frac", texts.EXAM_SCORES["stuck_walk_frac"], "lower"),
        ("empty_mag_reload_frac", texts.EXAM_SCORES["empty_mag_reload_frac"], "higher"),
    ],
)
def test_a_tracked_score_has_a_card_a_trend_and_a_change(tmp_path: Path, key: str, label: str, better: str) -> None:
    page = _play(_run(tmp_path / "run"), _recorded("step_000100", {key: 0.25}), _recorded("step_000200", {key: 0.5}))
    word = "better" if better == "higher" else "worse"
    assert f"+0.25 ({word})</span> vs step_000100" in _card(page, label)
    assert _row(page, label)[:2] == ["0.25", "0.5"]
    assert f"+0.25 ({word})" in _row(page, label)[2]
    chart = _figure(page, label)
    assert f'data-better="{better}"' in chart
    assert "<tr><td>100</td><td>0.25</td></tr><tr><td>200</td><td>0.5</td></tr>" in chart


def test_a_key_that_an_older_exam_lacks_is_not_measured_there(tmp_path: Path) -> None:
    page = _play(
        _run(tmp_path / "run"),
        _played("step_000100", win_rate=0.5),
        _played("step_000200", win_rate=0.5, stuck_walk_frac=0.25),
    )
    label = texts.EXAM_SCORES["stuck_walk_frac"]
    assert _row(page, label) == ["not measured", "0.25", "not measured"]
    assert "<tr><td>200</td><td>0.25</td></tr>" in _figure(page, label)
    assert "<td>100</td>" not in _figure(page, label)


def test_the_other_names_of_a_score_are_one_score(tmp_path: Path) -> None:
    page = _play(
        _run(tmp_path / "run"),
        _played("step_000100", aim_yaw_error_deg=6.0, aim_pitch_error_deg=4.0, scripted_aim_yaw_error_deg=2.0),
        _played("step_000200", aim_yaw_deg=3.0, aim_pitch_deg=2.0, team_kills=1.0, objectives=0.5, kills=2.0),
    )
    yaw = texts.EXAM_SCORES["aim_yaw_deg"]
    pitch = texts.EXAM_SCORES["aim_pitch_deg"]
    assert _row(page, yaw) == ["6°", "3°", '<span class="ok">-3 (better)</span>']
    assert _row(page, pitch)[:2] == ["4°", "2°"]
    assert 'data-ref-bench="2"' in _figure(page, yaw)  # the baseline's other name too
    for label in ("Team kills per episode", "Objectives per round", "Kills per episode"):
        assert _row(page, label)[0] == "not measured"
    assert texts.EXAMS["each_map"] not in page  # team_kills is no map called team


def test_elo_and_gate_score_are_read_from_the_result_too(tmp_path: Path) -> None:
    entry = {**_played("step_000100"), "elo": 1010.0, "gate_score": -0.5}
    page = _play(_run(tmp_path / "run"), entry)
    assert _row(page, "Elo") == ["1010"]
    assert _row(page, "Gate score") == ["-0.5"]
    assert "data-floor-zero" not in _figure(page, "Elo")


CONDITION_LABELS = (
    ("pass.beats_random", texts.EXAM_CONDITIONS["pass.beats_random"]),
    ("pass.beats_scripted", texts.EXAM_CONDITIONS["pass.beats_scripted"]),
    ("pass.beats_idle", texts.EXAM_CONDITIONS["pass.beats_idle"]),
    ("pass.has_combat_skill", texts.EXAM_CONDITIONS["pass.has_combat_skill"]),
    ("pass.holds_ground", "Holds ground"),
)


@pytest.mark.parametrize(("key", "label"), CONDITION_LABELS)
def test_each_pass_condition_is_listed_and_named_when_it_fails(tmp_path: Path, key: str, label: str) -> None:
    folder = _run(tmp_path / "run")
    entry = _recorded("step_000100", {key: 0.0})
    (folder / "exams.json").write_text(json.dumps(entry))
    index = _site(folder, tmp_path / "out")["index.html"]
    assert f"Failed: {label.lower()}." in index
    assert f"<td>{label}</td><td>no</td>" in index
    for other, name in CONDITION_LABELS[:4]:
        if other != key:
            assert f"<td>{name}</td><td>not measured</td>" in index


def test_conditions_are_compared_over_exams(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    page = _play(
        folder,
        _recorded("step_000100", {"pass.beats_random": 0.0, "pass.beats_idle": 1.0}),
        _recorded("step_000200", {"pass.beats_random": 1.0, "pass.beats_idle": 1.0}),
    )
    assert _row(page, texts.EXAM_CONDITIONS["pass.beats_random"]) == ["no", "yes", "no \u2192 yes"]
    assert _row(page, texts.EXAM_CONDITIONS["pass.beats_idle"]) == ["yes", "yes", "no change"]
    assert _row(page, texts.EXAM_CONDITIONS["pass.has_combat_skill"]) == ["not measured"] * 3
    assert _row(page, "Verdict") == ["not passed", "not passed", ""]


def test_several_failed_conditions_read_as_a_list(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    scores = {"pass.beats_random": 0.0, "pass.beats_scripted": 0.0, "pass.beats_idle": 0.0}
    (folder / "exams.json").write_text(json.dumps(_recorded("step_000100", scores)))
    index = _site(folder, tmp_path / "out")["index.html"]
    assert "Failed: beats random baseline, beats scripted baseline and beats idle baseline." in index


def test_training_pickup_and_cache_damage_curves_render_with_clean_labels(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(
        json.dumps({"schema": "core_train_run", "version": 1, "level": "level0", "maps": ["m"], "iterations": 2})
    )
    rows = [
        {"step": 1.0, "mean_reward": 0.2, "pickup_completion_rate": 0.4, "train_cache_damage": 12.5},
        {"step": 2.0, "mean_reward": 0.5, "pickup_completion_rate": 0.8, "train_cache_damage": 45.0},
    ]
    (folder / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    index = _site(folder, tmp_path / "out")["index.html"]
    assert "Pickup completion rate" in index
    assert "Training cache damage" in index


def test_new_combat_and_objective_exam_metrics_render_with_labels_and_units(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    page = _play(
        folder,
        _recorded(
            "step_000100",
            {
                "frags_thrown_per_episode": 1.5,
                "cache_damage_per_episode": 40.0,
                "directive_progress_u": 120.0,
                "target_route_angle_deg": 35.0,
            },
        ),
        _recorded(
            "step_000200",
            {
                "frags_thrown_per_episode": 2.5,
                "cache_damage_per_episode": 80.0,
                "directive_progress_u": 200.0,
                "target_route_angle_deg": 20.0,
            },
        ),
    )
    for key, expected_row in (
        ("frags_thrown_per_episode", ["1.5", "2.5"]),
        ("cache_damage_per_episode", ["40", "80"]),
        ("directive_progress_u", ["120", "200"]),
        ("target_route_angle_deg", ["35°", "20°"]),
    ):
        label = texts.EXAM_SCORES[key]
        assert _row(page, label)[:2] == expected_row
        assert _figure(page, label)


def test_obedience_exam_stages_render_dedicated_cards_tables_and_charts(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    l0_a: dict[str, object] = {
        "checkpoint": "step_000100",
        "stage": "level0-obedience",
        "passed": False,
        "scores": {
            "directive_move_progress_u": 50.0,
            "directive_move_angle_deg": 48.0,
            "directive_watch_yaw_error_deg": 40.0,
            "utility_exact_compliance_rate": 0.4,
            "utility_wrong_kind_rate": 0.3,
            "utility_uncommanded_rate": 0.2,
            "pickup_completion_rate": 0.5,
        },
    }
    l0_b: dict[str, object] = {
        "checkpoint": "step_000200",
        "stage": "level0-obedience",
        "passed": True,
        "scores": {
            "directive_move_progress_u": 140.0,
            "directive_move_angle_deg": 22.0,
            "directive_watch_yaw_error_deg": 18.0,
            "utility_exact_compliance_rate": 0.85,
            "utility_wrong_kind_rate": 0.05,
            "utility_uncommanded_rate": 0.04,
            "pickup_completion_rate": 0.9,
        },
    }
    l1_a: dict[str, object] = {
        "checkpoint": "step_000100",
        "stage": "level1-obedience",
        "passed": True,
        "scores": {
            "l2_order_target_angle_deg": 25.0,
            "l2_order_hold_within_200u_frac": 0.75,
            "l2_order_leave_progress_u": 180.0,
        },
    }
    page = _play(folder, l0_a, l0_b, l1_a)
    assert "Obedience &amp; utility" in page
    for stage, key in (
        ("level0-obedience", "directive_move_progress_u"),
        ("level0-obedience", "directive_move_angle_deg"),
        ("level0-obedience", "directive_watch_yaw_error_deg"),
        ("level0-obedience", "utility_exact_compliance_rate"),
        ("level0-obedience", "utility_wrong_kind_rate"),
        ("level0-obedience", "utility_uncommanded_rate"),
        ("level0-obedience", "pickup_completion_rate"),
        ("level1-obedience", "l2_order_target_angle_deg"),
        ("level1-obedience", "l2_order_hold_within_200u_frac"),
        ("level1-obedience", "l2_order_leave_progress_u"),
    ):
        label = texts.EXAM_SCORES[key]
        assert label in page
        assert _figure(page, f"{label} ({stage})")
    # Obedience stages do not show unmeasured combat win-rate cards.
    assert texts.EXAM_SCORES["win_rate"] not in page
