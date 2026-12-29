"""The overview raises at most one alert per training stage, and only for a drop that lasts and beats the noise."""

import copy
import json
import re
import shutil
from pathlib import Path
from typing import Any

from mapgen.report import site

FIXTURE = Path(__file__).parents[1] / "fixtures" / "synthetic_run"


def _exam(
    step: int, value: float, phase: str = "ppo", episodes: float | None = None, spread: float | None = None
) -> Any:
    policy: dict[str, float] = {"hit_rate": value}
    if episodes is not None:
        policy["episodes"] = episodes
    train: dict[str, Any] = {"policy": policy}
    if spread is not None:
        train["spread"] = {"hit_rate": spread}
    return {"stage": "s", "step": step, "phase": phase, "training": train}


def _run(values: list[float], **kw: Any) -> tuple[Any, dict[str, Any]]:
    decl = {
        "name": "s",
        "metrics": [{"key": "hit_rate", "label": "Hit", "better": "higher"}],
        "main_metric": "hit_rate",
    }
    exams = [_exam(250 * (i + 1), v, **kw) for i, v in enumerate(values)]

    class R:
        pass

    r = R()
    r.exams = exams  # ty: ignore[missing-attribute]
    return r, decl


def test_a_drop_held_for_three_exams_is_one_alert_naming_the_best() -> None:
    run, decl = _run([0.5, 0.8, 0.5, 0.5, 0.5])
    alert = site.stage_alert(run, decl)
    assert alert is not None
    assert (alert.step, alert.best_step) == (1250, 500)


def test_a_drop_that_lasts_two_exams_is_no_alert() -> None:
    run, decl = _run([0.5, 0.8, 0.8, 0.5, 0.5])
    assert site.stage_alert(run, decl) is None


def test_a_stage_that_recovered_has_no_alert() -> None:
    run, decl = _run([0.8, 0.5, 0.5, 0.5, 0.8])
    assert site.stage_alert(run, decl) is None


def test_a_drop_inside_the_binomial_noise_of_few_episodes_is_no_alert() -> None:
    values = [0.5, 0.8, 0.5, 0.5, 0.5]
    run, decl = _run(values)
    run.exams = [_exam(250 * (i + 1), v, episodes=5) for i, v in enumerate(values)]
    decl["metrics"][0]["key"] = decl["main_metric"] = "hit_rate"
    # hit_rate is not a "rate" suffix key: use the seed spread instead
    run.exams = [_exam(250 * (i + 1), v, spread=0.2) for i, v in enumerate(values)]
    assert site.stage_alert(run, decl) is None
    run.exams = [_exam(250 * (i + 1), v, spread=0.1) for i, v in enumerate(values)]
    assert site.stage_alert(run, decl) is not None


def test_warm_start_exams_never_raise_an_alert() -> None:
    run, decl = _run([0.5, 0.8, 0.5, 0.5, 0.5], phase="bc")
    assert site.stage_alert(run, decl) is None


def test_the_overview_has_at_most_three_alerts_and_the_timeline_comes_first(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    shutil.copytree(FIXTURE, folder)
    doc = json.loads((folder / "exams.json").read_text())
    for i in range(12):  # many noisy exams on the current stage's metrics
        extra = copy.deepcopy(doc["exams"][-1])
        extra["step"] = 100000 + i
        extra["stage"] = "level1-skill-choice"
        doc["exams"].append(extra)
    (folder / "exams.json").write_text(json.dumps(doc))
    out = tmp_path / "site"
    site.write_site(folder, out)
    page = (out / "index.html").read_text()
    assert len(re.findall(r'class="alert', page)) <= 3
    assert page.index('class="track"') < (page.index('class="alerts"') if 'class="alerts"' in page else 10**9)


def test_unknown_time_left_is_not_shown_as_zero_minutes() -> None:
    assert site._duration(20) == "under 1 min"
    assert site._duration(120) == "2 min"


def test_a_rate_drop_inside_the_binomial_error_of_its_episode_count_is_no_alert() -> None:
    decl = {
        "name": "s",
        "metrics": [{"key": "reach_rate", "label": "Reach", "better": "higher"}],
        "main_metric": "reach_rate",
    }

    def exam(step: int, value: float, episodes: float) -> dict[str, Any]:
        return {
            "stage": "s",
            "step": step,
            "phase": "ppo",
            "training": {"policy": {"reach_rate": value, "episodes": episodes}},
        }

    class R:
        pass

    run = R()
    values = [0.5, 0.8, 0.65, 0.65, 0.65]  # a 0.15 drop: two standard errors are 0.2 over 16 episodes, 0.08 over 100
    run.exams = [exam(250 * (i + 1), v, 16) for i, v in enumerate(values)]  # ty: ignore[missing-attribute]
    assert site.stage_alert(run, decl) is None  # ty: ignore[invalid-argument-type]
    run.exams = [exam(250 * (i + 1), v, 100) for i, v in enumerate(values)]  # ty: ignore[missing-attribute]
    assert site.stage_alert(run, decl) is not None  # ty: ignore[invalid-argument-type]


def _overview_run(tmp_path: Path, rows: list[dict[str, Any]], state: str = "training") -> Any:
    stages = [
        {
            "name": "level0-1-first",
            "level": 0,
            "step_cap": 10,
            "metrics": [{"key": "hit_rate", "label": "H", "better": "higher"}],
        },
        {"name": "level0-2-grenades", "level": 0, "step_cap": 10, "metrics": []},
    ]
    return site.Run(
        folder=tmp_path,
        out=tmp_path,
        config={},
        stages=stages,
        status={"current": "level0-1-first", "step": 30, "stages": {"level0-1-first": {"state": state}}},
        rows=rows,
        exams=[],
        info={},
        checkpoints=frozenset(),
        replay_steps=frozenset(),
        lights={},
    )


def _rows(**fixed: float) -> list[dict[str, Any]]:
    return [{"stage": "level0-1-first", "step": 10 * i, **fixed} for i in range(site.STALL_POINTS + 1)]


def test_settings_that_never_change_raise_no_stall_alert(tmp_path: Path) -> None:
    rows = [
        {**r, "return": float(i)} for i, r in enumerate(_rows(epochs=4.0, learning_rate=3e-4, episode_length=200.0))
    ]
    assert "Stalled" not in site.overview(_overview_run(tmp_path, rows))


def test_an_equal_return_or_exam_score_raises_a_stall_alert(tmp_path: Path) -> None:
    for key in ("return", "hit_rate", "policy_loss"):
        page = site.overview(_overview_run(tmp_path, _rows(**{key: 1.0, "epochs": 4.0})))
        assert f"<code>{key}</code> unchanged for the last 3 logs." in page
        assert "<code>epochs</code>" not in page


def test_between_stages_the_header_names_the_next_stage(tmp_path: Path) -> None:
    page = site.overview(_overview_run(tmp_path, _rows(), state="passed"))
    assert "Setting up stage 2 of 2: Grenades" in page
    assert "Stage 1 of 2" not in page
    assert "Stage 1 of 2" in site.overview(_overview_run(tmp_path, _rows()))
