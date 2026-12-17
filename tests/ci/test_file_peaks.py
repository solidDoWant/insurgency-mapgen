"""A pull request's split stage plans its memory from the measured peaks of the files it runs."""

from tests.ci import file_peaks as fp

LOG = """\
==================== stage sim-4: passed in 300s ====================
fast-lane: sim-4 runs only the test files that reach the changed files (1 workers):
tests/sim/test_light.py
::: memory plan of sim-4: expected 2823 MiB, budget 3276 MiB, running 0 MiB, waited 0 s, planned run 1260 s
::: stage-table: sim-4 wall 120 s, cpu 90 s, peak 700 MiB, queued 0 s
==================== stage sim-5: passed in 300s ====================
fast-lane: sim-5 runs only the test files that reach the changed files (1 workers):
tests/sim/test_light.py
tests/sim/test_heavy.py
::: stage-table: sim-5 wall 200 s, cpu 150 s, peak 2600 MiB, queued 30 s
==================== stage sim-6: passed in 300s ====================
fast-lane: sim-6 skipped: no test of it reaches the changed files
==================== stage unit: passed in 300s ====================
::: stage-table: unit wall 300 s, cpu 600 s, peak 2900 MiB, queued 0 s
"""


def test_a_log_gives_each_split_stage_its_files_and_peak() -> None:
    assert fp.measured_runs(LOG) == [
        (["tests/sim/test_light.py"], 700),
        (["tests/sim/test_light.py", "tests/sim/test_heavy.py"], 2600),
    ]


def test_a_file_run_alone_keeps_its_own_peak_and_a_shared_run_bounds_the_others() -> None:
    runs = [
        (["a.py"], 700),
        (["a.py"], 800),
        (["a.py", "b.py"], 2600),
        (["b.py", "c.py"], 1900),
    ]
    assert fp.peaks_of(runs) == {"a.py": 800, "b.py": 1900, "c.py": 1900}


def test_one_file_plans_its_peak_with_the_margin() -> None:
    assert fp.plan(["a.py"], {"a.py": 700}) == 832


def test_several_files_plan_at_least_the_release_limit_and_the_next_test() -> None:
    assert fp.plan(["a.py", "b.py"], {"a.py": 700, "b.py": 600}) == fp.SEVERAL_FILES_MIB
    assert fp.plan(["a.py", "b.py"], {"a.py": 3000, "b.py": 600}) == 3328


def test_a_file_with_no_peak_leaves_the_plan_to_the_stage() -> None:
    assert fp.plan(["a.py", "new.py"], {"a.py": 700}) is None
    assert fp.plan([], {"a.py": 700}) is None


def test_the_table_holds_a_positive_peak_per_test_file() -> None:
    table = fp.load()
    assert table
    for path, mib in table.items():
        assert path.startswith("tests/"), path
        assert path.endswith(".py"), path
        assert mib > 0, path
