"""A test session prints each test file's summed time, slowest first."""

import re
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]


def test_each_file_shows_its_summed_time_slowest_first(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2]))
    pytester.makeconftest(
        "import time\n"
        "import pytest\n"
        "@pytest.fixture\n"
        "def pause():\n"
        "    time.sleep(0.2)\n"
        "    yield\n"
        "    time.sleep(0.2)\n"
    )
    pytester.makepyfile(
        test_quick="def test_a():\n    pass\n",
        test_slow="import time\ndef test_a(pause):\n    time.sleep(0.2)\ndef test_b():\n    time.sleep(0.2)\n",
    )
    result = pytester.runpytest_subprocess("-p", "tests.conftest", "-p", "no:cacheprovider")
    lines = [line for line in result.outlines if re.match(r"\s+\d+\.\d\ds test_", line)]
    assert [line.split()[1] for line in lines] == ["test_slow.py", "test_quick.py"]
    assert float(lines[0].split()[0].rstrip("s")) >= 0.8
