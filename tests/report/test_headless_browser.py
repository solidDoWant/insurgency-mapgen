"""The waits of the headless browser end. A shell script stands in for the browser, so CI runs these too."""

from __future__ import annotations

from pathlib import Path

import pytest

from mapgen.report import headless_browser


def _stand_in(folder: Path, body: str) -> str:
    script = folder / "browser"
    script.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    script.chmod(0o755)
    return str(script)


def test_a_browser_that_does_not_answer_ends_in_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(headless_browser, "TIMEOUT_SECONDS", 0.5)
    with (
        headless_browser.launch(_stand_in(tmp_path, "exec sleep 60")) as browser,
        pytest.raises(TimeoutError, match=r"an answer to Browser\.getVersion"),
    ):
        browser.call("Browser.getVersion")


def test_a_browser_that_has_died_is_reported_at_once(tmp_path: Path) -> None:
    with (
        headless_browser.launch(_stand_in(tmp_path, "head -c 1 <&3 >/dev/null; exit 1")) as browser,
        pytest.raises(RuntimeError, match="closed its DevTools pipe"),
    ):
        browser.call("Browser.getVersion")
