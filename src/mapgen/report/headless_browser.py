"""A headless Chromium driven over its DevTools pipe, with the standard library only.

Developer tool: the dashboard screenshots (`scripts/screenshot-dashboard.sh`) and the browser tests use it. Pages
run their JavaScript. `find_browser` returns the binary named by `MAPGEN_BROWSER`, or `chromium` on the path,
and `None` when neither exists, so tests skip on a machine with no browser (CI has none).

No wait lasts longer than `TIMEOUT_SECONDS`. Chromium reserves far more address space than it uses, and under an
address space limit (`ulimit -v`) its renderer dies. So the browser lifts the soft limit for itself. A hard limit
stays, and then the error says so.
"""

import base64
import contextlib
import fcntl
import json
import os
import resource
import select
import shutil
import subprocess
import tempfile
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any

BROWSER_ENV = "MAPGEN_BROWSER"
SETTLE_MS = 1500  # after the load event, for scripts that draw (the replay player's canvas)
TIMEOUT_SECONDS = 120.0  # for one answer or one event; the 3D views are drawn in software and take seconds
STOP_SECONDS = 30.0


def _limit_note() -> str:
    hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    if hard == resource.RLIM_INFINITY:
        return ""
    return f" (the address space is limited to {hard >> 30} GiB by a hard `ulimit -v`, too little for Chromium)"


def find_browser() -> str | None:
    """The browser binary to use, or None when this machine has none."""
    named = os.environ.get(BROWSER_ENV)
    if named:
        return named if Path(named).is_file() else None
    return shutil.which("chromium")


class Page:
    """One open page: run script in it, click an element, read the DOM."""

    def __init__(self, browser: "Browser", target: str, session: str) -> None:
        self._browser = browser
        self._target = target
        self._session = session

    def evaluate(self, expression: str) -> Any:
        """Run a JavaScript expression (a promise is awaited) and return its JSON value."""
        result = self._browser.call(
            "Runtime.evaluate",
            {"expression": expression, "awaitPromise": True, "returnByValue": True},
            self._session,
        )
        if "exceptionDetails" in result:
            raise RuntimeError(f"script failed: {result['exceptionDetails']}")
        return result["result"].get("value")

    def settle(self, milliseconds: int = SETTLE_MS) -> None:
        self.evaluate(f"new Promise(r => setTimeout(r, {int(milliseconds)}))")

    def click(self, selector: str) -> None:
        """Click the first element matching the CSS selector; raise when none matches."""
        found = self.evaluate(
            f"(() => {{ const e = document.querySelector({json.dumps(selector)}); "
            "if (!e) return false; e.click(); return true; })()"
        )
        if not found:
            raise LookupError(f"nothing matches {selector!r}")

    def follow(self, selector: str) -> None:
        """Click a link and wait until the page it opens has loaded and its scripts have run.

        Waiting on the load event keeps the next call from running in the page that the click is replacing.
        """
        self._browser.clear_events()
        self.click(selector)
        self._browser.wait_event("Page.loadEventFired")
        self.settle()

    def text(self, selector: str) -> str:
        """The text of the first element matching the selector (what a reader sees)."""
        value = self.evaluate(
            f"(() => {{ const e = document.querySelector({json.dumps(selector)}); return e ? e.innerText : null; }})()"
        )
        if value is None:
            raise LookupError(f"nothing matches {selector!r}")
        return str(value)

    def count(self, selector: str) -> int:
        """How many elements match the selector and are visible."""
        return int(
            self.evaluate(
                f"[...document.querySelectorAll({json.dumps(selector)})]"
                ".filter(e => e.getClientRects().length > 0).length"
            )
        )

    def screenshot(self, width: int, height: int, target: Path) -> None:
        """Save the whole page, as tall as its content, as a PNG."""
        page_height = int(
            self._browser.call("Page.getLayoutMetrics", session=self._session)["cssContentSize"]["height"]
        )
        data = self._browser.call(
            "Page.captureScreenshot",
            {
                "format": "png",
                "captureBeyondViewport": True,
                "clip": {"x": 0, "y": 0, "width": width, "height": max(height, page_height), "scale": 1},
            },
            self._session,
        )["data"]
        target.write_bytes(base64.b64decode(data))


class Browser:
    def __init__(self, binary: str, profile: str) -> None:
        to_browser_r, to_browser_w = os.pipe()
        from_browser_r, from_browser_w = os.pipe()
        # Park the child's ends above fd 4, so moving them onto 3 and 4 cannot overwrite one another.
        # The low ones must be closed: a write end that stays open here would hide that the browser has died.
        low = (to_browser_r, from_browser_w)
        to_browser_r = fcntl.fcntl(to_browser_r, fcntl.F_DUPFD, 10)
        from_browser_w = fcntl.fcntl(from_browser_w, fcntl.F_DUPFD, 10)
        for descriptor in low:
            os.close(descriptor)

        def wire() -> None:  # the DevTools pipe protocol reads fd 3 and writes fd 4
            os.dup2(to_browser_r, 3)
            os.dup2(from_browser_w, 4)
            hard = resource.getrlimit(resource.RLIMIT_AS)[1]
            resource.setrlimit(resource.RLIMIT_AS, (hard, hard))

        self._proc = subprocess.Popen(
            [
                binary,
                "--headless",
                "--no-sandbox",
                "--disable-gpu",
                # Without a GPU, a recent Chromium gives a page no WebGL (the 3D views) unless this is set.
                "--enable-unsafe-swiftshader",
                "--hide-scrollbars",
                "--allow-file-access-from-files",
                f"--user-data-dir={profile}",
                "--remote-debugging-pipe",
                "about:blank",
            ],
            pass_fds=(3, 4, to_browser_r, from_browser_w),  # 3 and 4 are set by wire()
            preexec_fn=wire,  # noqa: PLW1509 - the only way to place fds 3 and 4; no threads run yet
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.close(to_browser_r)
        os.close(from_browser_w)
        self._out: IO[bytes] = os.fdopen(to_browser_w, "wb")
        self._in: IO[bytes] = os.fdopen(from_browser_r, "rb", buffering=0)
        self._next_id = 0
        self._buffer = b""
        self._events: list[str] = []

    def _read(self, deadline: float, waiting_for: str) -> dict[str, Any]:
        while b"\0" not in self._buffer:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([self._in], [], [], left)[0]:
                raise TimeoutError(
                    f"the browser did not send {waiting_for} within {TIMEOUT_SECONDS:g} s{_limit_note()}"
                )
            chunk = os.read(self._in.fileno(), 1 << 20)
            if not chunk:
                raise RuntimeError(f"the browser closed its DevTools pipe{_limit_note()}")
            self._buffer += chunk
        raw, self._buffer = self._buffer.split(b"\0", 1)
        message: dict[str, Any] = json.loads(raw)
        if message.get("method") == "Inspector.targetCrashed":
            raise RuntimeError(f"the page crashed while the browser was waited on for {waiting_for}{_limit_note()}")
        if "method" in message:
            self._events.append(str(message["method"]))
        return message

    def call(self, method: str, params: dict[str, Any] | None = None, session: str | None = None) -> dict[str, Any]:
        self._next_id += 1
        request: dict[str, Any] = {"id": self._next_id, "method": method, "params": params or {}}
        if session:
            request["sessionId"] = session
        self._out.write(json.dumps(request).encode() + b"\0")
        self._out.flush()
        deadline = time.monotonic() + TIMEOUT_SECONDS
        while True:
            message = self._read(deadline, f"an answer to {method}")
            if message.get("id") == self._next_id:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                result: dict[str, Any] = message["result"]
                return result

    def clear_events(self) -> None:
        self._events.clear()

    def wait_event(self, name: str) -> None:
        deadline = time.monotonic() + TIMEOUT_SECONDS
        while name not in self._events:
            self._read(deadline, f"the event {name}")
        self._events.clear()

    @contextmanager
    def open(self, url: str, width: int, height: int, timezone: str | None = None) -> Generator[Page]:
        """Open `url` in a window of this size, wait for its load event and scripts, and yield the page."""
        target = self.call("Target.createTarget", {"url": "about:blank"})["targetId"]
        session = self.call("Target.attachToTarget", {"targetId": target, "flatten": True})["sessionId"]
        try:
            self.call("Inspector.enable", session=session)  # reports a crash of the page
            self.call("Page.enable", session=session)
            self.call(
                "Emulation.setDeviceMetricsOverride",
                {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False},
                session,
            )
            if timezone is not None:
                self.call("Emulation.setTimezoneOverride", {"timezoneId": timezone}, session)
            self._events.clear()
            self.call("Page.navigate", {"url": url}, session)
            self.wait_event("Page.loadEventFired")
            page = Page(self, target, session)
            page.settle()
            yield page
        finally:
            with contextlib.suppress(RuntimeError, OSError):  # would hide the error that brought us here
                self.call("Target.closeTarget", {"targetId": target})

    def close(self) -> None:
        self._proc.terminate()
        try:
            self._proc.wait(timeout=STOP_SECONDS)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait(timeout=STOP_SECONDS)
        with contextlib.suppress(BrokenPipeError):
            self._out.close()
        self._in.close()


@contextmanager
def launch(binary: str) -> Generator[Browser]:
    """Start the browser with a throwaway profile; stop it on exit."""
    # A child of the browser may still write to the profile while it goes away.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        browser = Browser(binary, profile)
        try:
            yield browser
        finally:
            browser.close()
