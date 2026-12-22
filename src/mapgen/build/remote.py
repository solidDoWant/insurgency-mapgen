"""The client of the build gateway: send a build, wait for it and download what it made.

The gateway's interface is in ``mapgen.build.gateway``. This module only needs the
standard library, because the agents' VM calls it from the command line.
"""

from __future__ import annotations

import io
import json
import os
import re
import tarfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

URL_ENV = "MAPGEN_BUILD_URL"
TOKEN_ENV = "MAPGEN_BUILD_TOKEN"

POLL_SECONDS = 10.0
# How long in a row a poll or download may keep failing with a transient error before it gives up.
RETRY_SECONDS = 300.0
RETRY_FIRST_SECONDS = 2.0
RETRY_MAX_SECONDS = 30.0
TRANSIENT_STATUS = (502, 503, 504)
REQUEST_SECONDS = 60.0
# The gateway's longest build is 3 rounds of 30 minutes plus setup; wait a little longer than that.
DEFAULT_WAIT_SECONDS = 4 * 3600.0
FINAL_STATES = ("succeeded", "failed")
# What the gateway serves: a plain file name and nothing that could leave the output folder.
SAFE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
MAX_ARTIFACT_BYTES = 2 * 1024**3


class RemoteBuildError(Exception):
    """The service could not be reached, refused the request or answered nonsense."""


class TransientGatewayError(RemoteBuildError):
    """A connection error or HTTP 502, 503 or 504: the gateway may answer again soon."""


class BuildQueuedError(RemoteBuildError):
    """The build was still waiting for a worker when the wait ended: the service was busy, not the build bad."""

    def __init__(self, build_id: str, waited: float) -> None:
        super().__init__(f"{build_id} was still queued after {waited:.0f} seconds")
        self.build_id = build_id
        self.waited = waited


class BuildUnfinishedError(RemoteBuildError):
    """The build was past the queue (not queued, not finished) when the wait ended: it may still succeed."""

    def __init__(self, build_id: str, state: str, waited: float) -> None:
        super().__init__(f"{build_id} was still {state} after {waited:.0f} seconds")
        self.build_id = build_id
        self.state = state
        self.waited = waited


@dataclass(frozen=True)
class RemoteResult:
    """The outcome of one remote build."""

    build_id: str
    state: str
    failure: str | None
    files: list[Path]
    builder_tag: str | None = None


def service_from_environment(environ: dict[str, str] | None = None) -> tuple[str, str]:
    """The service URL and token from ``MAPGEN_BUILD_URL`` and ``MAPGEN_BUILD_TOKEN``."""
    env = os.environ if environ is None else environ
    url, token = env.get(URL_ENV, "").strip(), env.get(TOKEN_ENV, "").strip()
    missing = [n for n, v in ((URL_ENV, url), (TOKEN_ENV, token)) if not v]
    if missing:
        raise RemoteBuildError(f"set {' and '.join(missing)} to use the build service")
    return url.rstrip("/"), token


def service_reachable(url: str, timeout: float = 10.0) -> bool:
    """True when ``GET /healthz`` answers 200. It needs no token."""
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/healthz", timeout=timeout) as response:
            return bool(response.status == 200)
    except (OSError, ValueError):
        return False


def builder_tag_warning(built_on: str | None, current: str | None) -> str | None:
    """A warning when the build ran on a different builder image than the gateway's current one."""
    if not built_on or not current or built_on == current:
        return None
    return f"the build ran on builder image {built_on}, but the service's current image is {current}"


def current_builder_tag(url: str, timeout: float = 10.0) -> str | None:
    """The ``builder_tag`` the gateway's ``/healthz`` reports, or None when it cannot be read."""
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/healthz", timeout=timeout) as response:
            tag = json.loads(response.read(1024 * 1024)).get("builder_tag")
    except (OSError, ValueError, AttributeError):
        return None
    return tag if isinstance(tag, str) else None


def pack_request(map_name: str, vmf: bytes, script: bytes, options: Mapping[str, int | str]) -> bytes:
    """The tar the gateway expects: ``<map>.vmf``, ``<map>.txt`` and ``options.json``."""
    options_json = json.dumps({"map_name": map_name, **dict(options)}, sort_keys=True).encode()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in ((f"{map_name}.vmf", vmf), (f"{map_name}.txt", script), ("options.json", options_json)):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


class Gateway:
    """Calls to one gateway with its bearer token."""

    def __init__(self, url: str, token: str) -> None:
        self.url = url.rstrip("/")
        self.token = token

    def _open(self, path: str, data: bytes | None = None) -> Any:
        request = urllib.request.Request(
            f"{self.url}{path}", data=data, headers={"Authorization": f"Bearer {self.token}"}
        )
        try:
            return urllib.request.urlopen(request, timeout=REQUEST_SECONDS)
        except urllib.error.HTTPError as error:
            detail = error.read(2000).decode("utf-8", "replace").strip()
            message = f"{self.url}{path}: HTTP {error.code}: {detail}"
            if error.code in TRANSIENT_STATUS:
                raise TransientGatewayError(message) from error
            raise RemoteBuildError(message) from error
        except ValueError as error:
            raise RemoteBuildError(f"{self.url}{path}: {error}") from error
        except OSError as error:
            raise TransientGatewayError(f"{self.url}{path}: {error}") from error

    def json(self, path: str, data: bytes | None = None) -> dict[str, Any]:
        with self._open(path, data) as response:
            try:
                body = json.loads(response.read(10 * 1024 * 1024))
            except ValueError as error:
                raise RemoteBuildError(f"{self.url}{path}: the answer is not JSON") from error
        if not isinstance(body, dict):
            raise RemoteBuildError(f"{self.url}{path}: the answer is not a JSON object")
        return body

    def cancel(self, build_id: str) -> None:
        """Ask the service to drop a build that is still queued; an error means it was too late."""
        self.json(f"/builds/{build_id}/cancel", b"")

    def record_gate_timeout(self, build_id: str, pull_request: int, commit: str) -> None:
        """Tell the service that the gate of ``pull_request`` stopped waiting for this check of ``commit``."""
        body = json.dumps({"pull_request": pull_request, "commit": commit}).encode()
        self.json(f"/builds/{build_id}/gate-timeout", body)

    def download(self, path: str, target: Path) -> None:
        with self._open(path) as response, target.open("wb") as out:
            remaining = MAX_ARTIFACT_BYTES
            while chunk := response.read(1024 * 1024):
                remaining -= len(chunk)
                if remaining < 0:
                    raise RemoteBuildError(f"{path}: larger than {MAX_ARTIFACT_BYTES} bytes")
                out.write(chunk)


def remote_build(
    gateway: Gateway,
    request: bytes,
    out: Path,
    *,
    wait_seconds: float = DEFAULT_WAIT_SECONDS,
    poll_seconds: float = POLL_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    progress: Callable[[str], None] = lambda _message: None,
    retry_seconds: float = RETRY_SECONDS,
    endpoint: str = "/builds",
) -> RemoteResult:
    """Send ``request`` to ``endpoint``, wait for the build to finish and download its files into ``out``.

    A failed build still downloads its files; the result carries its ``failure``.
    Polls and downloads retry transient errors with backoff for up to ``retry_seconds``
    in a row. The first send is never retried, so a request is never sent twice.
    """

    def retrying(call: Callable[[], Any]) -> Any:
        first_failure: float | None = None
        delay = RETRY_FIRST_SECONDS
        while True:
            try:
                return call()
            except TransientGatewayError as error:
                now = clock()
                if first_failure is None:
                    first_failure = now
                if now - first_failure + delay > retry_seconds:
                    raise RemoteBuildError(
                        f"{error} (gave up after retrying for {retry_seconds:.0f} seconds)"
                    ) from error
                progress(f"retrying in {delay:.0f} seconds: {error}")
                sleep(delay)
                delay = min(delay * 2, RETRY_MAX_SECONDS)

    build_id = gateway.json(endpoint, request).get("build_id")
    if not isinstance(build_id, str) or not re.fullmatch(r"build-[0-9A-Z]{26}", build_id):
        raise RemoteBuildError("the service did not return a build id")
    submitted = clock()
    progress(f"submitted {build_id}")
    deadline = submitted + wait_seconds
    last = ""
    while True:
        status = retrying(lambda: gateway.json(f"/builds/{build_id}"))
        state = str(status.get("state"))
        if state != last:
            progress(f"{build_id}: {state} after {clock() - submitted:.0f} s")
            last = state
        if state in FINAL_STATES:
            break
        if clock() >= deadline:
            if state == "queued":
                raise BuildQueuedError(build_id, wait_seconds)
            raise BuildUnfinishedError(build_id, state, wait_seconds)
        sleep(poll_seconds)

    finished = clock()
    out.mkdir(parents=True, exist_ok=True)
    names = status.get("files", [])
    if not isinstance(names, list):
        raise RemoteBuildError("the service's file list is not a list")
    written: list[Path] = []
    for name in sorted(str(n) for n in names):
        if not SAFE_NAME.fullmatch(name) or ".." in name:
            raise RemoteBuildError(f"the service listed an unsafe file name: {name!r}")
        target = out / name
        retrying(partial(gateway.download, f"/builds/{build_id}/{name}", target))
        written.append(target)
    progress(f"downloaded {len(written)} files in {clock() - finished:.0f} s, {clock() - submitted:.0f} s after submit")
    failure = status.get("failure")
    tag = status.get("builder_tag")
    return RemoteResult(
        build_id, state, failure if isinstance(failure, str) else None, written, tag if isinstance(tag, str) else None
    )
