"""The real ``compile``, ``playtest``, ``baseline`` and ``write_summary`` activities the worker runs.

No server state crosses activities: ``compile`` leaves the BSP in the build's
folder on the artifacts volume, and ``playtest`` starts from that file on the
pod's own server clone. A map result (a compile error, a leak, a failed
``nav_generate``, a server crash loading the map, a round without bots) raises
a non-retryable ``ApplicationError`` whose details carry the result; anything
else that goes wrong is infrastructure and raises a retryable error.

``baseline`` plays a stock map with its shipped nav. It only reads the clone's
maps folder and writes nothing but the round server's log and console files into the build folder, so no
game file reaches the artifacts.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import secrets
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rcon.source import rcon
from temporalio import activity
from temporalio.exceptions import ApplicationError

from mapgen.build import playtest as pt
from mapgen.build.compile_log import read_compile_log, spec_ids_of_faults
from mapgen.build.models import (
    ARTIFACTS_ROOT,
    CompileInput,
    CompileResult,
    PlaytestInput,
    PlaytestResult,
    SummaryInput,
)
from mapgen.build.summary import write_summary
from mapgen.model.nav import NavFormatError, load_nav

HEARTBEAT_SECONDS = 30.0
RCON_WAIT_SECONDS = 300.0
MAP_LOAD_SECONDS = 300.0
POLL_SECONDS = 5.0
NAV_WAIT_SECONDS = 30 * 60.0
READY_WAIT_SECONDS = 600.0
STOP_SECONDS = 30.0
_SAFE_NAME = re.compile(r"[a-z0-9_]{1,64}")


@dataclass(frozen=True)
class WorkerPaths:
    """Where the worker finds its tools and volumes; the defaults are the chart's mounts."""

    artifacts_root: Path = Path(ARTIFACTS_ROOT)
    server_root: Path = Path("/game/server")
    client_root: Path = Path("/game/client")
    compile_map: str = "compile-map"
    wine: str = "wine"
    xvfb: str = "Xvfb"
    # The round length is in minutes; tests shorten it.
    seconds_per_minute: float = 60.0


def map_result(result: CompileResult | PlaytestResult) -> ApplicationError:
    """The non-retryable error that carries a map result to the workflow."""
    message = "; ".join(result.errors) or result.status
    return ApplicationError(message, asdict(result), type=result.status, non_retryable=True)


def infrastructure(message: str) -> ApplicationError:
    return ApplicationError(message, type="infrastructure", non_retryable=False)


@contextlib.asynccontextmanager
async def heartbeating() -> AsyncIterator[None]:
    """Heartbeat while the body waits on a process."""

    async def beat() -> None:
        while True:
            activity.heartbeat()
            await asyncio.sleep(HEARTBEAT_SECONDS)

    task = asyncio.create_task(beat())
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def _start(*command: str, cwd: Path, env: dict[str, str] | None = None, **kw: Any) -> asyncio.subprocess.Process:
    try:
        return await asyncio.create_subprocess_exec(*command, cwd=cwd, env={**os.environ, **(env or {})}, **kw)
    except OSError as exc:
        raise infrastructure(f"could not start {command[0]}: {exc}") from exc


async def _stop(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    process.terminate()
    try:
        await asyncio.wait_for(process.wait(), STOP_SECONDS)
    except TimeoutError:
        process.kill()
        await process.wait()


RconCall = Callable[..., Awaitable[str]]


class BuildActivities:
    """The activities; ``clock``, ``sleep`` and ``rcon_call`` are injected so tests never wait."""

    def __init__(
        self,
        paths: WorkerPaths | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rcon_call: RconCall = rcon,
    ) -> None:
        self.paths = paths or WorkerPaths()
        self.clock = clock
        self.sleep = sleep
        self.rcon_call = rcon_call

    def folder(self, build_id: str, map_name: str | None = None) -> Path:
        if map_name is not None:
            try:
                pt.check_map_name(map_name)
            except ValueError as exc:
                raise ApplicationError(str(exc), non_retryable=True) from exc
        folder = (self.paths.artifacts_root / build_id).resolve()
        if folder.parent != self.paths.artifacts_root.resolve() or not build_id.startswith("build-"):
            raise ApplicationError(f"bad build id {build_id!r}", non_retryable=True)
        return folder

    def activities(self) -> list[Callable[..., Awaitable[Any]]]:
        return [self.compile, self.playtest, self.baseline, self.write_summary]

    @activity.defn(name="compile")
    async def compile(self, request: CompileInput) -> CompileResult:
        folder = self.folder(request.build_id)
        if _SAFE_NAME.fullmatch(request.map_name) is None:
            raise ApplicationError(f"bad map name {request.map_name!r}", non_retryable=True)
        vmf = folder / f"{request.map_name}.vmf"
        if not vmf.is_file():
            raise infrastructure(f"{vmf.name} is missing from the build folder")
        bsp = folder / f"{request.map_name}.bsp"
        bsp.unlink(missing_ok=True)
        env = {
            "GAME_DIR": str(self.paths.client_root / "insurgency"),
            "TOOLS_DIR": str(self.paths.client_root / "bin"),
        }
        started = time.monotonic()
        with (folder / "compile.log").open("wb") as log:
            process = await _start(
                self.paths.compile_map, str(vmf), str(folder), cwd=folder, env=env, stdout=log, stderr=log
            )
            async with heartbeating():
                code = await process.wait()
        seconds = round(time.monotonic() - started, 1)
        text = (folder / "compile.log").read_text(encoding="utf-8", errors="replace")
        status, errors = read_compile_log(text, code, bsp.is_file() and bsp.stat().st_size > 0)
        if status != "ok":
            ids = spec_ids_of_faults(text, vmf.read_text(encoding="utf-8", errors="replace"))
            errors = [*errors, *(f"spec ID: {spec_id}" for spec_id in ids)]
        files = sorted(n for n in pt.artifact_names(request.map_name) if (folder / n).is_file())
        result = CompileResult(status=status, compile_seconds=seconds, errors=errors, files=files)
        if status != "ok":
            raise map_result(result)
        return result

    @activity.defn(name="playtest")
    async def playtest(self, request: PlaytestInput) -> PlaytestResult:
        folder = self.folder(request.build_id, request.map_name)
        bsp = folder / f"{request.map_name}.bsp"
        if not bsp.is_file():
            raise infrastructure(f"{bsp.name} is missing from the build folder")
        script = folder / f"{request.map_name}.txt"
        if not script.is_file():
            raise infrastructure(f"{script.name} is missing from the build folder")
        root = self.paths.server_root
        try:
            pt.prepare_clone(root, request.map_name, bsp, script)
        except OSError as exc:
            raise infrastructure(f"could not prepare the server clone: {exc}") from exc
        result = PlaytestResult(status="ok", patch_version=pt.patch_version(root))
        nav = await self.generate_nav(request.map_name, folder, result)
        if nav is None:
            if result.status == "ok":
                result.status = "nav_failed"
            raise map_result(result)
        nav = pt.install_nav(nav, root, request.map_name)
        try:
            result.nav_area_count = len(load_nav(nav).areas)
        except NavFormatError as exc:
            result.errors.append(f"the generated nav does not read: {exc}")
        result.files.append(pt.collect(nav, folder, f"{request.map_name}.nav", request.map_name))
        await self.play_rounds(request, folder, result)
        if result.status != "ok":
            raise map_result(result)
        return result

    @activity.defn(name="baseline")
    async def baseline(self, request: PlaytestInput) -> PlaytestResult:
        try:
            pt.check_stock_map_name(request.map_name)
        except ValueError as exc:
            raise ApplicationError(str(exc), non_retryable=True) from exc
        folder = self.folder(request.build_id)
        root = self.paths.server_root
        result = PlaytestResult(status="ok", patch_version=pt.patch_version(root))
        if not pt.stock_map_present(root, request.map_name):
            result.status = "unknown_map"
            result.errors.append(f"{request.map_name} is not a stock map with a nav in the server clone")
            raise map_result(result)
        folder.mkdir(parents=True, exist_ok=True)
        await self.play_rounds(request, folder, result)
        if result.status != "ok":
            raise map_result(result)
        return result

    async def generate_nav(self, map_name: str, folder: Path, result: PlaytestResult) -> Path | None:
        """``nav_generate`` on the x64 server under Wine on Xvfb; the saved nav, or ``None``.

        ``None`` with ``result.status`` still ``ok`` means ``nav_generate`` failed; a map
        that did not load sets ``map_load_crashed``. The server's console is copied into
        the build folder as ``server-x64.log`` whatever happens.
        """
        root = self.paths.server_root
        password = secrets.token_hex(16)
        console = pt.console_log(root)
        console.unlink(missing_ok=True)
        since = time.time()
        try:
            xvfb = await _start(self.paths.xvfb, *pt.xvfb_command()[1:], cwd=root)
            try:
                command = pt.nav_server_command(root, map_name, password)
                server = await _start(self.paths.wine, *command[1:], cwd=root, env={"DISPLAY": pt.DISPLAY})
                try:
                    async with heartbeating():
                        errors = await self._wait_for_map(server, map_name, password)
                        if errors:
                            result.status = "map_load_crashed"
                            result.errors += errors
                            return None
                        await self._rcon_nav(server, password)
                        return await self._wait_for_nav(server, map_name, since, result)
                finally:
                    await _stop(server)
            finally:
                await _stop(xvfb)
        finally:
            if console.is_file() and not console.is_symlink():
                result.files.append(pt.collect(console, folder, pt.NAV_SERVER_LOG, map_name))

    async def _rcon(self, command: str, password: str) -> str:
        return await self.rcon_call(command, host="127.0.0.1", port=pt.PORT, passwd=password, timeout=10)

    async def _wait_for_map(self, server: asyncio.subprocess.Process, map_name: str, password: str) -> list[str]:
        """Poll until the console shows the map loaded: no errors, or the errors with the console's last lines.

        A server that never answers RCON, or exits before it does, failed to start: that is
        infrastructure. A server that answers but does not load our map is a map result.
        """
        console = pt.console_log(self.paths.server_root)
        deadline = self.clock() + MAP_LOAD_SECONDS
        answered = False
        problem = ""
        while True:
            if server.returncode is not None:
                problem = f"the x64 server exited with status {server.returncode} before it loaded {map_name}"
                if not answered:
                    raise infrastructure("\n".join([problem, *pt.console_tail(console)]))
                break
            try:
                await self._rcon("status", password)
            except (OSError, TimeoutError) as exc:
                problem = f"the x64 server's RCON did not answer: {exc}"
            else:
                answered = True
                if pt.map_loaded(pt.console_text(console), map_name):
                    return []
                problem = f"the x64 server did not load {map_name} in {MAP_LOAD_SECONDS / 60:g} minutes"
            if self.clock() >= deadline:
                if not answered:
                    raise infrastructure("\n".join([problem, *pt.console_tail(console)]))
                break
            await self.sleep(POLL_SECONDS)
        return [f"{problem}; the last lines of its console:", *pt.console_tail(console)]

    async def _rcon_nav(self, server: asyncio.subprocess.Process, password: str) -> None:
        deadline = self.clock() + RCON_WAIT_SECONDS
        commands = list(pt.NAV_COMMANDS)
        while commands:
            if server.returncode is not None:
                raise infrastructure(f"the x64 server exited with status {server.returncode} before RCON answered")
            try:
                await self._rcon(commands[0], password)
                commands.pop(0)
            except (OSError, TimeoutError) as exc:
                if self.clock() > deadline:
                    raise infrastructure(f"the x64 server's RCON did not answer: {exc}") from exc
                await self.sleep(POLL_SECONDS)

    async def _wait_for_nav(
        self, server: asyncio.subprocess.Process, map_name: str, since: float, result: PlaytestResult
    ) -> Path | None:
        deadline = self.clock() + NAV_WAIT_SECONDS
        last_size = -1
        while self.clock() < deadline:
            nav = pt.find_generated_nav(self.paths.server_root, map_name, since)
            if nav is not None:
                size = nav.stat().st_size
                if size > 0 and size == last_size:
                    return nav
                last_size = size
            elif server.returncode is not None:
                result.errors.append(f"nav_generate: the x64 server exited with status {server.returncode}")
                return None
            await self.sleep(POLL_SECONDS)
        result.errors.append("nav_generate saved no nav in time")
        return None

    async def play_rounds(self, request: PlaytestInput, folder: Path, result: PlaytestResult) -> None:
        """Every requested round on ``srcds_linux``, logging to ``server.log`` in the build folder."""
        root = self.paths.server_root
        command = pt.round_server_command(request.map_name)
        # Both servers write <game>/console.log; keep the x64 server's out of the way.
        x64_console = pt.console_log(root)
        if x64_console.is_file() and not x64_console.is_symlink():
            x64_console.replace(x64_console.with_name(pt.CLONE_X64_CONSOLE))
        since = time.time()
        server = await _start(
            *command,
            cwd=root,
            env=pt.round_server_env(root),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        assert server.stdin is not None
        assert server.stdout is not None
        log_lines: list[str] = []
        log_path = folder / "server.log"
        console_path = folder / pt.ROUND_CONSOLE
        try:
            async with heartbeating():
                with log_path.open("w", encoding="utf-8") as log, console_path.open("w", encoding="utf-8") as console:
                    await self._rounds(
                        request=request,
                        server=server,
                        stdin=server.stdin,
                        stdout=server.stdout,
                        log=log,
                        console=console,
                        log_lines=log_lines,
                        result=result,
                    )
        finally:
            await _stop(server)
        result.files.append(pt.ROUND_CONSOLE)
        condebug = pt.console_log(root)
        if condebug.is_file() and not condebug.is_symlink():
            result.files.append(pt.collect(condebug, folder, pt.ROUND_CONDEBUG, request.map_name))
        logs = pt.server_logs(root, since)
        file_lines = pt.read_server_log_lines(logs)
        if logs:
            (folder / pt.ROUND_LOGS).write_text("".join(line + "\n" for line in file_lines), encoding="utf-8")
            result.files.append(pt.ROUND_LOGS)
        if not log_lines and file_lines:
            # The server wrote its log to a file and not to the console.
            log_lines.extend(file_lines)
            log_path.write_text("".join(line + "\n" for line in file_lines), encoding="utf-8")
            result.rounds = [
                pt.round_result(part, log_lines, result.rounds[i].minutes, result.rounds[i].end_reason)
                for i, part in enumerate(pt.split_rounds(file_lines, len(result.rounds)))
            ]
        result.files.append("server.log")
        if result.status == "ok":
            if not log_lines:
                raise infrastructure(
                    "the Linux server's log was empty: it printed no log lines to the console or to its logs folder"
                )
            missing = pt.count_bots(log_lines).missing_team()
            if missing is not None:
                result.status = "bot_round_failed"
                result.errors.append(f"no {missing} bot joined the round")

    async def _rounds(
        self,
        *,
        request: PlaytestInput,
        server: asyncio.subprocess.Process,
        stdin: asyncio.StreamWriter,
        stdout: asyncio.StreamReader,
        log: Any,
        console: Any,
        log_lines: list[str],
        result: PlaytestResult,
    ) -> None:
        minute = self.paths.seconds_per_minute

        async def next_line(timeout: float) -> str | None:
            """The next console line; ``None`` at the timeout. Raises EOFError when the server exits."""
            try:
                raw = await asyncio.wait_for(stdout.readline(), timeout)
            except TimeoutError:
                return None
            if not raw:
                raise EOFError
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            console.write(line + "\n")
            console.flush()
            if line.startswith("L "):
                log.write(line + "\n")
                log.flush()
                log_lines.append(line)
            return line

        async def send(commands: list[str]) -> None:
            stdin.write("".join(c + "\n" for c in commands).encode())
            await stdin.drain()

        ready_by = time.monotonic() + READY_WAIT_SECONDS
        try:
            while True:
                line = await next_line(max(0.0, ready_by - time.monotonic()))
                if line is not None and pt.READY_LINE in line:
                    break
                if time.monotonic() >= ready_by:
                    raise infrastructure("the Linux server never printed its ready line")
        except EOFError:
            await server.wait()
            result.status = "map_load_crashed"
            result.errors.append(f"the server exited with status {server.returncode} while loading the map")
            return
        await send(pt.round_recipe(request.bots_per_team))

        try:
            for index in range(request.rounds):
                if index:
                    await send(["mp_restartround 1"])
                start = len(log_lines)
                began = time.monotonic()
                reason = None
                while reason is None:
                    left = request.round_minutes * minute - (time.monotonic() - began)
                    line = await next_line(max(0.0, min(left, HEARTBEAT_SECONDS)))
                    elapsed_minutes = (time.monotonic() - began) / minute
                    reason = pt.round_over(elapsed_minutes * 60, request.round_minutes, line)
                result.rounds.append(
                    pt.round_result(log_lines[start:], log_lines, (time.monotonic() - began) / minute, reason)
                )
        except EOFError as exc:
            raise infrastructure(f"the Linux server exited mid-round (status {server.returncode})") from exc
        # `log off` closes and flushes the server's own log file too.
        await send(["log off", "quit"])
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(server.wait(), STOP_SECONDS)

    @activity.defn(name="write_summary")
    async def write_summary(self, request: SummaryInput) -> None:
        write_summary(request.summary, self.folder(request.summary.build_id))
