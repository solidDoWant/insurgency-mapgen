"""JAX's persistent compilation cache for the simulator.

Compiling the batch loop takes seconds, often longer than playing a small batch. Exams, `confirm` and
renders play small batches again and again, so the compiled programs are kept on disk and later runs
load them instead of compiling again.

JAX keys each entry on the program itself, the compile options, the backend and the jax and jaxlib
versions, so a code change that alters a program gives it a new entry; an entry from older code is
never used for a different program. A loaded program is the same executable, so the rounds it plays
are the same bytes.

JAX reads the directory once, at the first compile of the process, so `configure` runs when the
simulator's JAX modules are imported.

Several processes can use one directory at the same time, so `configure` also installs `ProgramStore`, and
`prune` keeps the directory under a size. JAX's own limit is slower: with it, every write reads the use time of every
stored program, under a lock that every read takes too.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Final

import jax
from jax._src import compilation_cache
from jax._src.lru_cache import LRUCache

from mapgen.analyze.cache import default_cache_dir

logger = logging.getLogger(__name__)

JAX_CACHE_ENV: Final = "MAPGEN_JAX_CACHE"
# JAX's own variable for the directory; a directory set through it is kept.
JAX_OWN_ENV: Final = "JAX_COMPILATION_CACHE_DIR"

# Dedicated S3 cache env vars (forwarded by ci-tools from Tekton's optional ci-s3-cache ConfigMap/Secret).
# Kept separate from AWS_* so tests mocking AWS credentials are never affected.
S3_CACHE_ENDPOINT_ENV: Final = "CI_S3_CACHE_ENDPOINT"
S3_CACHE_BUCKET_ENV: Final = "CI_S3_CACHE_BUCKET"
S3_CACHE_REGION_ENV: Final = "CI_S3_CACHE_REGION"
S3_CACHE_ACCESS_KEY_ENV: Final = "CI_S3_CACHE_ACCESS_KEY_ID"
S3_CACHE_SECRET_KEY_ENV: Final = "CI_S3_CACHE_SECRET_ACCESS_KEY"
S3_CACHE_DISABLE_ENV: Final = "MAPGEN_JAX_CACHE_S3_DISABLE"
S3_CACHE_PREFIX: Final = "jax/v1/"
S3_CIRCUIT_BREAKER_LIMIT: Final = 5


def jax_cache_dir() -> Path:
    """The cache directory: `MAPGEN_JAX_CACHE`, else `JAX_COMPILATION_CACHE_DIR`, else `jax` in the mapgen cache."""
    for name in (JAX_CACHE_ENV, JAX_OWN_ENV):
        value = os.environ.get(name, "")
        if value:
            return Path(value)
    return default_cache_dir() / "jax"


def _is_s3_status(exc: Exception, codes: frozenset[str], http_status: int) -> bool:
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return False
    error = response.get("Error")
    if isinstance(error, dict) and str(error.get("Code", "")) in codes:
        return True
    meta = response.get("ResponseMetadata")
    return isinstance(meta, dict) and meta.get("HTTPStatusCode") == http_status


_s3_counts: dict[str, int] = {"hits": 0, "misses": 0, "uploads": 0}


def s3_cache_summary() -> str | None:
    """One line summarizing remote S3 compilation cache activity, or `None` when unused."""
    if not any(_s3_counts.values()):
        return None
    return f"jax s3 cache: {_s3_counts['hits']} hits, {_s3_counts['misses']} misses, {_s3_counts['uploads']} uploads"


class _S3RemoteCache:
    """Lazy, best-effort Ceph RGW (S3) backing tier for content-addressed JAX compiled programs."""

    def __init__(
        self,
        *,
        bucket: str,
        endpoint: str,
        access_key: str,
        secret_key: str,
        region: str = "us-east-1",
        prefix: str = S3_CACHE_PREFIX,
        client: Any = None,
    ) -> None:
        self._bucket = bucket
        self._endpoint = endpoint
        self._access_key = access_key
        self._secret_key = secret_key
        self._region = region
        self._prefix = prefix
        self._client: Any = client
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self._disabled = False

    def _get_client(self) -> Any:
        with self._lock:
            if self._client is None:
                import boto3  # noqa: PLC0415 - only imported when S3 cache is configured
                from botocore.config import Config  # noqa: PLC0415

                self._client = boto3.client(
                    "s3",
                    endpoint_url=self._endpoint,
                    aws_access_key_id=self._access_key,
                    aws_secret_access_key=self._secret_key,
                    region_name=self._region,
                    config=Config(
                        connect_timeout=3,
                        read_timeout=10,
                        retries={"max_attempts": 2},
                        s3={"addressing_style": "path"},
                    ),
                )
            return self._client

    def _record_success(self) -> None:
        with self._lock:
            self._consecutive_failures = 0

    def _record_failure(self, op: str, key: str, exc: Exception) -> None:
        # Format eagerly so LogRecord.args does not retain exc.__traceback__ and pin caller frames.
        err_text = str(exc)
        with self._lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= S3_CIRCUIT_BREAKER_LIMIT and not self._disabled:
                self._disabled = True
                logger.warning(
                    "JAX S3 compilation cache disabled after %d consecutive errors (last %s %s: %s)",
                    self._consecutive_failures,
                    op,
                    key,
                    err_text,
                )
            elif not self._disabled:
                logger.warning("JAX S3 compilation cache %s failed for %s: %s", op, key, err_text)

    def _object_key(self, key: str) -> str:
        return f"{self._prefix}{key}{PROGRAM_SUFFIX}"

    def get(self, key: str) -> bytes | None:
        if self._disabled:
            return None
        try:
            response = self._get_client().get_object(Bucket=self._bucket, Key=self._object_key(key))
            data = response["Body"].read()
        except Exception as exc:
            if _is_s3_status(exc, frozenset({"NoSuchKey", "404", "NotFound"}), 404):
                self._record_success()
                _s3_counts["misses"] += 1
                return None
            self._record_failure("get", key, exc)
            return None
        self._record_success()
        _s3_counts["hits"] += 1
        return bytes(data)

    def put(self, key: str, value: bytes) -> None:
        if self._disabled:
            return
        try:
            self._get_client().put_object(
                Bucket=self._bucket,
                Key=self._object_key(key),
                Body=value,
                IfNoneMatch="*",
            )
        except Exception as exc:
            if _is_s3_status(exc, frozenset({"PreconditionFailed", "412"}), 412):
                self._record_success()
                return
            self._record_failure("put", key, exc)
            return
        self._record_success()
        _s3_counts["uploads"] += 1


def _s3_remote_from_env() -> _S3RemoteCache | None:
    if os.environ.get(S3_CACHE_DISABLE_ENV) == "1":
        return None
    bucket = os.environ.get(S3_CACHE_BUCKET_ENV, "")
    endpoint = os.environ.get(S3_CACHE_ENDPOINT_ENV, "")
    access_key = os.environ.get(S3_CACHE_ACCESS_KEY_ENV, "")
    secret_key = os.environ.get(S3_CACHE_SECRET_KEY_ENV, "")
    if not (bucket and endpoint and access_key and secret_key):
        return None
    region = os.environ.get(S3_CACHE_REGION_ENV, "") or "us-east-1"
    return _S3RemoteCache(
        bucket=bucket,
        endpoint=endpoint,
        access_key=access_key,
        secret_key=secret_key,
        region=region,
    )


class ProgramStore(LRUCache):  # type: ignore[misc, unused-ignore]  # JAX has no types for it
    """JAX's directory of compiled programs. Without JAX's size limit a program appears whole or not at all: JAX writes
    the file in place, and one that a stopped process left half written would be a miss for ever, because JAX never
    replaces a file. A read also marks the program as used, for `prune`. When `CI_S3_CACHE_*` env vars are configured,
    local misses read through to Ceph RGW S3 (backfilling local disk) and local writes upload content-addressed
    programs write-once (`IfNoneMatch="*"`). With JAX's limit it is JAX's own store."""

    def __init__(self, *args: Any, remote: _S3RemoteCache | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._remote = remote if remote is not None else _s3_remote_from_env()

    def _program(self, key: str) -> Path:
        return Path(str(self.path)) / f"{key}{PROGRAM_SUFFIX}"

    def _write_local(self, program: Path, key: str, value: bytes) -> None:
        part = program.with_name(f"{key}.{os.getpid()}.{threading.get_ident()}{_PART_SUFFIX}")
        try:
            part.write_bytes(value)
            part.replace(program)
        except OSError:
            return
        finally:
            with contextlib.suppress(OSError):
                part.unlink(missing_ok=True)

    def get(self, key: str) -> bytes | None:
        if self.eviction_enabled:
            kept: bytes | None = super().get(key)
            return kept
        program = self._program(key)
        try:
            value = program.read_bytes()
        except FileNotFoundError:
            if self._remote is None:
                return None
            remote_value = self._remote.get(key)
            if remote_value is None:
                return None
            self._write_local(program, key, remote_value)
            return remote_value
        with contextlib.suppress(OSError):  # pruned meanwhile, or a directory that this user can only read
            os.utime(program)
        return value

    def put(self, key: str, value: bytes) -> None:
        if self.eviction_enabled:
            super().put(key, value)
            return
        program = self._program(key)
        if not program.exists():
            self._write_local(program, key, value)
        if self._remote is not None:
            self._remote.put(key, value)


PROGRAM_SUFFIX: Final = "-cache"  # JAX's own name for a program's file
_PART_SUFFIX: Final = ".part"
_PART_SECONDS: Final = 3600.0  # a part file this old belongs to a process that was stopped


def prune(directory: Path, limit_bytes: int) -> int:
    """Drop the programs in `directory` that were not used for the longest time until the rest take at most
    `limit_bytes`, and what stopped processes left half written; the number of programs dropped. Safe while other
    processes read and write there: what they use is the newest."""
    programs: list[tuple[float, int, Path]] = []
    for path in directory.iterdir():
        with contextlib.suppress(FileNotFoundError):
            stat = path.stat()
            if path.name.endswith(PROGRAM_SUFFIX):
                programs.append((stat.st_mtime, stat.st_size, path))
            elif path.name.endswith(_PART_SUFFIX) and time.time() - stat.st_mtime > _PART_SECONDS:
                path.unlink()
    over = sum(size for _, size, _ in programs) - limit_bytes
    dropped = 0
    for _, size, path in sorted(programs):
        if over <= 0:
            break
        path.unlink(missing_ok=True)
        over -= size
        dropped += 1
    return dropped


_CONFIGURE_LOCK: Final = threading.Lock()


def configure() -> Path | None:
    """Point JAX's persistent compilation cache at `jax_cache_dir()`, and keep its programs in a `ProgramStore`.

    Returns the configured cache directory, or `None` when the directory cannot be created or read (never raises on
    read-only or unavailable paths).
    """
    with _CONFIGURE_LOCK:
        target = jax_cache_dir()
        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError:
            logger.warning(
                "JAX compilation cache directory %s is unavailable; running without persistent cache", target
            )
            return None
        if not os.access(target, os.R_OK):
            logger.warning(
                "JAX compilation cache directory %s is not readable; running without persistent cache", target
            )
            return None
        setattr(compilation_cache, "LRUCache", ProgramStore)  # noqa: B010 - the types take no other class here
        jax.config.update("jax_compilation_cache_dir", str(target))
        if "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS" not in os.environ:
            jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)
        return target


_HIT_EVENT: Final = "/jax/compilation_cache/cache_hits"
_MISS_EVENT: Final = "/jax/compilation_cache/cache_misses"
_counts = {"hits": 0, "misses": 0}
_listening = False


def _on_event(event: str, **_: object) -> None:
    if event == _HIT_EVENT:
        _counts["hits"] += 1
    elif event == _MISS_EVENT:
        _counts["misses"] += 1


def count_cache_events() -> None:
    """Start counting the compilation cache's hits and misses from JAX's own monitoring events (once)."""
    global _listening  # noqa: PLW0603
    if not _listening:
        _listening = True
        jax.monitoring.register_event_listener(_on_event)


def cache_summary() -> str:
    """One line: the cache folder and the hits and misses counted since `count_cache_events`."""
    return (
        f"JAX compilation cache {jax_cache_dir()}: {_counts['hits']} hits, {_counts['misses']} misses"
        " (a miss compiled the program and stored it)"
    )


_COMPILE_EVENT: Final = "/jax/core/compile/backend_compile_duration"
_compiled: list[tuple[str, float]] = []
_compiled_total = 0
_timing = False


def _on_duration(event: str, duration_secs: float, **kwargs: str | int) -> None:
    global _compiled_total  # noqa: PLW0603
    if event == _COMPILE_EVENT:
        _compiled_total += 1
        _compiled.append((str(kwargs.get("fun_name", "?")), float(duration_secs)))


def count_compiles() -> None:
    """Start recording every backend compile (its function name and seconds) from JAX's monitoring events (once)."""
    global _timing  # noqa: PLW0603
    if not _timing:
        _timing = True
        jax.monitoring.register_event_duration_secs_listener(_on_duration)


def compiles_so_far() -> int:
    """How many backend compiles have run in this process (`drain_compiles` does not reset it)."""
    return _compiled_total


def drain_compiles() -> dict[str, object]:
    """The compiles since the last call, as the `compiles`, `compile_seconds` and `compiled` keys of a timing line
    (the function names, sorted, each with its count), and forget them. Empty when nothing compiled."""
    taken, _compiled[:] = list(_compiled), []
    if not taken:
        return {}
    names: dict[str, int] = {}
    for name, _seconds in taken:
        names[name] = names.get(name, 0) + 1
    return {
        "compiles": len(taken),
        "compile_seconds": round(sum(s for _n, s in taken), 3),
        "compiled": {name: names[name] for name in sorted(names)},
    }


count_compiles()  # from import on, so the compiles before the first log line are counted too
