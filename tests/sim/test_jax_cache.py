"""The simulator keeps its compiled programs in JAX's persistent cache, and a cached program plays the same bytes."""

from __future__ import annotations

import gc
import os
import re
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path

import pytest
from jax._src import compilation_cache

from mapgen.sim import jaxcache
from mapgen.sim.jaxcache import ProgramStore, jax_cache_dir, prune

# Plays the corridor rounds of `tests.sim.test_play_loop` in a fresh process, so the cache is read from disk, never
# from memory, then prints their digest and the persistent cache's hits and misses.
_PLAY = """
import jax.monitoring
seen = []
jax.monitoring.register_event_listener(lambda event, **_: seen.append(event))
from tests.sim.test_play_loop import _played_digest
print(_played_digest(), *(seen.count(f"/jax/compilation_cache/cache_{kind}") for kind in ("hits", "misses")))
"""


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        ({"MAPGEN_JAX_CACHE": "/a", "JAX_COMPILATION_CACHE_DIR": "/b", "MAPGEN_CACHE_DIR": "/c"}, Path("/a")),
        ({"JAX_COMPILATION_CACHE_DIR": "/b", "MAPGEN_CACHE_DIR": "/c"}, Path("/b")),
        ({"MAPGEN_CACHE_DIR": "/c"}, Path("/c/jax")),
        ({"XDG_CACHE_HOME": "/x"}, Path("/x/mapgen/jax")),
    ],
)
def test_the_compilation_cache_directory_follows_the_environment(
    monkeypatch: pytest.MonkeyPatch, environment: dict[str, str], expected: Path
) -> None:
    for name in ("MAPGEN_JAX_CACHE", "JAX_COMPILATION_CACHE_DIR", "MAPGEN_CACHE_DIR", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    assert jax_cache_dir() == expected


def _play(cache: Path) -> tuple[str, int, int]:
    environment = {k: v for k, v in os.environ.items() if not k.startswith("JAX_COMPILATION_CACHE")}
    environment["MAPGEN_JAX_CACHE"] = str(cache)
    # Every program is cached, however quickly it compiles, so the small corridor loop is too.
    environment["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
    environment["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] = "0"
    done = subprocess.run(
        [sys.executable, "-c", _PLAY],
        env=environment,
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=240,
        check=True,
    )
    digest, hits, misses = done.stdout.split()
    return digest, int(hits), int(misses)


def test_a_play_loaded_from_the_compilation_cache_gives_the_same_bytes(tmp_path: Path) -> None:
    cache = tmp_path / "jax"
    # The cache is empty, so each program is compiled here. A process that makes a program twice loads its own the
    # second time, so there can be hits too.
    first, _, compiled = _play(cache)
    assert compiled > 0
    assert any(cache.iterdir())
    second, loaded, compiled = _play(cache)
    assert (loaded > 0, compiled) == (True, 0)
    assert first == second


_SUMMARY = """
import jax, jax.numpy as jnp
from mapgen.sim import jaxcache
jaxcache.configure()
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
jaxcache.count_cache_events()
jax.jit(lambda x: jnp.sin(x) * 3.0 + 1.0)(jnp.arange(7.0)).block_until_ready()
print(jaxcache.cache_summary())
"""


def test_the_summary_line_reports_misses_then_hits_for_the_same_program_run_twice(tmp_path: Path) -> None:
    environment = {k: v for k, v in os.environ.items() if not k.startswith("JAX_COMPILATION_CACHE")}
    environment["MAPGEN_JAX_CACHE"] = str(tmp_path / "jax")
    lines = [
        subprocess.run(
            [sys.executable, "-c", _SUMMARY], env=environment, check=True, capture_output=True, text=True
        ).stdout.strip()
        for _ in range(2)
    ]
    first, second = (
        re.search(rf"{re.escape(str(tmp_path / 'jax'))}: (\d+) hits, (\d+) misses", line) for line in lines
    )
    assert first is not None
    assert second is not None
    assert (first[1], int(first[2]) > 0) == ("0", True)
    assert (int(second[1]) > 0, second[2]) == (True, "0")


def test_the_simulator_keeps_its_programs_in_the_store_that_processes_can_share() -> None:
    jaxcache.configure()
    assert compilation_cache.LRUCache is ProgramStore


def test_a_program_is_read_whole_or_not_at_all_while_it_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAPGEN_JAX_CACHE_S3_DISABLE", "1")
    value = os.urandom(4_000_000)
    stores = [ProgramStore(str(tmp_path), max_size=-1) for _ in range(4)]
    seen: list[bytes | None] = []
    done = threading.Event()

    def read() -> None:
        while not done.is_set():
            seen.append(stores[0].get("a"))

    reader = threading.Thread(target=read)
    reader.start()
    writers = [threading.Thread(target=store.put, args=("a", value)) for store in stores]
    for writer in writers:
        writer.start()
    for writer in writers:
        writer.join()
    done.set()
    reader.join()
    assert set(seen) <= {None, value}
    assert stores[1].get("a") == value
    assert [path.name for path in tmp_path.iterdir()] == ["a-cache"]


def test_a_write_that_is_stopped_leaves_no_program(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAPGEN_JAX_CACHE_S3_DISABLE", "1")
    store = ProgramStore(str(tmp_path), max_size=-1)

    def stopped(self: Path, target: Path) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patched:
        patched.setattr(Path, "replace", stopped)
        with pytest.raises(KeyboardInterrupt):
            store.put("a", b"half")
    assert store.get("a") is None
    store.put("a", b"whole")
    assert store.get("a") == b"whole"


def test_pruning_drops_what_was_not_used_for_the_longest_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAPGEN_JAX_CACHE_S3_DISABLE", "1")
    store = ProgramStore(str(tmp_path), max_size=-1)
    for age, name in enumerate(("new", "middle", "old", "oldest")):
        store.put(name, b"x" * 100)
        used = time.time() - 1000 * (age + 1)
        os.utime(tmp_path / f"{name}-cache", (used, used))
    (tmp_path / "compile-misses").mkdir()
    (tmp_path / "stopped.1.2.part").write_bytes(b"x")
    os.utime(tmp_path / "stopped.1.2.part", (0, 0))
    (tmp_path / "written-now.1.2.part").write_bytes(b"x")
    assert store.get("oldest") is not None  # used now, so it stays
    assert prune(tmp_path, 200) == 2
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "compile-misses",
        "new-cache",
        "oldest-cache",
        "written-now.1.2.part",
    ]
    assert prune(tmp_path, 200) == 0


class _FakeBody:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        return self._data


class _FakeClientError(Exception):
    def __init__(self, code: str, status: int) -> None:
        super().__init__(f"{code} ({status})")
        self.response = {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}


class _FakeS3Client:
    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.get_calls: list[tuple[str, str]] = []
        self.put_calls: list[tuple[str, str, str | None]] = []
        self.fail_with = fail_with

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, _FakeBody]:
        self.get_calls.append((Bucket, Key))
        if self.fail_with is not None:
            raise self.fail_with
        data = self.objects.get((Bucket, Key))
        if data is None:
            raise _FakeClientError("NoSuchKey", 404)
        return {"Body": _FakeBody(data)}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, IfNoneMatch: str | None = None) -> None:
        self.put_calls.append((Bucket, Key, IfNoneMatch))
        if self.fail_with is not None:
            raise self.fail_with
        if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
            raise _FakeClientError("PreconditionFailed", 412)
        self.objects[(Bucket, Key)] = Body


def _make_remote(client: _FakeS3Client) -> jaxcache._S3RemoteCache:
    return jaxcache._S3RemoteCache(
        bucket="ci-insurgency-mapgen-cache",
        endpoint="https://s3.example.com:443",
        access_key="ak",
        secret_key="sk",
        client=client,
    )


def test_s3_store_reads_local_first_without_calling_s3(tmp_path: Path) -> None:
    client = _FakeS3Client()
    (tmp_path / "prog-cache").write_bytes(b"local-bytes")
    store = ProgramStore(str(tmp_path), max_size=-1, remote=_make_remote(client))
    assert store.get("prog") == b"local-bytes"
    assert client.get_calls == []


def test_s3_store_backfills_local_disk_on_remote_hit(tmp_path: Path) -> None:
    client = _FakeS3Client()
    client.objects[("ci-insurgency-mapgen-cache", "jax/v1/prog-cache")] = b"remote-bytes"
    store = ProgramStore(str(tmp_path), max_size=-1, remote=_make_remote(client))
    assert store.get("prog") == b"remote-bytes"
    assert client.get_calls == [("ci-insurgency-mapgen-cache", "jax/v1/prog-cache")]
    assert (tmp_path / "prog-cache").read_bytes() == b"remote-bytes"
    # Second read hits local disk without touching S3 again.
    assert store.get("prog") == b"remote-bytes"
    assert len(client.get_calls) == 1


def test_s3_store_uploads_write_once_and_ignores_412(tmp_path: Path) -> None:
    client = _FakeS3Client()
    store = ProgramStore(str(tmp_path), max_size=-1, remote=_make_remote(client))
    assert store.get("fresh") is None
    store.put("fresh", b"compiled-v1")
    assert (tmp_path / "fresh-cache").read_bytes() == b"compiled-v1"
    assert client.put_calls == [("ci-insurgency-mapgen-cache", "jax/v1/fresh-cache", "*")]
    assert client.objects[("ci-insurgency-mapgen-cache", "jax/v1/fresh-cache")] == b"compiled-v1"
    # A second upload of the same key receives 412 PreconditionFailed and is a harmless no-op.
    store.put("fresh", b"compiled-v1")
    assert len(client.put_calls) == 2


def test_s3_store_circuit_breaker_disables_after_consecutive_errors(tmp_path: Path) -> None:
    client = _FakeS3Client(fail_with=RuntimeError("network down"))
    remote = _make_remote(client)
    store = ProgramStore(str(tmp_path), max_size=-1, remote=remote)
    for i in range(jaxcache.S3_CIRCUIT_BREAKER_LIMIT + 3):
        assert store.get(f"miss-{i}") is None
    assert len(client.get_calls) == jaxcache.S3_CIRCUIT_BREAKER_LIMIT
    # Local disk writes and reads still work after the remote cache trips.
    store.put("local-ok", b"still-works")
    assert store.get("local-ok") == b"still-works"
    assert client.put_calls == []


def test_s3_remote_from_env_respects_disable_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(jaxcache.S3_CACHE_ENDPOINT_ENV, "https://s3.example.com:443")
    monkeypatch.setenv(jaxcache.S3_CACHE_BUCKET_ENV, "ci-cache")
    monkeypatch.setenv(jaxcache.S3_CACHE_ACCESS_KEY_ENV, "ak")
    monkeypatch.setenv(jaxcache.S3_CACHE_SECRET_KEY_ENV, "sk")
    monkeypatch.delenv(jaxcache.S3_CACHE_DISABLE_ENV, raising=False)
    assert jaxcache._s3_remote_from_env() is not None
    monkeypatch.setenv(jaxcache.S3_CACHE_DISABLE_ENV, "1")
    assert jaxcache._s3_remote_from_env() is None


def test_s3_store_failure_warning_does_not_pin_caller_locals(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Logging an S3 cache failure must not retain ``exc.__traceback__`` and pin caller frame locals."""

    class _FreshErrorClient(_FakeS3Client):
        def put_object(self, *, Bucket: str, Key: str, Body: bytes, IfNoneMatch: str | None = None) -> None:
            del Bucket, Key, Body, IfNoneMatch
            raise _FakeClientError("QuotaExceeded", 403)

    store = ProgramStore(str(tmp_path), max_size=-1, remote=_make_remote(_FreshErrorClient()))

    class _Sentinel:
        pass

    def _call_put_with_local() -> weakref.ref[_Sentinel]:
        local_obj = _Sentinel()
        ref = weakref.ref(local_obj)
        store.put("k", b"payload")
        return ref

    with caplog.at_level("WARNING", logger=jaxcache.logger.name):
        ref = _call_put_with_local()
    gc.collect()
    assert ref() is None
    assert any("QuotaExceeded" in rec.getMessage() for rec in caplog.records)
