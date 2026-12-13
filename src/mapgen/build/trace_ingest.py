"""Ingest of human traces from the trace bucket: check each round, write its Parquet copy.

A server uploads ``<round>.trace.json.gz`` and nothing else. One pass lists the bucket and, for each
round that is not yet done, runs the trace reader on the JSON:

* it passes: the three Parquet files are written next to the JSON;
* it fails: ``rejected/<round>.json`` with the error is written next to the JSON, and the round is not tried again;
* it has an event type or a field the reader does not know yet: ``pending/<round>.json`` records the reader
  version that refused it, and the round is tried again once the reader version changes.

The state is the bucket itself (the Parquet files, the ``rejected/`` and ``pending/`` objects), not a
read it with any S3 client. Nothing is ever deleted or moved, because the ingest has no delete right.
A round's state is the first of these that exists: the Parquet files, ``rejected/<round>.json``,
``pending/<round>.json``. A marker left behind after the round is done is ignored. The source JSON stays
untouched, and no object expires.
"""

from __future__ import annotations

import gc
import json
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

import boto3

from mapgen.sim.trace import TraceError, UnknownFieldError, convert_trace

SCHEMA_VERSION: Final = 1
JSON_SUFFIX: Final = ".trace.json.gz"
PARQUET_PARTS: Final = ("samples", "events", "players")
REJECTED_DIR: Final = "rejected"
PENDING_DIR: Final = "pending"
DEFAULT_PREFIX: Final = "v2/"
BUILDER_TAG_ENV: Final = "MAPGEN_BUILDER_TAG"
# An error text longer than this is cut, so a marker stays small.
MAX_ERROR_CHARS: Final = 2000


class ObjectStore(Protocol):
    """The part of an S3 bucket the ingest uses."""

    def list_keys(self, prefix: str) -> list[str]: ...

    def read(self, key: str) -> bytes: ...

    def write(self, key: str, data: bytes) -> None: ...


class DirectoryStore:
    """A folder as a bucket: for tests and for ``mapgen trace ingest-status --directory``."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError(f"key {key!r} leaves the store")
        return path

    def list_keys(self, prefix: str) -> list[str]:
        keys = (p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file())
        return sorted(k for k in keys if k.startswith(prefix))

    def read(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def write(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


class S3Store:
    """An S3-compatible bucket, through boto3 (credentials from the standard ``AWS_*`` variables)."""

    def __init__(self, bucket: str, endpoint: str | None = None) -> None:
        self._bucket = bucket
        self._client: Any = boto3.client("s3", endpoint_url=endpoint or None)

    def list_keys(self, prefix: str) -> list[str]:
        keys: list[str] = []
        for page in self._client.get_paginator("list_objects_v2").paginate(Bucket=self._bucket, Prefix=prefix):
            keys.extend(item["Key"] for item in page.get("Contents", []))
        return sorted(keys)

    def read(self, key: str) -> bytes:
        data: bytes = self._client.get_object(Bucket=self._bucket, Key=key)["Body"].read()
        return data

    def write(self, key: str, data: bytes) -> None:
        self._client.put_object(Bucket=self._bucket, Key=key, Body=data)


def store_from_environment(environ: Mapping[str, str]) -> ObjectStore:
    bucket = environ.get("MAPGEN_TRACE_BUCKET", "")
    if not bucket:
        raise ValueError("MAPGEN_TRACE_BUCKET is not set")
    return S3Store(bucket, environ.get("MAPGEN_TRACE_ENDPOINT"))


def prefix_from_environment(environ: Mapping[str, str]) -> str:
    return environ.get("MAPGEN_TRACE_PREFIX", DEFAULT_PREFIX)


def reader_version(environ: Mapping[str, str] | None = None) -> str:
    """Names the reader a worker runs: the builder image tag, which changes with every reader release."""
    return (os.environ if environ is None else environ).get(BUILDER_TAG_ENV, "") or "unknown"


def _split(key: str) -> tuple[str, str]:
    folder, _, name = key.rpartition("/")
    return (folder + "/" if folder else ""), name


def _sibling(key: str, directory: str, name: str) -> str:
    folder, _ = _split(key)
    return f"{folder}{directory}/{name}" if directory else f"{folder}{name}"


@dataclass(frozen=True)
class Round:
    """One round in the bucket: its JSON key and the keys of everything the ingest writes for it."""

    json_key: str

    @property
    def name(self) -> str:
        return _split(self.json_key)[1].removesuffix(JSON_SUFFIX)

    def parquet_key(self, part: str) -> str:
        return _sibling(self.json_key, "", f"{self.name}.{part}.parquet")

    @property
    def rejected_key(self) -> str:
        return _sibling(self.json_key, REJECTED_DIR, f"{self.name}.json")

    @property
    def pending_key(self) -> str:
        return _sibling(self.json_key, PENDING_DIR, f"{self.name}.json")


@dataclass(frozen=True)
class Counts:
    ingested: int = 0
    pending: int = 0
    rejected: int = 0
    unprocessed: int = 0

    def as_json(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "ingested": self.ingested,
            "pending": self.pending,
            "rejected": self.rejected,
            "unprocessed": self.unprocessed,
        }


def _is_source(key: str) -> bool:
    folder = _split(key)[0].rstrip("/").rpartition("/")[2]
    return key.endswith(JSON_SUFFIX) and folder not in (REJECTED_DIR, PENDING_DIR)


def classify(store: ObjectStore, prefix: str, reader: str) -> dict[str, list[Round]]:
    """Sorts every round under `prefix` into ``ingested``, ``rejected``, ``pending`` (refused by this reader),
    ``retry`` (refused by an older reader) and ``new``. Reads the pending markers, nothing else."""
    keys = store.list_keys(prefix)
    present = set(keys)
    groups: dict[str, list[Round]] = {"ingested": [], "rejected": [], "pending": [], "retry": [], "new": []}
    for key in keys:
        if not _is_source(key):
            continue
        item = Round(key)
        if all(item.parquet_key(part) in present for part in PARQUET_PARTS):
            groups["ingested"].append(item)
        elif item.rejected_key in present:
            groups["rejected"].append(item)
        elif item.pending_key in present:
            marker = json.loads(store.read(item.pending_key))
            groups["pending" if marker.get("reader") == reader else "retry"].append(item)
        else:
            groups["new"].append(item)
    return groups


def counts(store: ObjectStore, prefix: str, reader: str) -> Counts:
    groups = classify(store, prefix, reader)
    return Counts(
        ingested=len(groups["ingested"]),
        pending=len(groups["pending"]) + len(groups["retry"]),
        rejected=len(groups["rejected"]),
        unprocessed=len(groups["new"]),
    )


def _dump(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode("utf-8")


def ingest_round(store: ObjectStore, item: Round, reader: str) -> str:
    """Checks one round and writes its outcome; returns ``ingested``, ``pending`` or ``rejected``."""
    with tempfile.TemporaryDirectory(prefix="trace-ingest-") as folder:
        source = Path(folder) / "round.trace.json.gz"
        source.write_bytes(store.read(item.json_key))
        try:
            written = convert_trace(source, Path(folder) / "out")
        except UnknownFieldError as error:
            store.write(item.pending_key, _dump({"error": str(error)[:MAX_ERROR_CHARS], "reader": reader}))
            return "pending"
        except (TraceError, OSError, EOFError, UnicodeError, ValueError, MemoryError) as error:
            store.write(item.rejected_key, _dump({"error": str(error)[:MAX_ERROR_CHARS], "reader": reader}))
            return "rejected"
        by_part = {path.name.split(".")[-2]: path for path in written}
        for part in PARQUET_PARTS:
            store.write(item.parquet_key(part), by_part[part].read_bytes())
    return "ingested"


def ingest_pass(store: ObjectStore, prefix: str, reader: str, progress: Callable[[], None] | None = None) -> Counts:
    """One pass: tries every new round and every round an older reader left pending; the counts afterwards.

    A round that is still pending with this reader is left alone, so a second pass does nothing new.
    Rounds run one at a time and are freed before the next starts. A round that fails in any way the reader
    does not name is written to ``rejected/`` and the pass goes on. `progress` is called before each round.
    """
    groups = classify(store, prefix, reader)
    for item in groups["new"] + groups["retry"]:
        if progress is not None:
            progress()
        try:
            ingest_round(store, item, reader)
        except Exception as error:  # one bad round must not stop the later ones
            store.write(
                item.rejected_key,
                _dump({"error": f"{type(error).__name__}: {error}"[:MAX_ERROR_CHARS], "reader": reader}),
            )
        gc.collect()
    return counts(store, prefix, reader)
