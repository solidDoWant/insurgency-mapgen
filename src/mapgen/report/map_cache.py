"""The 3D viewer's map data kept on disk, so that a restarted server does not build it again.

A file's name holds a key over the map's exported files (name, size and time) and over the code that makes the
data, so a changed map or changed code gets another file. The file starts with the hash of its data; one that
does not match (cut off, damaged) is built again.
"""

from __future__ import annotations

import functools
import glob
import hashlib
import logging
import os
import re
from pathlib import Path

from mapgen.atomic import write_bytes_atomic
from mapgen.hashing import code_only
from mapgen.report import map3d
from mapgen.sim.builderhash import module_text, running_builder

_LOG = logging.getLogger(__name__)


def default_folder() -> Path:
    """`mapgen/map3d` in the cache folder of the user. The data is derived from game content: keep it local."""
    base = os.environ.get("XDG_CACHE_HOME", "")
    return (Path(base) if base else Path.home() / ".cache") / "mapgen" / "map3d"


@functools.cache
def _code() -> str:
    """The code that reads a map and writes its data, without comments."""
    digest = hashlib.sha256(running_builder().encode())
    for module in ("mapgen.sim.regions", "mapgen.report.map3d"):
        digest.update(code_only(module_text(module)))
    return digest.hexdigest()


def key(export_dir: Path, name: str) -> str:
    digest = hashlib.sha256(_code().encode())
    for path in sorted(export_dir.glob(f"{glob.escape(name)}.*")):
        stat = path.stat()
        digest.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def map_data(export_dir: Path, name: str, folder: Path) -> bytes:
    """`map3d.map_script` of the map, from `folder` when it holds it, else built and kept there."""
    # one subfolder per export folder, so two exports with the same map names do not remove each other's files
    folder = folder / hashlib.sha256(str(export_dir.resolve()).encode()).hexdigest()[:16]
    path = folder / f"{name}.{key(export_dir, name)}.js"
    try:
        stored = path.read_bytes()
    except OSError:
        stored = b""
    check, _, body = stored.partition(b"\n")
    if body and hashlib.sha256(body).hexdigest().encode() == check:
        return body
    body = map3d.map_script(export_dir, name, allow_stale=True).encode("utf-8")
    try:
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_bytes_atomic(path, hashlib.sha256(body).hexdigest().encode() + b"\n" + body)
        for old in folder.iterdir():
            if old != path and re.fullmatch(re.escape(name) + r"\.[0-9a-f]{64}\.js", old.name):
                old.unlink(missing_ok=True)
    except OSError as error:
        _LOG.warning("cannot keep the 3D data of %s in %s: %s", name, folder, error)
    return body
