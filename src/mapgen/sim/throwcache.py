"""The explosive tables of a whole map kept in a file, so that a run builds them once and not at every start.

The throws of a big map take minutes to fly. `saved_tables` reads them from `folder` when the file's name fits: it holds
a digest of all that the build reads (the areas and their sight, the mesh, the targets, the theater values and the code
of the throw flight), so a file never goes stale, it is only no longer asked for. A file is written under another name
and then renamed. While one process builds, the others that want the same tables wait for its file."""

from __future__ import annotations

import contextlib
import fcntl
import functools
import hashlib
import io
import json
import logging
import zipfile
from collections.abc import Generator
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from mapgen.atomic import write_bytes_atomic
from mapgen.geometry import collision, materials
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import theater_reads
from mapgen.sim.explosives import ExplosiveTables, build_tables
from mapgen.sim.grenadetable import TABLE_VERSION, LandingTable
from mapgen.sim.map import SimMap, eye_height
from mapgen.sim.model_versions import code_digest, rule_digest

logger = logging.getLogger(__name__)

SUFFIX: Final = ".throws.npz"
_STANCES: Final = ("landing", "landing_prone")


@functools.cache
def _code() -> str:
    """The digest of the code that flies a throw: the explosives' rules, and the mesh that they fly against."""
    return rule_digest("explosives") + code_digest([Path(m.__file__ or "") for m in (collision, materials)])


def tables_digest(sim: SimMap, mesh: CollisionMesh, targets: npt.NDArray[np.int64]) -> str:
    """The digest of all that `build_tables` reads."""
    digest = hashlib.sha256(f"{TABLE_VERSION} {_code()} {sim.nav_sha256}\0".encode())
    digest.update(json.dumps(theater_reads.load_items(), sort_keys=True).encode())
    sight = sim.visibility if sim.ray_visibility is None else sim.ray_visibility
    arrays: dict[str, Any] = {
        "centers": np.asarray([a.center for a in sim.areas], np.float64),
        "eyes": np.asarray([eye_height(a) for a in sim.areas], np.float64),
        "sight": sight,
        "targets": np.asarray(targets, np.int64),
        **{f"mesh.{k}": v for k, v in vars(mesh).items() if isinstance(v, np.ndarray) and not k.startswith("_")},
    }
    for name, value in sorted(arrays.items()):
        array = np.ascontiguousarray(value)
        digest.update(f"\0{name} {array.dtype.str} {array.shape}\0".encode() + array.tobytes())
    return digest.hexdigest()


def _packed(tables: ExplosiveTables) -> bytes:
    held: dict[str, Any] = {
        "radii": np.asarray(tables.radii, np.float64),
        "throw_speed": np.float64(tables.throw_speed),
        "blast": np.stack(tables.blast),
        "throw": tables.throw,
        "throw_prone": tables.throw_prone,
        "targets": tables.targets,
    }
    for stance in _STANCES:
        held |= {f"{stance}.{k}": v for k, v in getattr(tables, stance).flat().items()}
    buffer = io.BytesIO()
    np.savez_compressed(buffer, allow_pickle=False, **held)
    return buffer.getvalue()


def _read(path: Path, nav_sha256: str | None) -> ExplosiveTables | None:
    """The tables of the file at `path`; None when there is none, or, with a log line, when it cannot be read."""
    try:
        with np.load(path, allow_pickle=False) as held:
            landing, prone = (
                LandingTable.of_flat({k.removeprefix(f"{s}."): held[k] for k in held.files if k.startswith(f"{s}.")})
                for s in _STANCES
            )
            return ExplosiveTables(
                nav_sha256,
                tuple(float(r) for r in held["radii"]),
                float(held["throw_speed"]),
                tuple(held["blast"]),
                held["throw"],
                landing,
                held["throw_prone"],
                prone,
                held["targets"],
            )
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as error:
        logger.warning("throw tables: cannot read %s (%s); building them", path, error)
        return None


@contextlib.contextmanager
def _alone(path: Path) -> Generator[None]:
    """Hold the lock that belongs to `path`, or go on without one where none can be made."""
    try:
        handle = path.with_suffix(".lock").open("ab")
    except OSError:
        yield
        return
    with handle:
        # Closing the file, or the end of the process, lets the lock go.
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def saved_tables(sim: SimMap, mesh: CollisionMesh, targets: npt.NDArray[np.int64], folder: Path) -> ExplosiveTables:
    """`build_tables` of `sim` with these `targets`, read from its file in `folder` or built and written there. A
    folder that does not exist keeps nothing: only a run that has a cache pays for its disk space."""
    if not folder.is_dir():
        logger.warning("throw tables of %s: no folder %s to keep them in; building them", sim.map_name, folder)
        return build_tables(sim, mesh, targets=targets)
    path = folder / f"{Path(sim.map_name).name}.{tables_digest(sim, mesh, targets)[:32]}{SUFFIX}"
    found = _read(path, sim.nav_sha256)
    if found is not None:
        return found
    with _alone(path):
        # Another process may have built them while this one waited.
        found = _read(path, sim.nav_sha256)
        if found is None:
            found = build_tables(sim, mesh, targets=targets)
            try:
                write_bytes_atomic(path, _packed(found))
            except OSError as error:
                logger.warning("cannot keep the throw tables of %s in %s: %s", sim.map_name, path, error)
    return found


__all__ = ["SUFFIX", "saved_tables", "tables_digest"]
