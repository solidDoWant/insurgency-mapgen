"""The record file of one played round: its schema, and writing and reading it.

Kept apart from `mapgen.sim.play` so that the renderer reads records without importing JAX.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any, Final

import numpy as np

from mapgen.sim.workload import WorkloadError

RECORD_SCHEMA: Final = "sim_record"
RECORD_VERSION: Final = 5
ANGLE_STEPS: Final = 1 << 16  # facing in [0, 360) degrees, quantised to a uint16
ZIP_TIME: Final = (1980, 1, 1, 0, 0, 0)  # the earliest zip time, so the bytes do not depend on the clock


def write_npz(
    path: Path,
    arrays: dict[str, np.ndarray[Any, Any]],
    *,
    compresslevel: int | None = None,
) -> None:
    """Write `arrays` as an `.npz` that `numpy.load` reads, with the same bytes for the same arrays.

    `numpy.savez` stamps each member with the clock; this writes the members in name order with a fixed time.
    """
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=compresslevel) as archive:
        for name in sorted(arrays):
            info = zipfile.ZipInfo(f"{name}.npy", date_time=ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            if compresslevel is not None:
                buf = io.BytesIO()
                np.lib.format.write_array(buf, np.asarray(arrays[name]), allow_pickle=False)
                archive.writestr(info, buf.getvalue(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=compresslevel)
            else:
                with archive.open(info, "w", force_zip64=True) as member:
                    np.lib.format.write_array(member, np.asarray(arrays[name]), allow_pickle=False)


def read_record(path: Path) -> dict[str, np.ndarray[Any, Any]]:
    """A record file's arrays, checked for the schema name and version."""
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {name: loaded[name] for name in loaded.files}
    if "schema" not in arrays or str(arrays["schema"]) != RECORD_SCHEMA:
        raise WorkloadError(f"{path} is not a {RECORD_SCHEMA} file")
    if "version" not in arrays or int(arrays["version"]) != RECORD_VERSION:
        raise WorkloadError(f"{path} is not version {RECORD_VERSION} of {RECORD_SCHEMA}")
    return arrays


def record_path(base: Path, round_index: int) -> Path:
    """The record file of a round: `BASE.round-N.npz` beside the run's other output."""
    return base.with_name(f"{base.name}.round-{round_index}.npz")
