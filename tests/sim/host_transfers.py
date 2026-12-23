"""Which functions of the simulator copy arrays between the host and the device, seen on any backend.

On a CPU `jax.transfer_guard` stops every upload but no read: the host reads the device's own memory. So reads are
seen where NumPy and JAX take the array (`ArrayImpl.__buffer__`, `_value`), and uploads by the lines that the guard's
level `log_explicit` writes to standard error."""

from __future__ import annotations

import os
import sys
import tempfile
from collections import Counter
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import Any

import jax
import pytest
from jax._src.array import ArrayImpl

import mapgen

READ, UPLOAD = "read", "upload"
_ROOT = str(Path(mapgen.__file__).parent) + os.sep
# The ways through which others read: the function that called them is the one that reads.
_WAYS = {"to_host", "peek", "show_together", "_Stacked.host", "_Row.host", "_split_row"}


def _name(frame: FrameType | None) -> str | None:
    """The innermost function of the package at `frame`, as `module.function`; None when there is none."""
    while frame is not None:
        code = frame.f_code
        if code.co_filename.startswith(_ROOT):
            function = code.co_qualname.split(".<locals>")[0]
            if function not in _WAYS and not function.startswith("DeviceState."):
                return f"{Path(code.co_filename).stem}.{function}"
        frame = frame.f_back
    return None


class Transfers:
    """The transfers seen between `start` and `stop`: how many of each (function, direction)."""

    def __init__(self, log: Any) -> None:
        self.seen: Counter[tuple[str, str]] = Counter()
        self.starts = 0
        self._log, self._at, self._on = log, 0, False
        self._guard: Any = None

    def read(self) -> None:
        if self._on:
            self.seen[_name(sys._getframe(2)) or "elsewhere", READ] += 1

    def _uploads(self, frame: FrameType | None) -> None:
        """Give the lines written since the last look to the function that ran until now."""
        size = os.fstat(self._log.fileno()).st_size
        if size == self._at:
            return
        text = os.pread(self._log.fileno(), size - self._at, self._at)
        self._at = size
        if count := text.count(b"host-to-device transfer"):
            self.seen[_name(frame) or "elsewhere", UPLOAD] += count

    def _profile(self, frame: FrameType, event: str, _arg: Any) -> None:
        # Only where a function of the package begins or ends can the function that runs change.
        if event in ("call", "return") and frame.f_code.co_filename.startswith(_ROOT):
            self._uploads(frame.f_back if event == "call" else frame)

    def start(self) -> None:
        """Watch from here on."""
        if self._on:
            return
        self._at, self._on = os.fstat(self._log.fileno()).st_size, True
        self.starts += 1
        self._guard = jax.transfer_guard_host_to_device("log_explicit")
        self._guard.__enter__()
        sys.setprofile(self._profile)

    def stop(self) -> None:
        """Watch no longer, until the next `start`."""
        if not self._on:
            return
        sys.setprofile(None)
        self._guard.__exit__(None, None, None)
        self._uploads(sys._getframe(1))
        self._on = False


@contextmanager
def transfers(patch: pytest.MonkeyPatch) -> Generator[Transfers]:
    """What is copied between `start` and `stop` of the value this gives."""
    with tempfile.TemporaryFile() as log:
        found = Transfers(log)
        buffer, value = ArrayImpl.__buffer__, ArrayImpl._value

        def counted_buffer(self: Any, flags: int) -> memoryview:
            found.read()
            return buffer(self, flags)

        def counted_value(self: Any) -> Any:
            found.read()
            return value.fget(self)

        sys.stderr.flush()
        kept = os.dup(2)
        with patch.context() as m:
            m.setattr(ArrayImpl, "__buffer__", counted_buffer)
            m.setattr(ArrayImpl, "_value", property(counted_value))
            os.dup2(log.fileno(), 2)
            try:
                yield found
            finally:
                found.stop()
                os.dup2(kept, 2)
                os.close(kept)
                os.lseek(log.fileno(), 0, os.SEEK_SET)
                rest = [x for x in log.read().splitlines() if b"host-to-device transfer" not in x]
                os.write(2, b"\n".join(rest))
