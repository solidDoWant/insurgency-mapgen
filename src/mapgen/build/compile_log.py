"""Reading a compile's result from ``compile-map``'s log, exit code and outputs.

A compile fails on a ``**** leaked ****`` line (a leak), and otherwise on a
vbsp/vvis/vrad line starting with ``Error`` or naming a ``MAX_MAP_`` overflow,
a non-zero exit, or a missing BSP (a compile error).
"""

from __future__ import annotations

import re
from typing import Literal

CompileStatus = Literal["ok", "compile_error", "leak"]

_LEAK = re.compile(r"\*\*\*\* leaked \*\*\*\*")
_ERROR = re.compile(r"^\s*Error\b|MAX_MAP_\w+")
MAX_ERRORS = 50


def read_compile_log(text: str, exit_code: int, bsp_written: bool) -> tuple[CompileStatus, list[str]]:
    """The compile's status and its error lines, in log order (at most :data:`MAX_ERRORS`)."""
    lines = [line.rstrip() for line in text.splitlines()]
    leaks = [line for line in lines if _LEAK.search(line)]
    if leaks:
        return "leak", leaks[:MAX_ERRORS]
    errors = [line for line in lines if _ERROR.search(line)]
    if exit_code != 0:
        errors.append(f"compile-map exited with status {exit_code}")
    elif not bsp_written:
        errors.append("the compile wrote no BSP")
    if errors:
        return "compile_error", errors[:MAX_ERRORS]
    return "ok", []
