"""Configuration keys that were removed, and the one check that refuses them.

A key that is simply unknown gives a vague error. A removed key gets its own: it names the key and says why it is
gone, so a config written for the old behaviour fails loudly and not by training something else.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any


def reject_removed_keys(
    values: Mapping[str, Any], removed: Collection[str], reason: str, error: type[Exception], where: str = ""
) -> None:
    """Raise `error` when `values` sets a key of `removed`. The message names every such key (sorted), then `reason`
    (what was removed and what happens now)."""
    found = sorted(set(values) & set(removed))
    if found:
        prefix = f"{where}: " if where else ""
        raise error(f"{prefix}removed key {', '.join(found)}: {reason}")
