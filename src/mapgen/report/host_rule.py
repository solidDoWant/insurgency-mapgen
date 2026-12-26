"""Which `Host` headers the live dashboard servers answer.

The servers have no login. A web page in the user's browser could point its own domain name at the server's
address (DNS rebinding) and then read the run folder as its own origin. The browser still sends that domain name
in `Host`, so answering only known names stops it. This is not access control: any other program can send any
`Host` it likes.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from typing import Final
from urllib.parse import urlsplit

from mapgen.report import dashboard as base

LOOPBACK_HOSTS: Final = frozenset({"127.0.0.1", "localhost"})


def _host_name(header: str) -> str | None:
    """The host name of a `Host` header in lower case, without brackets and port; None if it is not one."""
    if "@" in header:
        return None
    try:
        parts = urlsplit(f"//{header}")
        _ = parts.port  # raises on a port that is not a number
    except ValueError:
        return None
    return parts.hostname if parts.netloc == header else None


def _allowed_name(text: str) -> str:
    """One `--allow-host` value as `_host_name` would give it."""
    ipv6 = text.startswith("[") or text.count(":") > 1
    name = _host_name(f"[{text}]" if ipv6 and not text.startswith("[") else text)
    if name is None or "*" in text or (name != text.strip("[]").lower()):
        raise base.DashboardError(f"--allow-host takes one host name or address without a port, not {text!r}")
    return name


class HostRule:
    """The loopback names, the address the server listens on and the names of `allowed`; all with `allow_all`.

    A name matches exactly, without regard to case, with any port.
    """

    def __init__(self, listening: str, allowed: Iterable[str] = (), allow_all: bool = False) -> None:
        self.allow_all = allow_all
        self.names = LOOPBACK_HOSTS | {listening.lower()} | {_allowed_name(text) for text in allowed}

    def allows(self, header: str | None) -> bool:
        return self.allow_all or (header is not None and _host_name(header) in self.names)


def for_command(serve: bool, listening: str, allowed: Collection[str], allow_all: bool) -> HostRule | None:
    """The rule of `sim dashboard`, or None without `--serve`; the host flags need it."""
    if serve:
        return HostRule(listening, allowed, allow_all)
    if allowed or allow_all:
        raise base.DashboardError("--allow-host and --allow-all-hosts need --serve")
    return None
