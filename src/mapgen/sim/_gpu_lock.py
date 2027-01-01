"""Shared process-wide re-entrant lock serializing JAX and native CUDA Driver API device access."""

from __future__ import annotations

import threading
from typing import Final

# Serializes JAX device uploads/launches and native CUDA Driver API (NVRTC) context/kernel calls so
# concurrent worker threads (e.g. ``--jobs 2``) never contend on the primary CUDA context.
JAX_DEVICE_LOCK: Final = threading.RLock()

__all__ = ["JAX_DEVICE_LOCK"]
