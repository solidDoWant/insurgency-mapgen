"""Analyzers and generators for Insurgency (2014) co-op Checkpoint maps."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("mapgen")
except PackageNotFoundError:
    # Run from the source tree without installing (the engine check's CI step uses PYTHONPATH=src).
    __version__ = "0+unknown"
