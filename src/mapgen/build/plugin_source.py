"""The puppet plugin's source that an engine check may carry, and how the worker builds it.

An engine check tests the plugin of a pull request, not only the one baked into the builder image. Its
upload may hold the plugin's source under ``PLUGIN_DIR``: the ``.sp`` and ``.inc`` files and the
gamedata files (``NAME.games.txt``) of ``images/builder/sourcemod/``. The worker compiles
``PLUGIN_MAIN`` with the image's ``spcomp`` and loads the result in place of the baked plugin, for that
check only. Compiled plugins and extensions (``.smx``, ``.so``) are refused: the service runs only code
it compiled itself.

Upload names are untrusted: each must be ``PLUGIN_DIR/NAME`` with a plain name of the allowed kinds, so
no name can leave the check's own folder.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping

PLUGIN_DIR = "plugin"
PLUGIN_MAIN = "mapgen_puppet.sp"
# spcomp's output when the check compiled the upload's plugin; served with the check's files.
PLUGIN_COMPILE_LOG = "plugin-compile.log"
# More files than the plugin has, and few enough that an upload's read cost stays bounded.
MAX_PLUGIN_FILES = 24
SOURCE_NAME = re.compile(r"[A-Za-z0-9_]{1,64}\.(?:sp|inc|games\.txt)")
GAMEDATA_SUFFIX = ".games.txt"
# What a build of the plugin or a SourceMod extension looks like; refused with its own message.
BINARY_SUFFIXES = (".smx", ".so", ".dll", ".dylib", ".ext", ".o", ".a")


class PluginSourceError(ValueError):
    """The upload's plugin files are not plugin source the service may compile."""


def is_plugin_member(name: str) -> bool:
    return name.startswith(PLUGIN_DIR + "/")


def check_plugin_files(files: Mapping[str, bytes]) -> dict[str, bytes]:
    """The plugin files of an upload keyed by their plain names; raises ``PluginSourceError``.

    ``files`` holds the upload members under ``PLUGIN_DIR``. An empty mapping is fine: the check then
    runs the baked plugin.
    """
    plain: dict[str, bytes] = {}
    for member, content in sorted(files.items()):
        name = member.removeprefix(PLUGIN_DIR + "/")
        if name.lower().endswith(BINARY_SUFFIXES):
            raise PluginSourceError(
                f"{member!r} is a compiled plugin or an extension; send the plugin's source, the service compiles it"
            )
        if not SOURCE_NAME.fullmatch(name):
            raise PluginSourceError(
                f"{member!r} is not plugin source: expected {PLUGIN_DIR}/NAME.sp, NAME.inc or NAME{GAMEDATA_SUFFIX}"
            )
        if b"\0" in content:
            raise PluginSourceError(f"{member!r} is binary, not source text")
        plain[name] = content
    if plain and PLUGIN_MAIN not in plain:
        raise PluginSourceError(f"the plugin source has no {PLUGIN_DIR}/{PLUGIN_MAIN}")
    return plain


def source_sha256(files: Mapping[str, bytes]) -> str:
    """One hash of the plugin source: each file's name, size and bytes, in name order."""
    digest = hashlib.sha256()
    for name, content in sorted(files.items()):
        digest.update(f"{name}\0{len(content)}\0".encode())
        digest.update(content)
    return digest.hexdigest()
