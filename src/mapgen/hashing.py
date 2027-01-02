"""The one SHA-256 of a file, and what the code of a module is without its words."""

from __future__ import annotations

import ast
import hashlib
import threading
from collections import OrderedDict
from pathlib import Path

_CHUNK = 1 << 20
_SHA256_CACHE_LOCK = threading.Lock()
_SHA256_CACHE_MAX = 32
_SHA256_CACHE: OrderedDict[tuple[str, int, int], str] = OrderedDict()


def code_only(source: str | bytes) -> bytes:
    """What Python source does: its syntax tree without docstrings, so a comment or the layout changes nothing."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) and (
            ast.get_docstring(node, clean=False) is not None
        ):
            node.body = node.body[1:]
    return ast.dump(tree).encode()


def file_sha256(path: Path) -> str:
    """The hex SHA-256 digest of the file at `path`, read in chunks."""
    cache_key: tuple[str, int, int] | None = None
    try:
        st = path.stat()
        cache_key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    except OSError:
        cache_key = None
    if cache_key is not None:
        with _SHA256_CACHE_LOCK:
            cached = _SHA256_CACHE.get(cache_key)
            if cached is not None:
                _SHA256_CACHE.move_to_end(cache_key)
                return cached
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
    result = digest.hexdigest()
    if cache_key is not None:
        with _SHA256_CACHE_LOCK:
            _SHA256_CACHE[cache_key] = result
            _SHA256_CACHE.move_to_end(cache_key)
            while len(_SHA256_CACHE) > _SHA256_CACHE_MAX:
                _SHA256_CACHE.popitem(last=False)
    return result
