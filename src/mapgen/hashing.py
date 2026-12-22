"""The one SHA-256 of a file, and what the code of a module is without its words."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

_CHUNK = 1 << 20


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
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()
