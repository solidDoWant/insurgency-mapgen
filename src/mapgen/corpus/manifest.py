"""Reads a corpus's MANIFEST.json and checks the files it lists.

MANIFEST.json has a "maps" object: map name -> file name -> {"size", "sha256"}.
Each file lives at <corpus>/<map>/<file>. Other top-level keys (the game
build, notes) are informational.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

MANIFEST_NAME = "MANIFEST.json"
_CHUNK = 1 << 20


@dataclass(frozen=True)
class ListedFile:
    """One file the manifest lists, with the size and digest it must have."""

    map_name: str
    name: str
    size: int
    sha256: str

    @property
    def relative_path(self) -> Path:
        return Path(self.map_name) / self.name


class ManifestError(Exception):
    """The manifest is missing or is not in the expected format."""


def read_manifest(corpus: Path) -> list[ListedFile]:
    """Every file MANIFEST.json in corpus lists, sorted by map and name."""
    path = corpus / MANIFEST_NAME
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ManifestError(f"{path}: no manifest") from error
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ManifestError(f"{path}: cannot read: {error}") from error
    maps = document.get("maps") if isinstance(document, dict) else None
    if not isinstance(maps, dict):
        raise ManifestError(f'{path}: no "maps" object')
    listed = []
    for map_name, files in sorted(maps.items()):
        if not isinstance(files, dict):
            raise ManifestError(f"{path}: map {map_name!r} is not an object of files")
        for name, entry in sorted(files.items()):
            size = entry.get("size") if isinstance(entry, dict) else None
            digest = entry.get("sha256") if isinstance(entry, dict) else None
            if not isinstance(size, int) or isinstance(size, bool) or not isinstance(digest, str):
                raise ManifestError(f'{path}: {map_name}/{name} needs an integer "size" and a string "sha256"')
            listed.append(ListedFile(map_name, name, size, digest.lower()))
    return listed


def sha256_file(path: Path) -> str:
    """The hex SHA-256 digest of the file at `path`."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def verify(corpus: Path) -> tuple[int, list[str]]:
    """Checks every file the manifest lists: it exists, and its size and
    sha256 match. Returns the number of files listed and one message per
    problem (empty when the corpus matches its manifest).

    Raises ManifestError when the manifest itself can't be read."""
    listed = read_manifest(corpus)
    problems = []
    for item in listed:
        path = corpus / item.relative_path
        if not path.is_file():
            problems.append(f"{item.relative_path}: missing")
            continue
        size = path.stat().st_size
        if size != item.size:
            problems.append(f"{item.relative_path}: size {size}, manifest says {item.size}")
            continue
        digest = sha256_file(path)
        if digest != item.sha256:
            problems.append(f"{item.relative_path}: sha256 {digest}, manifest says {item.sha256}")
    return len(listed), problems
