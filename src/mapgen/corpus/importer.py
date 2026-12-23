"""Builds the corpus directory from an Insurgency (2014) game install.

Layout of the install this reads (under `<game dir>/insurgency/`):

- `maps/<map>.bsp` and `maps/<map>.nav`, loose files;
- `insurgency_misc_dir.vpk`, the archive with the map scripts
  (`maps/<map>.txt`) and overviews (`resource/overviews/<map>.txt`), read
  with srctools' VPK reader;
- `steam.inf`, whose `PatchVersion` is the game build;
- the models the maps' props name (static props, and the solid entities that
  place a model), with the `.phy` physics model next to each where the game has
  one: loose under `models/`, or in any of the install's `*_dir.vpk` archives.

The checkpoint maps are the ones whose map script has a checkpoint block and
whose BSP is installed. A map that ships no nav of its own uses the nav its
script names with `navfile` (the game loads that base map's nav), and the
manifest says so.

The corpus holds the `.mdl` of every such prop the checkpoint maps use and
its `.phy`, at their game paths in lower case under `models/`, because the
sight analyzers count a prop as solid only when its `.phy` is in the corpus.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from srctools import Keyvalues
from srctools.keyvalues import KeyValError
from srctools.vpk import VPK, FileInfo

from mapgen.corpus.manifest import MANIFEST_NAME
from mapgen.geometry.collision import dynamic_props
from mapgen.hashing import file_sha256
from mapgen.model.bsp_file import open_bsp
from mapgen.model.mapscript import MapScriptError, parse_map_script

MISC_VPK = "insurgency_misc_dir.vpk"
GAME_NOTE = "Valve/New World Interactive content. Never commit, never push to a public registry."
SHIPPED_NAV = "shipped"

# Map and nav names become file and directory names in the output, so they
# are limited to plain file-name characters.
_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
# One component of a model path, which becomes a directory or file name.
_PATH_PART = re.compile(r"^[a-z0-9_][a-z0-9_.+-]*$")
MODELS_DIR = "models"


class CorpusImportError(Exception):
    """The install is missing something the corpus needs, or the output is unsafe."""


@dataclass(frozen=True)
class ImportResult:
    """What an import wrote: the maps, in order, and the game build."""

    maps: tuple[str, ...]
    build: str


def import_corpus(game_dir: Path, out: Path) -> ImportResult:
    """Write the corpus for every checkpoint map in the install at `game_dir`
    to `out`, with MANIFEST.json. Raises CorpusImportError on a missing file or an
    output directory inside a git work tree."""
    content = _content_dir(game_dir)
    _refuse_git_work_tree(out)
    build = _read_build(content / "steam.inf")
    vpk_path = content / MISC_VPK
    if not vpk_path.is_file():
        raise CorpusImportError(f"{vpk_path}: no such file")
    vpk = VPK(vpk_path)
    scripts = _checkpoint_scripts(vpk, content / "maps")
    if not scripts:
        raise CorpusImportError(f"{game_dir}: no checkpoint maps found")

    # Resolve every source first so a missing nav writes nothing.
    navs = {name: _find_nav(content / "maps", name, script) for name, script in sorted(scripts.items())}
    models = _find_models(content, sorted(scripts))
    maps: dict[str, dict[str, dict[str, object]]] = {}
    for name, script in sorted(scripts.items()):
        target = out / name
        target.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(content / "maps" / f"{name}.bsp", target / f"{name}.bsp")
        shutil.copyfile(navs[name][0], target / f"{name}.nav")
        (target / f"{name}.txt").write_bytes(script)
        overview = f"resource/overviews/{name}.txt"
        if overview in vpk:
            (target / "overview.txt").write_bytes(vpk[overview].read())
        else:
            (target / "overview.txt").unlink(missing_ok=True)
        files: dict[str, dict[str, object]] = {}
        for written in (f"{name}.bsp", f"{name}.nav", f"{name}.txt", "overview.txt"):
            path = target / written
            if path.is_file():
                files[written] = {"sha256": file_sha256(path), "size": path.stat().st_size}
        maps[name] = files

    model_files: dict[str, dict[str, object]] = {}
    for model, source in sorted(models.items()):
        path = out / model
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(source.read())
        model_files[model] = {"sha256": file_sha256(path), "size": path.stat().st_size}
    meshes = sum(1 for model in models if model.endswith(".mdl"))
    physics = len(models) - meshes

    document = {
        "build": build,
        "game": "Insurgency (2014)",
        "maps": maps,
        "models": model_files,
        "models_note": (
            f".mdl files used by the maps' static props, and the .phy physics models of those that have one "
            f"({physics} of {meshes}; the rest have no collision in game), at their game paths (lower case)."
        ),
        "navs": {name: note for name, (_, note) in navs.items()},
        "note": GAME_NOTE,
    }
    text = json.dumps(document, indent=2, sort_keys=True) + "\n"
    (out / MANIFEST_NAME).write_text(text, encoding="utf-8")
    return ImportResult(tuple(sorted(maps)), build)


def _content_dir(game_dir: Path) -> Path:
    """The `insurgency` content directory: under the install, or the directory itself."""
    for candidate in (game_dir / "insurgency", game_dir):
        if (candidate / MISC_VPK).is_file() or (candidate / "steam.inf").is_file():
            return candidate
    raise CorpusImportError(f"{game_dir}: not an Insurgency install (no insurgency/{MISC_VPK} or steam.inf)")


def _refuse_git_work_tree(out: Path) -> None:
    """Game content never goes into a git repository, so refuse to write into one."""
    for directory in (out.resolve(), *out.resolve().parents):
        if (directory / ".git").exists():
            raise CorpusImportError(
                f"{out}: inside the git work tree {directory}; write the corpus outside any repository"
            )


def _read_build(steam_inf: Path) -> str:
    try:
        lines = steam_inf.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as error:
        raise CorpusImportError(f"{steam_inf}: cannot read: {error}") from error
    for line in lines:
        key, sep, value = line.partition("=")
        if sep and key.strip().lower() == "patchversion" and value.strip():
            return f"PatchVersion {value.strip()}"
    raise CorpusImportError(f"{steam_inf}: no PatchVersion")


def _checkpoint_scripts(vpk: VPK, maps_dir: Path) -> dict[str, bytes]:
    """Map name -> script bytes, for every script in `maps/` with a checkpoint
    block whose BSP is installed."""
    found: dict[str, bytes] = {}
    for entry in vpk.fileinfos():
        path = PurePosixPath(entry.filename)
        name = path.stem
        if path.parent.as_posix().lower() != "maps" or path.suffix.lower() != ".txt" or not _NAME.match(name):
            continue
        if not (maps_dir / f"{name}.bsp").is_file():
            continue
        data = entry.read()
        try:
            parse_map_script(data.decode("utf-8", errors="replace"), name)
        except MapScriptError:
            continue
        found[name] = data
    return found


def _find_nav(maps_dir: Path, name: str, script: bytes) -> tuple[Path, str]:
    """The map's own nav, else the base map's nav the script names."""
    own = maps_dir / f"{name}.nav"
    if own.is_file():
        return own, SHIPPED_NAV
    base = _script_navfile(script, name)
    if base is not None:
        candidate = maps_dir / f"{base}.nav"
        if candidate.is_file():
            return candidate, f"shipped {base}.nav (the game loads the base map's nav when <map>.nav is missing)"
    raise CorpusImportError(f"{name}: no {own.name}, and no base-map nav named by the script's navfile")


class _Source:
    """One installed file: loose on disk or inside a VPK."""

    def __init__(self, loose: Path | None = None, packed: FileInfo | None = None) -> None:
        self._loose = loose
        self._packed = packed

    def read(self) -> bytes:
        if self._loose is not None:
            return self._loose.read_bytes()
        assert self._packed is not None
        return self._packed.read()


def _find_models(content: Path, names: list[str]) -> dict[str, _Source]:
    """Corpus path -> installed file, for the `.mdl` of every static prop and solid prop entity in the
    named maps and the `.phy` next to it where the install has one. A loose
    file wins over a packed one; VPKs are searched in name order. An entity's model that the install does not have
    is left out (the map can pack it); the region export's check names one that is nowhere."""
    installed: dict[str, _Source] = {}
    loose_root = content / MODELS_DIR
    if loose_root.is_dir():
        for path in sorted(loose_root.rglob("*")):
            if path.is_file():
                installed.setdefault(path.relative_to(content).as_posix().lower(), _Source(loose=path))
    for vpk_path in sorted(content.glob("*_dir.vpk")):
        for entry in VPK(vpk_path).fileinfos():
            key = entry.filename.replace("\\", "/").lower()
            if key.startswith(f"{MODELS_DIR}/"):
                installed.setdefault(key, _Source(packed=entry))

    found: dict[str, _Source] = {}
    for name in names:
        bsp_path = content / "maps" / f"{name}.bsp"
        try:
            bsp = open_bsp(bsp_path)
            props = bsp.props
            entities = dynamic_props(bsp)
        except (OSError, ValueError, KeyError) as error:
            raise CorpusImportError(f"{bsp_path}: cannot read its static props: {error}") from error
        static = {prop.model for prop in props}
        for raw in sorted(static | {prop.model for prop in entities}):
            model = _model_path(name, raw)
            if model not in installed:
                if raw not in static:
                    continue
                raise CorpusImportError(f"{name}: static prop model {model} is not in the install")
            found[model] = installed[model]
            physics = model.removesuffix(".mdl") + ".phy"
            if physics in installed:
                found[physics] = installed[physics]
    return found


def _model_path(name: str, raw: str) -> str:
    """A static prop's model name from a BSP as a lower-case corpus path under
    `models/`; the name is untrusted, so anything else is refused."""
    parts = raw.replace("\\", "/").lower().split("/")
    if (
        len(parts) < 2
        or parts[0] != MODELS_DIR
        or not parts[-1].endswith(".mdl")
        or not all(_PATH_PART.match(part) for part in parts)
    ):
        raise CorpusImportError(f"{name}: static prop model name {raw!r} is not a path under {MODELS_DIR}/")
    return "/".join(parts)


def _script_navfile(script: bytes, name: str) -> str | None:
    try:
        root = Keyvalues.parse(script.decode("utf-8", errors="replace"), filename=f"{name}.txt")
    except KeyValError:
        return None
    for block in (root, *(child for child in root if child.has_children())):
        for child in block:
            if child.name == "navfile" and not child.has_children() and _NAME.match(child.value):
                return child.value
    return None
